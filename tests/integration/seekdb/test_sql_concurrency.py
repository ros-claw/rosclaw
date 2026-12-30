"""Concurrency and idempotency against a disposable loopback SeekDB database."""

from __future__ import annotations

import math
import os
import threading
import time
import uuid

import pytest

from rosclaw.memory.seekdb_client import SeekDBSQLStore

pytestmark = pytest.mark.integration


@pytest.fixture
def store():
    yield from _disposable_store()


@pytest.fixture
def migration_target():
    yield from _disposable_store()


def _disposable_store():
    port = os.getenv("ROSCLAW_TEST_SEEKDB_RESTORE_PORT")
    if not port:
        pytest.skip("requires a disposable SeekDB server")
    database = f"concurrency_{uuid.uuid4().hex}"
    dsn = f"seekdb://root@127.0.0.1:{int(port)}/{database}"
    source = SeekDBSQLStore(dsn, initialize_schema=True)
    source.connect()
    try:
        yield source
    finally:
        source.disconnect()
        import pymysql

        with (
            pymysql.connect(host="127.0.0.1", port=int(port), user="root") as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute(f"DROP DATABASE `{database}`")


def _writer(store: SeekDBSQLStore, robot_id: str, count: int, errors: list, latencies: list[float]) -> None:
    for i in range(count):
        try:
            store.insert(
                "experience_graph",
                {
                    "id": f"{robot_id}_{i}",
                    "event_type": "praxis",
                    "robot_id": robot_id,
                    "timestamp": time.time(),
                    "instruction": f"action {i}",
                    "outcome": "SUCCESS" if i % 2 == 0 else "FAILED",
                },
            )
            # A committed fact must be readable immediately, without index
            # refresh, polling, or a retry hiding the first failed read.
            started = time.perf_counter()
            key = f"{robot_id}_{i}"
            rows = store.query("experience_graph", filters={"id": key}, limit=2)
            elapsed = (time.perf_counter() - started) * 1000
            if [(row["id"], row["robot_id"], row["instruction"]) for row in rows] != [
                (key, robot_id, f"action {i}")
            ]:
                raise AssertionError(f"wrong committed fact for {key}")
            latencies.append(elapsed)
        except Exception as exc:  # noqa: BLE001
            errors.append(("writer", robot_id, i, exc))


def _reader(
    store: SeekDBSQLStore, robot_ids: list[str], stop_event: threading.Event, errors: list
) -> None:
    while not stop_event.wait(0.002):
        try:
            store.query(
                "experience_graph",
                filters={"robot_id": robot_ids[len(robot_ids) // 2]},
                order_by="-timestamp",
                limit=10,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(("reader", exc))
        time.sleep(0.001)


def _preloader(store: SeekDBSQLStore, errors: list) -> None:
    """Simulate a background preloader that repeatedly connects and counts."""
    try:
        store.connect()
        store.count("experience_graph", {})
        store.query("experience_graph", limit=1)
    except Exception as exc:  # noqa: BLE001
        errors.append(("preloader", exc))


def test_seekdb_store_concurrent_writers_readers_preloader(store: SeekDBSQLStore, record_property) -> None:

    errors: list = []
    writer_count = 8
    records_per_writer = 250
    robot_ids = [f"robot_{i}" for i in range(writer_count)]

    stop_readers = threading.Event()
    reader_threads = [
        threading.Thread(target=_reader, args=(store, robot_ids, stop_readers, errors))
        for _ in range(8)
    ]
    for t in reader_threads:
        t.start()

    latencies: list[float] = []
    writer_threads = [
        threading.Thread(target=_writer, args=(store, robot_ids[i], records_per_writer, errors, latencies))
        for i in range(writer_count)
    ]
    for t in writer_threads:
        t.start()

    # Preloader thread that periodically reconnects/queries.
    preloader_threads = [
        threading.Thread(target=_preloader, args=(store, errors)) for _ in range(1)
    ]
    for t in preloader_threads:
        t.start()

    for t in writer_threads:
        t.join()

    stop_readers.set()
    for t in reader_threads:
        t.join()

    for t in preloader_threads:
        t.join()

    latencies.sort()
    record_property("exact_sql_attempts", writer_count * records_per_writer)
    record_property("exact_sql_hits", len(latencies))
    if latencies:
        for pct in (50, 95, 99):
            record_property(f"exact_sql_p{pct}_ms", latencies[math.ceil(pct * len(latencies) / 100) - 1])
    assert not errors, f"Concurrent operations raised exceptions: {errors[:10]}"

    assert len(latencies) == writer_count * records_per_writer
    total = store.count("experience_graph", {})
    assert total == writer_count * records_per_writer

    for i in range(writer_count):
        count = store.count("experience_graph", {"robot_id": robot_ids[i]})
        assert count == records_per_writer


def test_seekdb_store_upsert_no_lost_update(store: SeekDBSQLStore) -> None:
    """Concurrent inserts with the same id must not raise or duplicate rows."""

    errors: list = []
    threads: list[threading.Thread] = []

    def _upsert(i: int) -> None:
        try:
            store.insert(
                "experience_graph",
                {
                    "id": "shared",
                    "event_type": "praxis",
                    "robot_id": f"r{i}",
                    "timestamp": float(i),
                    "instruction": f"action {i}",
                    "outcome": "SUCCESS",
                },
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    for i in range(20):
        threads.append(threading.Thread(target=_upsert, args=(i,)))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Upserts raised exceptions: {errors[:10]}"
    rows = store.query("experience_graph", filters={"id": "shared"})
    assert len(rows) == 1
    assert rows[0]["robot_id"].startswith("r")


def test_real_sql_round_trip_and_compound_indexes(store):
    client = store
    record_id = client.insert(
        "experience_graph",
        {
            "id": "exp2",
            "event_type": "praxis",
            "robot_id": "r2",
            "timestamp": 2.0,
            "instruction": "move arm",
            "cot_trace": ["step1", "step2"],
            "tags": ["grasp", "red"],
        },
    )
    assert record_id is not None

    results = client.query("experience_graph", filters={"robot_id": "r2"})
    assert len(results) == 1
    assert results[0]["instruction"] == "move arm"
    # JSON fields deserialized
    assert results[0]["cot_trace"] == ["step1", "step2"]
    assert results[0]["tags"] == ["grasp", "red"]

    count = client.count("experience_graph")
    assert count == 1

    with store._connection as conn, conn.cursor() as cursor:
        cursor.execute("SHOW INDEX FROM experience_graph")
        indexes = {}
        for row in cursor.fetchall():
            indexes.setdefault(row["Key_name"], {})[row["Seq_in_index"]] = row["Column_name"]
        for suffix in ("timestamp", "outcome"):
            assert indexes[f"idx_experience_graph_robot_id_{suffix}"] == {1: "robot_id", 2: suffix}
    for i in range(1000):
        store.insert(
            "experience_graph",
            {
                "id": f"exp_{i}",
                "event_type": "praxis",
                "robot_id": "r1",
                "timestamp": float(i),
            },
        )
    t0 = time.perf_counter()
    hits = store.query("experience_graph", {"robot_id": "r1"}, order_by="-timestamp", limit=10)
    assert time.perf_counter() - t0 < 0.1
    assert [row["id"] for row in hits] == [f"exp_{i}" for i in range(999, 989, -1)]
    assert store.count("experience_graph", {"robot_id": "r1"}) == 1000
    store.insert("memory_items", {"id": "m1", "robot_id": "r1", "memory_type": "failure"})
    assert store.read_memory_items([]) == {}
    ids = [f"missing_{i}" for i in range(256)] + ["m1", "m1"]
    assert store.read_memory_items(ids)["m1"]["robot_id"] == "r1"


def test_evolution_roundtrip(store, tmp_path):
    from rosclaw.evolution.orchestrator.storage.local_store import LocalStore
    from rosclaw.evolution.repository import EvolutionRepository

    cache = LocalStore(str(tmp_path / "auto"))
    repo = EvolutionRepository(store, cache)
    repo.save("patches", "patch_1", {"changes": {"force": 300}})
    assert repo.load("patches", "patch_1")["changes"] == {"force": 300}
    assert repo.list_keys("patches") == ["patch_1"]


def test_knowledge_usage_events(store):
    store.insert(
        "knowledge_usage_events",
        {"id": "use_1", "knowledge_unit_id": "ku_1", "verdict": "useful"},
    )
    assert store.count("knowledge_usage_events", {}) == 1


def test_advice_citations_and_attempts_survive_reconnect(store):
    """Inspect durable rows after failed coverage, retry, replay and a revoked dependency."""
    from types import SimpleNamespace

    from rosclaw.knowledge.contracts import AdviceRecommendationV2, HowExplanationV1
    from rosclaw.knowledge.facade import KnowledgeFacade
    from rosclaw.knowledge.know_client import KnowUnavailableError
    from rosclaw.knowledge.usage_ledger import KnowledgeUsageLedger
    from rosclaw.knowledge.usage_tracker import KnowledgeUsageTracker
    from tests.knowledge.conftest import FakeHow, FakeKnow, make_reference_pack

    pack = make_reference_pack()
    first = pack.items[0]
    second = first.model_copy(deep=True)
    second.rank = 2
    second.knowledge_unit_ids = ["unit_2"]
    second.evidence_refs[0].evidence_id = "ev_2"
    pack.items.append(second)
    support = pack.model_copy(deep=True, update={"reference_pack_id": "support"})
    sources = {"pack_1": pack, "support": support}
    know = FakeKnow(pack)
    know.get_reference_pack = sources.get
    how = FakeHow(pack, know)
    recommendation = AdviceRecommendationV2(
        action_type="inspect",
        description="check",
        rationale="scope",
        knowledge_unit_ids=["unit_1", "unit_2"],
        evidence_refs=first.evidence_refs.copy(),
    )

    explanation = None

    def advise(req):
        result = how.advise(req)
        result.recommendations = [recommendation]
        result.explanation = explanation
        return result

    facade = KnowledgeFacade(SimpleNamespace(know=know, how=SimpleNamespace(advise=advise)))
    tracker = KnowledgeUsageTracker(None, facade, usage_ledger=KnowledgeUsageLedger(store))
    tracker.subscribe()
    request = {
        "request_id": "r",
        "mode": "consult",
        "query": "q",
        "context": {"runtime": {"task": "current"}},
    }
    try:
        refs = {}
        for attempt, required in (("A", (support,)), ("B", ())):
            _, refs[attempt] = facade.tracked_reference_pack(
                query="q",
                context={},
                scope="site",
                attempt=attempt,
                role="r",
                required_packs=required,
            )
            assert refs[attempt] is not None
        with pytest.raises(KnowUnavailableError):
            facade.advise(request, usage=refs["B"])
        assert not store.query("knowledge_usage_events", {"verdict": "advised"})
        recommendation.evidence_refs.extend(second.evidence_refs)
        explanation = HowExplanationV1(
            advice_id="advice_1",
            mode="consult",
            reference_pack_id="pack_1",
            knowledge_rejected=[
                {
                    "knowledge_unit_ids": ["unit_2"],
                    "title": "other system",
                    "compatibility": "incompatible",
                    "accepted": False,
                    "reasons": ["incompatible"],
                    "evidence_ids": ["ev_2"],
                }
            ],
        )
        with pytest.raises(KnowUnavailableError):
            facade.advise(request, usage=refs["B"])
        store.disconnect()
        store.connect()
        assert not store.query("knowledge_usage_events", {"verdict": "advised"})
        explanation = None
        del sources["support"]
        with pytest.raises(KnowUnavailableError):
            facade.advise(request, usage=refs["A"])
        for _ in range(2):
            assert facade.advise(request, usage=refs["B"]).advice_id == "advice_1"
    finally:
        tracker.unsubscribe()

    store.disconnect()
    store.connect()
    rows = store.query("knowledge_usage_events")
    expected = {
        (attempt, refs[attempt].key, unit, "presented", None)
        for attempt in refs
        for unit in ("unit_1", "unit_2")
    }
    expected.update(
        ("B", refs["B"].key, unit, "advised", "advice_1") for unit in ("unit_1", "unit_2")
    )
    assert len(rows) == len(expected)
    assert {
        (r["task_id"], r["usage_id"], r["knowledge_unit_id"], r["verdict"], r["advice_id"])
        for r in rows
    } == expected


def test_withdrawn_support_cannot_credit_an_outcome_after_verification(store):
    """A late withdrawal must leave only presentation and adoption in SQL."""
    from types import SimpleNamespace

    from rosclaw.knowledge.facade import KnowledgeFacade
    from rosclaw.knowledge.usage_ledger import KnowledgeUsageLedger
    from rosclaw.knowledge.usage_tracker import KnowledgeUsageTracker
    from tests.knowledge.conftest import FakeKnow, make_reference_pack

    primary = make_reference_pack()
    primary.items[0].knowledge_unit_ids = ["first", "second"]
    support = primary.model_copy(deep=True, update={"reference_pack_id": "exception"})
    know = FakeKnow(primary)
    packs = {"exception": support, "pack_1": primary}
    verified = False

    def verify(ref, episode, receipt, unit):
        nonlocal verified
        verified = True
        return "a" * 64

    def read(key):
        if verified and key == "pack_1":
            # A separate client withdraws the earlier reference without notifying us.
            packs.pop("exception", None)
        return packs.get(key)

    know.get_reference_pack = read
    facade = KnowledgeFacade(SimpleNamespace(know=know))
    ledger = KnowledgeUsageLedger(store)
    tracker = KnowledgeUsageTracker(None, facade, usage_ledger=ledger, verifier=verify)
    tracker.subscribe()
    try:

        def start(task, required):
            _, ref = facade.tracked_reference_pack(
                query="check",
                context={},
                scope="test",
                attempt=task,
                role="reader",
                required_packs=required,
            )
            assert ref is not None
            return ref

        joined = start("joined", (support,))
        independent = start("independent", ())
        assert tracker.adopt(joined, episode="a", units=["first"])
        assert tracker.adopt(independent, episode="b", units=["second"])
        assert not tracker.settle(joined, episode="a", receipt="receipt-a", success=True)
        assert tracker.settle(independent, episode="b", receipt="receipt-b", success=True)
        assert verified and not tracker.tracked_count and not tracker.stats["ledger_failed"]
    finally:
        tracker.unsubscribe()
    store.disconnect()
    store.connect()
    events = store.query("knowledge_usage_events")
    assert len(events) == 8
    assert {row["verdict"] for row in events if row["usage_id"] == joined.key} == {
        "presented",
        "used",
    }
    assert {row["receipt_id"] for row in events if row["receipt_id"]} == {"receipt-b"}
    totals = ledger.aggregate()
    assert [totals[key]["presented_count"] for key in ("first", "second")] == [2, 2]
    assert [totals[key]["useful_count"] for key in ("first", "second")] == [0, 1]


@pytest.mark.parametrize("loss", ["second_unit", "before_commit", "after_commit"])
def test_knowledge_usage_ledger_failure_isolates_one_attempt(store, monkeypatch, loss):
    """No feedback on an ambiguous write. Reconnect to inspect the actual committed set."""
    from types import SimpleNamespace

    from rosclaw.knowledge.facade import KnowledgeFacade
    from rosclaw.knowledge.usage_ledger import KnowledgeUsageLedger
    from rosclaw.knowledge.usage_tracker import KnowledgeUsageTracker
    from tests.knowledge.conftest import FakeHow, FakeKnow, make_reference_pack

    pack = make_reference_pack()
    pack.items[0].knowledge_unit_ids = ["first", "second"]
    know = FakeKnow(pack)
    facade = KnowledgeFacade(SimpleNamespace(know=know, how=FakeHow(pack, know)))
    ledger = KnowledgeUsageLedger(store)
    tracker = KnowledgeUsageTracker(
        None, facade, usage_ledger=ledger, verifier=lambda *_: "a" * 64, send_feedback=True
    )
    tracker.subscribe()
    table = "knowledge_usage_events"
    insert = store.insert
    injected = []

    def fail_last_row(name, row):
        if row.get("knowledge_unit_id") == "second" and row.get("verdict") == "useful":
            if loss == "second_unit":
                injected.append(loss)
                raise OSError("last row unavailable")
            value = insert(name, row)
            conn = store._row_tx.connection

            read_ok = conn._read_ok_packet

            def disconnect():
                if loss == "after_commit":
                    # Consume the server OK, then lose it before the store sees it.
                    read_ok()
                injected.append(loss)
                conn.close()
                raise ConnectionError("missing commit reply")

            if loss == "before_commit":
                disconnect()
            monkeypatch.setattr(conn, "_read_ok_packet", disconnect)
            return value
        return insert(name, row)

    def start(task):
        _, ref = facade.tracked_reference_pack(
            query="q", context={}, scope="site", attempt=task, role="reader"
        )
        assert tracker.adopt(ref, episode=task, units=["first", "second"])
        return ref

    try:
        first, other = start("a"), start("b")
        with monkeypatch.context() as patch:
            patch.setattr(store, "insert", fail_last_row)
            assert not tracker.settle(first, episode="a", receipt="r-a", success=True)
        assert injected == [loss]
        assert tracker.stats["ledger_failed"] == 1 and not know.feedback
        assert not tracker.retry(first)
        assert not tracker.settle(first, episode="a", receipt="r-a", success=True)
        assert tracker.settle(other, episode="b", receipt="r-b", success=True)
        assert [item.receipt_ref for item in know.feedback] == ["r-b", "r-b"]
    finally:
        tracker.unsubscribe()
    store.disconnect()
    store.connect()
    rows = store.query(table)
    for task in ("a", "b"):
        committed = task == "b" or loss == "after_commit"
        expected = ["presented", "used"]
        if committed:
            expected += ["outcome_success", "useful"]
        for unit in ("first", "second"):
            stages = [
                row["verdict"]
                for row in rows
                if row["task_id"] == task and row["knowledge_unit_id"] == unit
            ]
            assert sorted(stages) == sorted(expected)
    assert len(rows) == (16 if loss == "after_commit" else 12)


def test_sql_rule_evidence(store):
    from rosclaw.how.rule_efficacy import RecoveryRule, record_outcome_atomic

    client = store
    rule = RecoveryRule("r1", "sig", {})
    client.insert("heuristic_rules", rule.to_record())
    assert record_outcome_atomic(client, "r1", True, evidence_ref="evt_1")
    assert record_outcome_atomic(client, "r1", False)
    row = client.query("heuristic_rules", {"id": "r1"}, limit=1)[0]
    assert row["success_count"] == 1
    assert row["failure_count"] == 1
    assert row["evidence_count"] == 1  # only one evidence_ref given
    assert row["last_validated_at"] is not None


def test_lineage_schema(store):
    store.insert("execution_receipts", {"id": "r1", "action_id": "a1", "final_state": "SUCCEEDED"})
    store.insert(
        "lineage_edges",
        {
            "id": "l1",
            "from_type": "receipt",
            "from_id": "r1",
            "relation": "generated_from",
            "to_type": "action",
            "to_id": "a1",
        },
    )
    assert store.count("execution_receipts", {}) == 1
    assert store.count("lineage_edges", {}) == 1


def test_sql_memory_evidence(store):
    from rosclaw.memory.models import MemoryItem
    from rosclaw.memory.repository import MemoryRepository

    client = store
    repo = MemoryRepository(client)
    memory_id = repo.store(
        MemoryItem(
            memory_type="failure",
            robot_id="sim",
            title="fall",
            document="fail",
            evidence_refs=["e1"],
        )
    )
    trace = repo.trace(memory_id)
    assert trace["traceable"]
    assert client.count("memory_items") == 1
    assert client.count("memory_evidence") == 1


def test_sql_delete(store):
    c = store
    c.insert(
        "experience_graph", {"id": "e1", "robot_id": "r1", "timestamp": 1.0, "event_type": "t"}
    )
    assert c.count("experience_graph") == 1
    assert c.delete("experience_graph", "e1") is True
    assert c.count("experience_graph") == 0

    for i in range(5):
        c.insert(
            "experience_graph",
            {
                "id": f"e{i}",
                "robot_id": "r1",
                "outcome": "failure" if i < 3 else "success",
                "timestamp": float(i),
                "event_type": "t",
            },
        )
    deleted = c.delete_where("experience_graph", {"outcome": "failure"})
    assert deleted == 3
    assert c.count("experience_graph") == 2


@pytest.mark.parametrize("keyword_fallback", [False, True])
def test_verified_cleaning_memory_is_searchable_after_reopen(
    store, monkeypatch, keyword_fallback, tmp_path
):
    from rosclaw.connectors.ros.practice import RosPracticeAdapter
    from rosclaw.core.event_bus import Event, EventBus
    from rosclaw.memory.interface import MemoryInterface

    if keyword_fallback:
        import rosclaw.memory.interface as memory_module
        import rosclaw.memory.tokenizer as tokenizer_module

        monkeypatch.setattr(memory_module, "_HAS_SKLEARN", False)
        monkeypatch.setattr(memory_module, "_HAS_BM25", False)
        monkeypatch.setattr(tokenizer_module, "_HAS_JIEBA", False)

    bus = EventBus()
    memory = MemoryInterface("test_body", bus, store)
    memory.initialize()
    adapter = RosPracticeAdapter(bus)
    adapter.initialize()
    verification = {
        "body_id": "test_body",
        "mission_id": "verified_cleaning",
        "success": True,
        "verification_status": "PASS",
        "execution_receipts": [
            {
                "capability_id": "coverage.execute",
                "started_at": "2026-10-05T01:59:18.006043Z",
                "finished_at": "2026-10-05T02:10:33.396563Z",
                "final_state": "COMPLETED",
            }
        ],
    }
    bus.publish(
        Event(
            topic="rosclaw.ros.verification.completed",
            payload={
                "mission_id": "verified_cleaning",
                "verification": verification,
            },
            source="test",
        )
    )
    adapter.stop()
    memory.stop()

    reopened = MemoryInterface("test_body", seekdb_client=SeekDBSQLStore(store._url))
    reopened.initialize()
    try:
        for query in (
            "complete room cleaning",
            "cleaning coverage",
            "区域清扫",
            "完成整个房间清扫。",
            "clean the entire room",
        ):
            results = reopened.find_similar_experiences(query, outcome_filter="success")
            assert results[0]["id"] == "verified_cleaning"
            assert results[0]["duration_sec"] == pytest.approx(675.39052)
            assert results[0]["metadata"]["raw"]["verification"] == verification
    finally:
        reopened.stop()

    import json

    from integrations.ros_probe.acceptance.simulation_memory import verified_experience

    monkeypatch.setenv("ROSCLAW_SIM_SEEKDB_URL", store._url)
    row, queries = verified_experience(verification, 675.39052)
    assert row["id"] == "verified_cleaning"
    assert len(queries) == 5 and set(queries.values()) == {row["id"]}
    with pytest.raises(RuntimeError, match="persistence"):
        verified_experience({**verification, "body_id": "other"}, 675.39052)
    with pytest.raises(RuntimeError, match="persistence"):
        verified_experience(verification, 1.0)

    if not keyword_fallback:

        from integrations.ros_probe.acceptance.memory_reuse import run
        from tests.legacy_archive import seed_archive

        archive = tmp_path / "legacy.sqlite"
        verifier = tmp_path / "verification.json"
        output = tmp_path / "result"
        verifier.write_text(json.dumps(verification))
        store.connect()
        seed_archive(archive, "experience_graph", store.query("experience_graph"))
        original = archive.read_bytes()
        run(
            archive, verifier, output, test_port=int(os.environ["ROSCLAW_TEST_SEEKDB_RESTORE_PORT"])
        )
        assert archive.read_bytes() == original
        result = json.loads((output / "acceptance.json").read_text())
        assert result["status"] == "PASS"
        assert result["record_count_after_double_replay"] == 1
        snapshot = tmp_path / "verified-experience.json"
        snapshot.write_text(json.dumps(row))
        replay = tmp_path / "replay"
        run(
            snapshot, verifier, replay, test_port=int(os.environ["ROSCLAW_TEST_SEEKDB_RESTORE_PORT"])
        )
        assert json.loads((replay / "acceptance.json").read_text())["status"] == "PASS"
        snapshot.write_text(json.dumps({**row, "robot_id": "other"}))
        with pytest.raises(ValueError, match="binding"):
            run(snapshot, verifier, tmp_path / "invalid", test_port=1)


def test_episode_scope_precedes_limit_and_survives_reconnect(store, tmp_path):
    from rosclaw.practice.query import PracticeQuery

    for i in range(10):
        store.insert(
            "episodes",
            {
                "id": f"id{i}",
                "started_at": float(i),
                "robot_id": "bot",
                "outcome": "ok",
                "metadata": {
                    "body_id": "Left" if i else "left",
                    "skill_id": "pick",
                    "episode_id": "stale",
                    "robot_id": "other",
                },
            },
        )
    store.disconnect()
    with PracticeQuery(tmp_path, seekdb_client=store) as query:
        rows = query.list_episodes("left", "pick", "ok", limit=1)
        assert [(row["episode_id"], row["robot_id"]) for row in rows] == [("id0", "bot")]
        assert query.list_episodes("left", "other") == []
        assert query.list_episodes(outcome="failed") == []
        assert not list(tmp_path.iterdir())


def test_memory_failure_rolls_back_before_projection(store, monkeypatch):
    from unittest.mock import Mock

    from rosclaw.memory.models import MemoryItem
    from rosclaw.memory.repository import MemoryRepository

    projection = Mock()
    repo = MemoryRepository(store, projection=projection)
    old = MemoryItem("body", "sim", "old", "old", evidence_refs=["old"])
    new = MemoryItem("body", "sim", "new", "new", evidence_refs=["new"])
    repo.store(old)
    projection.reset_mock()
    original = store.claim_row

    def fail_evidence(table, row):
        if table == "memory_evidence":
            # count uses another pooled connection, so only committed rows are visible
            assert store.count("memory_items") == 1
            raise RuntimeError("evidence unavailable")
        return original(table, row)

    with monkeypatch.context() as patch:
        patch.setattr(store, "claim_row", fail_evidence)
        with pytest.raises(RuntimeError, match="evidence unavailable"):
            repo.supersede(old.memory_id, new)
        with pytest.raises(RuntimeError, match="evidence unavailable"):
            repo.merge_into(old.memory_id, new)
    assert repo.get(old.memory_id).status == "active"
    assert repo.get(old.memory_id).evidence_refs == ["old"]
    assert repo.get(new.memory_id) is None
    assert store.count("memory_evidence") == 1
    projection.project.assert_not_called()
    repo.supersede(old.memory_id, new)
    assert repo.get(old.memory_id).status == "superseded"
    assert len(repo.evidence_for(new.memory_id)) == 2
    assert projection.project.call_count == 2


def test_recording_transaction_and_robot_isolation(store, monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from rosclaw.memory.interface import MemoryInterface
    from tests.test_memory_ingest_practice_episode import _make_episode

    session = _make_episode(tmp_path, "ep")
    path = session / "raw/events.jsonl"
    path.write_text(path.read_text() + '\n{"payload":{"depth_ref":"d.png"}}')
    mem = MemoryInterface("d405_lab_01", seekdb_client=store)
    original = store.insert

    def fail_frame(table, row):
        if table == "artifacts" and row["uri"] == "d.png":
            raise RuntimeError("frame write failed")
        return original(table, row)

    with monkeypatch.context() as patch:
        patch.setattr(store, "insert", fail_frame)
        with pytest.raises(RuntimeError, match="frame write failed"):
            mem.ingest_episode("ep", tmp_path)
    for table in ("memory_items", "memory_evidence", "experience_graph", "artifacts"):
        assert store.count(table) == 0

    barrier = threading.Barrier(2)

    def ingest():
        barrier.wait(timeout=5)
        return mem.ingest_episode("ep", tmp_path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(ingest) for _ in range(2)]
        results = [job.result(timeout=15) for job in jobs]
    assert sorted(r["replayed"] for r in results) == [False, True]
    assert store.count("memory_items") == 1
    assert store.count("memory_evidence") == 3
    assert store.count("artifacts") == 2
    other = MemoryInterface("D405_lab_01", seekdb_client=store)
    assert other.get_experience("ep") is None
    assert other.get_statistics()["total_experiences"] == 0
    assert not other.delete_experience("ep")
    assert mem.get_experience("ep")

    assert store.active_memory_counts("D405_lab_01") == {}
    assert store.active_memory_counts("d405_lab_01") == {"episodic": 1}
    with pytest.raises(ValueError, match="identity conflict"):
        other.store_experience("ep", "test", "cannot overwrite")
    path.write_text(path.read_text().replace("d.png", "x.png"))
    assert mem.ingest_episode("ep", tmp_path)["status"] == "error"
    assert store.count("artifacts", {"uri": "x.png"}) == 0


def test_recording_preserves_sparse_ownership_on_retry(store, tmp_path):
    import json

    from rosclaw.memory.interface import MemoryInterface
    from tests.test_memory_ingest_practice_episode import _make_episode

    session = _make_episode(tmp_path, "ep")
    path = session / "raw/events.jsonl"
    declared = {"site_id": "Bay", "skill_id": "inspect", "policy_id": "observe-only"}
    path.write_text(path.read_text() + "\n" + json.dumps(declared))
    manifest = session / "manifest.yaml"
    manifest.write_text("session_id: SessionA\ntenant_id: team\nproject_id: trial\n")
    expected = {**declared, "session_id": "SessionA", "tenant_id": "team", "project_id": "trial"}
    memory = MemoryInterface("d405_lab_01", seekdb_client=store)
    assert memory.ingest_episode("ep", tmp_path)["status"] == "success"
    assert memory.ingest_episode("ep", tmp_path)["replayed"]
    row, = store.query("memory_items", expected)
    assert {k: row[k] for k in expected} == expected
    assert not store.query("memory_items", {"site_id": "bay"})
    for field, value in expected.items():
        if field in declared:
            manifest.write_text(f"{field}: other\n")
        else:
            manifest.write_text(json.dumps({**expected, field: value.swapcase()}))
        assert memory.ingest_episode("ep", tmp_path)["status"] == "error", field
    assert store.query("memory_items") == [row]
    assert store.count("experience_graph") == 1


def test_conflicting_first_imports_cannot_mix_frames(store, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from rosclaw.memory.interface import MemoryInterface
    from tests.test_memory_ingest_practice_episode import _make_episode

    roots = [tmp_path / name for name in ("left", "right")]
    for root in roots:
        _make_episode(root, "shared")
    barrier = threading.Barrier(2)

    def ingest(root):
        reader = MemoryInterface("d405_lab_01", seekdb_client=store)
        barrier.wait(timeout=5)
        return reader.ingest_episode("shared", root)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(ingest, roots, timeout=15))
    assert sorted(r["status"] for r in results) == ["error", "success"]
    winner = roots[0] if results[0]["status"] == "success" else roots[1]
    assert [a["uri"] for a in store.query("artifacts")] == [
        str(winner / "sessions/shared/color.png")
    ]
    assert store.count("memory_evidence") == 2
    assert store.count("memory_items") == store.count("experience_graph") == 1


def test_practice_start_exports_only_explicit_facts(store, tmp_path, monkeypatch):
    import json
    import subprocess
    import sys

    import yaml

    from rosclaw.practice.storage.layout import PracticeLayout

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", store._url)
    practice = [sys.executable, "-m", "rosclaw.entrypoint", "practice"]
    start = [
        *practice,
        "start",
        "--robot",
        "demo",
        "--mock",
        "--sources",
        "runtime",
        "--duration",
        "220ms",
    ]
    subprocess.run(start, check=True, timeout=30)
    assert not store.query("episodes")
    result = subprocess.run([*start, "--seekdb"], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "committed=true reconciled=true" in result.stdout
    (episode,) = store.query("episodes")
    assert episode["metadata"]["evidence_domain"] == "FIXTURE"
    recording = episode["metadata"]["practice_id"]
    manifest = PracticeLayout(tmp_path / "data/practice").manifest_path(recording)
    saved = yaml.safe_load(manifest.read_text())
    assert saved["seekdb"]["committed"] and saved["seekdb"]["reconciled"]
    assert saved["seekdb"]["table"] == "episodes"
    retry = subprocess.run(
        [*practice, "ingest-seekdb", recording, "--json"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert retry.returncode == 0, retry.stdout + retry.stderr
    assert json.loads(retry.stdout)["replayed"]
    assert store.query("episodes") == [episode]


def test_practice_atomic_retry_and_concurrent_replay(store, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from rosclaw.practice.seekdb_ingestor import PracticeFactIngestor
    from rosclaw.practice.storage.layout import PracticeLayout
    from tests.test_practice_v2_evidence_bridge import _record_practice_v2_fixture

    _record_practice_v2_fixture(tmp_path)
    pid = "practice_rh56_minimal_loop"
    layout = PracticeLayout(tmp_path)
    claim = store.claim_row

    def fail_body(table, record):
        if table == "body_cognition":
            raise RuntimeError("injected write failure")
        return claim(table, record)

    with PracticeFactIngestor(tmp_path, seekdb_client=store) as ing:
        with monkeypatch.context() as patch:
            patch.setattr(store, "claim_row", fail_body)
            failed = ing.ingest_practice(pid)
        assert not failed.success and not failed.committed
        assert not store.query("episodes") and not store.query("failures")
        assert layout.recorded_practice(pid)["reconcile_required"]
        ready = threading.Barrier(2)

        def submit():
            ready.wait(timeout=10)
            return ing.ingest_practice(pid)

        with ThreadPoolExecutor(2) as pool:
            results = [
                future.result(timeout=30) for future in (pool.submit(submit), pool.submit(submit))
            ]
        assert all(report.success for report in results), results
        assert sorted(report.replayed for report in results) == [False, True]
        assert layout.recorded_practice(pid)["fact_ingested"]
        for table, expected in results[0].table_counts.items():
            assert store.count(table) == expected

        from rosclaw.storage.cli import reconcile_practice

        verified = reconcile_practice(pid, str(tmp_path), remote_client=store)
        assert verified["passed"], verified
        assert verified["remote_episode"] == verified["remote_memories"] == 1
        path = layout.events_jsonl_path(pid)
        path.write_text(path.read_text().replace("over_contact", "other_contact"))
        assert not reconcile_practice(pid, str(tmp_path), remote_client=store)["passed"]


def test_forget_rolls_back_all_memory_rows_before_projection(store, monkeypatch):
    from unittest.mock import Mock

    from rosclaw.memory.models import MemoryItem
    from rosclaw.memory.repository import MemoryRepository

    projection = Mock()
    repo = MemoryRepository(store, projection=projection)
    key = repo.store(MemoryItem("body", "sim", "test", "test", evidence_refs=["e1"]))
    store.insert("memory_applicability", {"id": "env", "memory_id": key})
    tables = ["memory_items", "memory_evidence", "memory_applicability"]
    original = store.delete_where

    def fail_after_delete(table, filters):
        result = original(table, filters)
        if table == "memory_applicability":
            assert [store.count(t) for t in tables] == [1, 1, 1]
            raise RuntimeError("interrupted")
        return result

    with monkeypatch.context() as ctx:
        ctx.setattr(store, "delete_where", fail_after_delete)
        with pytest.raises(RuntimeError, match="interrupted"):
            repo.forget(key)
    assert [store.count(t) for t in tables] == [1, 1, 1]
    assert not store.count("forgotten_experience_sources")
    projection.project_delete.assert_not_called()
    projection.project_delete.return_value = True
    assert repo.forget(key) == (True, True)
    assert [store.count(t) for t in tables] == [0, 0, 0]
    assert repo.forget(key) == (False, False)
    assert store.count("forgotten_experience_sources") == 1
    projection.project_delete.assert_called_once_with(key)


def test_sql_index_sync_preserves_time_and_rechecks_evidence(store):
    from rosclaw.memory.models import MemoryItem
    from rosclaw.memory.repository import MemoryRepository
    from rosclaw.storage.versioned_collections import VersionedCollectionManager
    from rosclaw.storage.versioned_projection import catch_up_collection
    from tests.embedding.test_embedding_providers import FAKE_PROFILE, FakeProvider

    repo = MemoryRepository(store)
    provider = FakeProvider(FAKE_PROFILE)
    native = store.open_retrieval(provision=True)
    manager = VersionedCollectionManager(native, provider)
    item = MemoryItem("body", "sim", "test", "test", event_time=1797342722.0419757,
                      evidence_refs=["first"])
    try:
        key = repo.store(item)
        manager.build("memory_items", list(repo.active_records(limit=2).values()))
        name = manager.activate("memory_items", analyzer="ngram")["physical_collection"]

        def sync():
            return catch_up_collection(native, repo, "memory_items", name, provider)

        assert sync()["upserted_stale"] == 0
        store.update("memory_items", key, {"evidence_refs": ["new"]})
        assert sync()["upserted_stale"] == 1
        assert sync()["upserted_stale"] == 0
        assert MemoryRepository.with_index(store).forget(key) == (True, True)
        assert sync()["final_count"] == 0
    finally:
        with store._connection as conn, conn.cursor() as cursor:
            cursor.execute(f"DROP DATABASE `{store._database}_index`")


def test_doctor_checks_evidence_and_exact_action_links_in_two_statements(store, monkeypatch):
    from pymysql.cursors import Cursor

    from rosclaw.storage.cli import _flywheel_checks
    from rosclaw.storage.lineage import LineageRepository

    with store._row_write() as conn, conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO memory_items (id, robot_id, memory_type, status, evidence_refs) "
            "VALUES (%s, 'sim', 'failure', 'active', '[\"claim\"]')",
            [(f"m{i}",) for i in range(250)],
        )
        cursor.executemany(
            "INSERT INTO memory_evidence (id, memory_id, evidence_type) VALUES (%s, %s, 'event')",
            [(str(i), f"m{i}") for i in range(249)],
        )
    edges = LineageRepository(store)
    for i, parts in enumerate((
        ("receipt", "generated_from", "action", "job"),
        ("Receipt", "generated_from", "action", "job"),
        ("receipt", "generated_from", "Action", "job"),
        ("receipt", "generated_from", "action", "Job"),
        ("receipt", "Generated_from", "action", "job"),
        ("receipt", "generated_from", "action", "job "),
    )):
        store.insert("execution_receipts", {"id": f"r{i}", "action_id": "job"})
        kind, relation, target, action = parts
        edges.link(kind, f"r{i}", relation, target, action)
    edges.link("receipt", "r0", "derived_from", "session", "s")
    store.insert("execution_receipts", {"id": "r6", "action_id": "job"})
    edges.link("receipt", "R6", "generated_from", "action", "job")
    statements = []
    execute = Cursor.execute

    def record(cursor, sql, *args, **kwargs):
        statements.append(sql)
        return execute(cursor, sql, *args, **kwargs)

    checks, issues = [], []
    with monkeypatch.context() as ctx:
        ctx.setattr(Cursor, "execute", record)
        _flywheel_checks({"backend": "mysql"}, store, checks, issues)
    assert len(statements) == 2
    assert checks == [
        ("memory evidence", "1 orphan of 250", False),
        ("lineage edges", "6 receipt(s) unlinked of 7", False),
    ]
    assert len(issues) == 2
    for i in range(1, 7):
        edges.link("receipt", f"r{i}", "generated_from", "action", "job")
    store.insert("memory_evidence", {"id": "249", "memory_id": "m249", "evidence_type": "event"})
    checks, issues = [], []
    _flywheel_checks({"backend": "mysql"}, store, checks, issues)
    assert not issues and len(checks) == 2 and all(ok for _, _, ok in checks)


def test_doctor_env_only_detects_missing_evidence_table(store, monkeypatch, tmp_path, capsys):
    import json

    from rosclaw.entrypoint import _dispatch

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", store._url)
    command = ["db", "doctor", "--json"]
    assert _dispatch(command) == 0
    assert not json.loads(capsys.readouterr().out)["issues"]
    with store._row_write() as conn, conn.cursor() as cursor:
        cursor.execute("DROP TABLE memory_evidence")
    assert _dispatch(command) == 1
    issues = json.loads(capsys.readouterr().out)["issues"]
    assert len(issues) == 1 and "memory evidence" in issues[0]


def test_memory_verify_all_rows_one_statement(store, monkeypatch, capsys):
    import argparse
    import json

    from pymysql.cursors import Cursor

    from rosclaw.memory import cli
    from rosclaw.memory.repository import MemoryRepository

    repo = MemoryRepository(store)
    monkeypatch.setattr(cli, "_open_stack", lambda _: (store, repo, {}))
    monkeypatch.setattr(cli, "_close", lambda _: None)

    def verify(code):
        statements = []
        execute = Cursor.execute

        def record(cursor, sql, *args, **kwargs):
            statements.append(sql)
            return execute(cursor, sql, *args, **kwargs)

        with monkeypatch.context() as ctx:
            ctx.setattr(Cursor, "execute", record)
            assert cli.cmd_memory_v2_verify(argparse.Namespace()) == code
        assert len(statements) == 1
        return json.loads(capsys.readouterr().out)

    assert verify(0) == {"checked": 0, "untraceable": 0, "untraceable_ids": [], "passed": True}
    with store._row_write() as conn, conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO memory_items (id, robot_id, memory_type, status) "
            "VALUES (%s, 'sim', 'failure', 'active')",
            [(f"m{i:05}",) for i in range(10025)],
        )
        cursor.executemany(
            "INSERT INTO memory_evidence (id, memory_id, evidence_type) VALUES (%s, %s, 'event')",
            [(str(i), f"m{i:05}") for i in range(10000)]
            + [("second", "m00000"), ("other", "M10000")],
        )
    store.insert("memory_items", {
        "id": "old", "robot_id": "sim", "memory_type": "failure", "status": "superseded",
    })
    assert verify(1) == {
        "checked": 10025, "untraceable": 25, "passed": False,
        "untraceable_ids": [f"m{i}" for i in range(10000, 10020)],
    }


def test_scoped_retrieval_filters_before_candidate_window(store):
    from rosclaw.memory.repository import MemoryRepository
    from rosclaw.memory.retrieval import MemoryQuery
    from rosclaw.memory.runtime_retrieval import build_retrieval_facade
    from tests.memory.v2.runtime_retrieval.test_facade import (
        PHYSICAL,
        FakeNativeStore,
        _failure_row,
        _pointer_and_build_rows,
        _resolver,
    )

    # Newer rows include expired, low-confidence and unsupported memories.
    noise = [
        ("failure", 20, 1, 1.0), ("failure", 20, None, 0.1),
        ("failure", 20, None, 0.9), ("failure", 50, None, 0.9),
        ("body", 20, None, 1.0),
    ]
    with store._row_write() as conn, conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO memory_items (id, robot_id, memory_type, status, event_time, expires_at, "
            "confidence, evidence_refs) VALUES (%s,'r1',%s,'active',%s,%s,%s,'[\"claim\"]')",
            [(f"m{i:04}", *noise[i % len(noise)]) for i in range(1100)],
        )
    row = {**_failure_row("target", "rh56_left_01"), "event_time": 10}
    unlinked = {**row, "id": "unlinked"}
    for record in (row, unlinked):
        store.insert("memory_items", record)
    for key in ("target", "UNLINKED"):
        store.insert("memory_evidence", {"id": key, "memory_id": key, "evidence_type": "event"})
    assert not MemoryRepository(store).evidence_for("unlinked")
    native = FakeNativeStore(
        collections={PHYSICAL: [row, unlinked]}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL)
    )
    query = MemoryQuery(text="failure", robot_id="r1", minimum_confidence=0.5,
                        memory_types=["failure", "intervention"], time_range=(10, 20),
                        safety_filter=True)
    for engine in (None, native):
        facade = build_retrieval_facade(
            native_store=engine, source_store=store, provider_resolver=_resolver()
        )
        result = facade.retrieve(query)
        assert result.fallback is (engine is None)
        assert [hit.memory_id for hit in result.candidates] == ["target"]


def test_recording_discovery_scopes_before_limit_and_reconciles_replay(store):
    from rosclaw.storage.outbox import _canonical_sha256

    for i, (scope, body) in enumerate(
        [("lab", "body"), ("lab", "body"), ("LAB", "body"), ("lab", "BODY")]
    ):
        identity = {"scope_id": scope, "practice_id": f"p{i}", "episode_id": f"e{i}"}
        row = {
            **identity,
            "id": _canonical_sha256(identity),
            "session_id": f"s{i}",
            "body_id": body,
            "robot_id": "fixture",
            "recorded_at": f"2026-12-01T00:00:0{i}Z",
            "evidence_domain": "UNKNOWN",
            "event_count": 3,
            "manifest_sha256": "a" * 64,
            "outcome": "SUCCESS",
            "asset": {"sha256": "b" * 64, "media_type": "application/mcap", "size_bytes": 15},
        }
        fact = {**row, "content_hash": _canonical_sha256(row)}
        for _ in range(2):
            assert store.write_practice_recording_fact(fact) == fact["id"]
        changed = {**row, "event_count": 4}
        with pytest.raises(ValueError, match="IDEMPOTENCY_CONFLICT"):
            store.write_practice_recording_fact({**changed, "content_hash": _canonical_sha256(changed)})

    (latest,) = store.recent_recordings(scope_id="lab", body_id="body", limit=1)
    assert latest["practice_id"] == "p1" and latest["event_count"] == 3
    assert len(store.recent_recordings(scope_id="lab", body_id="body", limit=21)) == 2
    lookup = {"scope_id": "lab", "body_id": "body", "practice_id": "p0"}
    (target,) = store.find_practice_recordings(**lookup)
    assert target["episode_id"] == "e0"
    for field in lookup:
        assert not store.find_practice_recordings(**{**lookup, field: lookup[field].upper()})

    # A newer fixture with the same batch name must not displace an older unknown recording.
    fixture = dict(
        target, episode_id="fixture", evidence_domain="FIXTURE", recorded_at="2026-12-02T00:00:00Z"
    )
    fixture.pop("content_hash")
    fixture["id"] = _canonical_sha256(
        {key: fixture[key] for key in ("scope_id", "practice_id", "episode_id")}
    )
    fixture["content_hash"] = _canonical_sha256(fixture)
    store.write_practice_recording_fact(fixture)
    for domains, expected, count in (
        (("UNKNOWN",), "p1", 1),
        (("FIXTURE",), "p0", 1),
        (("UNKNOWN", "FIXTURE"), "p0", 2),
    ):
        (hit,) = store.recent_recordings(scope_id="lab", body_id="body", domains=domains, limit=1)
        assert hit["practice_id"] == expected
        assert hit["evidence_domain"] in domains
        assert len(store.find_practice_recordings(**lookup, domains=domains)) == count
    for bad in ((), ("unknown",), ("HARDWARE",), ("FIXTURE", "SHADOW")):
        with pytest.raises(ValueError):
            store.find_practice_recordings(**lookup, domains=bad)


def test_receipt_identity_is_case_exact_before_candidate_and_ambiguity_limits(store):
    from rosclaw.daemon.receipt_feed import receipt_fact

    filters = {"scope_id": "lab", "body_id": "body", "evidence_domain": "SHADOW"}
    exact = {**filters, "action_id": "job"}
    original = None
    for seq, variant in enumerate([{}, {"action_id": "JOB"}, {"scope_id": "LAB"}, {"body_id": "BODY"}], 1):
        values = {**exact, **variant}
        fact = receipt_fact(
            values.pop("scope_id"), "a" * 64, seq, f"2026-12-01T00:00:0{seq}Z", values
        )
        store.write_receipt_fact(fact)
        if not variant:
            original = fact

    assert store.read_receipt_facts(exact) == [original]
    assert store.read_receipt_facts({**exact, "evidence_domain": "shadow"}) == []
    hits = store.search_receipt_facts(filters, not_before=None, limit=1)
    assert [hit["action_id"] for hit in hits] == ["JOB"]
    assert store.search_receipt_facts(
        {**filters, "scope_id": "Lab"}, not_before=None, limit=1
    ) == []


def test_practice_sql_replay_verifies_the_stored_asset_and_counters(store):
    from tests.integration.seekdb.test_fact_roles import _facts

    _, fact = _facts("lab")
    assert store.write_practice_recording_fact(fact) == fact["id"]
    with store._connection as conn, conn.cursor() as cur:
        cur.execute("UPDATE practice_recording_facts SET event_count=0 WHERE id=%s", (fact["id"],))
        assert cur.rowcount == 1
        conn.commit()
    with pytest.raises(ValueError, match="IDEMPOTENCY_CONFLICT"):
        store.write_practice_recording_fact(fact)
    with pytest.raises(ValueError):
        store.read_practice_recording_fact(scope_id="lab", fact_id=fact["id"])


def test_receipt_sql_rejects_resealed_identity_before_insert(store):
    import hashlib
    import json

    from rosclaw.contracts.common import fact_digest
    from rosclaw.daemon.receipt_feed import receipt_fact

    receipt = {"action_id": "job", "body_id": "body", "evidence_domain": "SHADOW"}
    row = receipt_fact("lab", "a" * 64, 3, "2026-12-01T00:00:00Z", receipt)
    for patch in (
        {"id": "f" * 64}, {"source_sequence": 4}, {"body_id": "wrong"},
        {"receipt": {**receipt, "mode": "REAL"}},
        {"body_id": 123, "receipt": {**receipt, "body_id": 123}},
        {"receipt": {**receipt, "invalid": float("nan")}},
    ):
        bad = {k: v for k, v in {**row, **patch}.items() if k != "content_hash"}
        # Reproduce an older producer's permissive serialization. Current
        # fact_digest refuses non-finite numbers before either SQL entry point.
        encoded = json.dumps(bad, sort_keys=True, separators=(",", ":"), allow_nan=True)
        bad["content_hash"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        if "invalid" in bad["receipt"]:
            with pytest.raises(ValueError):
                fact_digest({k: v for k, v in bad.items() if k != "content_hash"})
        with pytest.raises(ValueError):
            store.write_receipt_fact(bad)
        with pytest.raises(ValueError):
            store.insert("daemon_receipt_facts", bad)
    assert store.count("daemon_receipt_facts") == 0


@pytest.mark.parametrize("payload", [
    "{}",
    '{"action_id":"other","action_id":"job","body_id":"body","evidence_domain":"SHADOW"}',
    "broken",
])
def test_receipt_sql_replay_does_not_ack_digest_of_different_stored_content(store, payload):
    from rosclaw.daemon.receipt_feed import receipt_fact

    receipt = {"action_id": "job", "body_id": "body", "evidence_domain": "SHADOW"}
    row = receipt_fact("lab", "a" * 64, 3, "2026-12-01T00:00:00Z", receipt)
    assert store.write_receipt_fact(row) == store.write_receipt_fact(row) == row["id"]
    # Offline corruption in a disposable DB. The stored digest was left unchanged.
    with store._connection as conn, conn.cursor() as cur:
        cur.execute("UPDATE daemon_receipt_facts SET receipt=%s WHERE id=%s", (payload, row["id"]))
        assert cur.rowcount == 1
        conn.commit()
    with pytest.raises(ValueError, match="IDEMPOTENCY_CONFLICT"):
        store.write_receipt_fact(row)
    with store._connection as conn, conn.cursor() as cur:
        cur.execute("SELECT receipt FROM daemon_receipt_facts WHERE id=%s", (row["id"],))
        assert cur.fetchone()["receipt"] == payload
    from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade

    result = build_retrieval_facade().retrieve_action_receipt(
        store, trusted_scope_id="lab", **receipt
    )
    assert result["status"] == "FACT_INTEGRITY_ERROR"


def test_sparse_episode_filters_precede_window_and_match_exact_case(store):
    from rosclaw.daemon.receipt_feed import receipt_fact
    from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade
    from rosclaw.memory.runtime_retrieval.physical import PhysicalMemoryQuery

    query = PhysicalMemoryQuery(
        body_id="lab-body",
        allowed_domains=["SHADOW"],
        episode_search={
            "capability_id": "lab.move", "final_state": "FAILED",
            "fault_code": "DRIVER_ACK_TIMEOUT", "candidate_limit": 1,
        },
    )
    base = {
        "body_id": "lab-body", "evidence_domain": "SHADOW", "mode": "SHADOW",
        "schema_version": "rosclaw.receipt.v1", "capability_id": "lab.move",
        "final_state": "FAILED", "evidence_level": "REQUESTED", "fault_code": "DRIVER_ACK_TIMEOUT",
    }
    variants = [
        {}, {"body_id": "Lab-body"}, {"capability_id": "lab.MOVE"},
        {"fault_code": "DAEMON_ACTION_FAILED"}, {"final_state": "TIMED_OUT"},
        {"fault_code": "driver_ack_timeout"}, {"mode": "FIXTURE", "evidence_domain": "FIXTURE"},
        {"capability_id": "lab.move "},
    ]
    for i, overrides in enumerate(variants, 1):
        record = dict(base, **overrides, action_id=f"action-{i}")
        store.write_receipt_fact(
            receipt_fact("lab", "c" * 64, i, f"2026-12-01T12:00:{i:02}Z", record)
        )
    facade = build_retrieval_facade()
    result = facade.retrieve_physical(query, trusted_scope_id="lab", store=store)
    assert [hit["value"]["action_id"] for hit in result["hits"]] == ["action-1"]
    assert result["hits"][0]["value"]["fault_code"] == "DRIVER_ACK_TIMEOUT"
    assert facade.retrieve_physical(query, trusted_scope_id="Lab", store=store)["hits"] == []
    for key in ("scope_id", "body_id", "evidence_domain"):
        filters = {"scope_id": "lab", "body_id": "lab-body", "evidence_domain": "SHADOW"}
        del filters[key]
        with pytest.raises(ValueError):
            store.search_receipt_facts(filters, not_before=None, limit=1)


def test_fact_discovery_compares_offsets_and_subseconds_before_limit(store):
    from rosclaw.contracts.common import fact_digest
    from rosclaw.daemon.receipt_feed import receipt_fact

    # Ascending instants, including different local dates and an exact second.
    stamps = [
        "2026-12-02T04:45:00+05:45",
        "2026-12-02T00:00:00Z",
        "2026-12-02T00:00:00.000001Z",
        "2026-12-01T18:30:00.005-0530",
        "2026-12-01T19:00:00.123456788-05:00",
        "2026-12-02T05:45:00.123456789+05:45",
        "2026-12-01T16:00:00.123457-08:00",
    ]
    for i, stamp in enumerate(stamps, 1):
        store.write_receipt_fact(receipt_fact(
            "lab", "a" * 64, i, stamp,
            {"body_id": "b", "action_id": f"action-{i}", "evidence_domain": "SHADOW"},
        ))
        identity = {"scope_id": "lab", "practice_id": f"p{i}", "episode_id": f"e{i}"}
        row = {
            **identity, "id": fact_digest(identity), "body_id": "b", "session_id": "s",
            "robot_id": "robot", "recorded_at": stamp, "evidence_domain": "UNKNOWN",
            "event_count": 1, "manifest_sha256": "a" * 64, "outcome": "SUCCESS",
            "asset": {"sha256": "b" * 64, "media_type": "application/mcap", "size_bytes": 30},
        }
        store.write_practice_recording_fact({**row, "content_hash": fact_digest(row)})
    filters = {"scope_id": "lab", "body_id": "b"}
    assert [
        r["recorded_at"] for r in store.recent_recordings(**filters, limit=5)
    ] == stamps[:-6:-1]
    filters["evidence_domain"] = "SHADOW"
    assert [
        r["recorded_at"] for r in store.search_receipt_facts(filters, not_before=None, limit=3)
    ] == stamps[:-4:-1]
    rows = store.search_receipt_facts(
        filters, not_before="2026-12-02T05:30:00.123456789+05:30",
        before="2026-12-02T00:00:00.123457Z", limit=2,
    )
    assert [r["recorded_at"] for r in rows] == [stamps[5]]


def test_episode_interval_compares_utc_instants_before_limit(store):
    from rosclaw.daemon.receipt_feed import receipt_fact
    from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade
    from rosclaw.memory.runtime_retrieval.physical import PhysicalMemoryQuery

    filters = {"scope_id": "lab", "body_id": "body-a", "evidence_domain": "SHADOW"}
    for i, stamp in enumerate(("00Z", "00.000001Z", "00.200000Z", "01Z"), 1):
        store.write_receipt_fact(receipt_fact(
            "lab", "c" * 64, i, "2026-12-01T00:00:" + stamp,
            {"body_id": "body-a", "evidence_domain": "SHADOW", "action_id": f"action-{i}"},
        ))
    hits = store.search_receipt_facts(filters, not_before=None, limit=4)
    assert [row["action_id"] for row in hits] == ["action-4", "action-3", "action-2", "action-1"]
    query = PhysicalMemoryQuery(
        body_id="body-a",
        allowed_domains=["SHADOW"],
        episode_search={
            "not_before": "2026-12-01T08:00:00.000001+08:00",
            "before": "2026-12-01T00:00:00.2Z",
            "candidate_limit": 1,
        },
    )
    result = build_retrieval_facade().retrieve_physical(query, trusted_scope_id="lab", store=store)
    assert [hit["value"]["action_id"] for hit in result["hits"]] == ["action-2"]


@pytest.mark.parametrize("problem", ["drift", "missing_checksum", "unknown"])
def test_migration_integrity_precedes_provision_status_and_doctor(
    store, tmp_path, problem, monkeypatch, capsys
):
    import json

    from rosclaw.entrypoint import _dispatch

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", store._url)
    assert _dispatch(["db", "status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["migrations"]["pending"] == 0
    with store._row_write() as conn, conn.cursor() as cursor:
        if problem == "unknown":
            cursor.execute("INSERT INTO schema_migrations VALUES ('999', 123, %s)", ("a" * 64,))
        else:
            value = "0" * 64 if problem == "drift" else None
            cursor.execute("UPDATE schema_migrations SET checksum=%s WHERE version='041'", (value,))
        cursor.execute("DROP TABLE memory_evidence")
    assert _dispatch(["db", "status", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ping"]["connected"]
    assert report["migrations"]["error"] == "MigrationIntegrityError"
    for fix in ([], ["--fix"]):
        assert _dispatch(["db", "doctor", "--json", *fix]) == 1
        checks = json.loads(capsys.readouterr().out)
        assert any("MigrationIntegrityError" in msg for msg in checks["issues"])
        assert not checks.get("fixes")
    admin = SeekDBSQLStore(store._url, initialize_schema=True)
    try:
        with pytest.raises(RuntimeError, match="Migration"):
            admin.connect()
    finally:
        admin.disconnect()
    with store._connection as conn, conn.cursor() as cursor:
        cursor.execute("SHOW TABLES LIKE 'memory_evidence'")
        assert not cursor.fetchall()


def test_status_and_doctor_reject_missing_intermediate_migration(store, tmp_path, monkeypatch, capsys):
    import json

    from rosclaw.entrypoint import _dispatch

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", store._url)
    with store._row_write() as conn, conn.cursor() as cursor:
        cursor.execute("DELETE FROM schema_migrations WHERE version='037'")
    assert _dispatch(["db", "status"]) == 1
    assert "MigrationIntegrityError" in capsys.readouterr().out
    assert _dispatch(["db", "doctor", "--json", "--fix"]) == 1
    diagnostic = json.loads(capsys.readouterr().out)
    assert any("MigrationIntegrityError" in issue for issue in diagnostic["issues"])
    assert not diagnostic["fixes"]


def test_status_reports_new_script_and_doctor_applies_verified_suffix(
    store, tmp_path, monkeypatch, capsys
):
    import json

    from rosclaw.entrypoint import _dispatch

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", store._url)
    with store._row_write() as conn, conn.cursor() as cursor:
        cursor.execute("DELETE FROM schema_migrations WHERE version IN ('041','042')")
        cursor.execute("DROP TABLE physical_restore_guard")
        cursor.execute("DROP TABLE forgotten_experience_sources")
    for fix in (False, True):
        assert _dispatch(["db", "status", "--json"]) == 0
        info = json.loads(capsys.readouterr().out)
        assert info["migrations"] == {"pending": 2, "versions": ["041", "042"]}
        assert _dispatch(["db", "doctor", "--json", *(["--fix"] if fix else [])]) == int(not fix)
        report = json.loads(capsys.readouterr().out)
        assert report["fixes"] == (["Applied migration 041.", "Applied migration 042."] if fix else [])
    assert _dispatch(["db", "status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["migrations"] == {"pending": 0, "versions": []}
    with store._connection as conn, conn.cursor() as cursor:
        cursor.execute("SELECT COUNT(*) AS n FROM physical_restore_guard")
        assert cursor.fetchone()["n"] == 1
        cursor.execute("SELECT COUNT(*) AS n FROM forgotten_experience_sources")
        assert cursor.fetchone()["n"] == 0


def test_domain_snapshot_cannot_omit_an_inaccessible_table(store, tmp_path):
    from rosclaw.storage.migrate import StoreMigrator

    with store._connection as conn, conn.cursor() as cursor:
        cursor.execute("DROP TABLE skill_metadata")
    from pymysql.err import MySQLError

    with pytest.raises((ValueError, MySQLError), match="skill_metadata|domain schema"):
        StoreMigrator(store).dump(tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()


def test_domain_backup_keeps_nondefault_revision_and_plain_text(store, tmp_path):
    from rosclaw.storage.migrate import StoreMigrator

    with store._connection as conn, conn.cursor() as cursor:
        cursor.execute(
            "INSERT INTO artifacts (id, uri, artifact_type, revision, producer) "
            "VALUES ('file', 'archive/data', 'depth', 7, 'stream')"
        )
        cursor.execute("INSERT INTO benchmarks (id, task_id, score) VALUES ('r', '[1, 2]', 0.343)")
        conn.commit()
    dump = tmp_path / "dump"
    manifest = StoreMigrator(store).dump(dump)
    import json

    row = json.loads((dump / "benchmarks.jsonl").read_text())
    assert row["task_id"] == "[1, 2]"
    with store._connection as conn, conn.cursor() as cursor:
        cursor.execute("DELETE FROM artifacts")
        cursor.execute("DELETE FROM benchmarks")
        conn.commit()
    from rosclaw.storage.migrate import manifest_digest

    StoreMigrator(store).restore(dump, manifest_sha256=manifest_digest(manifest))
    restored, = store.query("artifacts")
    assert (restored["revision"], restored["producer"]) == (7, "stream")
    assert StoreMigrator.parity(manifest, store)["ok"]


def test_domain_conflicting_restore_cannot_modify_any_table(store, tmp_path):
    from rosclaw.storage.migrate import StoreMigrator, manifest_digest

    store.insert("benchmarks", {"id": "run", "score": 0.1})
    store.insert("robots", {"id": "r", "name": "r"})
    d = tmp_path / "dump"
    digest = manifest_digest(StoreMigrator(store).dump(d))
    with store._connection as conn, conn.cursor() as c:
        c.execute("DELETE FROM benchmarks")
        c.execute("UPDATE robots SET name = 'other'")
        conn.commit()
    with pytest.raises(ValueError, match="different"):
        StoreMigrator(store).restore(d, manifest_sha256=digest)
    assert store.count("benchmarks") == 0 and store.query("robots")[0]["name"] == "other"


def test_domain_13_requires_all_historical_tables_and_version_checksums(
    store, migration_target, tmp_path
):
    import json

    from rosclaw.knowledge.usage_ledger import KnowledgeUsageLedger
    from rosclaw.storage.migrate import StoreMigrator, manifest_digest

    with pytest.raises(ValueError):
        StoreMigrator(store).dump(tmp_path / "current", legacy_sql=True)
    with store._connection as conn, conn.cursor() as cursor:
        cursor.execute("DELETE FROM schema_migrations WHERE version IN ('041','042')")
        conn.commit()
    with pytest.raises(ValueError):
        StoreMigrator(store).dump(tmp_path / "gap", legacy_sql=True)
    with store._connection as conn, conn.cursor() as cursor:
        for name in ("daemon_receipt_facts", "practice_recording_facts", "physical_restore_guard", "body_events",
                     "forgotten_experience_sources"):
            cursor.execute(f"DROP TABLE {name}")
        cursor.execute("ALTER TABLE regime_history DROP COLUMN policy_id")
        cursor.execute("ALTER TABLE selective_intervention_ledger DROP INDEX idx_selective_intervention_ledger_evidence_domain")
        for field in ("evidence_domain", "source_ref", "decision_hash", "conflict"):
            cursor.execute(f"ALTER TABLE selective_intervention_ledger DROP COLUMN {field}")
        cursor.execute("INSERT INTO selective_intervention_ledger (id, outcome) VALUES ('old','helpful')")
        conn.commit()
    with pytest.raises(ValueError):
        StoreMigrator(store).dump(tmp_path / "implicit")
    # A partial backport with a current proof column is not the 1.3 schema.
    with pytest.raises(ValueError, match="unexpected domain schema for knowledge_usage_events"):
        StoreMigrator(store).dump(tmp_path / "hybrid", legacy_sql=True)
    with store._row_write() as conn, conn.cursor() as cursor:
        cursor.execute("ALTER TABLE knowledge_usage_events DROP COLUMN evidence_sha256")
        cursor.execute(
            "INSERT INTO knowledge_usage_events "
            "(id, knowledge_unit_id, reference_pack_id, receipt_id, verdict) "
            "VALUES ('legacy-id','Camera','pack-1','receipt-1','useful')"
        )
    # Reproduce the published 1.3 layout, independently of today's column list.
    with pytest.raises(ValueError, match="unexpected domain schema for regime_history"):
        StoreMigrator(store).dump(tmp_path / "partial-regime", legacy_sql=True)
    with store._row_write() as conn, conn.cursor() as cursor:
        fields = (
            "action_frequency_hz",
            "ambient_temperature_c",
            "calibration_hash",
            "communication_error_rate",
            "consecutive_failures",
            "control_phase",
            "control_profile_hash",
            "cumulative_action_count",
            "failure_type",
            "firmware_version",
            "gesture_interval_sec",
            "gesture_name",
            "hardware_revision",
            "joint_name",
            "position_error_mean",
            "position_error_p95",
            "project_id",
            "recent_failure_rate",
            "recent_invalid_rate",
            "regime_id",
            "rounds_completed",
            "sensor_health",
            "session_elapsed_sec",
            "site_id",
            "skill_id",
            "tenant_id",
            "time_to_reach_mean_ms",
            "time_to_reach_p95_ms",
        )
        cursor.execute("ALTER TABLE regime_history " + ", ".join(f"DROP COLUMN {c}" for c in fields))
        cursor.execute(
            "INSERT INTO regime_history (id, row_kind, robot_id, temperature_c, evidence_refs) "
            "VALUES ('r1','snapshot','robot1',31.25,'[\"receipt-1\"]')"
        )
    manifest = StoreMigrator(store).dump(tmp_path / "legacy", legacy_sql=True)
    assert len(manifest["tables"]) == 37
    assert manifest["kind"] == "sql-1.3"
    assert json.loads((tmp_path / "legacy/selective_intervention_ledger.jsonl").read_text())["evidence_domain"] is None
    migrator = StoreMigrator(migration_target)
    for _ in range(2):
        counts = migrator.restore(tmp_path / "legacy", manifest_sha256=manifest_digest(manifest))
        assert counts["knowledge_usage_events"] == 1
        assert StoreMigrator.parity(manifest, migration_target)["ok"]
    row, = migration_target.query("knowledge_usage_events", {"knowledge_unit_id": "Camera"})
    assert row["id"] == "legacy-id" and row["verdict"] == "useful"
    assert row["reference_pack_id"] == "pack-1" and row["receipt_id"] == "receipt-1"
    assert row["evidence_sha256"] is None
    assert not KnowledgeUsageLedger(migration_target).aggregate(strict=True)
    history, = migration_target.query("regime_history", {"id": "r1"})
    assert history["temperature_c"] == 31.25 and history["robot_id"] == "robot1"
    assert history["evidence_refs"] == ["receipt-1"]
    assert all(history[k] is None for k in (*fields, "policy_id"))
    with store._connection as conn, conn.cursor() as cursor:
        cursor.execute("UPDATE schema_migrations SET checksum = 'unverified' WHERE version = '037'")
        conn.commit()
    from rosclaw.storage.migrations import MigrationIntegrityError

    with pytest.raises(MigrationIntegrityError):
        StoreMigrator(store).dump(tmp_path / "damaged", legacy_sql=True)


def test_skill_metadata_claims_do_not_lose_overlap_or_merge_versions(store, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from rosclaw.body.resolver import BodyResolver
    from rosclaw.core.event_bus import EventBus
    from rosclaw.runtime.plugin import RuntimeSkillPlugin
    from rosclaw.skill_manager.executor import SkillExecutor
    from rosclaw.skill_manager.registry import SkillEntry, SkillRegistry

    barrier = threading.Barrier(4)

    def run(i):
        bus = EventBus()
        registry = SkillRegistry(event_bus=bus)
        executor = SkillExecutor(
            bus,
            registry,
            seekdb_client=store,
            body_resolver=BodyResolver(workspace=tmp_path),
            runtime_plugin=RuntimeSkillPlugin(),
        )
        ids = [
            registry.register(
                SkillEntry(
                    name,
                    "test",
                    "programmed",
                    version=version,
                    handler=lambda _: {"ok": i % 2 == 0},
                )
            )
            for name, version in (("pick", "1.0.0"), ("pick", "1.1.0"), ("Pick", "1.0.0"))
        ]
        for _ in range(2):
            for skill_id in ids:
                barrier.wait(timeout=8)
                result = executor.execute(skill_id)
                assert result["status"] == ("success" if i % 2 == 0 else "error")
                assert result["metadata_persisted"] is True

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(4)))
    rows = store.query("skill_metadata")
    assert len(rows) == 3
    assert len(store.query("skill_metadata", {"skill_id": "pick"})) == 2
    assert {(r["name"], r["metadata"]["skill_version"]) for r in rows} == {
        ("pick", "1.0.0"),
        ("pick", "1.1.0"),
        ("Pick", "1.0.0"),
    }
    assert all((r["success_count"], r["failure_count"]) == (4, 4) for r in rows)


def test_practice_commit_reply_loss_against_sql(store, tmp_path, monkeypatch):
    from contextlib import contextmanager

    from rosclaw.practice.seekdb_ingestor import PracticeFactIngestor
    from tests.test_practice_v2_evidence_bridge import _record_practice_v2_fixture

    _record_practice_v2_fixture(tmp_path)
    pid = "practice_rh56_minimal_loop"
    transaction = store.row_transaction

    @contextmanager
    def lost_reply():
        with transaction():
            yield
        raise ConnectionError("simulated loss after SQL COMMIT")

    with PracticeFactIngestor(tmp_path, seekdb_client=store) as ingestor:
        with monkeypatch.context() as patch:
            patch.setattr(store, "row_transaction", lost_reply)
            report = ingestor.ingest_practice(pid)
        assert report.committed is None and not report.success
        rows = store.query("episodes")
        assert len(rows) == 1
        retry = ingestor.ingest_practice(pid)
        assert retry.success and retry.committed and retry.replayed
        assert rows == store.query("episodes")


def test_source_only_miss_cannot_replay_migrated_history(store):
    """An inactive migration can leave a perfectly readable raw event."""
    from rosclaw.memory.interface import MemoryInterface
    from rosclaw.memory.repository import MemoryRepository

    memory = MemoryInterface("r1", seekdb_client=store)
    memory.initialize()
    try:
        for key in ("migrated", "duplicate"):
            memory.store_experience(
                key, "failure", "gripper drift", outcome="failure",
                error_details="gripper drift", metadata={"recovery_hint": "retired"},
            )
        repo = MemoryRepository(store)
        assert repo.migrate_experience_graph()["migrated"] == 1
        [item] = repo.query()
        assert set(item.evidence_refs) == {"migrated", "duplicate"}
        assert repo.mark_status(item.memory_id, "superseded")
        assert not repo.query()
        # Exact source identities matter even with case-insensitive SQL defaults.
        store.insert("memory_evidence", {
            "id": "alias", "memory_id": item.memory_id,
            "source_event_id": "RAW", "evidence_type": "practice_event",
        })
        memory.store_experience(
            "raw", "failure", "gripper drift", outcome="failure",
            error_details="gripper drift", metadata={"recovery_hint": "original"},
        )
        # Skip the newer, linked events before applying the size-one window.
        assert store.update("experience_graph", "raw", {"timestamp": 1})
        assert [row["id"] for row in store.unlinked_experiences("r1", "failure", 1)] == ["raw"]
        assert not store.unlinked_experiences("R1", "failure", 1)
        assert not store.unlinked_experiences("r1", "FAILURE", 1)
        assert [row["id"] for row in memory.search("gripper drift")] == ["raw"]
        assert memory.find_analogy("gripper drift")["id"] == "raw"
        assert memory.delete_experience("raw")
        assert not memory.search("gripper drift")
        assert memory.find_analogy("gripper drift") is None
        assert store.count("experience_graph") == 2
    finally:
        memory.stop()


def _migrated_history(store):
    from rosclaw.memory.interface import MemoryInterface
    from rosclaw.memory.repository import MemoryRepository

    memory = MemoryInterface("r1", seekdb_client=store)
    repo = MemoryRepository(store)
    for key in ("first", "other"):
        memory.store_experience(
            key, "failure", "gripper drift", outcome="failure",
            error_details="gripper drift", metadata={"recovery_hint": "retired"},
        )
    assert repo.migrate_experience_graph()["migrated"] == 1
    [item] = repo.query()
    return repo, item.memory_id


@pytest.mark.parametrize("path", ["search", "analogy", "migration", "identity"])
def test_forgotten_source_cannot_reenter_after_reopen(store, path):
    from rosclaw.memory.interface import MemoryInterface

    repo, key = _migrated_history(store)
    before = store.query("experience_graph", order_by="id")
    if path == "identity":
        assert repo.forget(key.upper()) == (False, False)
        assert repo.get(key) and not repo.get(key.upper())
        assert not repo.mark_status(key.upper(), "superseded")
        return
    assert repo.forget(key) == (True, False)
    assert not repo.get(key) and not repo.evidence_for(key)
    store.disconnect()
    store.connect()
    memory = MemoryInterface("r1", seekdb_client=store)
    memory.initialize()
    try:
        assert store.query("experience_graph", order_by="id") == before
        if path == "search":
            assert not memory.search("gripper drift")
        elif path == "analogy":
            assert memory.find_analogy("gripper drift") is None
        else:
            result = repo.migrate_experience_graph()
            assert result == {"scanned": 2, "migrated": 0, "deduplicated": 0, "suppressed": 2, "skipped": 0}
            assert not repo.query()
    finally:
        memory.stop()


def test_forget_backup_restore_and_mixed_migration(store, tmp_path):
    from rosclaw.memory.repository import MemoryRepository
    from rosclaw.storage.migrate import StoreMigrator, manifest_digest

    repo = MemoryRepository(store)
    robot = "车:臂"
    raw = {"robot_id": robot, "event_type": "old", "timestamp": 1, "instruction": "scan"}
    for key in ('["Event"]', "故障:二"):
        store.insert("experience_graph", dict(raw, id=key))
    assert repo.migrate_experience_graph()["migrated"] == 1
    [item] = repo.query()
    assert repo.forget(item.memory_id) == (True, False)
    assert not store.unlinked_experiences(robot, None, 1)
    backup = tmp_path / "dump"
    migrator = StoreMigrator(store)
    manifest = migrator.dump(backup)
    assert manifest["tables"]["forgotten_experience_sources"]["rows"] == 2
    with store._row_write() as conn, conn.cursor() as cursor:
        cursor.execute("DELETE FROM experience_graph")
        cursor.execute("DELETE FROM forgotten_experience_sources")
    migrator.restore(backup, manifest_sha256=manifest_digest(manifest))
    assert store.count("experience_graph") == 2
    assert not store.unlinked_experiences(robot, None, 1)
    assert repo.migrate_experience_graph()["suppressed"] == 2

    store.insert("experience_graph", dict(raw, id="new", event_type="current", timestamp=8))
    assert repo.migrate_experience_graph() == {
        "scanned": 3, "migrated": 1, "deduplicated": 0, "suppressed": 2, "skipped": 0,
    }
    [new] = repo.query()
    assert new.memory_id != item.memory_id
    assert repo.forget(item.memory_id) == (False, False)
    assert new.evidence_refs == ["new"] and new.event_time == 8
    assert new.metadata == {"event_type": "current", "legacy_id": "new"}
    assert [ev.source_event_id for ev in repo.evidence_for(new.memory_id)] == ["new"]


def test_failed_suppression_leaves_memory_and_evidence_intact(store, tmp_path, monkeypatch):
    from rosclaw.entrypoint import _dispatch

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", store._url)
    repo, key = _migrated_history(store)
    with store._connection as conn, conn.cursor() as cursor:
        cursor.execute("DROP TABLE forgotten_experience_sources")
    from pymysql.err import MySQLError

    with pytest.raises(MySQLError):
        repo.forget(key)
    assert repo.get(key)
    assert len(repo.evidence_for(key)) == 2

    assert _dispatch(["db", "doctor", "--json", "--fix"]) == 1
    bootstrap = SeekDBSQLStore(store._url, initialize_schema=True)
    try:
        with pytest.raises(MySQLError):
            bootstrap.connect()
    finally:
        bootstrap.disconnect()
    with pytest.raises(MySQLError):
        store.count("forgotten_experience_sources")


def test_forget_large_evidence_set_with_one_connection(store):
    from rosclaw.memory.repository import MemoryRepository

    _, key = _migrated_history(store)
    with store._row_write() as conn, conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO memory_evidence (id,memory_id,source_event_id,evidence_type)"
            " VALUES (%s,%s,%s,'practice_event')",
            [(f"id-{i}", key, f"extra-{i}") for i in range(1001)],
        )
    single = SeekDBSQLStore(store._url, pool_size=1)
    single.connect()
    try:
        assert MemoryRepository(single).forget(key) == (True, False)
    finally:
        single.disconnect()
    assert store.count("forgotten_experience_sources") == 1003
    assert not store.count("memory_evidence")


def test_identical_content_from_concurrent_archives_has_one_owner(store, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from rosclaw.memory.repository import MemoryRepository
    from rosclaw.memory.seekdb_client import InMemoryStructuredStore

    # Pause the first import after choosing its ID. A second importer must
    # not publish a different ID for the same content in the meantime.
    choosing = threading.Event()
    resume = threading.Event()
    first = MemoryRepository(store)
    original = first._write

    def pause(item):
        choosing.set()
        assert resume.wait(10)
        return original(item)

    monkeypatch.setattr(first, "_write", pause)
    archives = [InMemoryStructuredStore(), InMemoryStructuredStore()]
    for archive, key in zip(archives, ("one", "two"), strict=True):
        archive.connect()
        archive.insert("experience_graph", {
            "id": key, "robot_id": "r", "instruction": "scan", "timestamp": 1,
        })
    other = SeekDBSQLStore(store._url)
    other.connect()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(first.migrate_experience_graph, source=archives[0])
            assert choosing.wait(5)
            b = pool.submit(MemoryRepository(other).migrate_experience_graph, source=archives[1])
            try:
                b.result(timeout=1)
            except TimeoutError:
                pass
            finally:
                resume.set()
            assert a.result()["migrated"] + b.result()["migrated"] == 1
            assert a.result()["deduplicated"] + b.result()["deduplicated"] == 1
        [item] = first.query()
        assert set(item.evidence_refs) == {"one", "two"}
        assert len(first.evidence_for(item.memory_id)) == 2
    finally:
        other.disconnect()


def test_intervention_automatically_checks_links_before_and_after_scoring(store):
    from rosclaw.memory.retrieval import InterventionScope, MemoryQuery
    from rosclaw.memory.runtime_retrieval import RetrievalPurpose, build_retrieval_facade
    from tests.memory.v2.runtime_retrieval.test_facade import PHYSICAL, _failure_row, _resolver
    from tests.memory.v2.runtime_retrieval.test_resolvers import (
        FakeNativeStore,
        _pointer_and_build_rows,
    )

    rows = []
    for key in ("unlinked", "withdrawn", "other", "site", "valid"):
        row = _failure_row(key, "rh56_left_01", "middle")
        row.update(document=f"middle joint_not_reached {key}", task_id="lab")
        if key == "other":
            row.update(task_id="LAB")
        if key == "site":
            row.update(site_id="foreign")
        store.insert("memory_items", row)
        rows.append(row)
        if key != "unlinked":
            store.insert("memory_evidence", {"id": key, "memory_id": key, "evidence_type": "event"})

    query = MemoryQuery(
        text="middle joint_not_reached", robot_id="r1",
        intervention_scope=InterventionScope("lab", None, "middle", None),
    )
    purpose = RetrievalPurpose.HOW_INTERVENTION
    lexical = build_retrieval_facade(source_store=store).retrieve(query, purpose=purpose)
    assert {c.memory_id for c in lexical.candidates} == {"withdrawn", "valid"}
    scored = []

    class Worker:
        def score(self, text, documents):
            scored.extend(documents)
            store.delete_where("memory_evidence", {"memory_id": "withdrawn"})
            return [float(doc.endswith("withdrawn")) for doc in documents]

    native = FakeNativeStore(
        collections={PHYSICAL: rows}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    response = build_retrieval_facade(
        native_store=native, source_store=store, reranker=Worker(), provider_resolver=_resolver(),
    ).retrieve(query, purpose=purpose)
    assert not query.safety_filter
    assert response.reranker_applied and not response.fallback
    assert sorted(doc.split()[-1] for doc in scored) == ["valid", "withdrawn"]
    assert [c.memory_id for c in response.candidates] == ["valid"]
    assert response.attempts[-1].reason == "candidate_invalidated"


def test_equal_text_task_fault_identity_before_sql_limit(store):
    from rosclaw.memory.consolidate import MemoryConsolidator
    from rosclaw.memory.gate import MemoryWriteGate
    from rosclaw.memory.models import MemoryItem
    from rosclaw.memory.repository import MemoryRepository

    repo = MemoryRepository(store)
    gate = MemoryWriteGate(repo)
    for key, task, fault in (("one", "lab", "A"), ("two", "LAB", "A"),
                             ("three", "LAB", "a"), ("four", None, "A")):
        row = MemoryItem(
            memory_id=key, memory_type="failure", robot_id="r1", title="timeout",
            document="same", evidence_refs=[key], task_id=task, failure_type=fault,
        )
        assert gate.evaluate(row).decision == "STORE"
        assert repo.store(row) == key
        assert repo.find_duplicate(row).memory_id == key
    assert repo.count() == 4
    assert MemoryConsolidator(repo).consolidate().superseded == 0


def test_regime_snapshot_and_envelope_preserve_operating_conditions(store):
    from rosclaw.memory.regime import (
        ApplicabilityStore,
        RegimeHistoryStore,
        RegimeMatcher,
        empty_regime,
        envelope_from_regime,
    )

    regime = empty_regime(robot_id="r", body_id="body", task_id="t", now=123)
    regime.calibration_hash = "cal"
    regime.policy_id = "P"
    regime.skill_id = "skill"
    regime.gesture_name = "rock"
    regime.joint_name = "middle"
    regime.temperature_c = 50.25
    regime.failure_type = "joint_not_reached"
    history = RegimeHistoryStore(store)
    history.append_snapshot(regime)
    history.append_snapshot(regime)
    regime.policy_id = "p"
    with pytest.raises(ValueError, match="conflict"):
        history.append_snapshot(regime)
    regime.policy_id = "P"
    assert not store.query("regime_history", {"policy_id": "p"})
    [row] = history.snapshots(body_id="body")
    for key, value in regime.to_dict().items():
        if not isinstance(value, list):
            assert row[key] == value
    envelope = envelope_from_regime("mem", regime)
    envelopes = ApplicabilityStore(store)
    envelopes.upsert(envelope)
    loaded = envelopes.for_memory("mem")
    assert loaded[0].skill_ids == ["skill"]
    assert loaded[0].failure_types == ["joint_not_reached"]
    regime.skill_id = "other"
    match = RegimeMatcher().match("mem", loaded, regime)
    assert not match.applicable and "skill_mismatch" in match.hard_rejections


def test_practice_event_identity_survives_sql_roundtrip(store, tmp_path):
    from tests.memory.v2.regime.test_session_envelopes import _check_local_event_identity

    _check_local_event_identity(tmp_path, store)


def test_session_backfills_serialize_and_keep_exact_origins(store, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from rosclaw.memory.regime import ApplicabilityStore
    from rosclaw.memory.regime.session_envelopes import build_session_envelopes
    from rosclaw.memory.repository import MemoryRepository
    from tests.memory.v2.regime.test_session_envelopes import _failure, _write_session

    repo = MemoryRepository(store)
    key = repo.store(_failure("p"))
    repo.merge_into(key, _failure("P"))
    records = [
        _write_session(tmp_path, "p", temp_start=31, temp_end=40),
        _write_session(tmp_path, "P", temp_start=46, temp_end=55),
    ]
    # The SQL database can use a case-insensitive default collation.
    assert store.count("memory_items", {"practice_id": "P"}) == 0
    barrier = threading.Barrier(4)

    def run(directory):
        barrier.wait(timeout=15)
        return build_session_envelopes(directory, store)

    with ThreadPoolExecutor(max_workers=4) as workers:
        reports = list(workers.map(run, records * 2))
    assert sum(row["envelopes_created"] for row in reports) == 1
    assert sum(row["envelopes_merged"] for row in reports) == 1
    env, = ApplicabilityStore(store).for_memory(key)
    assert sorted(env.evidence_refs) == ["P", "p"]
    assert (env.temperature_min, env.temperature_max, env.evidence_count) == (31, 55, 2)


def test_large_evidence_read_reuses_transaction_but_count_observes_commits(store, monkeypatch):
    from rosclaw.memory.repository import MemoryRepository

    with store._connection as conn, conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO memory_evidence(id, memory_id, evidence_type) VALUES (%s, %s, %s)",
            [(f"event-{n}", "bulk", "practice_event") for n in range(1000)],
        )
        conn.commit()

    def no_second_connection():
        pytest.fail("nested acquisition would exhaust a single-connection pool")

    with store.row_transaction():
        store.insert("memory_evidence", {"id": "extra", "memory_id": "bulk",
                                        "evidence_type": "practice_event"})
        with monkeypatch.context() as patch:
            patch.setattr(store._pool, "acquire", no_second_connection)
            assert len(MemoryRepository(store).evidence_for("bulk")) == 1001
        assert store.count("memory_evidence") == 1000
    assert store.count("memory_evidence") == 1001


def test_distillation_ledger_uses_exact_capture_and_recording_identities(store):
    table = "memory_distillation_runs"
    row = {
        "id": "Practice:abc",
        "practice_id": "Practice",
        "session_id": "Session",
        "episode_id": "Episode",
        "source_manifest_hash": "abc",
        "status": "completed",
    }
    store.insert(table, row)
    for field, value in row.items():
        assert store.query(table, {field: value})
        assert not store.query(table, {field: value.swapcase()}), field


def test_collating_ledger_key_cannot_overwrite_prior_capture(store):
    from rosclaw.memory.distillation_service import MemoryDistillationService
    from rosclaw.memory.gate import MemoryWriteGate
    from rosclaw.memory.repository import MemoryRepository

    repo = MemoryRepository(store)
    svc = MemoryDistillationService(None, repo, MemoryWriteGate(repo))
    svc._ledger_write("P:abc", {"practice_id": "P", "status": "completed"})
    # Existing SeekDB installations may use a case-insensitive primary key.
    try:
        svc._ledger_write("p:abc", {"practice_id": "p", "status": "running"})
    except ValueError as exc:
        assert "collision" in str(exc)
    (original,) = store.query("memory_distillation_runs", {"id": "P:abc"})
    assert (original["practice_id"], original["status"]) == ("P", "completed")


def test_ledger_recovery_repairs_partial_lineage_against_seekdb(store, tmp_path, monkeypatch):
    from rosclaw.core.event_bus import EventBus
    from rosclaw.memory.distillation_service import MemoryDistillationService
    from rosclaw.memory.gate import MemoryWriteGate
    from rosclaw.memory.repository import MemoryRepository
    from rosclaw.practice.config import PracticeConfig, SourceConfig
    from rosclaw.practice.coordinator import PracticeCoordinator
    from rosclaw.storage.lineage import LineageRepository

    bus = EventBus()
    repo = MemoryRepository(store)
    lineage = LineageRepository(store)
    link = lineage.link

    def fail_after_write(*args, **kwargs):
        link(*args, **kwargs)
        raise ConnectionError("link acknowledgement lost")

    def subscribe():
        service = MemoryDistillationService(bus, repo, MemoryWriteGate(repo), lineage)
        service.subscribe()
        return service

    monkeypatch.setattr(lineage, "link", fail_after_write)
    service = subscribe()
    try:
        coordinator = PracticeCoordinator(
            PracticeConfig(
                robot_id="sim_bot",
                task_name="pick cup",
                task_id="pick",
                skill_id="grasp",
                data_root=str(tmp_path),
                sources=SourceConfig(agent=True, runtime=True),
                mock=True,
                publish_to_event_bus=True,
                event_bus=bus,
            )
        )
        coordinator.initialize()
        coordinator.start()
        coordinator.stop()
        assert service.drain(timeout=15)
    finally:
        service.unsubscribe()
    (run,) = store.query("memory_distillation_runs")
    assert run["status"] == "failed" and "acknowledgement lost" in run["last_error"]
    items = store.query("memory_items")
    assert items and all(row["status"] == "active" for row in items)
    assert all(row["task_id"] == "pick" and row["skill_id"] == "grasp" for row in items)
    monkeypatch.setattr(lineage, "link", link)
    restarted = subscribe()
    try:
        assert restarted.drain(timeout=15)
    finally:
        restarted.unsubscribe()
    (replayed,) = store.query("memory_distillation_runs")
    assert replayed["id"] == run["id"]
    assert replayed["status"] == "completed" and replayed["attempt"] == 2
    assert store.count("memory_items") == len(items)
    assert store.count("lineage_edges") == len(items) + 1
    (edge,) = store.query("lineage_edges", {"from_type": "episode"})
    assert edge["from_id"] == run["episode_id"]
    assert edge["to_id"] == coordinator.summary.practice_id
    for item in items:
        (edge,) = store.query("lineage_edges", {"from_id": item["id"]})
        assert edge["to_id"] == run["episode_id"]


def test_intervention_policy_is_exact_before_sql_window(store):
    from rosclaw.memory.retrieval import InterventionScope, MemoryQuery

    for key, policy, at in [("target", "A", 1), ("foreign", "a", 3), ("unbound", None, 2)]:
        store.insert(
            "memory_items",
            {
                "id": key,
                "memory_type": "failure",
                "status": "active",
                "robot_id": "rig",
                "event_time": at,
                "policy_id": policy,
            },
        )
    for policy, expected in (("A", "target"), (None, "unbound")):
        query = MemoryQuery(
            robot_id="rig",
            intervention_scope=InterventionScope(None, None, None, None, policy_id=policy),
        )
        assert [row["id"] for row in store.memory_candidates(query, limit=1)] == [expected]


def test_selective_ledger_id_is_exact_and_concurrent_judgments_do_not_overwrite(store):
    from concurrent.futures import ThreadPoolExecutor

    from rosclaw.how.selective import LEDGER_TABLE, SelectiveRiskLedger
    from tests.how.test_selective_ledger import decision

    ledger = SelectiveRiskLedger(store, domain="FIXTURE")
    first = decision("Apply-1")
    ledger.record_decision(first)
    assert not ledger.record_outcome("apply-1", "helpful")
    with pytest.raises(ValueError, match="conflict"):
        ledger.record_decision(decision("apply-1"))
    start = threading.Barrier(2)

    def record(outcome):
        start.wait(timeout=5)
        try:
            assert ledger.record_outcome("Apply-1", outcome, wrong_joint=outcome == "harmful")
            return outcome
        except ValueError as exc:
            assert "conflict" in str(exc)
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(record, ["harmful", "helpful"]))
    assert results.count("conflict") == 1
    ledger.record_decision(first)
    row, = store.query(LEDGER_TABLE)
    assert row["outcome"] == next(r for r in results if r != "conflict")
    assert row["wrong_joint_apply"] == int(row["outcome"] == "harmful")
    assert row["conflict"] == 1
    assert ledger.gate_report()["metrics"]["conflicts"] == 1


def test_selective_ledger_provision_upgrades_without_claiming_legacy_results(store, tmp_path):
    from rosclaw.how.selective import LEDGER_TABLE, SelectiveRiskLedger
    from rosclaw.storage.cli import _migration_status
    from rosclaw.storage.migrate import StoreMigrator, manifest_digest
    from tests.how.test_selective_ledger import decision

    with store._row_write() as conn, conn.cursor() as cursor:
        cursor.execute("ALTER TABLE regime_history DROP COLUMN policy_id")
        cursor.execute("ALTER TABLE selective_intervention_ledger DROP INDEX idx_selective_intervention_ledger_evidence_domain")
        for field in ("evidence_domain", "source_ref", "decision_hash", "conflict"):
            cursor.execute(f"ALTER TABLE selective_intervention_ledger DROP COLUMN {field}")
        cursor.execute("INSERT INTO selective_intervention_ledger (id, outcome) VALUES ('old','helpful')")
    assert _migration_status(store, "mysql")["pending"] is None
    store.disconnect()
    store.connect()
    assert _migration_status(store, "mysql")["pending"] == 0
    ledger = SelectiveRiskLedger(store, domain="FIXTURE")
    assert ledger.metrics()["unattributed"] == 1
    assert not ledger.record_outcome("old", "helpful")
    d = decision("one")
    ledger.record_decision(d, body_id="B")
    assert ledger.record_outcome("one", "harmful", wrong_regime=True)
    backup = tmp_path / "dump"
    saved = StoreMigrator(store).dump(backup)
    with store._row_write() as conn, conn.cursor() as cursor:
        cursor.execute("DELETE FROM selective_intervention_ledger")
    StoreMigrator(store).restore(backup, manifest_sha256=manifest_digest(saved))
    ledger.record_decision(d, body_id="B")
    assert ledger.metrics()["wrong_regime_apply"] == 1
    assert ledger.metrics()["unattributed"] == 1
    assert store.count(LEDGER_TABLE) == 2


def test_applicability_outcome_requires_exact_id(store):
    from rosclaw.memory.regime import ApplicabilityEnvelope, ApplicabilityStore

    client = ApplicabilityStore(store)
    key = client.upsert(ApplicabilityEnvelope(memory_id="M", envelope_id="Env"))
    assert client.record_outcome("env", success=True, evidence_ref="trial") is None
    assert not client.delete("env")
    assert not client.query({"id": "env"})
    assert client.for_memory("M")[0].envelope_id == key
    assert client.for_memory("M")[0].evidence_count == 0
    with store._row_write() as conn, conn.cursor() as cursor:
        cursor.execute("UPDATE memory_applicability SET reason = '[ 1 ]' WHERE id = 'Env'")
    assert client.record_outcome(key, success=True, evidence_ref="trial").success_count == 1
    with store._row_write() as conn, conn.cursor() as cursor:
        cursor.execute("SELECT reason FROM memory_applicability WHERE id = 'Env'")
        row = cursor.fetchone()
        assert (row["reason"] if isinstance(row, dict) else row[0]) == "[ 1 ]"


def test_applicability_outcomes_survive_concurrent_replay_and_restore(store, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from rosclaw.memory.regime import ApplicabilityEnvelope, ApplicabilityStore
    from rosclaw.storage.migrate import StoreMigrator, manifest_digest

    client = ApplicabilityStore(store)
    key = client.upsert(ApplicabilityEnvelope(memory_id="M", envelope_id="Env"))
    barrier = threading.Barrier(6)

    def write(i):
        barrier.wait(timeout=10)
        return client.record_outcome(key, success=bool(i % 2), evidence_ref=str(i))

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert all(pool.map(write, [0, 0, 1, 1, 2, 3]))
    [row] = client.for_memory("M")
    assert (row.evidence_count, row.success_count, row.failure_count) == (4, 2, 2)
    assert row.judgments == {"0": False, "1": True, "2": False, "3": True}
    with pytest.raises(ValueError, match="conflict"):
        client.record_outcome(key, success=True, evidence_ref="0")
    backup = tmp_path / "dump"
    saved = StoreMigrator(store).dump(backup)
    assert client.delete(key)
    StoreMigrator(store).restore(backup, manifest_sha256=manifest_digest(saved))
    [loaded] = client.query()
    assert loaded.disputed_refs == ["0"] and loaded.judgments == row.judgments
    with pytest.raises(ValueError, match="conflict"):
        client.for_memory("M")


def test_applicability_outcome_rolls_back_and_never_recreates_forgotten_evidence(store, monkeypatch):
    from rosclaw.memory.models import MemoryItem
    from rosclaw.memory.regime import ApplicabilityEnvelope, ApplicabilityStore
    from rosclaw.memory.repository import MemoryRepository

    repo = MemoryRepository(store)
    mid = repo.store(MemoryItem("body", "sim", "test", "test", evidence_refs=["e1"]))
    client = ApplicabilityStore(store)
    env = ApplicabilityEnvelope(memory_id=mid, envelope_id="Env")
    key = client.upsert(env)
    update = store.update

    def fail_after_write(*args):
        assert update(*args)
        raise RuntimeError("interrupted")

    with monkeypatch.context() as ctx:
        ctx.setattr(store, "update", fail_after_write)
        with pytest.raises(RuntimeError, match="interrupted"):
            client.record_outcome(key, success=True, evidence_ref="trial")
    assert client.for_memory(mid) == [env]
    assert client.record_outcome(key, success=True, evidence_ref="trial").success_count == 1
    assert repo.forget(mid)[0]
    assert client.record_outcome(key, success=True, evidence_ref="late") is None
    assert client.query() == []


def test_applicability_outcome_opposite_judgments_race(store):
    from concurrent.futures import ThreadPoolExecutor

    from rosclaw.memory.regime import ApplicabilityEnvelope, ApplicabilityStore

    client = ApplicabilityStore(store)
    key = client.upsert(ApplicabilityEnvelope(memory_id="M", envelope_id="Env"))
    barrier = threading.Barrier(2)

    def judge(success):
        barrier.wait(timeout=10)
        try:
            client.record_outcome(key, success=success, evidence_ref="trial")
        except ValueError as exc:
            assert "conflict" in str(exc)
            return "disputed"
        return "accepted"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(judge, [True, False])) == ["accepted", "disputed"]
    [row] = client.query()
    assert row.evidence_count == 1 and row.disputed_refs == ["trial"]
    assert row.success_count == int(row.judgments["trial"])
    assert row.failure_count == 1 - row.success_count
    with pytest.raises(ValueError, match="conflict"):
        client.for_memory("M")


@pytest.mark.parametrize("direct", [False, True])
def test_physical_facts_follow_outer_commit_and_rollback(store, direct):
    from tests.integration.seekdb.test_fact_roles import _facts

    facts = dict(zip(("daemon_receipt_facts", "practice_recording_facts"), _facts("lab"), strict=True))
    writers = {
        "daemon_receipt_facts": store.write_receipt_fact,
        "practice_recording_facts": store.write_practice_recording_fact,
    }

    def stage():
        for table, fact in facts.items():
            for _ in range(2):
                key = writers[table](fact) if direct else store.insert(table, fact)
                assert key == fact["id"]

    with pytest.raises(RuntimeError, match="abort after facts"), store.row_transaction():
        stage()
        raise RuntimeError("abort after facts")
    assert {table: store.count(table) for table in facts} == dict.fromkeys(facts, 0)

    with store.row_transaction():
        stage()
        for table, fact in facts.items():
            assert store.query(table, {"id": fact["id"]}) == [fact]
            # An independent pool connection must see neither uncommitted insert.
            assert store.count(table) == 0
    store.disconnect()
    store.connect()
    for table, fact in facts.items():
        assert store.query(table, {"id": fact["id"]}) == [fact]


def test_immutable_fact_conflict_rolls_back_sibling_writes(store):
    from rosclaw.storage.outbox import _canonical_sha256
    from tests.integration.seekdb.test_fact_roles import _facts

    receipt, original = _facts("lab")
    store.write_practice_recording_fact(original)
    changed = {**original, "event_count": 4}
    del changed["content_hash"]
    changed["content_hash"] = _canonical_sha256(changed)
    with pytest.raises(ValueError, match="IDEMPOTENCY_CONFLICT"), store.row_transaction():
        store.write_receipt_fact(receipt)
        store.write_practice_recording_fact(changed)
    assert store.count("daemon_receipt_facts") == 0
    assert store.query("practice_recording_facts", {"id": original["id"]}) == [original]


@pytest.mark.parametrize("commit_sent", [False, True])
def test_waiting_reader_reconciles_pair_after_writer_disconnect(store, monkeypatch, commit_sent):
    """Lose the only link before COMMIT or after durable commit but before reading its reply."""
    from concurrent.futures import ThreadPoolExecutor

    import pymysql

    from tests.integration.seekdb.test_fact_roles import _facts

    client = SeekDBSQLStore(store._url, pool_size=1)
    client.connect()
    client._pool._timeout = 2
    waiting = threading.Event()
    condition = client._pool._available
    wait = condition.wait

    def watch_wait(timeout):
        waiting.set()
        return wait(timeout)

    monkeypatch.setattr(condition, "wait", watch_wait)
    receipt, recording = _facts("reconcile")

    def stage():
        client.write_receipt_fact(receipt)
        client.write_practice_recording_fact(recording)

    def read(reader):
        return (reader.query("daemon_receipt_facts"), reader.query("practice_recording_facts"))

    pair = ([receipt], [recording])
    empty = ([], [])
    lost = pymysql.err.OperationalError(2013, "injected loss at commit boundary")

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            with pytest.raises(pymysql.err.OperationalError) as error, client.row_transaction():
                stage()
                assert read(store) == empty
                pending = executor.submit(read, client)
                assert waiting.wait(3)
                connection = client._row_tx.connection

                def disconnect():
                    if commit_sent:
                        # PyMySQL has sent COMMIT. Confirm durability on another
                        # connection without consuming the original OK packet.
                        deadline = time.monotonic() + 5
                        while read(store) != pair:
                            assert time.monotonic() < deadline
                            time.sleep(0.01)
                    connection.close()
                    raise lost

                if not commit_sent:
                    disconnect()
                monkeypatch.setattr(connection, "_read_ok_packet", disconnect)
            assert error.value is lost
            assert pending.result(timeout=5) == (pair if commit_sent else empty)
        # Only the same immutable facts are reconciled. No actions are executed.
        with client.row_transaction():
            stage()
        assert read(store) == pair
    finally:
        client.disconnect()


@pytest.mark.parametrize("loss", ["before_send", "in_flight", "after_commit"])
def test_stop_and_ledger_replay_while_receipt_insert_is_blocked(
    store, tmp_path, monkeypatch, loss, record_testsuite_property
):
    """A blocked writer must not delay stop or cause a second dispatch on recovery."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing

    import pymysql

    from rosclaw.daemon.client import DaemonClient
    from rosclaw.daemon.ledger import DaemonLedger
    from rosclaw.daemon.receipt_feed import ReceiptFeedPublisher
    from rosclaw.daemon.server import RosclawDaemon
    from rosclaw.daemon.service import DaemonControlPlane
    from rosclaw.kernel import ActionExecutionResult, ActionState, EvidenceLevel, ExecutionMode
    from rosclaw.storage.outbox import OutboxStore
    from rosclaw.storage.receipt_facts import (
        flush_daemon_receipts,
        stage_daemon_receipts,
        stage_live_receipt_feed,
    )
    from tests.daemon.test_server import _runtime, _shadow_action

    ledger_path = tmp_path / "private" / "ledger"
    feed = tmp_path / "feed"
    feed.mkdir()
    feed.chmod(0o750)
    checkpoint = tmp_path / "queue" / "cursor"
    checkpoint.parent.mkdir(mode=0o700)
    runtime = _runtime()
    action = _shadow_action(action_id="one-shadow")
    dispatched = []
    stopped, sent, lost = threading.Event(), threading.Event(), threading.Event()

    def execute(request):
        dispatched.append(request.action_id)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED, evidence_level=EvidenceLevel.TASK_VERIFIED,
        )

    class TestStop:
        def emergency_stop(self):
            stopped.set()
            return {"acknowledged": True, "physical_stop_observed": False}

    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.SHADOW, execute)
    runtime.register_driver("test-stop", TestStop())
    writer = SeekDBSQLStore(store._url, pool_size=1)
    with (
        DaemonLedger(ledger_path) as ledger,
        ReceiptFeedPublisher(ledger, feed, scope_id="lab") as publisher,
        closing(OutboxStore(str(checkpoint.parent / "outbox"))) as queue,
    ):
        service = DaemonControlPlane(runtime=runtime, ledger=ledger, receipt_feed_scope="lab")
        daemon = RosclawDaemon(service=service, socket_path=tmp_path / "run" / "d.sock")
        daemon.start()
        try:
            client = DaemonClient(socket_path=daemon.socket_path, timeout_sec=3)
            client.arm_runtime("isolated SHADOW test")
            client.request_action(action)
            assert client.wait_for_action(action.action_id, timeout_sec=3)["final_state"] == "COMPLETED"
            original = client.get_execution_receipt(action.action_id)
            assert original["receipt"]["evidence_domain"] == "SHADOW"
            while publisher.publish_page():
                pass
            live = stage_live_receipt_feed(
                feed, owner_uid=os.geteuid(), scope_id="lab", outbox=queue, checkpoint=checkpoint,
            )
            (record,) = queue.records()
            assert record.payload["content_hash"] == original["receipt_fact_sha256"]
            with writer._connection as link:
                send = link._execute_command

                def drop_reply():
                    if loss == "after_commit":
                        # Sending COMMIT does not prove the server applied it.
                        # Use a separate connection as a visibility barrier
                        # before discarding the writer's unread OK packet.
                        deadline = time.monotonic() + 5
                        while store.query("daemon_receipt_facts") != [record.payload]:
                            assert time.monotonic() < deadline
                            time.sleep(0.01)
                    lost.set()
                    link.close()
                    raise pymysql.err.OperationalError(2013, "lost COMMIT reply")

                def observe(cmd, sql):
                    query = sql.encode() if isinstance(sql, str) else sql
                    if query == b"COMMIT" and loss == "before_send":
                        drop_reply()
                    send(cmd, sql)
                    if b"INSERT INTO" in query:
                        sent.set()
                    if query == b"COMMIT":
                        monkeypatch.setattr(link, "_read_ok_packet", drop_reply)

                monkeypatch.setattr(link, "_execute_command", observe)

            with ThreadPoolExecutor(max_workers=1) as pool:
                with pytest.raises(RuntimeError, match="release lock"), store.row_transaction():
                    store.write_receipt_fact(record.payload)
                    delivery = pool.submit(flush_daemon_receipts, queue, writer)
                    assert sent.wait(3)
                    assert queue.stats()["inflight"] == 1
                    receipt = client.emergency_stop("offline test")
                    assert stopped.is_set() and receipt["driver_acknowledged"] is True
                    assert receipt["physical_stop_observed"] is False
                    assert client.get_execution_receipt(action.action_id) == original
                    assert not delivery.done()
                    raise RuntimeError("release lock")
                assert delivery.result(timeout=10)["retry"] == 1 and lost.is_set()
            visible = store.query("daemon_receipt_facts")
            record_testsuite_property(f"rows_before_retry_{loss}", len(visible))
            if loss == "after_commit":
                assert visible == [record.payload]
            elif loss == "before_send":
                assert visible == []
            else:
                # A close while COMMIT is in flight can race either outcome.
                assert visible in ([], [record.payload])
            # Retry the same immutable fact on the replacement connection.
            # Both possible commit outcomes must converge to exactly one row.
            queue.wake_retries(record.target, {record.id})
            assert flush_daemon_receipts(queue, writer)["delivered"] == 1
            (retried,) = queue.records()
            assert retried.id == record.id and retried.payload == record.payload
            assert retried.idempotency_key == record.idempotency_key
            assert store.query("daemon_receipt_facts") == [record.payload]
            assert len(ledger.events(entity_kind="ACTION", event_type="ACTION_TERMINAL")) == 1
        finally:
            daemon.stop()
            writer.disconnect()

    # Even an empty outbox can recover from the stopped ledger without a second dispatch.
    with closing(OutboxStore(str(tmp_path / "rebuild"))) as fresh:
        replay = stage_daemon_receipts(ledger_path, scope_id="lab", outbox=fresh)
        assert replay["source_id"] == live["source_id"] and replay["staged"] == 1
        assert flush_daemon_receipts(fresh, store)["delivered"] == 1
        assert store.query("daemon_receipt_facts") == [record.payload]
    assert dispatched == [action.action_id]


@pytest.mark.parametrize("feed", ["receipt", "recording"])
def test_live_fact_followers_recover_without_manual_flush(
    store, tmp_path, feed, monkeypatch, record_property
):
    """Refuse writer TCP connections while new local facts arrive, then restore the route."""
    import json
    import socket
    from contextlib import closing

    import pymysql

    from rosclaw.daemon.ledger import DaemonLedger
    from rosclaw.daemon.receipt_feed import ReceiptFeedPublisher
    from rosclaw.entrypoint import _dispatch
    from rosclaw.storage import fact_delivery
    from rosclaw.storage.outbox import OutboxStore
    from tests.storage.test_live_daemon_receipt_feed import append_receipt
    from tests.storage.test_practice_recording_facts import _record

    positions = []
    root = tmp_path / "input"
    if feed == "receipt":
        root.mkdir()
        root.chmod(0o750)
        table, field = "daemon_receipt_facts", "action_id"
        args = ["receipt-facts", "--feed", str(root), "--feed-owner-uid", str(os.geteuid())]

        def append(key):
            with (
                DaemonLedger(tmp_path / "private" / "db") as ledger,
                ReceiptFeedPublisher(ledger, root, scope_id="lab") as publisher,
            ):
                positions.append(append_receipt(ledger, key).sequence)
                while publisher.publish_page():
                    pass

    else:
        table, field = "practice_recording_facts", "practice_id"
        args = ["practice-recordings", "--data-root", str(root), "--index-chunks"]

        def append(key):
            _record(root, practice_id=key)
            positions.append(len(positions) + 1)

    path = tmp_path / "delivery" / "facts"
    command = ["db", *args, "--follow", "--scope", "lab", "--outbox"]
    route_up = threading.Event()
    connect = pymysql.connect
    main = threading.get_ident()
    refused = []

    def route(**kwargs):
        # Only the writer loses connectivity. Keep the observer on the real server.
        if not route_up.is_set() and threading.get_ident() != main:
            kwargs["port"] = port
            try:
                return connect(**kwargs)
            except pymysql.OperationalError as exc:
                refused.append(exc.args[0])
                raise
        return connect(**kwargs)

    keys = ["one", "two", "three"]
    append(keys[0])
    generated = 1
    restored = None
    end = time.monotonic() + 35
    observed = None

    def observe(line, **kwargs):
        nonlocal generated, restored, observed
        status = json.loads(line)
        stats = status["outbox"]
        assert time.monotonic() < end, status
        assert not stats["dead_letters"]
        if stats["total"]:
            assert status["indexed_through"] is None
        if not route_up.is_set():
            assert status["indexed_through"] is None
            assert stats["total"] == generated
            if stats["retry"] == generated:
                if generated < len(keys):
                    append(keys[generated])
                    generated += 1
                else:
                    assert store.query(table) == []
                    assert len(refused) >= generated and set(refused) == {2003}
                    assert stats["oldest_unacknowledged_sec"] > 0
                    record_property("backlog", stats["total"])
                    record_property("outage_age_s", stats["oldest_unacknowledged_sec"])
                    restored = time.monotonic()
                    route_up.set()
        elif status["indexed_through"] is not None:
            observed = status["indexed_through"]
            assert observed == status["last_sequence"] == positions[-1]
            assert stats["oldest_unacknowledged_sec"] is None
            assert stats["delivered"] == len(keys)
            raise KeyboardInterrupt

    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", store._url)
    monkeypatch.setattr(fact_delivery, "print", observe, raising=False)
    with socket.socket() as closed, monkeypatch.context() as fault:
        closed.bind(("127.0.0.1", 0))  # Reserve a loopback port without listening.
        port = closed.getsockname()[1]
        fault.setattr(pymysql, "connect", route)
        assert _dispatch([*command, str(path)]) == 0
    assert restored is not None and observed == positions[-1]
    record_property("recovery_s", round(time.monotonic() - restored, 3))
    with closing(OutboxStore(str(path))) as queue:
        expected = sorted((row.payload for row in queue.records()), key=lambda r: r[field])
    assert [row[field] for row in expected] == sorted(keys)
    for replay in (None, path, path.with_name("new")):
        if replay is not None:
            assert _dispatch([*command, str(replay)]) == 0
        rows = sorted(store.query(table), key=lambda r: r[field])
        assert rows == expected
    record_property("verified_unique_facts", len(rows))
    record_property("indexed_through", observed)
    record_property("source_position", positions[-1])
    from rosclaw.storage.outbox import _canonical_sha256

    record_property("staged_sha256", _canonical_sha256({"rows": expected}))
    record_property("sql_sha256", _canonical_sha256({"rows": rows}))


def test_knowledge_usage_filters_retain_opaque_identities(store):
    """Usage handles and agent-provided IDs must behave as on the in-memory store."""
    from rosclaw.knowledge.usage_ledger import TABLE, KnowledgeUsageLedger

    ledger = KnowledgeUsageLedger(store)
    base = {
        "trace_id": "trace-A",
        "task_id": "Task",
        "reference_pack_id": "Region:A",
        "knowledge_unit_id": "Unit",
        "advice_id": "Recommendation",
        "episode_id": "Session",
        "receipt_id": "Result",
        "practice_id": "Practice",
        "skill_id": "Skill",
    }
    ids = {key: value.lower() for key, value in base.items()}
    for i, fields in enumerate((base, ids), 1):
        assert ledger.record("presented", usage_id=f"usage_{i:032x}", **fields)
    store.disconnect()
    store.connect()
    actual = {key: len(store.query(TABLE, {key: value})) for key, value in base.items()}
    assert actual == dict.fromkeys(base, 1)
    for i, unit in enumerate(("unit", "Unit"), 3):
        assert ledger.record(
            "presented",
            usage_id=f"usage_{i:032x}",
            trace_id="a" * 64,
            task_id="task",
            reference_pack_id="pack",
            knowledge_unit_id=unit,
        )
    assert set(ledger.aggregate("Unit")) == {"Unit"}
    assert set(ledger.aggregate("unit")) == {"unit"}
    assert not ledger.aggregate("UNIT")


def test_knowledge_usage_proof_survives_upgrade_and_restore(store, tmp_path):
    from types import SimpleNamespace

    from rosclaw.knowledge.facade import KnowledgeFacade
    from rosclaw.knowledge.usage_ledger import TABLE, KnowledgeUsageLedger
    from rosclaw.knowledge.usage_tracker import KnowledgeUsageTracker
    from rosclaw.storage.cli import _migration_status
    from rosclaw.storage.migrate import StoreMigrator, manifest_digest
    from tests.knowledge.conftest import FakeKnow, make_reference_pack

    pack = make_reference_pack()
    pack.items[0].knowledge_unit_ids = ["unit", "Unit"]
    facade = KnowledgeFacade(SimpleNamespace(know=FakeKnow(pack), how=None))
    ledger = KnowledgeUsageLedger(store)
    tracker = KnowledgeUsageTracker(
        None, facade, usage_ledger=ledger, verifier=lambda *a: "b" * 64 if a[-1] == "Unit" else None
    )
    tracker.subscribe()

    def settle(task):
        _, ref = facade.tracked_reference_pack(
            query="q", context={}, scope="site", attempt=task, role="reader"
        )
        assert ref is not None
        assert tracker.adopt(ref, episode=task, units=["unit", "Unit"])
        assert tracker.settle(ref, episode=task, receipt=f"r-{task}", success=True)

    try:
        settle("old")
        with store._row_write() as conn, conn.cursor() as cursor:
            cursor.execute("ALTER TABLE knowledge_usage_events DROP COLUMN evidence_sha256")
        assert _migration_status(store, "mysql")["pending"] is None
        store.disconnect()
        store.connect()
        assert _migration_status(store, "mysql")["pending"] == 0
        assert not ledger.aggregate("Unit")["Unit"]["verified_success_count"]
        settle("new")
    finally:
        tracker.unsubscribe()

    backup = tmp_path / "dump"
    migrator = StoreMigrator(store)
    manifest = migrator.dump(backup)
    with store._row_write() as conn, conn.cursor() as cursor:
        cursor.execute("DELETE FROM knowledge_usage_events")
    for _ in range(2):
        assert migrator.restore(backup, manifest_sha256=manifest_digest(manifest))[TABLE] == 16
    store.disconnect()
    store.connect()
    totals = ledger.aggregate(strict=True)
    assert totals["unit"]["unknown_count"] == 2
    assert totals["unit"]["verified_success_count"] == 0
    assert totals["Unit"]["outcome_success_count"] == 2
    assert totals["Unit"]["verified_success_count"] == 1
    rows = store.query(TABLE, {"knowledge_unit_id": "Unit", "verdict": "useful"})
    assert {r["task_id"]: r["evidence_sha256"] for r in rows} == {"new": "b" * 64, "old": None}


def test_sql_projection_recovers_unprovisioned_index(store, migration_target, tmp_path, monkeypatch, record_property):
    """Index outage, wrong server database, then recovery against the original source."""
    from contextlib import closing

    from rosclaw.config.models import OutboxConfig
    from rosclaw.memory.models import MemoryItem
    from rosclaw.memory.repository import MemoryRepository
    from rosclaw.memory.retrieval import MemoryQuery
    from rosclaw.memory.runtime_retrieval import EmbeddingProviderResolver
    from rosclaw.storage.context import DataPlaneContext
    from rosclaw.storage.outbox import OutboxStore, OutboxWorker
    from rosclaw.storage.versioned_collections import VersionedCollectionManager
    from rosclaw.storage.versioned_projection import ACTIVE_PROJECTION_TARGET
    from tests.embedding.test_embedding_providers import FAKE_PROFILE, FakeProvider

    # Drive the production drainer explicitly at both sides of the outage.
    provider = FakeProvider(FAKE_PROFILE)
    resolver = EmbeddingProviderResolver(
        provider_factory=lambda *_args, **_kwargs: provider,
        profiles={FAKE_PROFILE.profile_id: FAKE_PROFILE},
    )
    monkeypatch.setattr(OutboxWorker, "start", lambda self: None)
    monkeypatch.setattr(
        "rosclaw.storage.versioned_projection.shared_projection_resolver", lambda: resolver
    )
    queue = OutboxStore(str(tmp_path / "outbox"))
    context = DataPlaneContext(structured_store=store, outbox=queue)
    admin = SeekDBSQLStore(store._url)
    admin.connect()
    worker = None
    try:
        worker = context.configure_retrieval(enabled=True, outbox_config=OutboxConfig(enabled=True))
        assert worker is not None and context.retrieval_store is None
        repo = MemoryRepository(store, projection=context.memory_projection)
        item = MemoryItem(
            "body", "sim", "cold startup", "cold startup", evidence_refs=["e1"],
            memory_id="cold-revision", event_time=1797342722.0419757,
        )
        key = repo.store(item)
        [pending] = queue.pending()
        assert pending.payload == {"id": key}
        assert worker.flush() == 1
        assert queue.stats()["retry"] == 1 and not queue.stats()["delivered"]
        before = context.memory_retrieval.retrieve(MemoryQuery(text="cold startup", limit=1))
        assert before.fallback and before.candidates[0].memory_id == key
        record_property("offline_mode", before.retrieval_mode)
        assert store.retrieval is None

        # A service restarted on the same host and port with an overlapping memory ID.
        # Source queries remain available. Its writer must not drain the first queue.
        assert store._database != migration_target._database
        with closing(OutboxStore(str(tmp_path / "outbox"))) as reopened:
            other = DataPlaneContext(structured_store=migration_target, outbox=reopened)
            assert other.configure_retrieval(enabled=True, outbox_config=OutboxConfig(enabled=True)) is None
            assert other.memory_projection is None
            alternate = MemoryRepository(migration_target, projection=other.memory_projection)
            assert alternate.store(MemoryItem(
                "body", "sim", "different site", "different site", evidence_refs=["e2"],
                memory_id=key, event_time=1797342722.0419757,
            )) == key
            second = other.memory_retrieval.retrieve(MemoryQuery(text="different site", limit=1))
            assert second.fallback and second.candidates[0].memory_id == key
            assert alternate.get(key).document == "different site"
            assert repo.get(key).document == "cold startup"
            with pytest.raises(ValueError, match="destination"):
                reopened.claim(owner="other", target=ACTIVE_PROJECTION_TARGET)
            assert reopened.stats()["retry"] == reopened.stats()["total"] == 1
            record_property("other_database", "rejected")

        native = admin.open_retrieval(provision=True)
        queue.wake_retries(ACTIVE_PROJECTION_TARGET, {pending.id})
        assert worker.flush() == 1
        assert queue.stats()["retry"] == 1 and not queue.dead_letters()
        assert native.list_collections() == []
        manager = VersionedCollectionManager(native, provider)
        manager.build("memory_items", list(repo.active_records(limit=2).values()))
        name = manager.activate("memory_items", analyzer="ngram")["physical_collection"]
        store.update("memory_items", key, {"title": "current revision", "document": "current revision"})
        queue.wake_retries(ACTIVE_PROJECTION_TARGET, {pending.id})
        assert worker.flush() == 1
        assert context.retrieval_store is store.retrieval and store.retrieval is not None
        [record] = native.query(name, filters={"id": key})
        assert record["title"] == "current revision"
        assert record["document"] == "current revision"
        assert queue.stats()["delivered"] == 1
        result = context.memory_retrieval.retrieve(MemoryQuery(text="current revision", limit=1))
        assert result.physical_collection == name and result.candidates[0].memory_id == key
        record_property("online_mode", result.retrieval_mode)
        record_property("readback", record["document"])
        assert repo.forget(key) == (True, False)
        assert worker.flush() == 1
        assert not native.count(name) and queue.stats()["delivered"] == 2
        record_property("confirmed", queue.stats()["delivered"])
    finally:
        if worker is not None:
            worker.stop()
        queue.close()
        admin.disconnect()
        with store._connection as conn, conn.cursor() as cursor:
            cursor.execute(f"DROP DATABASE IF EXISTS `{store._database}_index`")


def _consume_fact(path, target, dsn, *, interrupt=False):
    """Exit after the real writer returned, before any durable local acknowledgement."""
    from contextlib import closing

    from rosclaw.storage import practice_recording_facts, receipt_facts
    from rosclaw.storage.fact_delivery import FactCursor, fact_retry_limit
    from rosclaw.storage.outbox import OutboxStore, OutboxWorker

    class LosingConsumer(OutboxStore):
        def mark_delivered(self, *args, **kwargs):
            os._exit(47)

    sql = SeekDBSQLStore(dsn)
    queue_type = LosingConsumer if interrupt else OutboxStore
    with closing(queue_type(str(path))) as queue:
        assert FactCursor(queue, target, path.with_suffix(".cursor")).destination(False) == dsn
        sql.connect()
        try:
            writer = (
                receipt_facts._ReceiptFactWriter(sql, None)
                if target == receipt_facts.TARGET
                else practice_recording_facts._RecordingWriter(sql)
            )
            return OutboxWorker(
                queue, writer, target=target, owner_id="restarted",
                retry_limit=fact_retry_limit, lease_sec=0.1, batch_size=1,
            ).flush()
        finally:
            sql.disconnect()


@pytest.mark.parametrize("feed", ["receipt", "recording"])
def test_fact_consumer_dies_after_sql_commit(store, tmp_path, monkeypatch, record_property, feed):
    import multiprocessing
    from contextlib import closing

    from rosclaw.contracts.common import fact_digest
    from rosclaw.storage import practice_recording_facts, receipt_facts
    from rosclaw.storage.fact_delivery import FactCursor
    from rosclaw.storage.outbox import OutboxStore
    from tests.integration.seekdb.test_fact_roles import _facts

    receipt, recording = _facts("lab")
    table, fact = (
        (receipt_facts.TARGET, receipt)
        if feed == "receipt"
        else (practice_recording_facts.TARGET, recording)
    )
    path = tmp_path / "private" / "queue"
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", store._url)
    with closing(OutboxStore(str(path))) as queue:
        FactCursor(queue, table, path.with_suffix(".cursor")).destination(False)
        job = queue.enqueue(table, fact, idempotency_key=fact["id"])
    child = multiprocessing.get_context("spawn").Process(
        target=_consume_fact, args=(path, table, store._url), kwargs={"interrupt": True}
    )
    child.start()
    try:
        child.join(30)
        assert child.exitcode == 47
        record_property("lost_ack", str(child.exitcode))
    finally:
        if child.is_alive():
            child.kill()
            child.join(5)
        child.close()

    with closing(OutboxStore(str(path))) as queue:
        [leased] = queue.records()
        assert leased.id == job and leased.status == "inflight"
        assert queue.stats()["delivered"] == 0
        assert leased.lease_expires_at is not None
        time.sleep(max(0, leased.lease_expires_at - time.time()) + 0.01)
    before = store.query(table)
    assert before == [fact]
    assert _consume_fact(path, table, store._url) == 1
    assert _consume_fact(path, table, store._url) == 0
    after = store.query(table)
    assert after == before
    with closing(OutboxStore(str(path))) as queue:
        [confirmed] = queue.records()
        assert confirmed.id == job and confirmed.status == "delivered"
        assert confirmed.idempotency_key == fact["id"] and not queue.dead_letters()
        record_property("confirmed", str(queue.stats()["delivered"]))
    record_property("before", str(len(before)))
    record_property("after", str(len(after)))
    record_property("staged_sha256", fact_digest(fact))
    record_property("sql_sha256", fact_digest(after[0]))


def test_memory_query_scope_is_explicit_before_sql_window(store):
    from rosclaw.memory.retrieval import MemoryQuery
    from rosclaw.memory.runtime_retrieval import MODE_ABSTAIN, build_retrieval_facade

    for key, site, stamp in [("target", "Lab", 1), ("foreign", "lab", 3), ("unbound", None, 2)]:
        store.insert("memory_items", {
            "id": key, "memory_type": "failure", "robot_id": "rig", "status": "active",
            "site_id": site, "event_time": stamp, "title": "joint", "document": "joint history",
        })
    query = MemoryQuery(text="joint", robot_id="rig", site_id="Lab")
    facade = build_retrieval_facade(source_store=store)
    assert [row["id"] for row in store.memory_candidates(query, limit=1)] == ["target"]
    assert [c.memory_id for c in facade.retrieve(query).candidates] == ["target"]
    for invalid in ("", " ", "Lab ", False):
        query.site_id = invalid
        with pytest.raises(ValueError, match="scope"):
            store.memory_candidates(query, limit=1)
        report = facade.retrieve(query)
        assert report.retrieval_mode == MODE_ABSTAIN
        assert not report.candidates and not report.allows_history_lookup
    query.site_id = "lab"
    assert [c.memory_id for c in facade.retrieve(query).candidates] == ["foreign"]


def test_time_and_confidence_require_observations_before_sql_window(store):
    import time

    from rosclaw.memory.retrieval import MemoryQuery
    from rosclaw.memory.runtime_retrieval import build_retrieval_facade

    for key, stamp, confidence in [
        ("dated", 0, 0.5), ("no_time", None, 0.8), ("no_confidence", 1, None),
        ("too_low", 2, 0.1), ("absent", None, None), ("out_of_bounds", 3, 1.1),
    ]:
        store.insert("memory_items", {
            "id": key, "memory_type": "failure", "robot_id": "rig", "status": "active",
            "event_time": stamp, "confidence": confidence, "title": "joint", "document": "joint",
        })
    query = MemoryQuery(text="joint", robot_id="rig", time_range=(0, time.time() + 300),
                        minimum_confidence=0.5)
    assert [row["id"] for row in store.memory_candidates(query, limit=1)] == ["dated"]
    facade = build_retrieval_facade(source_store=store)
    assert [c.memory_id for c in facade.retrieve(query).candidates] == ["dated"]
    query.time_range = None
    assert {c.memory_id for c in facade.retrieve(query).candidates} == {"dated", "no_time"}
    query.minimum_confidence = 0
    assert {c.memory_id for c in facade.retrieve(query).candidates} == {
        "dated", "no_time", "no_confidence", "too_low", "absent",
    }


def test_sparse_memory_inserts_do_not_supply_or_erase_confidence(store):
    from rosclaw.memory.retrieval import MemoryQuery

    base = {"id": "observation", "robot_id": "r", "status": "active", "memory_type": "body"}
    query = MemoryQuery(robot_id="r", minimum_confidence=0.01)
    store.insert("memory_items", base)
    assert not store.memory_candidates(query)
    store.insert("memory_items", {**base, "confidence": 0.5})
    store.insert("memory_items", {**base, "title": "renamed"})
    [updated] = store.memory_candidates(query)
    assert updated["confidence"] == 0.5 and updated["title"] == "renamed"
    store.insert("memory_items", {**base, "confidence": None})
    assert not store.memory_candidates(query)


def test_practice_relocated_replay_uses_only_selected_root(store, tmp_path):
    """A moved recording must verify without the original data root or a new SQL identity."""
    import json

    from rosclaw.memory.models import practice_source_uri
    from rosclaw.practice.seekdb_ingestor import PracticeFactIngestor, verify_practice_facts
    from rosclaw.practice.storage.layout import PracticeLayout
    from tests.test_practice_v2_evidence_bridge import _record_practice_v2_fixture

    original, moved = tmp_path / "original", tmp_path / "moved"
    _record_practice_v2_fixture(original)
    pid = "practice_rh56_minimal_loop"
    with PracticeFactIngestor(original, seekdb_client=store) as writer:
        first = writer.ingest_practice(pid)
    assert first.success and first.committed and not first.replayed
    episode = store.query("episodes")[0]
    assert episode["artifact_uri"] == practice_source_uri(pid, "session_rh56_minimal_loop")
    original.rename(moved)
    assert verify_practice_facts(store, moved, pid) == first.table_counts
    with PracticeFactIngestor(moved, seekdb_client=store) as writer:
        again = writer.ingest_practice(pid)
        assert again.success and again.replayed
        path = PracticeLayout(moved).events_jsonl_path(pid)
        lines = path.read_text().splitlines()
        payload = json.loads(lines[-1])
        payload["payload"]["unrelated"] = "changed"
        path.write_text("\n".join([*lines[:-1], json.dumps(payload)]) + "\n")
        assert not writer.ingest_practice(pid).committed
        with pytest.raises(ValueError):
            verify_practice_facts(store, moved, pid)
    assert store.query("episodes") == [episode]
    assert not original.exists()
    assert {name: store.count(name) for name in first.table_counts} == first.table_counts


def test_scoped_practice_rejects_late_owner_changes_before_sql(store, tmp_path, capsys):
    from rosclaw.practice.seekdb_ingestor import PracticeFactIngestor, verify_practice_facts
    from tests.practice.test_fact_ownership import OWNER, PID, record, replace_events

    layout = record(tmp_path, capsys)
    frames = layout.load_export_events(PID)
    path = layout.events_jsonl_path(PID)
    original = path.read_bytes()
    with PracticeFactIngestor(layout.data_root, seekdb_client=store) as writer:
        for field in OWNER:
            frames[-1][field] = OWNER[field].upper()
            replace_events(layout, frames)
            result = writer.ingest_practice(PID)
            assert not result.committed
            assert not store.count("episodes") and not store.count("failures")
            frames[-1][field] = OWNER[field]
        path.write_bytes(original)
        result = writer.ingest_practice(PID)
        assert result.success and not result.replayed
        assert writer.ingest_practice(PID).replayed
        for table, count in verify_practice_facts(store, layout.data_root, PID).items():
            rows = store.query(table)
            assert len(rows) == count
            assert all(OWNER.items() <= row["metadata"].items() for row in rows)


def test_practice_intervention_scope_precedes_the_sql_window(store, tmp_path, capsys):
    from tests.practice.test_fact_ownership import record
    from tests.practice.test_linked_facts import (
        assert_separate_hands,
        both_hands,
        verify_intervention_windows,
    )

    layout = record(tmp_path, capsys, mutate=both_hands)
    assert_separate_hands(store, layout.data_root)
    # Stopping after the first valid result must return the same healthy
    # connection. Closing a partially consumed iterator is not a SQL failure.
    assert store._pool._idle
    before = list(store._pool._idle)
    verify_intervention_windows(store, layout.data_root)
    assert set(before) == set(store._pool._idle)


def test_fault_history_refuses_cross_device_suggestions_across_episodes(store):
    from rosclaw.memory.interface import MemoryInterface

    memory = MemoryInterface("bench", seekdb_client=store)
    memory.initialize()
    try:
        for key, detail, tags in (
            ("direct", "CH340 EIO -110", ["serial"]),
            ("conflict", "CH340 EBUSY, FTDI EIO", []),
            ("tag-only", "CH340", ["EIO"]),
        ):
            memory.store_experience(
                key, "failure", "serial", outcome="failure", error_details=detail, tags=tags,
                metadata={"recovery_hint": key},
            )
        assert memory.find_analogy("CH340 EIO")["id"] == "direct"
        assert memory.find_analogy("FTDI EBUSY") is None
        assert memory.delete_experience("direct")
        assert memory.find_analogy("CH340 EIO") is None
    finally:
        memory.stop()
