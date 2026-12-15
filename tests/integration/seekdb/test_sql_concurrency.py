"""Concurrency and idempotency against a disposable loopback SeekDB database."""

from __future__ import annotations

import os
import threading
import time
import uuid

import pytest

from rosclaw.memory.seekdb_client import SeekDBSQLStore

pytestmark = pytest.mark.integration


@pytest.fixture
def store():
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


def _writer(store: SeekDBSQLStore, robot_id: str, count: int, errors: list) -> None:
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


def test_seekdb_store_concurrent_writers_readers_preloader(store: SeekDBSQLStore) -> None:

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

    writer_threads = [
        threading.Thread(target=_writer, args=(store, robot_ids[i], records_per_writer, errors))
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

    assert not errors, f"Concurrent operations raised exceptions: {errors[:10]}"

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

    if not keyword_fallback:
        import json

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
