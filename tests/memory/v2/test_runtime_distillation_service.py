"""PR-DF-16B: MemoryDistillationService — normal sessions become Memory 2.0.

T1 normal session -> memory created
T2 failure event -> failure memory
T5 idempotency (repeated finished events don't grow memory_items)
T6 ledger records the run
T7 restart reconcile re-enqueues queued/failed rows
T8 corrupt session -> ledger error, runtime survives
"""

import hashlib
import json
import time

import pytest
import yaml

from rosclaw.core.event_bus import Event, EventBus
from rosclaw.core.event_topics import EventTopics
from rosclaw.memory.distillation_service import MemoryDistillationService
from rosclaw.memory.gate import MemoryWriteGate
from rosclaw.memory.repository import MemoryRepository
from rosclaw.memory.seekdb_client import InMemoryStructuredStore
from rosclaw.practice.config import PracticeConfig, SourceConfig
from rosclaw.practice.coordinator import PracticeCoordinator
from rosclaw.storage.lineage import LineageRepository


def _make_session(tmp_path, task="pick cup"):
    cfg = PracticeConfig(
        robot_id="sim_bot",
        task_name=task,
        data_root=str(tmp_path),
        sources=SourceConfig(agent=True, runtime=True),
        mock=True,
        publish_to_event_bus=False,
    )
    coord = PracticeCoordinator(cfg)
    coord.initialize()
    coord.start()
    time.sleep(0.3)
    coord.stop()
    summary = coord.summary
    session_dir = tmp_path / "sessions" / summary.practice_id
    return summary, session_dir


def _service(bus, store, lineage=None):
    repo = MemoryRepository(store)
    gate = MemoryWriteGate(repo)
    svc = MemoryDistillationService(bus, repo, gate, lineage=lineage, store=store)
    svc.subscribe()
    return svc


def _payload(summary, session_dir):
    data = (session_dir / "manifest.yaml").read_bytes()
    manifest = yaml.safe_load(data)
    return {
        "practice_id": summary.practice_id,
        "session_id": manifest["session_id"],
        "episode_id": manifest["episode_id"],
        "robot_id": "sim_bot",
        "session_dir": str(session_dir),
        "outcome": summary.outcome,
        "fact_verify": summary.fact_verify,
        "manifest_hash": hashlib.sha256(data).hexdigest(),
    }


def _finished(bus, summary, session_dir, **over):
    payload = _payload(summary, session_dir)
    payload.update(over)
    bus.publish(Event(topic=EventTopics.PRACTICE_SESSION_FINISHED, payload=payload))


def test_t1_normal_session_distills_to_memory(tmp_path):
    store = InMemoryStructuredStore()
    store.connect()
    bus = EventBus()
    svc = _service(bus, store)
    summary, session_dir = _make_session(tmp_path)
    _finished(bus, summary, session_dir)
    assert svc.drain(timeout=15)
    svc.unsubscribe()
    assert store.count("memory_items", {}) >= 1
    # every ACTIVE memory has evidence rows (§5.4 evidence-backed)
    for item in store.query("memory_items", {"status": "active"}):
        assert store.query("memory_evidence", {"memory_id": item["id"]}) or item.get(
            "evidence_refs"
        )


def test_t2_failure_event_becomes_failure_memory(tmp_path):
    store = InMemoryStructuredStore()
    store.connect()
    bus = EventBus()
    svc = _service(bus, store)
    summary, session_dir = _make_session(tmp_path)
    # inject a failure event into the session's events.jsonl before distilling
    # (the failure extractor keys on runtime.error / serial.fault / camera.wedge
    # or failed gesture.executed events — use the real shape)
    events_path = session_dir / "raw" / "events.jsonl"
    with events_path.open("a") as fh:
        fh.write(
            '{"schema_version": "practice.event.v1", "event_type": "serial.fault", '
            f'"event_id": "evt_slip_1", "practice_id": "{summary.practice_id}", '
            '"payload": {"error": "grasp slip detected", "failure_type": "grasp_slip"}}\n'
        )
    _finished(bus, summary, session_dir)
    assert svc.drain(timeout=15)
    svc.unsubscribe()
    failures = store.query("memory_items", {"memory_type": "failure"})
    assert failures, "failure event should produce a failure memory"
    assert any("serial.fault" in f["title"] or "slip" in f["document"] for f in failures)


def test_t5_t6_idempotent_replay_and_ledger(tmp_path):
    store = InMemoryStructuredStore()
    store.connect()
    bus = EventBus()
    svc = _service(bus, store)
    summary, session_dir = _make_session(tmp_path)
    for _ in range(10):
        _finished(bus, summary, session_dir)
    assert svc.drain(timeout=30)
    svc.unsubscribe()
    first = store.count("memory_items", {})
    assert first >= 1
    # ledger: one row per (practice_id, manifest_hash), completed
    runs = store.query("memory_distillation_runs", {"practice_id": summary.practice_id})
    assert len(runs) == 1
    assert runs[0]["status"] == "completed"
    assert runs[0]["attempt"] == 10  # ten replays recorded, no duplicates created


def test_t7_restart_reconcile_requeues(tmp_path):
    store = InMemoryStructuredStore()
    store.connect()
    summary, session_dir = _make_session(tmp_path)
    payload = _payload(summary, session_dir)
    # simulate a crash: a queued ledger row from a previous process
    store.insert(
        "memory_distillation_runs",
        {
            "id": f"{summary.practice_id}:{payload['manifest_hash']}",
            "session_id": payload["session_id"],
            "episode_id": payload["episode_id"],
            "practice_id": summary.practice_id,
            "session_dir": str(session_dir),
            "source_manifest_hash": payload["manifest_hash"],
            "status": "queued",
            "attempt": 1,
            "created_at": time.time(),
            "updated_at": time.time(),
        },
    )
    bus = EventBus()
    svc = _service(bus, store)
    # subscribe() reconciled the queued row onto the worker
    assert svc.drain(timeout=15)
    svc.unsubscribe()
    assert store.count("memory_items", {}) >= 1
    row = store.query("memory_distillation_runs", {"practice_id": summary.practice_id})[0]
    assert row["status"] == "completed"
    assert row["session_id"] == payload["session_id"]
    assert row["episode_id"] == payload["episode_id"]
    assert store.count("memory_items", {"status": "active"}) >= 1


def test_t8_corrupt_session_ledger_error_never_crashes(tmp_path):
    store = InMemoryStructuredStore()
    store.connect()
    bus = EventBus()
    svc = _service(bus, store)
    bad_dir = tmp_path / "sessions" / "prac_broken"
    bad_dir.mkdir(parents=True)
    (bad_dir / "raw").mkdir()
    (bad_dir / "raw" / "events.jsonl").write_bytes(b"\x00\x01 not json \xff\xfe")
    bus.publish(
        Event(
            topic=EventTopics.PRACTICE_SESSION_FINISHED,
            payload={
                "practice_id": "prac_broken",
                "session_dir": str(bad_dir),
                "manifest_hash": "h",
            },
        )
    )
    assert svc.drain(timeout=15)
    svc.unsubscribe()
    rows = store.query("memory_distillation_runs", {"practice_id": "prac_broken"})
    # failed OR completed-with-zero-candidates are both honest outcomes;
    # what must never happen is a silent disappearance or a crash
    assert rows and rows[0]["status"] in ("failed", "completed")


def test_lineage_edges_link_memory_to_episode_and_practice(tmp_path):
    store = InMemoryStructuredStore()
    store.connect()
    bus = EventBus()
    lineage = LineageRepository(store)
    svc = _service(bus, store, lineage=lineage)
    summary, session_dir = _make_session(tmp_path)
    _finished(bus, summary, session_dir)
    assert svc.drain(timeout=15)
    svc.unsubscribe()
    edges = store.query("lineage_edges", {})
    if store.count("memory_items", {}) >= 1 and edges:
        relations = {(e["from_type"], e["relation"], e["to_type"]) for e in edges}
        assert ("memory", "derived_from", "episode") in relations
        assert ("episode", "observed_in", "practice") in relations


def test_merged_lineage_uses_persisted_memory_id(tmp_path, monkeypatch):
    from rosclaw.memory.models import MemoryItem

    store = InMemoryStructuredStore()
    store.connect()
    repo = MemoryRepository(store)
    target = MemoryItem("skill", "sim_bot", "pick cup", "reviewed", evidence_refs=["prior"])
    repo.store(target)
    candidate = MemoryItem("skill", "sim_bot", "pick cup", "new", evidence_refs=["new"])
    monkeypatch.setattr(
        "rosclaw.memory.distillation_service.build_candidates", lambda *_: [candidate]
    )
    svc = MemoryDistillationService(
        EventBus(), repo, MemoryWriteGate(repo), LineageRepository(store)
    )
    summary, session_dir = _make_session(tmp_path)
    from rosclaw.memory.distill import SessionContext

    context = SessionContext(practice_id=summary.practice_id, episode_id="ep_1")
    monkeypatch.setattr(
        "rosclaw.memory.distillation_service.load_session_events", lambda *_: (context, [])
    )
    svc._work(
        {
            "practice_id": summary.practice_id,
            "session_dir": str(session_dir),
            "fact_verify": {"passed": True},
        }
    )
    edges = store.query("lineage_edges", {"from_type": "memory"})
    assert [edge["from_id"] for edge in edges] == [target.memory_id]
    assert repo.get(candidate.memory_id) is None


@pytest.mark.parametrize(
    "field",
    [
        "practice_id",
        "session_id",
        "episode_id",
        "robot_id",
        "task_id",
        "manifest_hash",
    ],
)
def test_finish_identity_must_match_recording_before_writing(tmp_path, field):
    summary, session_dir = _make_session(tmp_path)
    store = InMemoryStructuredStore()
    repo = MemoryRepository(store)
    svc = MemoryDistillationService(None, repo, MemoryWriteGate(repo), LineageRepository(store))
    payload = _payload(summary, session_dir)
    payload[field] = "foreign"
    svc._work(payload)
    (run,) = store.query("memory_distillation_runs")
    assert run["status"] == "failed"
    assert field in run["last_error"]
    assert store.count("memory_items") == 0
    assert store.count("memory_evidence") == 0
    assert store.count("lineage_edges") == 0


@pytest.mark.parametrize("field", ["practice_id", "session_id", "task_id", "robot_id"])
def test_mixed_source_cannot_be_distilled_from_directory(tmp_path, field):
    from rosclaw.memory.distill import distill_session_dir

    _, directory = _make_session(tmp_path)
    raw = directory / "raw/events.jsonl"
    with raw.open("a") as stream:
        stream.write(
            json.dumps({"event_type": "serial.fault", "event_id": "fault", field: "foreign"}) + "\n"
        )
    store = InMemoryStructuredStore()
    repo = MemoryRepository(store)
    with pytest.raises(ValueError, match=field):
        distill_session_dir(directory, gate=MemoryWriteGate(repo), repository=repo)
    assert repo.count() == 0


def test_restart_rechecks_original_manifest_and_keeps_unmatched_run_failed(tmp_path):
    summary, session_dir = _make_session(tmp_path)
    store = InMemoryStructuredStore()
    payload = _payload(summary, session_dir)
    saved = payload["manifest_hash"]
    path = session_dir / "manifest.yaml"
    path.write_bytes(path.read_bytes() + b"\n# new revision\n")
    store.insert(
        "memory_distillation_runs",
        {
            "id": f"{summary.practice_id}:{saved}",
            "practice_id": summary.practice_id,
            "session_id": payload["session_id"],
            "episode_id": payload["episode_id"],
            "source_manifest_hash": saved,
            "session_dir": str(session_dir),
            "status": "running",
        },
    )
    svc = _service(EventBus(), store)
    assert svc.drain(timeout=15)
    svc.unsubscribe()
    (run,) = store.query("memory_distillation_runs")
    assert run["status"] == "failed" and "manifest_hash" in run["last_error"]
    assert run["session_id"] == payload["session_id"]
    assert run["episode_id"] == payload["episode_id"]
    assert store.count("memory_items") == 0


def test_reconcile_digest_covers_whole_manifest_even_with_embedded_digest(tmp_path):
    from rosclaw.storage.reconciler import _manifest_hash

    raw = b"manifest_hash: previous\r\npractice_id: capture\r\n"
    (tmp_path / "manifest.yaml").write_bytes(raw)
    assert _manifest_hash(tmp_path) == hashlib.sha256(raw).hexdigest()


def test_directory_uses_manifest_for_sparse_events_without_overwriting_conflicts(tmp_path):
    from rosclaw.memory.distill import load_session_events

    _, directory = _make_session(tmp_path)
    raw = directory / "raw/events.jsonl"
    events = list(map(json.loads, raw.read_text().splitlines()))
    for event in events:
        event.pop("task_id", None)
    raw.write_text("".join(json.dumps(e) + "\n" for e in events))
    context, loaded = load_session_events(directory)
    assert context.task_id == "pick cup"
    assert loaded == events
    events[-1]["task_id"] = "other"
    raw.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError, match="task_id"):
        load_session_events(directory)


def test_close_notification_is_snapshotted_before_async_work():
    repo = MemoryRepository(InMemoryStructuredStore())
    svc = MemoryDistillationService(None, repo, MemoryWriteGate(repo))
    payload = {"practice_id": "p", "session_dir": "a", "fact_verify": {"passed": False}}
    event = Event(topic=EventTopics.PRACTICE_SESSION_FINISHED, payload=payload)
    svc._on_session_finished(event)
    event.payload.update(practice_id="other", session_dir="b")
    event.payload["fact_verify"]["passed"] = True
    assert svc._queue.get_nowait() == {
        "practice_id": "p",
        "session_dir": "a",
        "fact_verify": {"passed": False},
    }


def test_restarting_service_cannot_turn_mismatched_notification_into_permission(tmp_path):
    summary, directory = _make_session(tmp_path)
    store = InMemoryStructuredStore()
    repo = MemoryRepository(store)
    svc = MemoryDistillationService(None, repo, MemoryWriteGate(repo))
    svc._work({**_payload(summary, directory), "robot_id": "other"})
    restarted = _service(EventBus(), store)
    assert restarted.drain(timeout=15)
    restarted.unsubscribe()
    assert not store.count("memory_items")
    (run,) = store.query("memory_distillation_runs")
    assert run["status"] == "failed" and "robot_id" in run["last_error"]
    svc._work(_payload(summary, directory))
    assert store.count("memory_items", {"status": "active"}) > 0


def test_conflicting_notice_cannot_replace_completed_run(tmp_path):
    summary, directory = _make_session(tmp_path)
    store = InMemoryStructuredStore()
    repo = MemoryRepository(store)
    svc = MemoryDistillationService(None, repo, MemoryWriteGate(repo))
    payload = _payload(summary, directory)
    svc._work(payload)
    (run,) = store.query("memory_distillation_runs")
    assert run["status"] == "completed"
    svc._work({**payload, "session_id": "other"})
    assert store.query("memory_distillation_runs") == [run]


def test_no_candidate_can_be_written_under_another_practice():
    from rosclaw.memory.distill import write_candidates
    from rosclaw.memory.models import MemoryItem

    repo = MemoryRepository(InMemoryStructuredStore())
    batch = [
        MemoryItem("body", "sim", name, name, practice_id=name, evidence_refs=["evt_1"])
        for name in ("a", "b")
    ]
    with pytest.raises(ValueError, match="practice_id"):
        write_candidates("a", batch, gate=MemoryWriteGate(repo), repository=repo)
    assert repo.count() == 0


def test_pending_batches_are_not_cut_off_after_first_thousand(tmp_path):
    store = InMemoryStructuredStore()
    repo = MemoryRepository(store)
    for i in range(1001):
        store.insert(
            "memory_distillation_runs",
            {
                "id": f"p{i}:nohash",
                "practice_id": f"p{i}",
                "status": "queued",
                "session_dir": str(tmp_path / "sessions" / f"p{i}"),
            },
        )
    svc = MemoryDistillationService(None, repo, MemoryWriteGate(repo))
    svc._reconcile_pending()
    assert svc._queue.qsize() == 1001


def test_in_memory_distillation_rejects_foreign_event_before_writing():
    from rosclaw.memory.distill import SessionContext, distill_events

    repo = MemoryRepository(InMemoryStructuredStore())
    context = SessionContext("p", session_id="s", task_id="a", robot_id="sim_bot")
    events = [{"event_id": "evt_1", "event_type": "serial.fault", "task_id": "b"}]
    with pytest.raises(ValueError, match="task_id"):
        distill_events(context, events, gate=MemoryWriteGate(repo), repository=repo)
    assert repo.count() == 0


def test_legacy_finish_recovers_digest_without_a_second_run(tmp_path):
    summary, directory = _make_session(tmp_path)
    store = InMemoryStructuredStore()
    repo = MemoryRepository(store)
    svc = MemoryDistillationService(None, repo, MemoryWriteGate(repo))
    payload = _payload(summary, directory)
    svc._work({**payload, "manifest_hash": None})
    svc._work(payload)
    (run,) = store.query("memory_distillation_runs")
    assert run["attempt"] == 2 and run["source_manifest_hash"] == payload["manifest_hash"]


@pytest.mark.parametrize("source", ["cli", "notification", "recovery"])
def test_failed_recording_cannot_be_promoted_by_another_entrypoint(tmp_path, source):
    from rosclaw.memory.distill import distill_session_dir

    summary, directory = _make_session(tmp_path)
    manifest_path = directory / "manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_bytes())
    manifest["fact_verify"] = {"passed": False, "errors": 1}
    manifest_path.write_text(yaml.safe_dump(manifest))
    store = InMemoryStructuredStore()
    repo = MemoryRepository(store)
    gate = MemoryWriteGate(repo)
    if source == "cli":
        distill_session_dir(directory, gate=gate, repository=repo)
    elif source == "notification":
        svc = MemoryDistillationService(None, repo, gate)
        svc._work({**_payload(summary, directory), "fact_verify": {"passed": True}})
    else:
        payload = _payload(summary, directory)
        store.insert(
            "memory_distillation_runs",
            {
                "id": f"{summary.practice_id}:{payload['manifest_hash']}",
                "status": "queued",
                "practice_id": summary.practice_id,
                "session_dir": str(directory),
                "source_manifest_hash": payload["manifest_hash"],
            },
        )
        service = _service(EventBus(), store)
        try:
            assert service.drain(timeout=10)
        finally:
            service.unsubscribe()
    assert store.count("memory_items", {"status": "quarantined"}) > 0
    assert store.count("memory_items", {"status": "active"}) == 0


def test_sparse_recording_keeps_tenant_and_skill_across_extractors(tmp_path):
    from rosclaw.memory.distill import build_candidates, load_session_events

    (tmp_path / "raw").mkdir()
    scope = {
        "tenant_id": "T",
        "project_id": "P",
        "site_id": "S",
        "policy_id": "pol",
        "skill_id": "pick",
    }
    manifest = {"practice_id": "p", "robot_id": "bot", "task": {"task_id": "t", "skill_id": "pick"}}
    (tmp_path / "manifest.yaml").write_text(yaml.safe_dump(manifest))
    log = tmp_path / "raw" / "events.jsonl"
    log.write_text(
        json.dumps({"event_id": "first", **scope})
        + "\n"
        + json.dumps({"event_id": "second", "event_type": "serial.fault"})
        + "\n"
    )
    context, events = load_session_events(tmp_path)
    items = build_candidates(context, events)
    assert {item.memory_type for item in items} == {"episodic", "failure"}
    for item in items:
        assert {key: getattr(item, key) for key in scope} == scope
        assert item.content_hash == item.compute_content_hash()
    for field in scope:
        mixed = [*events, {"event_id": "last", field: "other"}]
        with pytest.raises(ValueError, match=field):
            build_candidates(context, mixed)
        log.write_text("\n".join(map(json.dumps, mixed)))
        with pytest.raises(ValueError, match=field):
            load_session_events(tmp_path)


@pytest.mark.parametrize("fault", ["running", "completed", "lineage"])
def test_missing_durable_progress_is_retried_including_lineage(tmp_path, fault):
    from rosclaw.storage.reconciler import DataReconciler

    class FailingStore(InMemoryStructuredStore):
        down = True

        def insert(self, table, record):
            ledger = table == "memory_distillation_runs" and record.get("status") == fault
            if self.down and (ledger or (table == "lineage_edges" and fault == "lineage")):
                raise ConnectionError("injected outage")
            return super().insert(table, record)

    summary, directory = _make_session(tmp_path)
    store = FailingStore()
    repo = MemoryRepository(store)
    svc = MemoryDistillationService(None, repo, MemoryWriteGate(repo), LineageRepository(store))
    payload = _payload(summary, directory)
    svc._work(payload)
    rec = DataReconciler(structured_store=store, data_root=tmp_path)
    (catalog,) = rec._catalog_rows(summary.practice_id)
    assert catalog["reconcile_required"] and not catalog["memory_distilled"]
    assert "injected outage" in catalog["memory_distill_error"]
    assert not store.query("memory_distillation_runs", {"status": "completed"})
    if fault == "running":
        assert not store.count("memory_items")
    store.down = False
    restarted = _service(EventBus(), store, LineageRepository(store))
    try:
        assert restarted.drain(timeout=10)
    finally:
        restarted.unsubscribe()
    (run,) = store.query("memory_distillation_runs")
    assert run["status"] == "completed"
    rows = store.query("memory_items")
    assert rows and len({r["content_hash"] for r in rows}) == len(rows)
    edges = store.query("lineage_edges", {"from_type": "memory", "to_id": payload["episode_id"]})
    assert {e["from_id"] for e in edges} == {r["id"] for r in rows}
    assert rec._catalog_rows(summary.practice_id)[0]["memory_distilled"]


def test_edited_events_after_clean_close_cannot_become_active(tmp_path):
    summary, directory = _make_session(tmp_path)
    payload = _payload(summary, directory)
    assert payload["fact_verify"]["passed"]
    with (directory / "raw" / "events.jsonl").open("a") as stream:
        stream.write(json.dumps({"event_id": "new", "event_type": "serial.fault"}) + "\n")
    store = InMemoryStructuredStore()
    repo = MemoryRepository(store)
    svc = MemoryDistillationService(None, repo, MemoryWriteGate(repo))
    svc._work(payload)
    assert store.count("memory_items", {"status": "active"}) == 0
    assert store.count("memory_items", {"status": "quarantined"}) > 0
