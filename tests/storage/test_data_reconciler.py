"""PR-DF-19 (phase-II §17-§26): DataReconciler — recovery after store outages.

Fault E2E coverage (§26):
* Case 1: retrieval down -> projection lag -> rebuild -> lag 0
* Case 2: structured down -> reconcile_required ledger -> catch-up, 0 dup
* Case 3: repeated reconcile runs -> counts unchanged (idempotency §24)
* Case 4: crash between practice close and distill -> discovered + finished
Plus the §21 catalog ledger columns and the §25 evolution spool replay.
"""

from __future__ import annotations

import json
import time

from rosclaw.memory.gate import MemoryWriteGate
from rosclaw.memory.repository import MemoryRepository
from rosclaw.memory.seekdb_client import InMemoryStructuredStore
from rosclaw.practice.config import PracticeConfig, SourceConfig
from rosclaw.practice.coordinator import PracticeCoordinator
from rosclaw.practice.storage.events import manifest_digest, read_session
from rosclaw.storage.reconciler import DataReconciler


def _store():
    s = InMemoryStructuredStore()
    s.connect()
    return s


def _make_session(data_root, task="slide puck"):
    cfg = PracticeConfig(
        robot_id="sim_bot",
        task_name=task,
        data_root=str(data_root),
        sources=SourceConfig(agent=True, runtime=True),
        mock=True,
        publish_to_event_bus=False,
    )
    coord = PracticeCoordinator(cfg)
    coord.initialize()
    coord.start()
    time.sleep(0.3)
    coord.stop()
    return coord.summary


def _reconciler(store, data_root, **kw):
    return DataReconciler(structured_store=store, data_root=data_root, **kw)


# -- §21 catalog ledger columns ----------------------------------------------


def test_catalog_has_reconcile_columns(tmp_path):
    summary = _make_session(tmp_path)
    rows = DataReconciler(structured_store=_store(), data_root=tmp_path)._catalog_rows(
        summary.practice_id
    )
    assert rows, "practice row missing"
    for col in (
        "fact_ingested",
        "memory_distilled",
        "last_fact_ingest_at",
        "last_memory_distill_at",
        "fact_ingest_error",
        "memory_distill_error",
        "reconcile_required",
    ):
        assert col in rows[0], f"column {col} missing"


# -- §22/§24 reconcile_practice + idempotency ---------------------------------


def test_reconcile_practice_end_to_end_and_idempotent(tmp_path):
    summary = _make_session(tmp_path)
    store = _store()
    rec = _reconciler(store, tmp_path)

    pending = rec.pending_practices()
    assert any(r["practice_id"] == summary.practice_id for r in pending)

    result = rec.reconcile_practice(summary.practice_id)
    assert result["processed"] is True
    assert result["steps"]["memory_distill"]["status"] == "completed"
    episodes_before = store.count("episodes", {})
    memories_before = store.count("memory_items", {})
    assert memories_before >= 1, "distillation must store at least the episode memory"

    row = rec._catalog_rows(summary.practice_id)[0]
    assert row["fact_ingested"] == 1
    assert row["memory_distilled"] == 1
    assert row["reconcile_required"] == 0

    # §24: reconcile again — 0 duplicate facts / memories
    again = rec.reconcile_practice(summary.practice_id)
    assert again["steps"]["fact_ingest"] == "already_done"
    assert again["steps"]["memory_distill"] == "already_done"
    assert store.count("episodes", {}) == episodes_before
    assert store.count("memory_items", {}) == memories_before


def test_reconcile_dry_run_writes_nothing(tmp_path):
    summary = _make_session(tmp_path)
    store = _store()
    rec = _reconciler(store, tmp_path)
    result = rec.reconcile_practice(summary.practice_id, dry_run=True)
    assert result["steps"]["fact_ingest"] == "would_run"
    assert result["steps"]["memory_distill"] == "would_run"
    assert store.count("memory_items", {}) == 0
    assert store.count("episodes", {}) == 0


# -- §26 Case 2: structured down -> ledger -> catch-up ------------------------


class _DeadStore:
    def __init__(self, inner):
        self._inner = inner
        self.alive = False

    def insert(self, *a, **k):
        if not self.alive:
            raise ConnectionError("structured store down")
        return self._inner.insert(*a, **k)

    def query(self, *a, **k):
        return self._inner.query(*a, **k)

    def count(self, *a, **k):
        return self._inner.count(*a, **k)


def test_case2_structured_down_marks_and_recovers(tmp_path):
    from rosclaw.memory.distillation_service import MemoryDistillationService

    inner = _store()
    dead = _DeadStore(inner)
    summary = _make_session(tmp_path)

    # structured down: distillation must fail loudly into the ledger, never
    # fake a stored memory
    repo = MemoryRepository(dead)
    svc = MemoryDistillationService(None, repo, MemoryWriteGate(repo))
    directory = tmp_path / "sessions" / summary.practice_id
    identity, _ = read_session(directory)
    svc._work(
        {
            **identity,
            "session_dir": str(directory),
            "manifest_hash": manifest_digest(directory),
            "fact_verify": summary.fact_verify,
        }
    )
    assert inner.count("memory_items", {}) == 0, "no fake memory stored while down"
    row = DataReconciler(structured_store=inner, data_root=tmp_path)._catalog_rows(
        summary.practice_id
    )[0]
    assert row["reconcile_required"] == 1
    assert row["memory_distilled"] == 0
    assert "structured store down" in row["memory_distill_error"]

    # store recovers: reconcile catches everything up
    dead.alive = True
    rec = _reconciler(inner, tmp_path)
    report = rec.reconcile_memory()
    assert report["processed"] == 1
    assert inner.count("memory_items", {}) >= 1
    row = rec._catalog_rows(summary.practice_id)[0]
    assert row["reconcile_required"] == 0

    # Case 3 (§26): repeated reconcile leaves counts unchanged
    memories = inner.count("memory_items", {})
    episodes = inner.count("episodes", {})
    rec.reconcile_memory()
    rec.reconcile_memory()
    assert inner.count("memory_items", {}) == memories
    assert inner.count("episodes", {}) == episodes


# -- §26 Case 4: crash between practice close and distill ---------------------


def test_case4_crash_before_distill_discovered_and_finished(tmp_path):
    summary = _make_session(tmp_path)  # practice closed, process "dies" here
    store = _store()
    rec = _reconciler(store, tmp_path)

    # restart: reconciler discovers the pending practice and finishes it
    pending = rec.pending_practices()
    assert [r["practice_id"] for r in pending] == [summary.practice_id]
    report = rec.reconcile_memory()
    assert report["processed"] == 1
    assert store.count("memory_items", {}) >= 1
    assert rec.pending_practices() == []


# -- §26 Case 1: retrieval down -> projection lag -> rebuild ------------------


def test_case1_projection_lag_rebuilds_to_zero(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from rosclaw.storage.versioned_collections import VersionedCollectionManager

    summary = _make_session(tmp_path)
    store = _store()
    _reconciler(store, tmp_path).reconcile_practice(summary.practice_id)
    source = store.count("memory_items", {"status": "active"})
    assert source >= 1

    retrieval = Mock()
    retrieval.count.return_value = 0
    active = {"physical_collection": "generation", "embedding_profile_id": "test"}
    monkeypatch.setattr(VersionedCollectionManager, "active", lambda self, name: active)
    monkeypatch.setattr("rosclaw.embedding.registry.get_provider", lambda name: "provider")
    sync = Mock(return_value={"final_count": source})
    monkeypatch.setattr("rosclaw.storage.versioned_projection.catch_up_collection", sync)
    rec = _reconciler(store, tmp_path, retrieval_store=retrieval)
    status = rec.reconcile_projection(dry_run=True)
    assert status["lag_before"] == source
    assert status["action"] == "would_sync"
    sync.assert_not_called()
    assert rec.reconcile_projection()["lag_after"] == 0
    assert sync.call_args.args[2:] == ("memory_items", "generation", "provider")
    retrieval.count.return_value = source
    rec.reconcile_projection()
    assert sync.call_count == 2  # same count can hide supersession


def test_projection_skipped_without_retrieval_store(tmp_path):
    rec = _reconciler(_store(), tmp_path)
    assert rec.reconcile_projection()["skipped"] == "no retrieval store"


# -- §25 evolution spool replay ------------------------------------------------


def test_evolution_spool_reconcile_upserts_and_marks_synced(tmp_path):
    from rosclaw.evolution.orchestrator.storage.local_store import LocalStore

    store = _store()
    cache = LocalStore(str(tmp_path / "auto"))
    cache.save("proposals", "prop_1", {"id": "prop_1", "hypothesis": "h1"})
    cache.save("patches", "patch_1", {"id": "patch_1"})
    # one record already in the store (current — must not be re-upserted)
    store.insert(
        "evolution_records",
        {
            "id": "proposals:prop_0",
            "namespace": "proposals",
            "key": "prop_0",
            "data": json.dumps({"id": "prop_0"}),
            "updated_at": time.time() + 100,
        },
    )
    cache.save("proposals", "prop_0", {"id": "prop_0"})

    rec = _reconciler(store, tmp_path, evolution_cache=cache)
    dry = rec.reconcile_evolution_spool(dry_run=True)
    assert dry["upserted"] == 2
    assert store.count("evolution_records", {}) == 1, "dry-run must not write"

    done = rec.reconcile_evolution_spool()
    assert done["upserted"] == 2
    assert done["skipped_current"] == 1
    assert store.count("evolution_records", {}) == 3
    rows = store.query("evolution_records", {"id": "proposals:prop_1"})
    assert json.loads(rows[0]["data"])["hypothesis"] == "h1"
    # local copies stay (cache remains a cache), sync marks written
    assert cache.load("proposals", "prop_1") is not None
    assert cache.load("_reconcile", "proposals:prop_1") is not None
    # second run is a noop
    again = rec.reconcile_evolution_spool()
    assert again["upserted"] == 0


def test_evolution_spool_skipped_without_cache(tmp_path):
    rec = _reconciler(_store(), tmp_path)
    assert rec.reconcile_evolution_spool()["skipped"] == "no evolution cache"


# -- CLI ------------------------------------------------------------------------


def test_cmd_data_reconcile_json(tmp_path, capsys, monkeypatch):
    summary = _make_session(tmp_path)
    store = _store()

    import argparse

    from rosclaw.storage.cli import cmd_data_reconcile

    args = argparse.Namespace(
        practice=summary.practice_id,
        all=False,
        dry_run=False,
        json=True,
        data_root=str(tmp_path),
        spool_path=str(tmp_path / "auto"),
        backend="memory",
        url=None,
        path=None,
    )
    monkeypatch.setattr("rosclaw.storage.cli._create_client", lambda cfg: store)
    rc = cmd_data_reconcile(args)
    out = capsys.readouterr().out
    report = json.loads(out[out.index("{") :])
    assert rc == 0
    assert report["memory"]["processed"] is True
    assert report["memory"]["steps"]["memory_distill"]["status"] == "completed"

    assert store.count("memory_items", {}) >= 1


def test_single_recording_recovery_fails_closed_on_incomplete_checkpoint(
    tmp_path, monkeypatch, capsys
):
    import argparse

    from rosclaw.storage.cli import cmd_data_reconcile

    store = _store()
    pid = _make_session(tmp_path).practice_id
    args = argparse.Namespace(
        practice=pid,
        dry_run=False,
        json=True,
        data_root=str(tmp_path),
        spool_path=str(tmp_path / "auto"),
        backend="memory",
    )
    monkeypatch.setattr("rosclaw.storage.cli._create_client", lambda cfg: store)
    with monkeypatch.context() as patch:
        patch.setattr("rosclaw.practice.seekdb_ingestor.update_reconcile_fields", lambda *_: False)
        assert cmd_data_reconcile(args) == 1
    result = json.loads(capsys.readouterr().out)["memory"]
    assert result["reconcile_required_after"]
    assert result["steps"]["memory_distill"] == "deferred_fact_ingest"
    assert store.count("memory_items") == 0
    assert cmd_data_reconcile(args) == 0
    assert store.count("episodes") == 1
    args.practice = "absent"
    assert cmd_data_reconcile(args) == 1


def test_restored_database_must_recover_distillation_despite_local_checkpoint(tmp_path):
    from rosclaw.storage.lineage import LineageRepository

    pid = _make_session(tmp_path).practice_id
    first = _reconciler(_store(), tmp_path)
    assert not first.reconcile_practice(pid)["reconcile_required_after"]
    restored = _store()
    rec = _reconciler(restored, tmp_path, lineage=LineageRepository(restored))
    result = rec.reconcile_practice(pid)
    assert restored.count("memory_items", {"practice_id": pid, "status": "active"}) == 1
    assert result["steps"]["memory_distill"]["status"] == "completed"
    assert not result["reconcile_required_after"]
    assert rec.reconcile_practice(pid)["steps"]["memory_distill"] == "already_done"


def test_foreign_ledger_cannot_confirm_local_checkpoint(tmp_path):
    pid = _make_session(tmp_path).practice_id
    db = _store()
    rec = _reconciler(db, tmp_path)
    rec.reconcile_practice(pid)
    (run,) = db.query("memory_distillation_runs")
    db.update("memory_distillation_runs", run["id"], {"episode_id": "unrelated"})
    result = rec.reconcile_practice(pid)
    assert result["reconcile_required_after"]
    assert result["steps"]["memory_distill"]["status"] == "failed"
    assert db.query("memory_distillation_runs")[0]["episode_id"] == "unrelated"
