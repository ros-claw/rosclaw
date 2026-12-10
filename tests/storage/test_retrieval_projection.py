"""PR-DF-07: retrieval projection wiring — status watermark/lag, runtime
assembly, target-filtered outbox drain."""

import time

import pytest


@pytest.fixture()
def native_projection_store():
    from rosclaw.memory.seekdb_client import InMemoryStructuredStore

    class NativeProjectionStore(InMemoryStructuredStore):
        def refresh_index(self, table):
            pass

        def insert_many(self, table, records):
            for record in records:
                self.insert(table, record)

    return NativeProjectionStore()


def test_projection_status_reports_lag():
    from rosclaw.memory.repository import MemoryRepository
    from rosclaw.memory.seekdb_client import InMemoryStructuredStore
    from rosclaw.storage.seekdb_projection import MemoryRetrievalProjection

    source = InMemoryStructuredStore()
    source.connect()
    native = InMemoryStructuredStore()  # stand-in for the native store (count API)
    native.connect()
    repo = MemoryRepository(source)

    from rosclaw.memory.models import MemoryItem

    for i in range(3):
        repo.store(
            MemoryItem(
                memory_type="episodic",
                robot_id="sim",
                title=f"mem {i}",
                document=f"doc {i}",
                evidence_refs=[f"evd_{i}"],
            )
        )
    proj = MemoryRetrievalProjection(native)
    status = proj.status(repo)
    assert status["source_count"] == 3
    assert status["projection_count"] == 0
    assert status["lag"] == 3

    # project one record; lag closes
    proj.project(source.query("memory_items", {})[0])
    status = proj.status(repo)
    assert status["lag"] == 2


def test_projection_outbox_enqueue():
    from rosclaw.memory.seekdb_client import InMemoryStructuredStore
    from rosclaw.storage.outbox import OutboxStore
    from rosclaw.storage.seekdb_projection import MemoryRetrievalProjection

    outbox = OutboxStore(db_path=":memory:")
    outbox.connect()
    native = InMemoryStructuredStore()
    proj = MemoryRetrievalProjection(native, outbox=outbox)
    proj.project({"id": "mem_1", "title": "t", "document": "d"})
    stats = outbox.stats()
    assert stats["pending"] == 1
    # nothing written to the native store until a worker drains
    assert native.count("memory_items") == 0


def test_distinct_mutations_of_a_memory_queue_separately():
    from rosclaw.memory.seekdb_client import InMemoryStructuredStore
    from rosclaw.storage.outbox import OutboxStore
    from rosclaw.storage.seekdb_projection import MemoryRetrievalProjection

    outbox = OutboxStore(db_path=":memory:")
    projection = MemoryRetrievalProjection(InMemoryStructuredStore(), outbox=outbox)
    active = {"id": "mem_1", "status": "active", "updated_at": 10}
    superseded = {"id": "mem_1", "status": "superseded", "updated_at": 11}
    projection.project(active)
    projection.project(superseded)
    projection.project(superseded)
    assert [record.payload for record in outbox.records()] == [superseded, active]


def test_target_filtered_worker_drains_only_its_target():
    """Two pipelines share one outbox; each worker claims only its target."""
    from rosclaw.memory.seekdb_client import InMemoryStructuredStore
    from rosclaw.storage.outbox import OutboxStore, OutboxWorker
    from rosclaw.storage.seekdb_projection import MemoryRetrievalProjectionCommitter

    outbox = OutboxStore(db_path=":memory:")
    outbox.connect()
    outbox.enqueue("seekdb_projection", {"id": "mem_a", "title": "a"}, entity_id="mem_a")
    outbox.enqueue("practice_events", {"id": "evt_1"}, entity_id="evt_1")

    native = InMemoryStructuredStore()
    worker = OutboxWorker(
        outbox,
        MemoryRetrievalProjectionCommitter(native),
        target="seekdb_projection",
        interval_sec=0.05,
    )
    delivered = worker.flush(timeout=5.0)
    assert delivered == 1
    assert native.count("memory_items") == 1
    # the practice record is untouched for its own worker
    assert outbox.stats()["pending"] == 1


def test_legacy_projection_replays_the_latest_committed_state(native_projection_store):
    from rosclaw.memory.seekdb_client import InMemoryStructuredStore
    from rosclaw.storage.outbox import OutboxStore, OutboxWorker
    from rosclaw.storage.seekdb_projection import (
        PROJECTION_TABLE,
        PROJECTION_TARGET,
        MemoryRetrievalProjection,
        MemoryRetrievalProjectionCommitter,
    )

    source = InMemoryStructuredStore()
    native = native_projection_store
    with_outbox = OutboxStore(":memory:")
    projection = MemoryRetrievalProjection(native, outbox=with_outbox, source_store=source)
    worker = OutboxWorker(
        with_outbox,
        MemoryRetrievalProjectionCommitter(native, source_store=source),
        target=PROJECTION_TARGET,
    )
    active = {"id": "mem_a", "status": "active", "title": "before", "updated_at": 10}
    superseded = {**active, "status": "superseded", "updated_at": 20}
    try:
        source.insert(PROJECTION_TABLE, superseded)
        projection.project(superseded)
        assert worker.flush() == 1
        projection.project(active)
        assert worker.flush() == 1
        assert native.query(PROJECTION_TABLE) == [superseded]

        source.delete(PROJECTION_TABLE, "mem_a")
        projection.project_delete("mem_a")
        assert worker.flush() == 1
        assert native.count(PROJECTION_TABLE) == 0
    finally:
        with_outbox.close()


def test_runtime_assembles_configured_projection_outbox_without_practice_http(
    tmp_path, native_projection_store
):
    from unittest.mock import patch

    from rosclaw.core.runtime import Runtime, RuntimeConfig
    from rosclaw.memory.models import MemoryItem
    from rosclaw.memory.repository import MemoryRepository

    cfg = RuntimeConfig(
        robot_id="sim_test",
        seekdb_backend="sqlite",
        seekdb_path=str(tmp_path / "knowledge.sqlite"),
        seekdb_http_url=None,
        storage={
            "retrieval": {"enabled": True, "path": str(tmp_path / "seekdb")},
            "outbox": {"enabled": True, "flush_interval_sec": 60},
        },
    )
    rt = Runtime(cfg)
    native = native_projection_store
    with patch("rosclaw.storage.seekdb_native.SeekDBEmbeddedRetrievalStore", return_value=native):
        context = rt._create_data_plane(tmp_path)
    try:
        assert context.outbox is not None
        item = MemoryItem(
            memory_id="mem_a",
            memory_type="episodic",
            robot_id="sim_test",
            title="runtime projection",
            document="runtime projection record",
            evidence_refs=["demo"],
        )
        MemoryRepository(context.structured_store, projection=context.memory_projection).store(item)
        rt._projection_worker.flush()
        [row] = native.query("memory_items")
        assert row["title"] == item.title
        assert context.outbox.stats()["delivered"] == 1
    finally:
        if rt._projection_worker is not None:
            rt._projection_worker.stop()
        if context.outbox is not None:
            context.outbox.close()
        if context.structured_store is not None:
            context.structured_store.disconnect()


def test_unavailable_configured_outbox_preserves_the_canonical_commit(
    tmp_path, native_projection_store
):
    from unittest.mock import patch

    from rosclaw.core.runtime import Runtime, RuntimeConfig
    from rosclaw.memory.models import MemoryItem
    from rosclaw.memory.repository import MemoryRepository

    cfg = RuntimeConfig(
        seekdb_backend="sqlite",
        seekdb_path=str(tmp_path / "knowledge.sqlite"),
        seekdb_http_url=None,
        storage={
            "retrieval": {"enabled": True, "path": str(tmp_path / "seekdb")},
            "outbox": {"enabled": True, "path": str(tmp_path)},
        },
    )
    rt = Runtime(cfg)
    with patch(
        "rosclaw.storage.seekdb_native.SeekDBEmbeddedRetrievalStore",
        return_value=native_projection_store,
    ):
        context = rt._create_data_plane(tmp_path)
    try:
        assert context.outbox is None
        assert context.memory_projection is None
        item = MemoryItem(
            memory_id="mem_a",
            memory_type="episodic",
            robot_id="sim_test",
            title="available canonical memory",
            document="available canonical memory record",
            evidence_refs=["demo"],
        )
        repo = MemoryRepository(context.structured_store, projection=context.memory_projection)
        repo.store(item)
        assert repo.get(item.memory_id).title == item.title
        assert native_projection_store.count("memory_items") == 0
    finally:
        context.structured_store.disconnect()


def test_runtime_builds_projection_when_retrieval_enabled(tmp_path):
    from rosclaw.core.runtime import Runtime, RuntimeConfig

    cfg = RuntimeConfig(
        robot_id="sim_test",
        seekdb_backend="sqlite",
        seekdb_path=str(tmp_path / "knowledge.sqlite"),
        enable_memory=True,
        enable_practice=False,
        enable_how=False,
        enable_auto=False,
        enable_knowledge=False,
        enable_skill_manager=False,
        enable_provider=False,
        enable_sense=False,
        enable_firewall=False,
        enable_event_persistence=False,
        enable_tracing=False,
        storage={"retrieval": {"enabled": True, "path": str(tmp_path / "seekdb")}},
    )
    rt = Runtime(cfg)
    try:
        rt.initialize()
    except Exception as exc:  # native store unavailable on this host
        pytest.skip(f"native SeekDB unavailable: {exc}")
    assert rt._data_plane is not None
    assert rt._data_plane.retrieval_store is not None
    assert rt._data_plane.memory_projection is not None
    # repository got the projection injected (DF-05 x DF-07 link)
    assert rt._memory_repository is not None
    assert rt._memory_repository._projection is rt._data_plane.memory_projection
    rt.stop()
    time.sleep(0.1)


def test_runtime_projection_disabled_by_default(tmp_path):
    from rosclaw.core.runtime import Runtime, RuntimeConfig

    cfg = RuntimeConfig(
        robot_id="sim_test",
        seekdb_backend="sqlite",
        seekdb_path=str(tmp_path / "knowledge.sqlite"),
        enable_memory=True,
        enable_practice=False,
        enable_how=False,
        enable_auto=False,
        enable_knowledge=False,
        enable_skill_manager=False,
        enable_provider=False,
        enable_sense=False,
        enable_firewall=False,
        enable_event_persistence=False,
        enable_tracing=False,
    )
    rt = Runtime(cfg)
    rt.initialize()
    assert rt._data_plane.memory_projection is None
    rt.stop()
