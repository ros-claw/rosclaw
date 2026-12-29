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


def test_target_filtered_worker_drains_only_its_target():
    """Two pipelines share one outbox; each worker claims only its target."""
    from unittest.mock import Mock

    from rosclaw.storage.outbox import OutboxStore, OutboxWorker
    from rosclaw.storage.versioned_projection import ACTIVE_PROJECTION_TARGET

    outbox = OutboxStore(db_path=":memory:")
    outbox.connect()
    outbox.enqueue(ACTIVE_PROJECTION_TARGET, {"id": "mem_a", "title": "a"}, entity_id="mem_a")
    outbox.enqueue("practice_events", {"id": "evt_1"}, entity_id="evt_1")

    committer = Mock()
    worker = OutboxWorker(
        outbox,
        committer,
        target=ACTIVE_PROJECTION_TARGET,
        interval_sec=0.05,
    )
    delivered = worker.flush(timeout=5.0)
    assert delivered == 1
    assert committer.save_to_seekdb.call_args.args[0]["id"] == "mem_a"
    # the practice record is untouched for its own worker
    assert outbox.stats()["pending"] == 1


def _sql_source(native):
    from unittest.mock import MagicMock

    from rosclaw.memory.seekdb_client import InMemoryStructuredStore, SeekDBSQLStore

    source = MagicMock(spec=SeekDBSQLStore, wraps=InMemoryStructuredStore())
    source.projection_destination = lambda: "fixture-index"
    source.open_retrieval = MagicMock(return_value=native)
    return source


def test_runtime_assembles_configured_projection_outbox_without_practice_http(
    tmp_path, native_projection_store
):
    from unittest.mock import patch

    from rosclaw.core.runtime import Runtime, RuntimeConfig
    from rosclaw.memory.models import MemoryItem
    from rosclaw.memory.repository import MemoryRepository

    cfg = RuntimeConfig(
        robot_id="sim_test",
        seekdb_backend="mysql",
        seekdb_url="seekdb://fixture@localhost/robot",
        seekdb_http_url=None,
        storage={
            "retrieval": {"enabled": True, "path": str(tmp_path / "seekdb")},
            "outbox": {"enabled": True, "flush_interval_sec": 60},
        },
    )
    rt = Runtime(cfg)
    native = native_projection_store
    with patch.object(rt, "_create_seekdb_client", return_value=_sql_source(native)):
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
        from rosclaw.storage.versioned_projection import read_watermark

        rt._projection_worker.flush()
        # No ACTIVE generation yet. Record a repairable gap without writing
        # any unversioned index or losing the original source row.
        assert context.structured_store.count("memory_items") == 1
        assert native.count("memory_items") == 0
        assert read_watermark(native, "memory_items")["failed_count"] == 1
        assert context.outbox.stats()["delivered"] == 0
        assert context.outbox.stats()["retry"] == 1
        [initial] = context.outbox.records()
        assert initial.retry_count == 1
        with context.outbox._lock, context.outbox._connection as db:
            db.execute("UPDATE outbox SET next_retry_at = 0, retry_count = 10")
        # The runtime's background worker can claim the ready retry before
        # flush(). Count the actual attempt whichever thread claimed it.
        rt._projection_worker.flush()
        [retried] = context.outbox.records()
        assert retried.id == initial.id
        assert retried.payload_sha256 == initial.payload_sha256
        assert retried.retry_count == 11
        assert retried.lease_owner is None
        assert context.outbox.stats()["retry"] == 1
        assert not context.outbox.dead_letters()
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
        seekdb_backend="mysql",
        seekdb_url="seekdb://fixture@localhost/robot",
        seekdb_http_url=None,
        storage={
            "retrieval": {"enabled": True, "path": str(tmp_path / "seekdb")},
            "outbox": {"enabled": True, "path": str(tmp_path)},
        },
    )
    rt = Runtime(cfg)
    with patch.object(rt, "_create_seekdb_client", return_value=_sql_source(native_projection_store)):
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


def test_runtime_builds_projection_when_retrieval_enabled(tmp_path, native_projection_store, monkeypatch):
    from rosclaw.core.runtime import Runtime, RuntimeConfig

    cfg = RuntimeConfig(
        robot_id="sim_test",
        seekdb_backend="mysql",
        seekdb_url="seekdb://fixture@localhost/robot",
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
    monkeypatch.setattr(rt, "_create_seekdb_client", lambda: _sql_source(native_projection_store))
    rt.initialize()
    assert rt._data_plane is not None
    assert rt._data_plane.retrieval_store is not None
    assert rt._data_plane.memory_projection is not None
    # repository got the projection injected (DF-05 x DF-07 link)
    assert rt._memory_repository is not None
    assert rt._memory_repository._projection is rt._data_plane.memory_projection
    rt.stop()
    time.sleep(0.1)


def test_runtime_projection_disabled_by_default(tmp_path, monkeypatch):
    from rosclaw.core.runtime import Runtime, RuntimeConfig

    cfg = RuntimeConfig(
        robot_id="sim_test",
        seekdb_backend="mysql",
        seekdb_url="seekdb://fixture@localhost/robot",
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
    source = _sql_source(None)
    monkeypatch.setattr(rt, "_create_seekdb_client", lambda: source)
    rt.initialize()
    source.open_retrieval.assert_not_called()
    assert rt._data_plane.memory_projection is None
    rt.stop()


@pytest.mark.parametrize("change", ["db", "port", "socket", "workspace", "rotation"])
def test_restart_cannot_project_another_workspaces_queue(tmp_path, monkeypatch, caplog, change):
    from rosclaw.core.runtime import Runtime, RuntimeConfig
    from rosclaw.memory.seekdb_client import SeekDBSQLStore
    from rosclaw.storage.outbox import OutboxWorker

    monkeypatch.setattr(OutboxWorker, "start", lambda self: None)
    monkeypatch.setattr(SeekDBSQLStore, "open_retrieval", lambda self: None)
    path = tmp_path / "queue"
    dsn = "seekdb://first:private_password@localhost/robot"

    def assemble(home, url, unix_socket=None):
        cfg = RuntimeConfig(
            seekdb_backend="mysql",
            seekdb_url=url,
            seekdb_http_url=None,
            storage={
                "retrieval": {"enabled": True},
                "outbox": {"enabled": True, "path": str(path)},
            },
        )
        runtime = Runtime(cfg)
        source = SeekDBSQLStore(url, unix_socket=unix_socket)
        monkeypatch.setattr(runtime, "_create_seekdb_client", lambda: source)
        return runtime, runtime._create_data_plane(home)

    runtime, ctx = assemble(tmp_path, dsn)
    try:
        ctx.memory_projection.project({"id": "memory-1", "text": "old"})
        [job] = ctx.outbox.pending()
    finally:
        ctx.outbox.close()
        ctx.structured_store.disconnect()
    home = tmp_path / "next" if change == "workspace" else tmp_path
    second_url = "mysql://second:another_password@LOCALHOST:2881/robot"
    if change == "db":
        second_url += "_test"
    if change == "port":
        second_url = second_url.replace("2881", "2883")
    runtime, ctx = assemble(home, second_url, str(tmp_path / "socket") if change == "socket" else None)
    try:
        assert ctx.memory_retrieval is not None
        assert [r.id for r in ctx.outbox.pending()] == [job.id]
        if change == "rotation":
            assert ctx.memory_projection is not None and runtime._projection_worker is not None
            assert runtime._projection_worker.flush() == 1
        else:
            assert ctx.memory_projection is None and runtime._projection_worker is None
            assert "outbox" in caplog.text.lower() and "destination" in caplog.text.lower()
            assert ctx.outbox.stats()["retry"] == 0
        for secret in ("private_password", "another_password", str(tmp_path)):
            assert secret not in caplog.text and secret.encode() not in path.read_bytes()
    finally:
        ctx.outbox.close()
        ctx.structured_store.disconnect()


def test_runtime_data_plane_errors_never_log_endpoint_userinfo(tmp_path, monkeypatch, caplog):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from rosclaw.core.runtime import Runtime, RuntimeConfig

    url = "https://user:private_password@host.invalid/private_route"
    config = RuntimeConfig(seekdb_http_url=url)
    runtime = Runtime(config)
    monkeypatch.setattr(runtime, "_create_seekdb_client", Mock(side_effect=ValueError(url)))
    monkeypatch.setitem(
        sys.modules,
        "rosclaw.practice.seekdb_bridge",
        SimpleNamespace(SeekDBBridge=Mock(side_effect=ValueError(url))),
    )
    ctx = runtime._create_data_plane(tmp_path)
    assert ctx.structured_store is None and ctx.practice_sink is None
    assert "private_password" not in caplog.text and "private_route" not in caplog.text
