"""PR-DF-15: observability — db doctor flywheel checks + dashboard endpoint."""


from rosclaw.memory.seekdb_client import InMemoryStructuredStore
from rosclaw.storage.cli import _flywheel_checks


def _make_cfg(tmp_path, **over):
    cfg = {
        "backend": "memory",
        "path": None,
        "retrieval_enabled": False,
        "outbox_enabled": False,
        "outbox_path": str(tmp_path / "outbox.sqlite"),
        "retrieval_path": str(tmp_path / "seekdb"),
    }
    cfg.update(over)
    return cfg


def test_doctor_flags_active_memory_without_evidence(tmp_path):
    store = InMemoryStructuredStore()
    store.connect()
    store.insert(
        "memory_items",
        {
            "id": "mem_orphan",
            "memory_type": "episodic",
            "robot_id": "sim",
            "title": "t",
            "document": "d",
            "status": "active",
            "content_hash": "x",
        },
    )
    checks, issues = [], []
    _flywheel_checks(_make_cfg(tmp_path), store, checks, issues)
    names = [c[0] for c in checks]
    assert "memory evidence" in names
    assert any("no evidence" in i for i in issues)
    store.disconnect()


def test_doctor_clean_when_evidence_present(tmp_path):
    store = InMemoryStructuredStore()
    store.connect()
    store.insert(
        "memory_items",
        {
            "id": "mem_ok",
            "memory_type": "episodic",
            "robot_id": "sim",
            "title": "t",
            "document": "d",
            "status": "active",
            "content_hash": "y",
        },
    )
    store.insert(
        "memory_evidence",
        {"id": "evd_1", "memory_id": "mem_ok", "evidence_type": "practice_event"},
    )
    checks, issues = [], []
    _flywheel_checks(_make_cfg(tmp_path), store, checks, issues)
    mem = next(c for c in checks if c[0] == "memory evidence")
    assert mem[2] is True
    assert not issues
    store.disconnect()


def test_doctor_flags_unlinked_receipts(tmp_path):
    store = InMemoryStructuredStore()
    store.connect()
    store.insert("execution_receipts", {"id": "rcpt_1", "action_id": "a1"})
    checks, issues = [], []
    _flywheel_checks(_make_cfg(tmp_path), store, checks, issues)
    lin = next(c for c in checks if c[0] == "lineage edges")
    assert lin[2] is False
    assert any("lineage" in i for i in issues)
    store.disconnect()


def test_doctor_survives_dead_store(tmp_path):
    class _Dead:
        def query(self, *a, **k):
            raise ConnectionError("down")

        def count(self, *a, **k):
            raise ConnectionError("down")

    checks, issues = [], []
    _flywheel_checks(_make_cfg(tmp_path), _Dead(), checks, issues)  # must not raise
    assert len(checks) == len(issues) == 2
    assert all(not check[2] and "ConnectionError" in check[1] for check in checks)
    assert "down" not in str(issues)


def test_doctor_rejects_inline_claims_and_edges_from_other_entities(tmp_path):
    store = InMemoryStructuredStore()
    store.connect()
    store.insert("memory_items", {"id": "m", "status": "active", "evidence_refs": ["claim"]})
    store.insert("execution_receipts", {"id": "receipt", "action_id": "task"})
    store.insert("lineage_edges", {"id": "edge", "from_id": "receipt", "from_type": "session"})
    checks, issues = [], []
    _flywheel_checks(_make_cfg(tmp_path), store, checks, issues)
    assert len(checks) == len(issues) == 2
    assert all(not check[2] for check in checks)


def test_dashboard_flywheel_endpoint(tmp_path, monkeypatch, domain_store):
    """The aggregate endpoint reports store counts without a runtime."""
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / ".rosclaw"))
    store = domain_store
    store.connect()
    store.insert(
        "memory_items",
        {"id": "m1", "memory_type": "episodic", "robot_id": "sim", "title": "t",
         "document": "d", "status": "active", "content_hash": "z"},
    )
    store.disconnect()

    import asyncio

    from rosclaw.dashboard.web_server import DashboardWebServer

    server = DashboardWebServer()
    routes = {r.path: r.endpoint for r in server.app.routes}
    assert "/api/data-flywheel" in routes
    payload = asyncio.run(routes["/api/data-flywheel"]())
    assert payload["structured_store_connected"] is True
    assert payload["memory"]["items"] == 1


def test_sql_diagnostics_follow_active_index_without_local_fallback(tmp_path):
    from unittest.mock import MagicMock

    from rosclaw.memory.seekdb_client import SeekDBSQLStore
    from rosclaw.storage.cli import _projection_status
    from rosclaw.storage.seekdb_native import REGISTRY_TABLE

    cfg = _make_cfg(tmp_path, backend="mysql", retrieval_enabled=True)
    source = MagicMock(spec=SeekDBSQLStore)
    source.memory_evidence_summary.return_value = (0, 0, [])
    source.receipt_lineage_summary.return_value = (0, 0)
    source.count.return_value = 3
    native = source.open_retrieval.return_value
    native.list_collections.return_value = [REGISTRY_TABLE, "version2"]
    native.query.side_effect = lambda *a, **k: (
        [{"active_physical_collection": "version2"}]
        if "id" in k["filters"]
        else [{"physical_collection": "version2"}]
    )
    native.count.return_value = 2
    assert _projection_status(cfg, source)["lag"] == 1
    source.count.assert_called_once_with("memory_items", {"status": "active"})
    native.count.assert_called_once_with("version2")
    checks, issues = [], []
    _flywheel_checks(cfg, source, checks, issues)
    assert checks == [("projection lag", "1 (source 3 / projected 2)", False)]
    assert len(issues) == 1
    native.list_collections.return_value = []
    assert _projection_status(cfg, source)["lag"] == 3
    source.open_retrieval.side_effect = ConnectionError("private details")
    checks, issues = [], []
    _flywheel_checks(cfg, source, checks, issues)
    assert issues == ["Retrieval projection unavailable: ConnectionError"]
    assert not (tmp_path / "seekdb").exists()
