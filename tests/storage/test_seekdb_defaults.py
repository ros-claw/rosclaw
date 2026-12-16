"""Regression checks for the production storage boundary."""

import sys
from unittest.mock import MagicMock, patch

import pytest

from rosclaw.cli import main
from rosclaw.core.runtime import RuntimeConfig
from rosclaw.firstboot.config import FirstbootConfig
from rosclaw.memory.runtime_retrieval.health import RetrievalHealthProbe
from rosclaw.memory.seekdb_client import SeekDBSQLStore
from rosclaw.storage.factory import StoreConfigurationError, StoreFactory, resolve_store_config
from rosclaw.storage.versioned_collections import rebuild_memory_index

DSN = "seekdb://reader@localhost:2881/robot"


@pytest.fixture(autouse=True)
def isolated_workspace(monkeypatch, tmp_path):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    for key in ("ROSCLAW_SEEKDB_URL", "ROSCLAW_SEEKDB_MODE", "ROSCLAW_PRACTICE_HTTP_ADAPTER_URL"):
        monkeypatch.delenv(key, raising=False)


def test_offline_profile_and_runtime_agree(monkeypatch, tmp_path):
    cfg = FirstbootConfig()
    cfg.apply_profile("offline")
    assert cfg.runtime["seekdb_backend"] == cfg.storage["structured"]["backend"] == "mysql"
    assert cfg.memory["backend"] == "seekdb"
    assert cfg.storage["structured"]["path"] is None
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", DSN)
    assert RuntimeConfig().storage.structured.dsn == DSN
    assert RuntimeConfig(storage=RuntimeConfig().storage).seekdb_url == DSN
    assert resolve_store_config(cfg.to_dict(), tmp_path) == {
        "backend": "mysql", "url": DSN, "path": None
    }
    from rosclaw.cli import _practice_http_url

    assert _practice_http_url() == "http://localhost:2882"


def test_sql_dsn_overrides_legacy_workspace(tmp_path, monkeypatch):
    cfg = {"runtime": {"seekdb_backend": "sqlite", "seekdb_path": "legacy.sqlite"}}
    with pytest.raises(StoreConfigurationError, match="Legacy SQLite"):
        resolve_store_config(cfg, tmp_path)
    with pytest.raises(StoreConfigurationError, match="Legacy SQLite"):
        resolve_store_config(cfg, tmp_path, backend="sqlite")
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", DSN)
    assert resolve_store_config(cfg, tmp_path) == {"backend": "mysql", "url": DSN, "path": None}


@pytest.mark.parametrize("flags", [[], ["--v2"]])
def test_no_dsn_creates_no_business_database(tmp_path, monkeypatch, capsys, flags):
    monkeypatch.setattr(sys, "argv", ["rosclaw", "memory", "query", *flags, "contact"])
    assert main() == 2
    assert "ROSCLAW_SEEKDB_URL" in capsys.readouterr().err
    assert not list(tmp_path.rglob("*.sqlite*"))


def test_contradictory_fixture_does_not_create_a_dsn_named_file(tmp_path):
    with pytest.raises(StoreConfigurationError) as error:
        StoreFactory.create_structured_store(backend="sqlite", url=DSN)
    assert DSN not in str(error.value)
    with pytest.raises(StoreConfigurationError):
        resolve_store_config({}, tmp_path, backend="mysql", path="other.sqlite")


def test_connect_uses_existing_database_without_ddl():
    client = SeekDBSQLStore(DSN)
    with patch.object(client, "_open_connection") as connect:
        try:
            client.connect()
            client.connect()
            connect.assert_called_once_with("robot")
            connect.return_value.cursor.assert_not_called()
        finally:
            client.disconnect()


def test_no_unconfigured_sqlite_in_health_chain():
    report = RetrievalHealthProbe(native_store=None, source_store=None).probe()
    assert report["source_fallback"] is None
    assert report["fallback_chain"] == ["abstain"]


@pytest.mark.parametrize("count,documents", [
    (0, []), (3, []), (2, [{"id": "a"}]), (2, [{"id": "a"}, {"id": "a"}]),
    (1, [{"id": "a", "text": "first"}]),
])
def test_index_publish_rejects_partial_or_changed_snapshot(count, documents):
    source = MagicMock()
    source.count.return_value = count
    source.query.side_effect = [documents, [{"id": "a", "text": "edited"}]]
    with patch("rosclaw.storage.versioned_collections.VersionedCollectionManager") as cls:
        manager = cls.return_value
        manager.active.return_value = None
        with pytest.raises((ValueError, RuntimeError), match="empty|Incomplete|changed"):
            rebuild_memory_index(source, MagicMock(), limit=2)
        manager.activate.assert_not_called()
        if count == 1:
            manager._mark_build_status.assert_called_once()
        else:
            manager.build.assert_not_called()

def test_legacy_firstboot_cannot_silently_resume_local_writes(tmp_path, monkeypatch):
    from rosclaw.config import load_typed_configs

    (tmp_path / "config").mkdir()
    (tmp_path / "config/rosclaw.yaml").write_text(
        "storage:\n  structured:\n    backend: sqlite\n  retrieval:\n    enabled: true\n"
    )
    with pytest.raises(StoreConfigurationError, match="Legacy SQLite"):
        load_typed_configs(tmp_path)
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", DSN)
    storage, *_ = load_typed_configs(tmp_path)
    assert storage.structured.backend == "mysql"
    assert storage.structured.path is None
    assert storage.structured.dsn == DSN
    assert storage.retrieval.enabled
    assert not list(tmp_path.rglob("*.sqlite*"))


def test_hybrid_search_never_attaches_old_sqlite(tmp_path):
    from argparse import Namespace

    from rosclaw.memory.cli import _build_facade

    legacy = tmp_path / "data/memory/knowledge.sqlite"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"old")
    client = MagicMock(spec=SeekDBSQLStore)
    with patch("rosclaw.memory.cli.build_retrieval_facade") as build:
        _build_facade(Namespace(), client)
        build.assert_called_once_with(native_store=client.retrieval, source_store=client, reranker=None)
    assert legacy.read_bytes() == b"old"


def test_firstboot_doctor_cannot_pass_on_empty_memory(tmp_path, monkeypatch):
    from rosclaw.firstboot.doctor import CheckStatus, FirstbootDoctor

    doctor = FirstbootDoctor(tmp_path)
    [missing] = doctor._check_memory()
    assert missing.status == CheckStatus.WARN and not missing.required
    assert "ROSCLAW_SEEKDB_URL" in missing.message
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", DSN)
    with patch.object(StoreFactory, "create_structured_store") as create:
        create.return_value.count.return_value = 5
        [ok] = doctor._check_memory()
        assert ok.status == CheckStatus.PASS and "5 active" in ok.message
        create.return_value.count.assert_called_once_with("memory_items", {"status": "active"})
        create.return_value.disconnect.assert_called_once()
        create.return_value.connect.side_effect = RuntimeError("internal connection details")
        [down] = doctor._check_memory()
        assert down.status == CheckStatus.WARN
        assert "internal connection details" not in down.message
        assert create.return_value.disconnect.call_count == 2


def test_direct_sdk_requires_a_configured_store(tmp_path, monkeypatch):
    from rosclaw.memory.interface import MemoryInterface
    from rosclaw.practice.query import PracticeQuery
    from rosclaw.practice.seekdb_ingestor import PracticeFactIngestor

    for constructor in (lambda: MemoryInterface("sim"), lambda: PracticeQuery(tmp_path),
                        lambda: PracticeFactIngestor(tmp_path)):
        with pytest.raises(StoreConfigurationError, match="ROSCLAW_SEEKDB_URL"):
            constructor()
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", DSN)
    assert isinstance(MemoryInterface("sim").seekdb_client, SeekDBSQLStore)
    assert not list(tmp_path.rglob("*.sqlite*"))


def test_native_server_requires_identity_and_explicit_provisioning():
    from rosclaw.storage.seekdb_native import SeekDBServerRetrievalStore

    with pytest.raises(ValueError, match="explicit user"):
        SeekDBServerRetrievalStore()
    reader = SeekDBServerRetrievalStore(user="reader")
    reader._client = MagicMock()
    reader._client.get_collection.side_effect = ValueError("Collection 'foo' does not exist")
    with pytest.raises(ValueError, match="does not exist"):
        reader.query("foo")
    reader._client.create_collection.assert_not_called()


def test_retired_workspace_fixture_cannot_revive_sqlite(tmp_path, monkeypatch):
    path = str(tmp_path / "legacy.sqlite")
    url = f"sqlite:///{path}"
    cfg = {"storage": {"structured": {"backend": "sqlite", "fixture": True, "path": path}}}
    with pytest.raises(StoreConfigurationError, match="Legacy SQLite"):
        resolve_store_config(cfg, tmp_path)
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", url)
    with pytest.raises(StoreConfigurationError, match="Legacy SQLite"):
        StoreFactory.create_structured_store()
    with pytest.raises(StoreConfigurationError, match="Legacy SQLite"):
        resolve_store_config({}, tmp_path, backend="sqlite", path=path)
    with pytest.raises(StoreConfigurationError, match="Legacy SQLite"):
        StoreFactory.create_structured_store(backend="mysql", url=url)
    assert not list(tmp_path.iterdir())


def test_legacy_archive_is_read_only_and_never_provisions(tmp_path):
    import sqlite3

    from rosclaw.storage.legacy_archive import LegacyArchive

    path = tmp_path / "old #archive?.sqlite"
    archive = LegacyArchive(str(path))
    with pytest.raises(sqlite3.OperationalError):
        archive.connect()
    assert not path.exists()
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE experience_graph (id TEXT, robot_id TEXT)")
    conn.execute("INSERT INTO experience_graph VALUES ('one', 'r1')")
    conn.commit()
    conn.close()
    before = path.read_bytes()
    try:
        assert archive.count("experience_graph", {"robot_id": "r1"}) == 1
        assert not hasattr(archive, "insert")
        with pytest.raises(sqlite3.OperationalError):
            archive._connection.execute("DELETE FROM experience_graph")
    finally:
        archive.disconnect()
    assert path.read_bytes() == before


def test_sql_query_survives_index_failure_and_honors_no_vector(tmp_path, caplog):
    from argparse import Namespace

    from rosclaw.storage.factory import open_memory_store

    (tmp_path / "config").mkdir()
    (tmp_path / "config/rosclaw.yaml").write_text("storage:\n  retrieval:\n    enabled: true\n")
    client = MagicMock(spec=SeekDBSQLStore)
    client.open_retrieval.side_effect = RuntimeError("private connection details")
    with patch.object(StoreFactory, "create_structured_store", return_value=client):
        args = Namespace(memory_command="query", no_vector=True)
        assert open_memory_store(args)[0] is client
        client.open_retrieval.assert_not_called()
        args.no_vector = False
        assert open_memory_store(args)[0] is client
        client.open_retrieval.assert_called_once()
        assert "private connection details" not in caplog.text
        args.index_command = "rebuild"
        with pytest.raises(RuntimeError):
            open_memory_store(args)
        client.disconnect.assert_called_once()


def test_domain_packages_do_not_open_sqlite():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "src/rosclaw"
    for package in ("memory", "knowledge", "how", "embedding", "hub", "cognition", "continual"):
        for module in (root / package).rglob("*.py"):
            for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    assert all(name.name != "sqlite3" for name in node.names), module
                if isinstance(node, ast.ImportFrom):
                    assert node.module != "sqlite3", module


@pytest.mark.parametrize("flags", [[], ["--v2"]])
def test_status_reports_unconfigured_without_opening_a_store(tmp_path, monkeypatch, capsys, flags):
    import json

    monkeypatch.setattr(sys, "argv", ["rosclaw", "memory", "status", *flags, "--robot-id", "rh56"])
    with patch.object(SeekDBSQLStore, "connect") as connect:
        assert main() == 0
        connect.assert_not_called()
    output = capsys.readouterr()
    assert "ROSCLAW_SEEKDB_URL" in output.out
    if flags:
        status = json.loads(output.out)
        assert status["status"] == "unconfigured"
        assert status["robot_id"] == "rh56"
        assert status["total_active"] is None
    assert not list(tmp_path.rglob("*.sqlite*"))


def test_status_rejects_invalid_explicit_configuration(monkeypatch, capsys):
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "sqlite:///retired.sqlite")
    monkeypatch.setattr(sys, "argv", ["rosclaw", "memory", "status", "--v2"])
    assert main() == 2
    assert "Legacy SQLite" in capsys.readouterr().err


def test_sqlite_connection_owners_are_explicit():
    """Keep new serving paths from silently acquiring a local database."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "src/rosclaw"
    allowed = {
        "daemon/ledger.py",  # local control and recovery
        "storage/outbox.py",  # bounded offline delivery
        "practice/storage/catalog.py",  # local recordings and reconciliation
        "storage/legacy_archive.py",
        "native_archive.py",
        "task_kernel/artifact_cli.py",
    }
    for module in root.rglob("*.py"):
        if module.relative_to(root).as_posix() in allowed:
            continue
        source = module.read_text(encoding="utf-8")
        if "sqlite3" not in source:
            continue
        nodes = list(ast.walk(ast.parse(source)))
        aliases = {
            a.asname or a.name
            for n in nodes
            if isinstance(n, ast.Import)
            for a in n.names
            if a.name == "sqlite3"
        }
        for node in nodes:
            if isinstance(node, ast.ImportFrom) and node.module == "sqlite3":
                assert all(a.name not in {"connect", "Connection", "*"} for a in node.names), module
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in aliases
            ):
                assert node.func.attr not in {"connect", "Connection"}, module
