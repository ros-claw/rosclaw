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
    assert resolve_store_config(cfg, tmp_path, backend="sqlite")["path"] == "legacy.sqlite"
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
    report = RetrievalHealthProbe(native_store=None, sqlite_store=None).probe()
    assert report["sqlite_fallback"] is None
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
        build.assert_called_once_with(native_store=client.retrieval, sqlite_store=None, reranker=None)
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
