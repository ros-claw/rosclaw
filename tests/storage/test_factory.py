"""Tests for rosclaw.storage.factory."""

from __future__ import annotations

from pathlib import Path

import pytest

from rosclaw.memory.seekdb_client import (
    InMemoryKnowledgeStore,
    SeekDBMySQLClient,
)
from rosclaw.storage.factory import StorageFactory


def test_factory_requires_seekdb_or_explicit_fixture(monkeypatch):
    monkeypatch.delenv("ROSCLAW_SEEKDB_URL", raising=False)
    assert StorageFactory.resolve_backend() == "mysql"
    with pytest.raises(ValueError, match="ROSCLAW_SEEKDB_URL"):
        StorageFactory.create_structured_store()
    client = StorageFactory.create_knowledge_store(backend="memory")
    assert isinstance(client, InMemoryKnowledgeStore)


@pytest.mark.parametrize("backend", [None, "memory", "mysql", "sqlite", "seekdb_server"])
def test_factory_rejects_sqlite_url(backend, tmp_path):
    path = tmp_path / "archive.sqlite"
    with pytest.raises(ValueError, match="--source-sqlite"):
        StorageFactory.create_knowledge_store(backend=backend, url=f"sqlite://{path}")
    assert not path.exists()


def test_factory_detects_mysql_url():
    # We cannot connect, but instantiation should succeed with a valid DSN.
    client = StorageFactory.create_knowledge_store(url="mysql://root@127.0.0.1:2881/rosclaw")
    assert isinstance(client, SeekDBMySQLClient)


def test_factory_detects_seekdb_url():
    client = StorageFactory.create_knowledge_store(url="seekdb://root@127.0.0.1:2881/rosclaw")
    assert isinstance(client, SeekDBMySQLClient)


def test_factory_rejects_http_for_sql_backend():
    with pytest.raises(ValueError):
        StorageFactory.create_knowledge_store(backend="mysql", url="http://localhost:2882")


def test_factory_rejects_http_when_detected_with_memory_backend():
    with pytest.raises(ValueError):
        StorageFactory.create_knowledge_store(url="http://localhost:2882")


def test_factory_rejects_unknown_backend():
    with pytest.raises(ValueError):
        StorageFactory.create_knowledge_store(backend="postgres")


def test_resolve_backend():
    assert StorageFactory.resolve_backend(url="mysql://x") == "mysql"
    assert StorageFactory.resolve_backend(url="http://x") == "http"
    with pytest.raises(ValueError, match="Legacy SQLite"):
        StorageFactory.resolve_backend(backend="sqlite", url="mysql://x")


def test_capabilities():
    mem = StorageFactory.create_knowledge_store(backend="memory")
    assert StorageFactory.capabilities(mem)["persistent"] is False
    sql = StorageFactory.create_structured_store(url="seekdb://reader@localhost/robot")
    caps = StorageFactory.capabilities(sql)
    assert caps["persistent"] and caps["sql"] and caps["mysql"]
    assert "sqlite" not in caps


def test_native_seekdb_capabilities(tmp_path: Path):
    native = StorageFactory.create_knowledge_store(
        backend="seekdb_embedded", path=str(tmp_path / "seekdb")
    )
    caps = StorageFactory.capabilities(native)
    assert caps["persistent"] is True
    assert caps["vector"] is True
    assert caps["native_seekdb"] is True
    assert caps["sql"] is False


def test_ping_memory():
    mem = StorageFactory.create_knowledge_store(backend="memory")
    result = StorageFactory.ping(mem)
    assert result["connected"] is True
    assert result["latency_ms"] is not None
    assert result["error"] is None


def test_ping_index_reads_catalog_without_provisioning_domain_tables():
    from unittest.mock import MagicMock

    from rosclaw.storage.seekdb_native import SeekDBServerRetrievalStore

    index = SeekDBServerRetrievalStore(user="reader")
    index._client = MagicMock()
    index._client.list_collections.return_value = []
    index._client.get_collection.side_effect = ValueError("No such collection")
    assert StorageFactory.ping(index)["connected"]
    index._client.get_collection.assert_not_called()
    index._client.list_collections.side_effect = RuntimeError("catalog unavailable")
    assert not StorageFactory.ping(index)["connected"]
