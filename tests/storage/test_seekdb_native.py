"""Real native SeekDB tests (PR-SDB-1) — no mocks, real embedded engine.

Skipped when pyseekdb is not installed (optional dependency).
"""
# ruff: noqa: E402 - imports follow pytest.importorskip by design

from __future__ import annotations

import time

import pytest

pyseekdb = pytest.importorskip(  # noqa: E402
    "pyseekdb", reason="pyseekdb optional dependency not installed"
)
pytestmark = pytest.mark.integration

from rosclaw.memory.models import MemoryItem
from rosclaw.memory.repository import MemoryRepository
from rosclaw.storage.seekdb_native import SeekDBEmbeddedStore
from rosclaw.storage.versioned_collections import rebuild_memory_index

TEST_PATH = "/tmp/seekdb_native_tests"


@pytest.fixture(scope="module")
def embedded_path(shared_embedded_seekdb_target):
    # One embedded target per process — shared via tests/conftest.py.
    return shared_embedded_seekdb_target["path"]


@pytest.fixture
def store(shared_embedded_seekdb_target):
    store = SeekDBEmbeddedStore(
        path=shared_embedded_seekdb_target["path"],
        database=shared_embedded_seekdb_target["database"],
    )
    store.connect()
    store.delete_where("memory_items", {})
    store.delete_where("projection_registry", {})
    try:
        yield store
    finally:
        if not store.is_connected():
            store.connect()
        store.delete_where("memory_items", {})
        store.delete_where("projection_registry", {})
        store.disconnect()


def _sample_records() -> list[dict]:
    return [
        {
            "id": f"mem_{i:03d}",
            "memory_type": "failure",
            "robot_id": "rh56_rps_robot",
            "body_id": "rh56_right",
            "task_id": "rh56_rps",
            "title": f"failure case {i}: scissors overcurrent",
            "document": f"剪刀手势失败 {i}，食指过流 overcurrent，温度 {40 + i % 5}°C。",
            "status": "active",
            "event_time": time.time(),
        }
        for i in range(20)
    ] + [
        {
            "id": "mem_other",
            "memory_type": "failure",
            "robot_id": "other_robot",
            "body_id": "other_body",
            "task_id": "painting",
            "title": "other robot scissors failure",
            "document": "scissors failure on another robot.",
            "status": "active",
            "event_time": time.time(),
        }
    ]


def test_crud_roundtrip(store: SeekDBEmbeddedStore) -> None:
    records = _sample_records()
    for record in records:
        store.insert("memory_items", record)
    assert store.count("memory_items") == len(records)
    rh56 = store.query("memory_items", {"robot_id": "rh56_rps_robot"}, limit=50)
    assert len(rh56) == 20
    assert store.update("memory_items", "mem_000", {"status": "superseded"})
    row = store.query("memory_items", {"id": "mem_000"}, limit=1)[0]
    assert row["status"] == "superseded"
    assert store.delete("memory_items", "mem_000")
    assert store.count("memory_items") == len(records) - 1


def test_native_vector_search(store: SeekDBEmbeddedStore) -> None:
    store.insert_many("memory_items", _sample_records())
    hits = store.similar("memory_items", "剪刀 过流", limit=5)
    assert hits, "native vector search returned nothing"
    assert all(hit["robot_id"] in {"rh56_rps_robot", "other_robot"} for hit in hits)
    # Metadata pre-filter isolates robots.
    rh56_hits = store.similar(
        "memory_items", "scissors failure", filters={"robot_id": "rh56_rps_robot"}, limit=5
    )
    assert rh56_hits
    assert all(hit["robot_id"] == "rh56_rps_robot" for hit in rh56_hits)


def test_native_hybrid_search(store: SeekDBEmbeddedStore) -> None:
    store.insert_many("memory_items", _sample_records())
    hits = store.hybrid_search("memory_items", "剪刀", limit=5)
    assert hits, "native hybrid search returned nothing"


def test_restart_persistence(store: SeekDBEmbeddedStore) -> None:
    store.insert_many("memory_items", _sample_records())
    store.disconnect()

    store.connect()
    assert store.count("memory_items") == len(_sample_records())
    hits = store.similar("memory_items", "剪刀", limit=3)
    assert hits


def test_embedding_info(store: SeekDBEmbeddedStore) -> None:
    info = store.embedding_info("memory_items")
    assert info["dimension"] == 384
    assert info["model_name"] == "all-MiniLM-L6-v2"


def test_projection_rebuild(store: SeekDBEmbeddedStore) -> None:
    from rosclaw.memory.seekdb_client import InMemoryStructuredStore
    from rosclaw.storage.versioned_projection import ActiveProjection

    source = InMemoryStructuredStore()
    source.connect()
    for row in _sample_records()[:10]:
        source.insert("memory_items", {**row, "status": "active"})
    active = rebuild_memory_index(source, store)
    physical = active["physical_collection"]
    assert store.count(physical) == 10
    assert store.fulltext_search(physical, "剪刀", limit=5)
    repo = MemoryRepository(source, projection=ActiveProjection(store, source_store=source))
    item = MemoryItem(
        memory_type="failure", robot_id="rh56_rps_robot", title="dual write test failure",
        document="双手剪刀失败 dual write。", evidence_refs=["evt_1"],
    )
    repo.store(item)
    assert store.count(physical) == 11
    assert store.query(physical, {"id": item.memory_id})[0]["document"] == item.document
    source.disconnect()


@pytest.mark.slow
@pytest.mark.perf_serial
def test_native_benchmark_search_10k(store: SeekDBEmbeddedStore) -> None:
    """Measure the real index separately from ingestion and validate top-k."""
    base = _sample_records()
    records = [
        {
            **record,
            "id": f"{record['id']}_{copy}",
            "document": f"{record['document']} variant {copy}",
        }
        for copy in range(480)
        for record in base
    ]  # 10,080 records
    # Native SeekDB (HNSW index)
    for offset in range(0, len(records), 1000):
        store.insert_many("memory_items", records[offset : offset + 1000])
    t0 = time.perf_counter()
    for _ in range(10):
        store.similar("memory_items", "剪刀 过流", limit=5)
    native_ms = (time.perf_counter() - t0) / 10 * 1000

    print(f"native hnsw: {native_ms:.1f}ms ({len(records)} records)")
    assert native_ms < 500
    hits = store.similar("memory_items", "剪刀 过流", limit=5)
    assert len({hit["id"] for hit in hits}) == 5


# ---------------------------------------------------------------------------
# Server-mode SeekDB (real container: quay.io/oceanbase/seekdb on :2881)
# ---------------------------------------------------------------------------


def _server_reachable() -> bool:
    import socket

    try:
        with socket.create_connection(("127.0.0.1", 2881), timeout=2):
            return True
    except OSError:
        return False


@pytest.mark.skipif(
    not _server_reachable(), reason="seekdb server container not reachable on :2881"
)
def test_server_mode_native_retrieval() -> None:
    """Real server-mode SeekDB: CRUD + native vector + hybrid + metadata."""
    from rosclaw.storage.seekdb_native import SeekDBServerStore

    store = SeekDBServerStore(
        host="127.0.0.1", port=2881, user="root", password="", database="rosclaw_pytest_server",
        provision=True,
    )
    store.connect()
    try:
        records = [
            {
                "id": f"srv_t_{i:03d}",
                "memory_type": "failure",
                "robot_id": "rh56_rps_robot",
                "title": f"server failure {i}",
                "document": f"服务器模式 剪刀失败 {i} overcurrent",
                "status": "active",
            }
            for i in range(20)
        ]
        store.insert_many("memory_items", records)
        assert store.count("memory_items") == 20
        hits = store.similar("memory_items", "剪刀 过流", limit=5)
        assert hits
        assert store.hybrid_search("memory_items", "剪刀", limit=5)
        assert store.query("memory_items", {"robot_id": "rh56_rps_robot"}, limit=5)
        assert store.delete("memory_items", "srv_t_000")
        assert store.count("memory_items") == 19
        info = store.embedding_info("memory_items")
        assert info["dimension"] == 384
    finally:
        store.delete_where("memory_items", {"robot_id": "rh56_rps_robot"})
        store.disconnect()


def test_default_collection_never_invokes_download_capable_encoder(store, monkeypatch, tmp_path):
    """Exercise real SDK wiring with a new HOME and no model cache."""
    from rosclaw.embedding.errors import EmbeddingUnavailableError

    collection = store._collection("memory_items")
    assert collection.embedding_function.model_name == "all-MiniLM-L6-v2"

    def reject(*args, **kwargs):
        pytest.fail("implicit SDK embedding requested")

    monkeypatch.setattr(type(collection.embedding_function), "__call__", reject)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(EmbeddingUnavailableError):
        store.insert("memory_items", _sample_records()[0])
    with pytest.raises(EmbeddingUnavailableError):
        store.similar("memory_items", "test")
    assert store.count("memory_items") == 0
    assert not (tmp_path / ".cache").exists()
