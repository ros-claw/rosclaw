from __future__ import annotations

from typing import Any

from rosclaw.storage.seekdb_native import SeekDBNativeStore


def _result(rows: list[tuple[str, str]]) -> dict[str, Any]:
    return {
        "ids": [[record_id for record_id, _ in rows]],
        "metadatas": [[{"id": record_id, "body_id": body_id} for record_id, body_id in rows]],
    }


class _EmbeddedCollection:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def hybrid_search(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if kwargs.get("query") is not None:
            return _result([("bm25", "left"), ("shared", "left")])
        return _result([("shared", "left"), ("knn", "left")])


def test_embedded_hybrid_filters_both_legs_before_deterministic_rrf() -> None:
    collection = _EmbeddedCollection()
    store = SeekDBNativeStore(path="/tmp/not-opened")
    store._collections["memory_items"] = collection

    rows = store.hybrid_search(
        "memory_items",
        "joint_not_reached",
        filters={"body_id": "left"},
        limit=3,
        candidate_window=5,
        query_embedding=[0.1, 0.2],
    )

    assert [row["id"] for row in rows] == ["shared", "bm25", "knn"]
    assert len(collection.calls) == 2
    assert collection.calls[0]["query"]["where"] == {"body_id": "left"}
    assert collection.calls[1]["knn"]["where"] == {"body_id": "left"}
    assert collection.calls[1]["knn"]["query_embeddings"] == [[0.1, 0.2]]


def test_fulltext_degradation_keeps_engine_side_filter() -> None:
    collection = _EmbeddedCollection()
    store = SeekDBNativeStore(path="/tmp/not-opened")
    store._collections["memory_items"] = collection

    rows = store.fulltext_search(
        "memory_items",
        "joint_not_reached",
        filters={"robot_id": "robot-a"},
        limit=2,
    )

    assert rows
    assert collection.calls[0]["query"]["where"] == {"robot_id": "robot-a"}


def test_projection_control_records_never_request_embeddings():
    from unittest.mock import Mock

    store = SeekDBNativeStore(path="/tmp/not-opened")
    registry = Mock()
    store._collections["projection_registry"] = registry
    registry.get.return_value = {"ids": ["build"], "metadatas": [{"id": "build"}]}
    store.insert("projection_registry", {"id": "build", "status": "READY"})
    store.insert_many("projection_registry", [{"id": "pointer"}, {"id": "watermark"}])
    assert store.update("projection_registry", "build", {"status": "ACTIVE"})
    assert registry.upsert.call_count == 2
    for call in [*registry.upsert.call_args_list, registry.update.call_args]:
        assert call.kwargs["metadatas"]
        assert not call.kwargs.get("documents")
        assert not call.kwargs.get("embeddings")
    registry.refresh_index.assert_not_called()

    data = Mock()
    store._collections["memory_items"] = data
    store.insert("memory_items", {"id": "example", "document": "payload"})
    assert data.upsert.call_args.kwargs["documents"] == ["payload"]


def test_results_reject_aliased_or_incomplete_metadata():
    import pytest

    for result in (
        {"ids": ["a"], "metadatas": [{"id": "b"}]},
        {"ids": [["a"]], "metadatas": [[{"id": "b"}]]},
        {"ids": ["a", "b"], "metadatas": [{"id": "a"}]},
        {"ids": ["a", "a"], "metadatas": [{}, {}]},
    ):
        with pytest.raises(ValueError):
            SeekDBNativeStore._records_from_result(result)


def test_native_keys_are_canonical_and_immutable():
    from unittest.mock import Mock

    import pytest

    store = SeekDBNativeStore(path="/tmp/not-opened")
    collection = Mock()
    store._collections["memory_items"] = collection
    store.insert("memory_items", {"id": 42, "title": "record"})
    assert collection.upsert.call_args.kwargs["metadatas"][0]["id"] == "42"
    collection.get.return_value = {"ids": ["42"], "metadatas": [{"id": "42"}]}
    with pytest.raises(ValueError):
        store.update("memory_items", "42", {"id": "unrelated"})
    collection.get.return_value = {"ids": ["42"], "metadatas": [{"id": "other"}]}
    with pytest.raises(ValueError):
        store.read_memory_items(["42"])
    with pytest.raises(ValueError):
        store.update("memory_items", "42", {"status": "active"})
    collection.update.assert_not_called()


def test_default_vectors_require_local_assets_before_any_sdk_embedding(tmp_path, monkeypatch):
    from unittest.mock import Mock

    import pytest

    from rosclaw.embedding.errors import EmbeddingUnavailableError

    monkeypatch.setenv("HOME", str(tmp_path))
    collection = Mock(dimension=384)
    sdk = pytest.importorskip("pyseekdb")
    collection.embedding_function = sdk.DefaultEmbeddingFunction()
    collection.get.return_value = {"ids": ["a"], "metadatas": [{"id": "a"}]}
    collection.query.return_value = collection.hybrid_search.return_value = {}
    store = SeekDBNativeStore(path=str(tmp_path))
    store._collections["memory_items"] = collection
    with pytest.raises(EmbeddingUnavailableError):
        store.insert("memory_items", {"id": "a", "document": "test"})
    with pytest.raises(EmbeddingUnavailableError):
        store.update("memory_items", "a", {"document": "test"})
    with pytest.raises(EmbeddingUnavailableError):
        store.similar("memory_items", "test")
    with pytest.raises(EmbeddingUnavailableError):
        store.hybrid_search("memory_items", "test")
    collection.upsert.assert_not_called()
    collection.update.assert_not_called()
    collection.query.assert_not_called()
    collection.hybrid_search.assert_not_called()
    assert store.fulltext_search("memory_items", "test") == []
    assert store.hybrid_search("memory_items", "test", query_embedding=[0.0] * 384) == []


def test_minilm_absent_or_corrupt_is_unavailable(tmp_path, monkeypatch):
    import pytest

    from rosclaw.embedding.errors import EmbeddingUnavailableError, ModelRevisionChangedError
    from rosclaw.embedding.minilm import MiniLMProvider

    monkeypatch.setenv("HOME", str(tmp_path))
    provider = MiniLMProvider()
    with pytest.raises(EmbeddingUnavailableError):
        provider.encode_queries(["query"])
    root = tmp_path / ".cache/pyseekdb/onnx_models/all-MiniLM-L6-v2/onnx"
    root.mkdir(parents=True)
    (root / "config.json").write_bytes(b"wrong")
    with pytest.raises(ModelRevisionChangedError):
        provider.encode_documents(["fact"])
