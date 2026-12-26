"""Memory 2.0 CLI regression tests."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pytest

from rosclaw.memory.cli import (
    _close,
    _open_stack,
    cmd_memory_v2_benchmark,
    cmd_memory_v2_explain,
    cmd_memory_v2_query,
)
from rosclaw.memory.models import MemoryItem


def test_benchmark_command_resolves_source_harness(monkeypatch) -> None:
    called: list[list[str]] = []

    def fake_call(command: list[str]) -> int:
        called.append(command)
        return 0

    monkeypatch.setattr(subprocess, "call", fake_call)
    assert cmd_memory_v2_benchmark(argparse.Namespace()) == 0
    assert called
    assert Path(called[0][1]).is_file()
    assert called[0][1].endswith("benchmarks/memory/run_benchmark.py")


def test_explain_v2_requires_memory_id(capsys) -> None:
    args = argparse.Namespace(memory_id=None)
    assert cmd_memory_v2_explain(args) == 2
    assert "--memory-id" in capsys.readouterr().err


pyseekdb = pytest.importorskip("pyseekdb", reason="native SeekDB engine not installed")


def _native_stack_args(path: str) -> argparse.Namespace:
    return argparse.Namespace(
        v2_path=path,
        backend="seekdb_embedded",
        seekdb_url=None,
        no_vector=False,
    )


def test_open_stack_native_seekdb_backend(shared_embedded_seekdb_target) -> None:
    """P0-3: --backend seekdb_embedded routes via StorageFactory, not SQLite."""
    client, repo, meta = _open_stack(
        _native_stack_args(shared_embedded_seekdb_target["path"])
    )
    try:
        from rosclaw.storage.seekdb_native import SeekDBNativeStore

        assert isinstance(client, SeekDBNativeStore)
        assert meta["backend"] == "SeekDBEmbeddedRetrievalStore"
        from rosclaw.memory.cli import _build_facade

        facade = _build_facade(argparse.Namespace(), client)
        assert facade._native_store is client
    finally:
        _close(client)


def _query_args(path: str, query: str) -> argparse.Namespace:
    return argparse.Namespace(
        **{
            **vars(_native_stack_args(path)),
            "query": query,
            "limit": 5,
            "type": None,
            "tenant_id": None,
            "project_id": None,
            "site_id": None,
            "robot_id": None,
            "body_id": None,
            "task_id": None,
            "safety_filter": False,
            "purpose": "human_search",
            "reranker": False,
        }
    )


def _build_active_collection(path: str, records: list[dict]) -> str:
    """Build + activate a versioned ACTIVE collection with the fake profile."""
    from rosclaw.storage.versioned_collections import VersionedCollectionManager
    from tests.embedding.test_embedding_providers import FAKE_PROFILE, FakeProvider

    client, _, _ = _open_stack(_native_stack_args(path))
    try:
        mgr = VersionedCollectionManager(client, FakeProvider(FAKE_PROFILE))
        mgr.build("memory_items", records, analyzer="ik")
        activated = mgr.activate("memory_items", analyzer="ik")
        return str(activated["physical_collection"])
    finally:
        _close(client)


def test_query_native_without_active_declares_fallback(
    shared_embedded_seekdb_target, capsys
) -> None:
    """PR-MEM-5 (v4 §3.3): a missing ACTIVE pointer must NOT silently fall
    back to the logical collection's built-in embedder — the query declares
    the fallback chain and its reason."""
    path = shared_embedded_seekdb_target["path"]
    client, repo, _ = _open_stack(_native_stack_args(path))
    client.delete_where("memory_items", {})
    # A preceding projection rebuild in the shared engine can leave an ACTIVE pointer.
    client.delete_where("projection_registry", {})
    repo.store(
        MemoryItem(
            memory_type="episodic",
            robot_id="r1",
            title="native calibration note",
            document="native seekdb retrieval path completed successfully",
            evidence_refs=["evt_native_1"],
        )
    )
    client.refresh_index("memory_items")
    _close(client)

    try:
        strict = _query_args(path, "astronomy")
        strict.require_term_match = True
        assert cmd_memory_v2_query(strict) == 0
        empty = json.loads(capsys.readouterr().out)
        assert empty["require_term_match"] and not empty["results"]
        assert cmd_memory_v2_query(_query_args(path, "native calibration")) == 0
    finally:
        cleanup, _, _ = _open_stack(_native_stack_args(path))
        cleanup.delete_where("memory_items", {})
        _close(cleanup)
    output = json.loads(capsys.readouterr().out)
    assert output["retrieval"]["backend"] == "SeekDBEmbeddedRetrievalStore"
    # No ACTIVE pointer and (in this environment) no sqlite fallback file:
    # the response abstains with the declared reason.
    assert output["retrieval"]["fallback"] is True
    assert "no_active_pointer" in (output["retrieval"]["fallback_reason"] or "") or (
        output["retrieval"]["retrieval_mode"] == "source_memory_v2_lexical"
    )
    # The built-in-embedder logical collection never served this query.
    assert output["retrieval"]["retrieval_mode"] != "seekdb_native"


def test_query_native_active_serves_physical_collection(
    shared_embedded_seekdb_target, capsys
) -> None:
    """PR-MEM-5: with an ACTIVE pointer, query --v2 serves the ACTIVE
    physical collection (BM25-only here: the fake profile has no production
    provider, and the fallback is declared, never another model)."""
    path = shared_embedded_seekdb_target["path"]
    record = {
        "id": "mem_active_1",
        "memory_type": "episodic",
        "robot_id": "r1",
        "title": "active native calibration note",
        "document": "active physical collection retrieval path",
        "status": "active",
        "evidence_refs": ["evt_native_1"],
    }
    physical = _build_active_collection(path, [record])

    try:
        assert cmd_memory_v2_query(_query_args(path, "active native calibration")) == 0
    finally:
        cleanup, _, _ = _open_stack(_native_stack_args(path))
        cleanup.delete_where("memory_items", {})
        cleanup.delete_where("projection_registry", {})
        for name in cleanup.list_collections():
            if name.startswith("memory_items__"):
                cleanup._client.delete_collection(name)
        _close(cleanup)
    output = json.loads(capsys.readouterr().out)
    assert output["retrieval"]["backend"] == "SeekDBEmbeddedRetrievalStore"
    assert output["retrieval"]["retrieval_mode"] == "active_bm25_metadata"
    assert output["retrieval"]["physical_collection"] == physical
    assert output["retrieval"]["fallback"] is True
    assert output["retrieval"]["fallback_reason"].startswith("embedding_provider_unavailable")
    assert output["results"], "expected the ACTIVE collection to serve results"
    assert output["results"][0]["memory_id"] == "mem_active_1"
    assert output["results"][0]["physical_collection"] == physical


def test_explain_native_includes_retrieval_block(shared_embedded_seekdb_target, capsys) -> None:
    """PR-MEM-5: explain --v2 reports the ACTIVE truth (collection, mode,
    score semantics) instead of the built-in embedder's."""
    path = shared_embedded_seekdb_target["path"]
    record = {
        "id": "mem_explain_1",
        "memory_type": "episodic",
        "robot_id": "r1",
        "title": "explain target",
        "document": "explain retrieval disclosure check",
        "status": "active",
        "evidence_refs": ["evt_explain_1"],
    }
    physical = _build_active_collection(path, [record])

    args = argparse.Namespace(
        **{
            **vars(_native_stack_args(path)),
            "memory_id": "mem_explain_1",
            "text": "explain target",
            "tenant_id": None,
            "project_id": None,
            "site_id": None,
            "robot_id": None,
            "purpose": "human_search",
            "reranker": False,
        }
    )
    try:
        assert cmd_memory_v2_explain(args) == 0
    finally:
        cleanup, _, _ = _open_stack(_native_stack_args(path))
        cleanup.delete_where("memory_items", {})
        cleanup.delete_where("projection_registry", {})
        for name in cleanup.list_collections():
            if name.startswith("memory_items__"):
                cleanup._client.delete_collection(name)
        _close(cleanup)
    output = json.loads(capsys.readouterr().out)
    assert output["retrieval"]["physical_collection"] == physical
    assert output["retrieval"]["retrieval_mode"] == "active_bm25_metadata"
    assert "score_semantics" in output["retrieval"]
    assert output["memory_id"] == "mem_explain_1"


def test_open_stack_honors_yaml_seekdb_backend(
    shared_embedded_seekdb_target, monkeypatch, tmp_path
) -> None:
    """Without --backend, the v2 stack must read runtime.seekdb_backend from
    rosclaw.yaml — switching the workspace to seekdb_embedded must not break
    the v2 CLI with a sqlite open on the embedded directory."""
    home = tmp_path / "home"
    (home / "config").mkdir(parents=True)
    (home / "config" / "rosclaw.yaml").write_text(
        "runtime:\n"
        "  robot_id: test\n"
        "  seekdb_backend: seekdb_embedded\n"
        f"  seekdb_path: {shared_embedded_seekdb_target['path']}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
    args = argparse.Namespace(v2_path=None, backend=None, seekdb_url=None, no_vector=False)
    client, _, meta = _open_stack(args)
    try:
        from rosclaw.storage.seekdb_native import SeekDBNativeStore

        assert isinstance(client, SeekDBNativeStore)
        from rosclaw.memory.cli import _build_facade

        facade = _build_facade(argparse.Namespace(), client)
        assert facade._native_store is client
    finally:
        _close(client)


def test_index_maintenance_returns_structured_failure_on_drift(monkeypatch, capsys):
    from unittest.mock import Mock

    from rosclaw.memory import cli
    from rosclaw.memory.runtime_retrieval import ActiveCollectionResolver

    client = Mock()
    monkeypatch.setattr(cli, "_open_stack", lambda _: (client, Mock(), {}))
    monkeypatch.setattr(cli, "retrieval_store", lambda _: None)
    assert cli.cmd_memory_v2_index_rebuild(argparse.Namespace()) == 2
    assert json.loads(capsys.readouterr().out)["rebuilt"] is False
    monkeypatch.setattr(cli, "retrieval_store", lambda _: Mock())
    monkeypatch.setattr(ActiveCollectionResolver, "resolve", lambda *_: Mock())
    monkeypatch.setattr("rosclaw.embedding.registry.get_provider", lambda _: Mock())
    failure = Mock(side_effect=RuntimeError("source changed"))
    monkeypatch.setattr("rosclaw.storage.versioned_projection.catch_up_collection", failure)
    monkeypatch.setattr("rosclaw.storage.versioned_collections.rebuild_memory_index", failure)
    for command, field in (
        (cli.cmd_memory_v2_index_rebuild, "rebuilt"),
        (cli.cmd_memory_v2_index_sync, "ok"),
    ):
        assert command(argparse.Namespace()) == 2
        assert json.loads(capsys.readouterr().out) == {field: False, "error": "source changed"}
    assert client.disconnect.call_count == 3


@pytest.fixture
def lexical_stack(monkeypatch):
    from rosclaw.memory.repository import MemoryRepository
    from rosclaw.memory.seekdb_client import InMemoryStructuredStore
    from tests.memory.v2.runtime_retrieval.test_facade import _failure_row

    client = InMemoryStructuredStore()
    client.connect()
    for key, joint in (("missing", "middle"), ("eligible", "thumb_rot")):
        row = _failure_row(key, "rh56_left_01", joint)
        if key == "missing":
            row["evidence_refs"] = "[]"
        client.insert("memory_items", row)
    repo = MemoryRepository(client)
    monkeypatch.setattr("rosclaw.memory.cli._open_stack",
                        lambda args: (client, repo, {"backend": "test", "store": "fixture"}))
    args = _query_args("", "middle failure")
    args.no_vector = True
    return args


def test_safety_filter_precedes_limit(lexical_stack, capsys):
    args = lexical_stack
    args.safety_filter = True
    args.limit = 1
    assert cmd_memory_v2_query(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [item["memory_id"] for item in payload["results"]] == ["eligible"]


def test_explain_excludes_foreign_trace(lexical_stack, capsys):
    args = lexical_stack
    args.memory_id = "eligible"
    args.robot_id = "other"
    assert cmd_memory_v2_explain(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["found"] is False
    assert not payload.get("trace", {}).get("found")
    assert "thumb_rot" not in str(payload)


def test_how_query_and_explain_share_effective_policy(lexical_stack, capsys):
    args = lexical_stack
    args.purpose = "how_intervention"
    args.query = args.text = "thumb_rot joint_not_reached"
    assert cmd_memory_v2_query(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["safety_filter"] == "applied before ranking"
    assert [item["memory_id"] for item in payload["results"]] == ["eligible"]
    args.memory_id = "eligible"
    assert cmd_memory_v2_explain(args) == 0
    explanation = json.loads(capsys.readouterr().out)
    assert explanation["safety_filter"] == payload["safety_filter"]
    assert explanation["trace"]["found"]


def test_explain_rejects_same_body_replacement_after_ranking(lexical_stack, capsys, monkeypatch):
    from rosclaw.memory.repository import MemoryRepository

    original = MemoryRepository.trace

    def replace_on_read(repo, key, **kwargs):
        repo._client.update("memory_items", key, {"task_id": "other", "document": "unrelated"})
        return original(repo, key, **kwargs)

    monkeypatch.setattr(MemoryRepository, "trace", replace_on_read)
    args = lexical_stack
    args.memory_id = "eligible"
    args.text = "thumb_rot"
    assert cmd_memory_v2_explain(args) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["found"] is False
    assert "unrelated" not in str(output) and "document" not in output
