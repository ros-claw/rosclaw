"""Real-engine integration for the runtime retrieval facade (PR-MEM-5, v4 §13).

Runs against the shared embedded SeekDB engine: build → activate → serve.
"""

from __future__ import annotations

import argparse
import json

import pytest

from rosclaw.memory.cli import _close, _open_stack, cmd_memory_v2_query
from rosclaw.memory.retrieval import MemoryQuery
from rosclaw.memory.runtime_retrieval import (
    MODE_ACTIVE_BM25,
    EmbeddingProviderResolver,
    RetrievalPurpose,
    build_retrieval_facade,
)
from rosclaw.memory.runtime_retrieval.fallback import hybrid_mode_for
from rosclaw.storage.versioned_collections import VersionedCollectionManager
from tests.embedding.test_embedding_providers import FAKE_PROFILE, FakeProvider

pyseekdb = pytest.importorskip("pyseekdb", reason="native SeekDB engine not installed")


def _stack_args(path: str) -> argparse.Namespace:
    return argparse.Namespace(v2_path=path, backend="seekdb_embedded", seekdb_url=None)


def _records() -> list[dict]:
    base = {
        "robot_id": "r1",
        "memory_type": "failure",
        "status": "active",
        "outcome": "failure",
        "failure_type": "joint_not_reached",
    }
    return [
        {
            **base,
            "id": "mem_it_left_middle",
            "body_id": "rh56_left_01",
            "joint_name": "middle",
            "title": "左手 middle joint_not_reached",
            "document": "左手 middle 未达到目标位置，joint_not_reached，热退化工况",
        },
        {
            **base,
            "id": "mem_it_right_middle",
            "body_id": "rh56_right_01",
            "joint_name": "middle",
            "title": "右手 middle joint_not_reached",
            "document": "右手 middle 未达到目标位置，joint_not_reached，健康工况",
        },
    ]


@pytest.fixture()
def active_collection(shared_embedded_seekdb_target):
    path = shared_embedded_seekdb_target["path"]
    client, _, _ = _open_stack(_stack_args(path))
    try:
        for table in ("memory_items", "projection_registry"):
            client.delete_where(table, {})
        mgr = VersionedCollectionManager(client, FakeProvider(FAKE_PROFILE))
        mgr.build("memory_items", _records(), analyzer="ik")
        activated = mgr.activate("memory_items", analyzer="ik")
        yield client, str(activated["physical_collection"])
    finally:
        for table in ("memory_items", "projection_registry"):
            client.delete_where(table, {})
        for name in client.list_collections():
            if name.startswith("memory_items__fake_8d_v1__"):
                client._client.delete_collection(name)
        _close(client)


def test_facade_hybrid_on_real_engine(active_collection) -> None:
    client, physical = active_collection
    resolver = EmbeddingProviderResolver(
        provider_factory=lambda profile_id, **kwargs: FakeProvider(FAKE_PROFILE),
        profiles={FAKE_PROFILE.profile_id: FAKE_PROFILE},
    )
    facade = build_retrieval_facade(native_store=client, provider_resolver=resolver)
    response = facade.retrieve(
        MemoryQuery(text="左手 middle joint_not_reached", limit=5),
        purpose=RetrievalPurpose.HUMAN_SEARCH,
    )
    assert response.retrieval_mode == hybrid_mode_for(FAKE_PROFILE.profile_id)
    assert response.fallback is False
    assert response.physical_collection == physical
    assert response.candidates
    top = response.candidates[0]
    assert top.memory_id == "mem_it_left_middle"
    assert top.body_match is True
    assert top.joint_match is True
    # The wrong-body memory is demoted or filtered out of top-1, never boosted.
    right = [c for c in response.candidates if c.memory_id == "mem_it_right_middle"]
    assert not right or right[0].fusion_rank > top.fusion_rank


def test_how_purpose_abstains_cross_body_on_real_engine(active_collection) -> None:
    client, physical = active_collection
    resolver = EmbeddingProviderResolver(
        provider_factory=lambda profile_id, **kwargs: FakeProvider(FAKE_PROFILE),
        profiles={FAKE_PROFILE.profile_id: FAKE_PROFILE},
    )
    # Only right-body memories remain in the ACTIVE physical collection.
    client.delete(physical, "mem_it_left_middle")
    client.refresh_index(physical)
    facade = build_retrieval_facade(native_store=client, provider_resolver=resolver)
    response = facade.retrieve(
        MemoryQuery(text="左手 middle joint_not_reached", limit=5),
        purpose=RetrievalPurpose.HOW_INTERVENTION,
    )
    left = [c for c in response.candidates if c.memory_id == "mem_it_left_middle"]
    cross = [c for c in response.candidates if c.body_match is False]
    assert left == []
    assert cross == []


def test_cli_and_facade_topk_match(shared_embedded_seekdb_target, capsys) -> None:
    """v4 §13: Runtime facade and CLI query --v2 return the same Top-K."""
    path = shared_embedded_seekdb_target["path"]
    client, _, _ = _open_stack(_stack_args(path))
    try:
        for table in ("memory_items", "projection_registry"):
            client.delete_where(table, {})
        mgr = VersionedCollectionManager(client, FakeProvider(FAKE_PROFILE))
        mgr.build("memory_items", _records(), analyzer="ik")
        mgr.activate("memory_items", analyzer="ik")

        # Facade with the DEFAULT resolver: the fake profile has no production
        # provider, so both paths serve the declared BM25-on-ACTIVE mode.
        facade = build_retrieval_facade(native_store=client)
        facade_response = facade.retrieve(
            MemoryQuery(text="middle joint_not_reached", limit=5),
            purpose=RetrievalPurpose.HUMAN_SEARCH,
        )
        assert facade_response.retrieval_mode == MODE_ACTIVE_BM25

        args = argparse.Namespace(
            **{
                **vars(_stack_args(path)),
                "query": "middle joint_not_reached",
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
                "no_vector": False,
            }
        )
        assert cmd_memory_v2_query(args) == 0
        cli_output = json.loads(capsys.readouterr().out)
        cli_ids = [row["memory_id"] for row in cli_output["results"]]
        facade_ids = [c.memory_id for c in facade_response.candidates]
        assert cli_ids == facade_ids
        assert cli_output["retrieval"]["retrieval_mode"] == facade_response.retrieval_mode
    finally:
        for table in ("memory_items", "projection_registry"):
            client.delete_where(table, {})
        for name in client.list_collections():
            if name.startswith("memory_items__fake_8d_v1__"):
                client._client.delete_collection(name)
        _close(client)


@pytest.mark.parametrize("withdraw", [False, True])
@pytest.mark.parametrize("rerank", [True, False])
def test_rechecks_index_only_records(active_collection, withdraw, rerank, monkeypatch):
    client, physical = active_collection
    calls = []

    class Worker:
        def score(self, text, documents):
            calls.append(len(documents))
            if withdraw:
                client._collection(physical).delete(ids=["mem_it_left_middle"])
            return [0.5] * len(documents)

    resolver = EmbeddingProviderResolver(
        provider_factory=lambda *args, **kwargs: FakeProvider(FAKE_PROFILE),
        profiles={FAKE_PROFILE.profile_id: FAKE_PROFILE},
    )
    search = client.hybrid_search

    def search_then_change(*args, **kwargs):
        rows = search(*args, **kwargs)
        if withdraw:
            client._collection(physical).delete(ids=["mem_it_left_middle"])
        return rows

    if not rerank:
        monkeypatch.setattr(client, "hybrid_search", search_then_change)
    facade = build_retrieval_facade(
        native_store=client, provider_resolver=resolver, reranker=Worker() if rerank else None,
    )
    result = facade.retrieve(MemoryQuery(text="middle", body_id="rh56_left_01"))
    assert calls == ([1] if rerank else [])
    assert result.reranker_applied is rerank and not result.fallback
    assert [c.memory_id for c in result.candidates] == ([] if withdraw else ["mem_it_left_middle"])
    assert result.attempts[-1].reason == ("candidate_invalidated" if withdraw else None)


def test_active_bm25_can_find_a_canonical_fault_from_chinese(active_collection):
    client, physical = active_collection
    # No shared text between the Chinese report and the English event.
    row = dict(
        _records()[0], id="alias-only", joint_name="thumb", title="thumb",
        document="thumb joint_not_reached", evidence_refs='["evt"]',
    )
    mgr = VersionedCollectionManager(client, FakeProvider(FAKE_PROFILE))
    mgr.build("memory_items", [row], analyzer="ik")
    active = mgr.activate("memory_items", analyzer="ik")
    assert active["physical_collection"] != physical
    facade = build_retrieval_facade(native_store=client)
    purpose = RetrievalPurpose.HOW_INTERVENTION
    hit = facade.retrieve(MemoryQuery(text="左手拇指关节未到位"), purpose=purpose)
    assert hit.retrieval_mode == MODE_ACTIVE_BM25
    assert [c.memory_id for c in hit.candidates] == ["alias-only"]
    for text in ("左手拇指根关节未到位", "右手拇指关节未到位", "左手拇指过流", "左手拇指未出现关节未到位"):
        assert not facade.retrieve(MemoryQuery(text=text), purpose=purpose).candidates


def test_scoped_shorthand_survives_real_bm25_without_upgrading_fault_identity(active_collection):
    from rosclaw.memory.retrieval import InterventionScope

    client, _ = active_collection
    facade = build_retrieval_facade(native_store=client)
    scope = InterventionScope("lab", None, "middle", None)

    def lookup(text):
        query = MemoryQuery(
            text=text, robot_id="r1", body_id="rh56_left_01", outcome="failure",
            intervention_scope=scope,
        )
        return facade.retrieve(query, purpose=RetrievalPurpose.HOW_INTERVENTION)

    # The base fixture has matching metadata but no evidence references.
    assert not lookup("左手中指JNR复现").candidates
    manager = VersionedCollectionManager(client, FakeProvider(FAKE_PROFILE))
    rows = [dict(row, evidence_refs='["evt"]') for row in _records()]
    manager.build("memory_items", rows, analyzer="ik")
    manager.activate("memory_items", analyzer="ik")
    response = lookup("左手中指JNR复现")
    assert response.retrieval_mode == MODE_ACTIVE_BM25
    assert [hit.memory_id for hit in response.candidates] == ["mem_it_left_middle"]
    assert response.candidates[0].failure_type_match is None
    colloquial = lookup("左手中指又不到了")
    assert colloquial.retrieval_mode == MODE_ACTIVE_BM25
    assert [hit.memory_id for hit in colloquial.candidates] == ["mem_it_left_middle"]
    assert colloquial.candidates[0].failure_type_match is None
    for text in ("right middle JNR", "左手中指JNR已排除", "左手中指JNR EBUSY", "中指位置正常，冷却间隔"):
        assert not lookup(text).candidates


def test_real_bm25_cannot_use_a_conflicting_instance_or_description(active_collection):
    client, _ = active_collection
    manager = VersionedCollectionManager(client, FakeProvider(FAKE_PROFILE))
    base = dict(_records()[0], evidence_refs='["evt"]')
    rows = [
        dict(base, id="wrong-fault", document="middle overcurrent"),
        dict(base, id="wrong-instance", document="rh56_left_02 middle joint_not_reached"),
        dict(base, id="wrong-side", document="右手中指未到位"),
        base,
    ]
    manager.build("memory_items", rows, analyzer="ik")
    manager.activate("memory_items", analyzer="ik")
    facade = build_retrieval_facade(native_store=client)

    def lookup(text):
        response = facade.retrieve(
            MemoryQuery(text=text, robot_id="r1", body_id="rh56_left_01", outcome="failure"),
            purpose=RetrievalPurpose.HOW_INTERVENTION,
        )
        assert response.retrieval_mode == MODE_ACTIVE_BM25
        return [c.memory_id for c in response.candidates]

    assert lookup("rh56_left_01 middle joint_not_reached") == [base["id"]]
    for text in ("RH56_LEFT_02中指未到位", "rh56_right_01 middle joint_not_reached"):
        assert not lookup(text)


def test_scoped_shortlist_on_embedded_engine(active_collection, monkeypatch):
    client, _ = active_collection
    _check_shortlists(client, monkeypatch)


@pytest.mark.integration
def test_scoped_shortlist_on_server(disposable_seekdb_database, monkeypatch):
    from rosclaw.storage.seekdb_native import SeekDBServerStore

    port, database = disposable_seekdb_database
    store = SeekDBServerStore(
        host="127.0.0.1", port=port, user="root", password="", database=database, provision=True,
    )
    store.connect()
    try:
        _check_shortlists(store, monkeypatch)
    finally:
        store.disconnect()


def _check_shortlists(client, monkeypatch):
    """Many exact lexical/vector decoys must not occupy a narrow typed search."""
    base = {
        "status": "active", "robot_id": "rack", "title": "thermal", "document": "thermal",
        "memory_type": "failure", "event_time": 20, "confidence": 0.8,
    }
    exclude = [
        {"memory_type": "episodic"}, {"confidence": 0.1}, {"event_time": 19}, {"event_time": 22},
    ]
    rows = [{**base, "id": f"irrelevant-{i}", **exclude[i % 4]} for i in range(100)]
    rows += [
        {**base, "id": "current", "document": "thermal drift under load"},
        {**base, "id": "measurement", "memory_type": "body", "event_time": 21,
         "document": "thermal measurement"},
    ]
    manager = VersionedCollectionManager(client, FakeProvider(FAKE_PROFILE))
    manager.build("memory_items", rows, analyzer="ik")
    manager.activate("memory_items", analyzer="ik")
    for provider in (True, False):
        with monkeypatch.context() as patch:
            _check_scoped_requests(client, provider, patch)


def _check_scoped_requests(client, provider, monkeypatch):
    resolver = EmbeddingProviderResolver(
        provider_factory=lambda *args, **kwargs: FakeProvider(FAKE_PROFILE, fail=not provider),
        profiles={FAKE_PROFILE.profile_id: FAKE_PROFILE},
    )
    name = "hybrid_search" if provider else "fulltext_search"
    search = getattr(client, name)
    received = []

    def observe(*args, **kwargs):
        ranked = search(*args, **kwargs)
        received.append([row["id"] for row in ranked])
        return ranked

    monkeypatch.setattr(client, name, observe)
    facade = build_retrieval_facade(native_store=client, provider_resolver=resolver)
    for types, expected in [
        (["failure"], {"current"}), (["failure", "body"], {"current", "measurement"}),
        (["body"], {"measurement"}), (["semantic"], set()),
    ]:
        query = MemoryQuery(
            text="thermal", robot_id="rack", memory_types=types, time_range=(20, 21),
            minimum_confidence=0.8, limit=2,
        )
        response = facade.retrieve(query)
        assert response.retrieval_mode == (hybrid_mode_for(FAKE_PROFILE.profile_id) if provider else MODE_ACTIVE_BM25)
        assert set(received[-1]) == expected
        assert {item.memory_id for item in response.candidates} == expected


def test_real_bm25_rejects_cross_device_code_attribution(active_collection):
    client, _ = active_collection
    rows = [
        {
            **_records()[0], "id": key, "title": "serial", "document": text,
            "failure_type": None, "evidence_refs": '["observed"]',
        }
        for key, text in (("pair", "CH340 EBUSY and FTDI EIO"), ("single", "CH340 EIO -110"))
    ]
    manager = VersionedCollectionManager(client, FakeProvider(FAKE_PROFILE))
    manager.build("memory_items", rows, analyzer="ik")
    manager.activate("memory_items", analyzer="ik")
    facade = build_retrieval_facade(native_store=client)
    for text, expected in (("CH340 EIO", ["single"]), ("FTDI EBUSY", [])):
        result = facade.retrieve(
            MemoryQuery(text=text, robot_id="r1", outcome="failure"),
            purpose=RetrievalPurpose.KNOW_REASONING,
        )
        assert result.retrieval_mode == MODE_ACTIVE_BM25
        assert [hit.memory_id for hit in result.candidates] == expected
