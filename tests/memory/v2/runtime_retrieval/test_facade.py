"""Facade fallback chain + purpose policy tests (PR-MEM-5, v4 §13)."""

from __future__ import annotations

import time

from rosclaw.memory.models import MemoryItem
from rosclaw.memory.repository import MemoryRepository
from rosclaw.memory.retrieval import MemoryQuery
from rosclaw.memory.runtime_retrieval import (
    MODE_ABSTAIN,
    MODE_ACTIVE_BM25,
    MODE_SOURCE_LEXICAL,
    EmbeddingProviderResolver,
    RetrievalPurpose,
    build_retrieval_facade,
)
from rosclaw.memory.runtime_retrieval.fallback import hybrid_mode_for
from rosclaw.memory.seekdb_client import InMemoryStructuredStore
from tests.embedding.test_embedding_providers import FAKE_PROFILE, FakeProvider
from tests.memory.v2.runtime_retrieval.test_resolvers import (
    FakeNativeStore,
    _pointer_and_build_rows,
)

PHYSICAL = "memory_items__fake_8d_v1__ik__gabc"


def _failure_row(memory_id: str, body: str, joint: str | None = None) -> dict:
    return {
        "id": memory_id,
        "memory_type": "failure",
        "robot_id": "r1",
        "body_id": body,
        "joint_name": joint,
        "failure_type": "joint_not_reached",
        "gesture_name": "rock",
        "title": f"{body} {joint} failure",
        "document": f"{body} 的 {joint} 未达到目标位置 joint_not_reached",
        "status": "active",
        "outcome": "failure",
        "confidence": 0.9,
        "importance": 0.75,
        "event_time": time.time(),
        "evidence_refs": '["evt_1"]',
        "tags": '["failure"]',
        "metadata": "{}",
    }


def _resolver(provider: FakeProvider | None = None) -> EmbeddingProviderResolver:
    provider = provider or FakeProvider(FAKE_PROFILE)
    return EmbeddingProviderResolver(
        provider_factory=lambda profile_id, **kwargs: provider,
        profiles={FAKE_PROFILE.profile_id: FAKE_PROFILE},
    )


def test_active_hybrid_serves_and_discloses_truth() -> None:
    store = FakeNativeStore(
        collections={PHYSICAL: [_failure_row("mem_left_1", "rh56_left_01", "middle")]},
        registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    facade = build_retrieval_facade(native_store=store, provider_resolver=_resolver())
    response = facade.retrieve(
        MemoryQuery(text="左手 middle joint_not_reached", limit=5),
        purpose=RetrievalPurpose.HUMAN_SEARCH,
    )
    assert response.retrieval_mode == hybrid_mode_for(FAKE_PROFILE.profile_id)
    assert response.fallback is False
    assert response.fallback_reason is None
    assert response.physical_collection == PHYSICAL
    assert response.embedding_profile_id == FAKE_PROFILE.profile_id
    assert [c.memory_id for c in response.candidates] == ["mem_left_1"]
    candidate = response.candidates[0]
    assert candidate.body_match is True
    assert candidate.joint_match is True
    assert candidate.exact_entity_match is True
    assert candidate.cross_body_reference is False
    # The query named one hand: the search carried the hard body filter.
    assert store.hybrid_calls[0]["filters"]["body_id"] == "rh56_left_01"
    assert store.hybrid_calls[0]["query_embedding"] is not None


def test_provider_failure_bm25_fallback_on_active() -> None:
    store = FakeNativeStore(
        collections={PHYSICAL: [_failure_row("mem_right_1", "rh56_right_01", "thumb")]},
        registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    failing = FakeProvider(FAKE_PROFILE, fail=True)
    facade = build_retrieval_facade(native_store=store, provider_resolver=_resolver(failing))
    response = facade.retrieve(
        MemoryQuery(text="thumb failure", limit=5),
        purpose=RetrievalPurpose.HUMAN_SEARCH,
    )
    assert response.retrieval_mode == MODE_ACTIVE_BM25
    assert response.fallback is True
    assert response.fallback_reason.startswith("embedding_provider_unavailable")
    assert response.physical_collection == PHYSICAL
    assert [c.memory_id for c in response.candidates] == ["mem_right_1"]
    # BM25 leg used fulltext_search, never another model's vectors.
    assert store.fulltext_calls
    assert not store.hybrid_calls


def test_missing_active_pointer_falls_to_source_lexical() -> None:
    store = FakeNativeStore(registry_rows=[])  # no pointer at all
    source = InMemoryStructuredStore()
    source.connect()
    repo = MemoryRepository(source)
    repo.store(
        MemoryItem(
            memory_type="failure",
            robot_id="r1",
            title=" lexical-only fallback target",
            document="source lexical path document",
            evidence_refs=["evt_1"],
        )
    )
    facade = build_retrieval_facade(native_store=store, source_store=source)
    response = facade.retrieve(
        MemoryQuery(text="fallback target", limit=5),
        purpose=RetrievalPurpose.HUMAN_SEARCH,
    )
    assert response.retrieval_mode == MODE_SOURCE_LEXICAL
    assert response.fallback is True
    assert response.fallback_reason == "no_active_pointer"
    assert response.candidates
    assert response.candidates[0].physical_collection is None


def test_all_stores_down_abstains_honestly() -> None:
    facade = build_retrieval_facade(native_store=None, source_store=None)
    response = facade.retrieve(MemoryQuery(text="anything", limit=5))
    assert response.retrieval_mode == MODE_ABSTAIN
    assert response.candidates == []
    assert response.fallback is True
    assert response.fallback_reason


def test_how_intervention_never_retries_cross_body() -> None:
    """v4 §7.4: starved same-body query on the HOW path must NOT surface the
    other body's memory — ABSTAIN upstream, never borrow."""
    store = FakeNativeStore(
        # Only right-body memories exist.
        collections={PHYSICAL: [_failure_row("mem_right_1", "rh56_right_01", "middle")]},
        registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    facade = build_retrieval_facade(native_store=store, provider_resolver=_resolver())
    response = facade.retrieve(
        MemoryQuery(text="左手 middle joint_not_reached", limit=5),
        purpose=RetrievalPurpose.HOW_INTERVENTION,
    )
    assert response.candidates == []
    assert store.hybrid_calls  # the constrained query ran...
    assert all(
        call["filters"].get("body_id") == "rh56_left_01" for call in store.hybrid_calls
    )  # ...but no unfiltered retry happened


def test_human_search_annotates_cross_body_reference() -> None:
    store = FakeNativeStore(
        collections={PHYSICAL: [_failure_row("mem_right_1", "rh56_right_01", "middle")]},
        registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    facade = build_retrieval_facade(native_store=store, provider_resolver=_resolver())
    response = facade.retrieve(
        MemoryQuery(text="左手 middle joint_not_reached", limit=5),
        purpose=RetrievalPurpose.HUMAN_SEARCH,
    )
    assert [c.memory_id for c in response.candidates] == ["mem_right_1"]
    assert response.candidates[0].cross_body_reference is True
    assert response.candidates[0].body_match is False
    # The second call was the unfiltered retry.
    assert len(store.hybrid_calls) == 2
    assert "body_id" not in store.hybrid_calls[1]["filters"]


def test_know_reasoning_also_forbids_cross_body_retry() -> None:
    store = FakeNativeStore(
        collections={PHYSICAL: [_failure_row("mem_right_1", "rh56_right_01", "middle")]},
        registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    facade = build_retrieval_facade(native_store=store, provider_resolver=_resolver())
    response = facade.retrieve(
        MemoryQuery(text="左手 middle", limit=5),
        purpose=RetrievalPurpose.KNOW_REASONING,
    )
    assert response.candidates == []
    assert len(store.hybrid_calls) == 1


def test_missing_entity_attribution_is_not_a_match() -> None:
    """v4 §4.4: joint_name=None means unattributed, never 'matches anything'."""
    store = FakeNativeStore(
        collections={PHYSICAL: [_failure_row("mem_left_na", "rh56_left_01", None)]},
        registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    facade = build_retrieval_facade(native_store=store, provider_resolver=_resolver())
    response = facade.retrieve(
        MemoryQuery(text="左手 middle joint_not_reached", limit=5),
        purpose=RetrievalPurpose.HUMAN_SEARCH,
    )
    assert response.candidates[0].joint_match is None
    assert response.candidates[0].exact_entity_match is False


def test_reranker_required_disclosed_for_how_purpose() -> None:
    store = FakeNativeStore(
        collections={PHYSICAL: [_failure_row("mem_left_1", "rh56_left_01", "middle")]},
        registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    facade = build_retrieval_facade(native_store=store, provider_resolver=_resolver())
    response = facade.retrieve(
        MemoryQuery(text="左手 middle joint_not_reached", limit=5),
        purpose=RetrievalPurpose.HOW_INTERVENTION,
    )
    assert response.reranker_required is True
    assert response.reranker_applied is False  # no reranker wired — disclosed, not hidden


# ---------------------------------------------------------------------------
# KNOW / HOW integration points (v4 §13: know/how use the active collection)
# ---------------------------------------------------------------------------


def _stub_facade_response(rows: list[dict], physical: str = PHYSICAL):
    """Build a facade-like response object from ACTIVE-shaped rows."""
    from rosclaw.memory.models import MemoryItem
    from rosclaw.memory.runtime_retrieval.result import (
        RetrievalCandidate,
        RetrievalResponse,
    )

    candidates = []
    for rank, row in enumerate(rows, start=1):
        candidates.append(
            RetrievalCandidate(
                memory_id=row["id"],
                memory_type=row.get("memory_type", "failure"),
                vector_rank=None,
                bm25_rank=None,
                fusion_rank=rank,
                rerank_score=None,
                exact_entity_match=True,
                body_match=True,
                joint_match=True,
                failure_type_match=True,
                physical_collection=physical,
                embedding_profile_id=FAKE_PROFILE.profile_id,
                score_semantics="test semantics",
                item=MemoryItem.from_record(row),
            )
        )
    return RetrievalResponse(
        retrieval_mode="fake_hybrid",
        logical_collection="memory_items",
        physical_collection=physical,
        embedding_profile_id=FAKE_PROFILE.profile_id,
        purpose=RetrievalPurpose.HOW_INTERVENTION,
        fallback=False,
        fallback_reason=None,
        candidates=candidates,
    )


class _StubFacade:
    def __init__(self, response) -> None:
        self._response = response
        self.calls: list[tuple] = []

    def retrieve(self, query, *, purpose):
        self.calls.append((query, purpose))
        return self._response


def test_memory_interface_find_analogy_uses_active_collection() -> None:
    from rosclaw.memory.interface import MemoryInterface

    row = _failure_row("mem_left_hint", "rh56_left_01", "middle")
    import json

    row["metadata"] = json.dumps({"recovery_hint": "增加回合间冷却"})
    facade = _StubFacade(_stub_facade_response([row]))
    memory = MemoryInterface.in_memory("r1", retrieval_facade=facade)
    analogy = memory.find_analogy("middle joint_not_reached", limit=1)
    assert analogy is not None
    assert analogy["id"] == "mem_left_hint"
    assert analogy["action_suggestion"] == "增加回合间冷却"
    assert analogy["source"] == "memory_v2_active"
    assert analogy["physical_collection"] == PHYSICAL
    # HOW path: purpose must be how_intervention (cross-body forbidden).
    _, purpose = facade.calls[0]
    assert purpose is RetrievalPurpose.HOW_INTERVENTION


def test_know_match_symptom_uses_active_collection() -> None:
    import json

    from rosclaw.knowledge.legacy.interface import KnowledgeInterface
    from rosclaw.memory.interface import MemoryInterface

    row = _failure_row("mem_left_hint", "rh56_left_01", "middle")
    row["metadata"] = json.dumps({"recovery_hint": "冷却并复位"})
    facade = _StubFacade(_stub_facade_response([row]))
    memory = MemoryInterface.in_memory("r1", retrieval_facade=facade)
    know = KnowledgeInterface(robot_id="r1", memory_interface=memory)
    know._initialized = True
    match = know.match_symptom("middle joint_not_reached")
    assert match is not None
    assert match["source"] == "memory_v2_active"
    assert match["memory_id"] == "mem_left_hint"
    assert match["fix"] == "冷却并复位"
    assert match["similarity"] is None  # fused rank is not a similarity
    _, purpose = facade.calls[0]
    assert purpose is RetrievalPurpose.KNOW_REASONING


def test_memory_interface_falls_back_to_legacy_when_facade_empty() -> None:
    from rosclaw.memory.interface import MemoryInterface

    facade = _StubFacade(_stub_facade_response([]))
    memory = MemoryInterface.in_memory("r1", retrieval_facade=facade)
    memory._client.connect()
    memory.store_experience(
        event_id="evt_legacy_1",
        event_type="calibration",
        instruction="legacy calibration experience",
        outcome="success",
        tags=["legacytag"],
    )
    results = memory.find_similar_experiences("legacytag calibration", limit=3)
    assert results  # legacy experience_graph path still serves
    assert results[0].get("source") != "memory_v2_active"


def test_how_intervention_boosts_recovery_hint_memories() -> None:
    """v4 §7.2 actionability: on the intervention path, memories carrying
    recovery guidance outrank unactionable near-duplicates — they are the
    only candidates the selective pipeline can turn into a patch (live
    finding, EVO-3 Exp1 pilot / self-evolution demo 2026-07-24)."""
    rows = [_failure_row(f"mem_dup_{i}", "rh56_right_01", "middle") for i in range(3)]
    hinted = _failure_row("mem_recovery", "rh56_right_01", "middle")
    hinted["metadata"] = '{"recovery_hint": "增加回合间冷却"}'
    rows.append(hinted)  # hinted LAST in fusion order
    store = FakeNativeStore(
        collections={PHYSICAL: rows},
        registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    facade = build_retrieval_facade(native_store=store, provider_resolver=_resolver())
    response = facade.retrieve(
        MemoryQuery(text="右手 middle joint_not_reached 失败 恢复", limit=5),
        purpose=RetrievalPurpose.HOW_INTERVENTION,
    )
    assert response.candidates[0].memory_id == "mem_recovery"
    # HUMAN_SEARCH: no boost — fusion order preserved (hinted stays last).
    response2 = facade.retrieve(
        MemoryQuery(text="右手 middle joint_not_reached 失败 恢复", limit=5),
        purpose=RetrievalPurpose.HUMAN_SEARCH,
    )
    assert response2.candidates[-1].memory_id == "mem_recovery"


def test_how_intervention_widens_candidate_window() -> None:
    """The intervention path scans a wider pool so recovery-bearing memories
    reach re-ranking even inside corpora full of near-duplicate failures."""
    store = FakeNativeStore(
        collections={PHYSICAL: [_failure_row("m1", "rh56_right_01", "middle")]},
        registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    facade = build_retrieval_facade(native_store=store, provider_resolver=_resolver())
    facade.retrieve(
        MemoryQuery(text="右手 middle joint_not_reached", limit=5),
        purpose=RetrievalPurpose.HOW_INTERVENTION,
    )
    facade.retrieve(
        MemoryQuery(text="右手 middle joint_not_reached", limit=5),
        purpose=RetrievalPurpose.HUMAN_SEARCH,
    )
    assert store.hybrid_calls[0]["limit"] >= 50
    assert store.hybrid_calls[0]["candidate_window"] >= 50
    assert store.hybrid_calls[1]["limit"] == 20
    assert store.hybrid_calls[1]["candidate_window"] == 20


def test_source_fallback_respects_hand_before_limiting() -> None:
    source = InMemoryStructuredStore()
    source.connect()
    source.insert("memory_items", _failure_row("right", "rh56_right_01", "middle"))
    facade = build_retrieval_facade(source_store=source)
    query = MemoryQuery(text="左手 middle joint_not_reached", limit=1)
    assert not facade.retrieve(query, purpose=RetrievalPurpose.HOW_INTERVENTION).candidates
    assert query.body_id is None
    assert facade.retrieve(query).candidates[0].body_match is False


def test_native_scope_expiry_ranking_and_final_limit() -> None:
    row = _failure_row("target", "rh56_left_01")
    rows = [
        {**row, "id": "expired", "expires_at": "1.0"},
        {**row, "id": "other", "robot_id": "r2"},
        {**row, "id": "type", "memory_type": "episodic"},
        {**row, "id": "weak", "confidence": 0.1},
        {**row, "id": "distant", "event_time": 1},
        {**row, "id": "secondary"},
        {**row, "title": "overshoot"},
    ]
    store = FakeNativeStore(
        collections={PHYSICAL: rows}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL)
    )
    facade = build_retrieval_facade(native_store=store, provider_resolver=_resolver())
    query = MemoryQuery(
        robot_id="r1", memory_types=["failure"], text="overshoot",
        minimum_confidence=0.5, time_range=(2, time.time() + 1), limit=10,
    )
    assert [c.memory_id for c in facade.retrieve(query).candidates] == ["target", "secondary"]
    query.limit = 1
    assert [c.memory_id for c in facade.retrieve(query).candidates] == ["target"]
    query.limit = 0
    assert not facade.retrieve(query).candidates


def test_lagging_index_cannot_replay_deleted_or_reassigned_memory() -> None:
    from unittest.mock import Mock, call

    rows = [_failure_row(key, "rh56_left_01") for key in ("gone", "moved", "old", "fresh")]
    store = FakeNativeStore(
        collections={PHYSICAL: rows}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL)
    )
    source = Mock()
    source.read_memory_items.return_value = {
        "moved": {**rows[1], "robot_id": "r2"},
        "old": {**rows[2], "status": "superseded"},
        "fresh": {**rows[3], "document": "updated recovery instructions"},
    }
    facade = build_retrieval_facade(native_store=store, source_store=source, provider_resolver=_resolver())
    response = facade.retrieve(MemoryQuery(robot_id="r1", text="failure"))
    assert not response.fallback
    [hit] = response.candidates
    assert hit.memory_id == "fresh"
    assert hit.item.document == "updated recovery instructions"
    assert source.read_memory_items.call_args_list == [call(["gone", "moved", "old", "fresh"]), call(["fresh"])]


def test_repeat_sdk_query_rechecks_authoritative_scope() -> None:
    from rosclaw.memory.interface import MemoryInterface

    facade = _StubFacade(_stub_facade_response([_failure_row("gone", "rh56_left_01")]))
    memory = MemoryInterface.in_memory("r1", retrieval_facade=facade)
    assert memory.find_similar_experiences("failure")[0]["id"] == "gone"
    facade._response = _stub_facade_response([])
    assert memory.find_similar_experiences("failure") == []
    assert len(facade.calls) == 2


def test_retry_reuses_embedding_and_zero_limit_skips_search():
    provider = FakeProvider(FAKE_PROFILE)
    store = FakeNativeStore(
        collections={PHYSICAL: [_failure_row("right", "rh56_right_01", "middle")]},
        registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    facade = build_retrieval_facade(native_store=store, provider_resolver=_resolver(provider))
    text = "左手 middle joint_not_reached"
    result = facade.retrieve(MemoryQuery(text=text))
    assert result.candidates[0].cross_body_reference
    assert provider.calls == [("query", [text])]
    empty = facade.retrieve(MemoryQuery(text=text, limit=0))
    assert not empty.candidates and not empty.attempts
    assert provider.calls == [("query", [text])]


def test_source_candidates_skip_serialization_and_per_hit_explanations(monkeypatch):
    from rosclaw.memory import retrieval

    source = InMemoryStructuredStore()
    source.connect()
    for index in range(10):
        source.insert("memory_items", _failure_row(str(index), "rh56_left_01", "middle"))
    calls = []
    extract = retrieval.extract_exact_terms

    def once(text):
        calls.append(text)
        return extract(text)

    def unexpected(*args):
        raise AssertionError("unexpected serialization or explanation")

    monkeypatch.setattr(retrieval, "extract_exact_terms", once)
    monkeypatch.setattr(MemoryItem, "to_record", unexpected)
    monkeypatch.setattr(retrieval.MemoryRetriever, "_explain", unexpected)
    text = "左手 middle joint_not_reached"
    response = build_retrieval_facade(source_store=source).retrieve(MemoryQuery(text=text))
    assert len(response.candidates) == 10
    assert all(c.exact_entity_match for c in response.candidates)
    assert calls == [text]


def test_incomplete_or_invalid_rerank_is_atomic() -> None:
    rows = [_failure_row(key, "rh56_left_01", "middle") for key in ("a", "b")]
    rows[1]["event_time"] = rows[0]["event_time"]
    store = FakeNativeStore(
        collections={PHYSICAL: rows}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    query = MemoryQuery(text="middle failure", limit=2)

    class Reranker:
        scores: list[float] = []

        def score(self, text, documents):
            return self.scores

    model = Reranker()
    facade = build_retrieval_facade(
        native_store=store, provider_resolver=_resolver(), reranker=model,
    )
    for scores in ([1.0], [1.0, 2.0, 3.0], [0.0, float("nan")], [0.0, float("inf")]):
        model.scores = scores
        response = facade.retrieve(query)
        assert not response.reranker_applied
        assert [(c.memory_id, c.rerank_score) for c in response.candidates] == [
            ("a", None), ("b", None)
        ]
    model.scores = [0.1, 0.9]
    response = facade.retrieve(query)
    assert response.reranker_applied
    assert [c.memory_id for c in response.candidates] == ["b", "a"]


def test_require_term_match_is_scoped_and_bilingual() -> None:
    rows = [_failure_row("a", "rh56_left_01"), _failure_row("b", "rh56_left_01")]
    rows[0].update(title="camera", document="no frames")
    store = FakeNativeStore(
        collections={PHYSICAL: rows}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    facade = build_retrieval_facade(native_store=store, provider_resolver=_resolver())
    assert facade.retrieve(MemoryQuery(text="astronomy")).candidates
    for text in ("astronomy", "?!"):
        result = facade.retrieve(MemoryQuery(text=text, require_term_match=True))
        assert not result.candidates and not result.fallback
    result = facade.retrieve(MemoryQuery(text="相机", require_term_match=True))
    assert [c.memory_id for c in result.candidates] == ["a"]
    assert facade.retrieve(MemoryQuery(robot_id="r1", require_term_match=True)).candidates


def test_strict_fault_checks_current_source_before_reranking() -> None:
    row = _failure_row("serial", "rh56_left_01")
    row.update(title="CH340", document="串口错误-110故障")
    store = FakeNativeStore(
        collections={PHYSICAL: [row]}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    source = InMemoryStructuredStore()
    source.connect()
    source.insert("memory_items", {**row, "document": "串口错误-111故障"})
    facade = build_retrieval_facade(
        native_store=store, source_store=source, provider_resolver=_resolver(),
    )
    stale = facade.retrieve(MemoryQuery(text="CH340 -110", require_term_match=True))
    assert not stale.fallback and not stale.candidates
    current = facade.retrieve(MemoryQuery(text="-111", require_term_match=True))
    assert [c.memory_id for c in current.candidates] == ["serial"]
    # A source with only the generic query API must also override the stale index.
    class QueryOnly:
        query = source.query

    facade = build_retrieval_facade(
        native_store=store, source_store=QueryOnly(), provider_resolver=_resolver(),
    )
    assert not facade.retrieve(MemoryQuery(text="CH340 -110", require_term_match=True)).candidates
    source.delete("memory_items", "serial")
    assert not facade.retrieve(MemoryQuery(text="CH340")).candidates


def test_how_requires_current_failure_evidence_before_ranking_and_limit():
    source = InMemoryStructuredStore()
    source.connect()
    rows = [_failure_row(k, "rh56_left_01", "middle") for k in ("conflict", "missing", "old", "ok", "updated")]
    # The index still describes a tracking error. Only the last source
    # record has both an updated fault field and the corresponding report.
    rows[0].update(failure_type="overcurrent")
    rows[-1].update(failure_type="overcurrent", document="middle overcurrent")
    rows[1].update(evidence_refs="[]")
    rows[2].update(document="已被新证据取代")
    for row in rows:
        source.insert("memory_items", row)
    indexed = [dict(row, failure_type="joint_not_reached", evidence_refs='["old"]',
                    document="middle failure") for row in rows]
    store = FakeNativeStore(
        collections={PHYSICAL: indexed}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    for index in (None, store):
        facade = build_retrieval_facade(
            source_store=source, native_store=index, provider_resolver=_resolver(),
        )

        def hits(text, facade=facade):
            result = facade.retrieve(
                MemoryQuery(text=text, limit=1), purpose=RetrievalPurpose.HOW_INTERVENTION,
            )
            return [c.memory_id for c in result.candidates]

        assert hits("中指关节未到位") == ["ok"]
        assert hits("middle overcurrent") == ["updated"]
        for text in ("", "middle battery overheat", "kubernetes pod eviction",
                     "middle CH340 -110", "middle and thumb joint_not_reached"):
            assert hits(text) == [], text
        assert facade.retrieve(MemoryQuery(text="astronomy")).candidates


def test_how_analogy_does_not_relax_fault_identity_on_event_fallback():
    from rosclaw.memory.interface import MemoryInterface

    memory = MemoryInterface.in_memory("r1")
    memory._client.connect()
    memory.store_experience(
        event_id="one", event_type="failure", instruction="serial", outcome="failure",
        error_details="CH340 EIO -110", metadata={"recovery_hint": "check connector"},
    )
    assert memory.find_analogy("CH340 EIO -110")["id"] == "one"
    for text in ("FTDI EIO -110", "CH340 ENOSPC", "CH340 -110 mA"):
        assert memory.find_analogy(text) is None


def test_intervention_rejects_negated_faults_without_changing_exploration():
    rows = [_failure_row(k, "rh56_left_01", "middle") for k in ("en", "zh", "positive")]
    rows[0].update(document="CH340 no EIO detected")
    rows[1].update(document="CH340 未出现 EIO")
    rows[2].update(document="CH340 EIO")
    source = InMemoryStructuredStore()
    source.connect()
    for row in rows:
        source.insert("memory_items", row)
    facade = build_retrieval_facade(source_store=source)
    query = MemoryQuery(text="CH340 EIO", require_term_match=True)
    assert len(facade.retrieve(query).candidates) == 3
    purpose = RetrievalPurpose.HOW_INTERVENTION
    assert [c.memory_id for c in facade.retrieve(query, purpose=purpose).candidates] == ["positive"]
    for query_text in ("not CH340 EIO", "CH340 没有 EIO", "CH340 EIO ruled out"):
        result = facade.retrieve(MemoryQuery(text=query_text), purpose=purpose)
        assert not result.candidates and not result.allows_history_lookup


def test_intervention_cannot_fall_through_to_a_different_joint_on_a_clean_miss():
    from rosclaw.memory.interface import MemoryInterface

    memory = MemoryInterface.in_memory("r1")
    memory._client.connect()
    memory.store_experience(
        event_id="one", event_type="failure", instruction="thumb", outcome="failure",
        error_details="thumb joint_not_reached", metadata={"recovery_hint": "retry"},
    )
    assert memory.find_analogy("thumb joint_not_reached")["id"] == "one"
    assert memory.find_analogy("middle joint_not_reached") is None


def test_know_failure_lookup_rejects_unrelated_hint_and_keeps_bilingual_evidence():
    from rosclaw.knowledge.legacy.interface import KnowledgeInterface
    from rosclaw.memory.interface import MemoryInterface

    source = InMemoryStructuredStore()
    source.connect()
    row = _failure_row("one", "rh56_left_01", "middle")
    row.update(metadata='{"recovery_hint":{"hint":"retry","unrelated":"omit"}}')
    source.insert("memory_items", row)
    facade = build_retrieval_facade(source_store=source)
    memory = MemoryInterface.in_memory("r1", retrieval_facade=facade)
    know = KnowledgeInterface(robot_id="r1", memory_interface=memory)
    for text in ("astronomy", "thumb joint_not_reached", "middle overcurrent", "CH340 EIO"):
        assert know._vector_match_symptom(text) is None
    assert know._vector_match_symptom("中指关节未到位")["fix"] == "retry"


def test_analogy_requires_the_declared_reranker_and_current_hint():
    from rosclaw.memory.interface import MemoryInterface

    row = _failure_row("one", "rh56_left_01", "middle")
    row["metadata"] = '{"recovery_hint":"cool"}'
    store = FakeNativeStore(
        collections={PHYSICAL: [row]}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )

    class Worker:
        def score(self, text, documents):
            return [1.0] * len(documents)

    for worker in (None, Worker()):
        facade = build_retrieval_facade(
            native_store=store, provider_resolver=_resolver(), reranker=worker,
        )
        memory = MemoryInterface.in_memory("r1", retrieval_facade=facade)
        result = memory.find_analogy("middle joint_not_reached")
        if worker is None:
            assert result is None
        else:
            assert result["action_suggestion"] == "cool"


def test_untyped_intervention_rejects_incidental_words_and_absent_codes():
    source = InMemoryStructuredStore()
    source.connect()
    row = _failure_row("one", "rh56_left_01")
    row.update(title="D405 ETIMEDOUT after startup", document="encoder stopped after cable slip",
               failure_type=None)
    source.insert("memory_items", row)
    facade = build_retrieval_facade(source_store=source)

    def hits(text):
        return facade.retrieve(MemoryQuery(text=text), purpose=RetrievalPurpose.HOW_INTERVENTION).candidates

    for text in ("cable voltage sag", "unrelated error after startup", "D405 ETIMEDOUT absent"):
        assert not hits(text)
    for text in ("D405 ETIMEDOUT", "encoder slip", "encoder", "cable slip"):
        assert [c.memory_id for c in hits(text)] == ["one"]


def test_intervention_binds_unlisted_identifiers_denials_and_signed_sensor_values():
    source = InMemoryStructuredStore()
    source.connect()
    for key, doc in (
        ("code", "D455 ENOSPC"), ("chip", "FTDI EIO"), ("usb", "CH340 EBUSY"),
        ("hot", "D405 temperature +17.0°C"), ("reading", "motor current 120 mA"),
        ("cold", "CH340 temperature -17.0°C"), ("excluded", "RH56 EIO was excluded"),
    ):
        row = _failure_row(key, "rh56_left_01")
        row.update(title="fault", document=doc, failure_type=None)
        source.insert("memory_items", row)
    facade = build_retrieval_facade(source_store=source)

    def hits(text):
        response = facade.retrieve(MemoryQuery(text=text), purpose=RetrievalPurpose.HOW_INTERVENTION)
        assert not response.allows_history_lookup
        return [c.memory_id for c in response.candidates]

    for text in (
        "D457 ENOSPC", "D455-2 ENOSPC", "FTDI2 EIO", "FTDI-2 EIO", "CH340 EPIPE", "CH340 EBUSY EPIPE",
        "RH56 EIO", "FTDI EIO was excluded", "FTDI EIO 未复现", "D405 -17.0°C",
        "motor current 110 mA", "motor current 120 mV", "CH340 17.0°C", "D405 +18.0°C",
    ):
        assert not hits(text), text
    for text, key in (
        ("D455 ENOSPC", "code"), ("FTDI EIO", "chip"), ("CH340 EBUSY", "usb"),
        ("D405 17.0 ℃", "hot"), ("motor current +120 毫安", "reading"), ("CH340 −17.0°C", "cold"),
    ):
        assert hits(text) == [key], text


def test_benchmark_recency_is_independent_of_live_expiry(monkeypatch):
    from rosclaw.memory import retrieval

    source = InMemoryStructuredStore()
    source.connect()
    old, recent = [_failure_row(key, "rh56_left_01", "middle") for key in ("old", "recent")]
    old.update(event_time=1.0)
    recent.update(event_time=3_000_000.0, expires_at=8_000_000.0)
    for row in (old, recent):
        source.insert("memory_items", row)
    observed = []
    score = retrieval.score_parts

    def record(*args, **kwargs):
        observed.append(kwargs["now"])
        return score(*args, **kwargs)

    monkeypatch.setattr(retrieval, "score_parts", record)
    store = FakeNativeStore(
        collections={PHYSICAL: [old, recent]}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    query = MemoryQuery(text="middle")
    for native in (None, store):
        common = {"native_store": native, "source_store": source, "provider_resolver": _resolver()}
        replay = build_retrieval_facade(**common, recency_reference=3_000_000.0)
        current = build_retrieval_facade(**common)
        for clock in (4_000_000.0, 7_000_000.0, 8_000_000.0):
            monkeypatch.setattr(time, "time", lambda t=clock: t)
            expected = ["recent", "old"] if clock < 8_000_000 else ["old"]
            for facade, scoring_time in ((replay, 3_000_000.0), (current, clock)):
                observed.clear()
                response = facade.retrieve(query)
                assert [hit.memory_id for hit in response.candidates] == expected
                assert observed == [scoring_time] * len(expected)


def test_aliases_only_expand_the_failure_search_without_changing_evidence_or_embeddings():
    provider = FakeProvider(FAKE_PROFILE)
    rows = [_failure_row("one", "rh56_left_01", "middle")]
    store = FakeNativeStore(
        collections={PHYSICAL: rows}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    searches, reranked = [], []
    original = store.hybrid_search

    def observe(table, query_text, *args, **kwargs):
        searches.append(query_text)
        return original(table, query_text, *args, **kwargs)

    class Worker:
        def score(self, text, documents):
            reranked.append(text)
            return [1.0 for _ in documents]

    store.hybrid_search = observe
    facade = build_retrieval_facade(
        native_store=store, provider_resolver=_resolver(provider), reranker=Worker()
    )
    text = "左手中指关节未到位"
    query = MemoryQuery(text=text)
    assert facade.retrieve(query, purpose=RetrievalPurpose.HOW_INTERVENTION).candidates
    assert len(searches) == 1 and searches[0].startswith(text)
    assert {"middle", "joint_not_reached"} <= set(searches[0].split())
    assert query.text == text and reranked == [text] and provider.calls == [("query", [text])]
    facade.retrieve(query, purpose=RetrievalPurpose.HUMAN_SEARCH)
    assert searches[1] == text
    for conflict in ("中指和拇指都未到位", "中指未出现关节未到位", "中指过流且关节未到位"):
        result = facade.retrieve(MemoryQuery(text=conflict), purpose=RetrievalPurpose.HOW_INTERVENTION)
        assert searches[-1] == conflict and not result.candidates


def test_shorthand_matches_only_scoped_interventions_against_typed_evidence():
    from dataclasses import replace

    from rosclaw.memory.retrieval import InterventionScope

    row = _failure_row("ring", "rh56_left_01", "ring")
    store = FakeNativeStore(
        collections={PHYSICAL: [row]}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL)
    )
    source = InMemoryStructuredStore()
    source.connect()
    source.insert("memory_items", row)
    provider = FakeProvider(FAKE_PROFILE)
    searches = []
    original = store.hybrid_search

    def observe(table, text, *args, **kwargs):
        searches.append(text)
        if "joint_not_reached" not in text.split():
            return []
        return original(table, text, *args, **kwargs)

    store.hybrid_search = observe
    how = RetrievalPurpose.HOW_INTERVENTION
    query = MemoryQuery(
        text="left ring JNR", robot_id="r1", body_id="rh56_left_01", outcome="failure",
        intervention_scope=InterventionScope("grasp", None, "ring", None),
    )
    active = build_retrieval_facade(native_store=store, provider_resolver=_resolver(provider))
    for facade in (active, build_retrieval_facade(source_store=source)):
        response = facade.retrieve(query, purpose=how)
        assert [c.memory_id for c in response.candidates] == ["ring"]
        assert response.candidates[0].failure_type_match is None
        colloquial = replace(query, text="左手无名指又不到了")
        review = facade.retrieve(colloquial, purpose=how)
        assert [c.memory_id for c in review.candidates] == ["ring"]
        assert review.candidates[0].failure_type_match is None
        for request in (
            replace(colloquial, intervention_scope=None),
            replace(colloquial, robot_id=None),
            replace(colloquial, body_id="rh56_right_01"),
            replace(colloquial, text="左手食指又不到了"),
            replace(colloquial, text="左手无名指冷却一下"),
            replace(query, intervention_scope=None),
            replace(query, body_id=None),
            replace(query, robot_id=None),
            replace(query, text="ring JNR denied"),
            replace(query, text="ring JNR EBUSY"),
            replace(query, text="right ring JNR"),
        ):
            assert not facade.retrieve(request, purpose=how).candidates
    assert searches[0].startswith(query.text)
    assert provider.calls[0] == ("query", [query.text])
    for purpose in (RetrievalPurpose.HUMAN_SEARCH, RetrievalPurpose.KNOW_REASONING):
        active.retrieve(query, purpose=purpose)
        assert searches[-1] == query.text


def test_scoped_symptom_is_rechecked_after_reranking():
    from rosclaw.memory.retrieval import InterventionScope

    row = _failure_row("ring", "rh56_left_01", "ring")
    store = FakeNativeStore(
        collections={PHYSICAL: [row]}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL)
    )
    seen = []

    class Withdraw:
        def score(self, text, documents):
            seen.append((text, documents))
            store.collections[PHYSICAL].clear()
            return [1.0]

    facade = build_retrieval_facade(
        native_store=store, provider_resolver=_resolver(), reranker=Withdraw()
    )
    query = MemoryQuery(
        text="left ring JNR", robot_id="r1", body_id="rh56_left_01", outcome="failure",
        intervention_scope=InterventionScope("grasp", None, "ring", None),
    )
    response = facade.retrieve(query, purpose=RetrievalPurpose.HOW_INTERVENTION)
    assert seen == [(query.text, [row["document"]])]
    assert not response.candidates and not response.allows_history_lookup


def test_intervention_rejects_self_contradictory_facts_before_limit():
    how = RetrievalPurpose.HOW_INTERVENTION
    rows = [_failure_row(key, "rh56_left_01", "ring") for key in ("foreign", "mixed", "ok")]
    rows[0].update(document="right ring joint_not_reached")
    rows[1].update(document="ring joint_not_reached and overcurrent")
    source = InMemoryStructuredStore()
    source.connect()
    for row in rows:
        source.insert("memory_items", row)
    index = FakeNativeStore(
        collections={PHYSICAL: rows}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL)
    )
    for native in (None, index):
        facade = build_retrieval_facade(
            native_store=native, source_store=source, provider_resolver=_resolver(),
        )
        query = MemoryQuery(text="ring joint_not_reached", robot_id="r1", limit=3)
        assert len(facade.retrieve(query).candidates) == 3
        for limit in (3, 1):
            query.limit = limit
            result = facade.retrieve(query, purpose=how)
            assert [c.memory_id for c in result.candidates] == ["ok"]


def test_event_fallback_cannot_ignore_an_instance_conflict():
    from rosclaw.memory.retrieval import QueryTerms

    request = QueryTerms("right middle joint_not_reached")
    for report in (
        "rh56_left_01 right middle joint_not_reached",
        "rh56_right_02 right middle joint_not_reached",
        "rh56_right_01 rh56_left_01 right middle joint_not_reached",
    ):
        assert not request.supports_failure_text(report)
    assert request.supports_failure_text("rh56_right_01 right middle joint_not_reached")


def test_fault_search_does_not_join_devices_to_another_devices_observation():
    cases = (
        ("serial", "CH340 EIO", "CH340 EIO -110", "CH340 EBUSY；FTDI EIO"),
        ("camera", "D405 -17.0℃", "D405 温度 -17.0°C", "D405 12℃，D455-2 -17.0°C"),
        ("suffix", "D455-2 ENOSPC", "D455-2 ENOSPC", "D455-2 connected, D455 ENOSPC"),
        ("title", "FTDI EIO", "FTDI EIO", "CH340 EIO"),
    )
    for case, text, direct, other in cases:
        rows = []
        for key, report in (("mixed", other), ("bound", direct)):
            row = _failure_row(key, "test-device")
            row.update(title="FTDI" if case == "title" else "log", document=report, failure_type=None)
            rows.append(row)
        source = InMemoryStructuredStore()
        source.connect()
        for row in rows:
            source.insert("memory_items", row)
        native = FakeNativeStore(
            collections={PHYSICAL: rows}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL)
        )
        for facade in (
            build_retrieval_facade(source_store=source),
            build_retrieval_facade(native_store=native, provider_resolver=_resolver()),
        ):
            query = MemoryQuery(text=text, robot_id="r1", outcome="failure", require_term_match=True)
            assert len(facade.retrieve(query).candidates) == 2
            for purpose in (RetrievalPurpose.KNOW_REASONING, RetrievalPurpose.HOW_INTERVENTION):
                result = facade.retrieve(query, purpose=purpose)
                assert [c.memory_id for c in result.candidates] == ["bound"], (case, purpose)


def test_event_tags_cannot_supply_missing_device_fault_or_measurement():
    from rosclaw.memory.interface import MemoryInterface

    for detail, tags in (
        ("CH340 EBUSY, FTDI EIO", []),
        ("CH340", ["EIO"]),
        ("EIO", ["CH340"]),
        ("CH340 EIO", ["FTDI"]),
        ("CH340 EIO", ["false alarm"]),
        ("CH340 EIO -110", ["mA"]),
    ):
        memory = MemoryInterface.in_memory("r1")
        memory._client.connect()
        memory.store_experience(
            "mixed", "failure", "serial", outcome="failure", error_details=detail, tags=tags,
            metadata={"recovery_hint": "must not be used"},
        )
        text = "CH340 EIO -110 mA" if tags == ["mA"] else "CH340 EIO"
        assert memory.find_analogy(text) is None, (detail, tags)
