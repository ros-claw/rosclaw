"""Invalidations during retrieval with and without a ranking worker."""

import pytest

from rosclaw.memory.retrieval import MemoryQuery
from rosclaw.memory.runtime_retrieval import MODE_ABSTAIN, build_retrieval_facade
from rosclaw.memory.seekdb_client import InMemoryStructuredStore
from tests.embedding.test_embedding_providers import FAKE_PROFILE, FakeProvider
from tests.memory.v2.runtime_retrieval.test_facade import PHYSICAL, _failure_row, _resolver
from tests.memory.v2.runtime_retrieval.test_resolvers import (
    FakeNativeStore,
    _pointer_and_build_rows,
)


def _index():
    rows = [dict(_failure_row(key, "rh56_left_01", "middle"), task_id="a") for key in ("keep", "drop")]
    store = FakeNativeStore(
        collections={PHYSICAL: rows}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL)
    )
    return store, rows


@pytest.mark.parametrize("bm25", [False, True])
@pytest.mark.parametrize("change", ["deleted", "withdrawn", "retasked", "revised", "expired", "error"])
def test_rerank_never_publishes_stale_evidence(change, bm25):
    store, rows = _index()
    source = InMemoryStructuredStore()
    source.connect()
    for row in rows:
        source.insert("memory_items", row)

    class Worker:
        def score(self, text, documents):
            assert len(documents) == 2
            if change == "deleted":
                source.delete("memory_items", "drop")
            else:
                delta = {
                    "withdrawn": {"status": "superseded"},
                    "retasked": {"task_id": "b"},
                    "revised": {"document": "replacement"},
                    "expired": {"expires_at": 1},
                    "error": {"status": "superseded"},
                }[change]
                source.update("memory_items", "drop", delta)
            if change == "error":
                raise RuntimeError("private document")
            return [0.1, 0.9]

    response = build_retrieval_facade(
        native_store=store, source_store=source, reranker=Worker(),
        provider_resolver=_resolver(FakeProvider(FAKE_PROFILE, fail=bm25)),
    ).retrieve(MemoryQuery(text="middle failure", task_id="a", limit=2))
    assert [(hit.memory_id, hit.fusion_rank) for hit in response.candidates] == [("keep", 1)]
    assert response.reranker_applied == (change != "error")
    assert response.attempts[-1].reason == "candidate_invalidated"
    assert len(store.fulltext_calls) + len(store.hybrid_calls) == 1


@pytest.mark.parametrize("bm25", [False, True])
@pytest.mark.parametrize("field", ["active_activated_at", "model_revision"])
def test_index_change_while_serving_cannot_attest_old_hits(field, bm25):
    store, _ = _index()

    class Worker:
        def score(self, text, documents):
            if field == "active_activated_at":
                store.registry_rows[1][field] += 1
            else:
                store.registry_rows[0][field] = "next"
            return [1.0] * len(documents)

    response = build_retrieval_facade(
        native_store=store, reranker=Worker(),
        provider_resolver=_resolver(FakeProvider(FAKE_PROFILE, fail=bm25)),
    ).retrieve(MemoryQuery(text="middle"))
    assert not response.candidates
    assert response.retrieval_mode == MODE_ABSTAIN
    assert any(a.reason == "active_index_changed" for a in response.attempts)


def test_no_reranker_also_detects_activation(monkeypatch):
    store, _ = _index()
    search = store.hybrid_search

    def activate(*args, **kwargs):
        result = search(*args, **kwargs)
        store.registry_rows[1]["active_activated_at"] += 1
        return result

    monkeypatch.setattr(store, "hybrid_search", activate)
    response = build_retrieval_facade(native_store=store, provider_resolver=_resolver()).retrieve(
        MemoryQuery(text="middle")
    )
    assert response.retrieval_mode == MODE_ABSTAIN
    assert not response.candidates


def test_unchanged_record_can_expire_during_rerank(monkeypatch):
    import time

    store, rows = _index()
    deadline = time.time() + 60
    rows[1]["expires_at"] = deadline

    class Worker:
        def score(self, text, documents):
            monkeypatch.setattr(time, "time", lambda: deadline)
            return [1.0] * len(documents)

    response = build_retrieval_facade(
        native_store=store, reranker=Worker(), provider_resolver=_resolver(),
    ).retrieve(MemoryQuery(text="middle"))
    assert [c.memory_id for c in response.candidates] == ["keep"]
    assert response.attempts[-1].reason == "candidate_invalidated"


@pytest.mark.parametrize("path", ["context", "analogy", "symptom"])
@pytest.mark.parametrize("when", ["before", "during", "denied"])
def test_legacy_history_does_not_resurrect_rejected_candidates(path, when, monkeypatch):
    from rosclaw.knowledge.legacy.interface import KnowledgeInterface
    from rosclaw.memory.interface import MemoryInterface

    store, rows = _index()
    source = InMemoryStructuredStore()
    source.connect()
    for row in rows:
        source.insert("memory_items", row)

    def withdraw():
        for row in rows:
            source.update("memory_items", row["id"], {"status": "superseded"})

    class Worker:
        def score(self, text, documents):
            withdraw()
            return [1.0] * len(documents)

    facade = build_retrieval_facade(
        native_store=store, source_store=source, reranker=Worker(), provider_resolver=_resolver(),
    )
    if when == "before":
        withdraw()
    elif when == "denied":
        def deny(*args, **kwargs):
            raise PermissionError("private source")

        monkeypatch.setattr(source, "read_memory_items", deny)
        monkeypatch.setattr(source, "query", deny)
    memory = MemoryInterface.in_memory("r1", retrieval_facade=facade)
    memory._client.connect()
    memory.store_experience(
        event_id="drop", event_type="failure", instruction="middle failure", outcome="failure",
        error_details="middle failure", tags=["middle"], metadata={"recovery_hint": "obsolete"},
    )
    if path == "context":
        assert memory.find_similar_experiences("middle failure") == []
    elif path == "analogy":
        assert memory.find_analogy("middle failure") is None
    else:
        know = KnowledgeInterface(robot_id="r1", memory_interface=memory)

        def unexpected(*args, **kwargs):
            pytest.fail("retry would weaken KNOW scope")

        monkeypatch.setattr(memory, "find_similar_experiences", unexpected)
        assert know._vector_match_symptom("middle failure") is None


def test_failed_final_read_does_not_expand_into_lexical_search(monkeypatch, caplog):
    store, rows = _index()
    source = InMemoryStructuredStore()
    source.connect()
    for row in rows:
        source.insert("memory_items", row)

    def deny(ids):
        raise PermissionError("private document")

    class Worker:
        def score(self, text, documents):
            monkeypatch.setattr(source, "read_memory_items", deny)
            return [0.8] * len(documents)

    response = build_retrieval_facade(
        native_store=store, source_store=source, reranker=Worker(), provider_resolver=_resolver(),
    ).retrieve(MemoryQuery(text="middle"))
    assert response.retrieval_mode == MODE_ABSTAIN
    assert not response.candidates
    assert response.attempts[-1].reason == "candidate_recheck_failed"
    assert "private document" not in repr(response.to_dict()) + caplog.text


def test_intervention_withdrawn_during_reranking_blocks_legacy_analogy():
    from rosclaw.memory.interface import MemoryInterface

    store, rows = _index()
    source = InMemoryStructuredStore()
    source.connect()
    for row in rows:
        source.insert("memory_items", row)
    scored = []

    class Worker:
        def score(self, text, documents):
            scored.extend(documents)
            for row in rows:
                source.update("memory_items", row["id"], {"status": "superseded"})
            return [1.0] * len(documents)

    facade = build_retrieval_facade(
        native_store=store, source_store=source, reranker=Worker(), provider_resolver=_resolver(),
    )
    memory = MemoryInterface.in_memory("r1", retrieval_facade=facade)
    memory._client.connect()
    memory.store_experience(
        event_id="old", event_type="failure", instruction="middle joint_not_reached",
        outcome="failure", error_details="middle joint_not_reached",
        metadata={"recovery_hint": "obsolete"},
    )
    assert memory.find_analogy("middle joint_not_reached") is None
    assert len(scored) == len(rows)


@pytest.mark.parametrize("mode", ["hybrid", "bm25", "lexical", "legacy"])
@pytest.mark.parametrize("change", ["control", "task", "source", "evidence", "calibration"])
def test_no_worker_rechecks_provenance_after_scoring(monkeypatch, mode, change):
    from rosclaw.memory.repository import MemoryRepository
    from rosclaw.memory.retrieval import MemoryRetriever, QueryTerms

    store, rows = _index()
    source = InMemoryStructuredStore()
    source.connect()
    for row in rows:
        source.insert("memory_items", row)
    updates = {
        "task": {"task_id": "b"},
        "source": {"metadata": '{"locator":"other"}'},
        "evidence": {"evidence_refs": '["evt_2"]'},
        "calibration": {"metadata": '{"calibration":"v2"}'},
    }
    original = QueryTerms.rank
    calls = []

    def rank_then_change(*args, **kwargs):
        results = original(*args, **kwargs)
        calls.append(len(results))
        if change != "control":
            source.update("memory_items", "drop", updates[change])
        return results

    monkeypatch.setattr(QueryTerms, "rank", rank_then_change)
    query = MemoryQuery(text="middle failure", task_id="a", limit=2)
    if mode == "legacy":
        hits = MemoryRetriever(MemoryRepository(source)).retrieve(query)
    else:
        facade = build_retrieval_facade(
            native_store=None if mode == "lexical" else store, source_store=source,
            provider_resolver=_resolver(FakeProvider(FAKE_PROFILE, fail=mode == "bm25")),
        )
        response = facade.retrieve(query)
        hits = response.candidates
        if change != "control":
            assert response.attempts[-1].reason == "candidate_invalidated"
            assert hits[0].fusion_rank == 1
    assert calls == [2]
    assert sorted(hit.memory_id for hit in hits) == (["drop", "keep"] if change == "control" else ["keep"])


def test_denied_lexical_recheck_cannot_reopen_history(monkeypatch, caplog):
    source = InMemoryStructuredStore()
    source.connect()
    source.insert("memory_items", _failure_row("drop", "rh56_left_01", "middle"))

    def deny(ids):
        raise PermissionError("private document")

    monkeypatch.setattr(source, "read_memory_items", deny)
    response = build_retrieval_facade(source_store=source).retrieve(MemoryQuery(text="middle"))
    assert response.retrieval_mode == MODE_ABSTAIN
    assert not response.candidates and not response.allows_history_lookup
    assert "private document" not in repr(response.to_dict()) + caplog.text


@pytest.mark.parametrize("mode", ["lexical", "hybrid"])
@pytest.mark.parametrize("change", ["same", "reordered", "metadata", "evidence", "type"])
def test_nested_provenance_is_pinned_during_scoring(monkeypatch, mode, change):
    from rosclaw.memory.retrieval import QueryTerms

    store, rows = _index()
    source = InMemoryStructuredStore()
    source.connect()
    metadata = {"version": 1, "calibration": {"revision": "c1"}}
    evidence = ["evt_1"]
    rows[1].update(metadata=metadata, evidence_refs=evidence)
    for row in rows:
        source.insert("memory_items", row)
    rank = QueryTerms.rank

    def change_after_rank(*args, **kwargs):
        hits = rank(*args, **kwargs)
        if change == "metadata":
            metadata["calibration"]["revision"] = "c2"
        elif change == "evidence":
            evidence.append("evt_2")
        elif change == "type":
            metadata["version"] = True
        elif change == "reordered":
            metadata["version"] = metadata.pop("version")
        return hits

    monkeypatch.setattr(QueryTerms, "rank", change_after_rank)
    response = build_retrieval_facade(
        native_store=store if mode == "hybrid" else None,
        source_store=source, provider_resolver=_resolver(),
    ).retrieve(MemoryQuery(text="middle", task_id="a", limit=2))
    expected = ["drop", "keep"] if change in {"same", "reordered"} else ["keep"]
    assert sorted(hit.memory_id for hit in response.candidates) == expected
    if len(expected) == 1:
        assert response.attempts[-1].reason == "candidate_invalidated"
