"""A malformed explicit scope must never turn into a broader memory search."""
import pytest

from rosclaw.memory.models import MemoryItem
from rosclaw.memory.repository import MemoryRepository
from rosclaw.memory.retrieval import MemoryQuery, MemoryRetriever
from rosclaw.memory.runtime_retrieval import MODE_ABSTAIN, RetrievalPurpose, build_retrieval_facade
from rosclaw.memory.seekdb_client import InMemoryStructuredStore
from tests.memory.v2.runtime_retrieval.test_facade import PHYSICAL, _failure_row, _resolver
from tests.memory.v2.runtime_retrieval.test_resolvers import (
    FakeNativeStore,
    _pointer_and_build_rows,
)


def _stores():
    rows = [
        dict(_failure_row(key, "rh56_right_01", "middle"), site_id=site, tenant_id="tenant",
             project_id="project", task_id="pick", skill_id="grasp")
        for key, site in (("first", "Lab"), ("second", "lab"))
    ]
    native = FakeNativeStore(
        collections={PHYSICAL: rows}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    source = InMemoryStructuredStore()
    source.connect()
    for row in rows:
        source.insert("memory_items", row)
    return source, native, rows


@pytest.mark.parametrize("key", [
    "tenant_id", "project_id", "site_id", "robot_id", "task_id", "body_id", "skill_id", "outcome",
])
@pytest.mark.parametrize("value", ["", "  ", False, 0, "Lab ", "\x00"])
def test_explicit_unusable_filter_abstains_before_search(key, value):
    source, native, rows = _stores()
    query = MemoryQuery(text="failure", **{key: value})
    for index in (native, None):
        response = build_retrieval_facade(
            native_store=index, source_store=source, provider_resolver=_resolver(),
        ).retrieve(query)
        assert response.retrieval_mode == MODE_ABSTAIN
        assert not response.candidates and not response.allows_history_lookup
        assert response.attempts[0].reason == "invalid_query_scope"
    assert not native.hybrid_calls
    assert MemoryRetriever(MemoryRepository(source)).retrieve(query) == []
    assert not query.accepts(MemoryItem.from_record(rows[0]))
    with pytest.raises(ValueError, match="scope"):
        query.filters()


@pytest.mark.parametrize("purpose", ["how_intervention", "know_reasoning"])
def test_wire_purpose_cannot_downgrade_to_exploratory_policy(purpose):
    source, native, _ = _stores()
    response = build_retrieval_facade(
        native_store=native, source_store=source, provider_resolver=_resolver(),
    ).retrieve(MemoryQuery(text="left hand middle joint_not_reached", site_id="Lab"), purpose=purpose)
    assert not response.candidates
    assert response.purpose is RetrievalPurpose(purpose)
    assert response.to_dict()["purpose"] == purpose
    assert response.reranker_required == (purpose == "how_intervention")
    assert len(native.hybrid_calls) == 1
    assert native.hybrid_calls[0]["filters"]["body_id"] == "rh56_left_01"


def test_unknown_purpose_never_defaults_to_a_looser_policy():
    source, native, _ = _stores()
    facade = build_retrieval_facade(native_store=native, source_store=source)
    with pytest.raises(ValueError):
        facade.retrieve(MemoryQuery(text="failure"), purpose="unsupported-purpose")
    assert not native.hybrid_calls


@pytest.mark.parametrize("active", [True, False])
def test_explicit_case_sensitive_scope_and_unspecified_search_remain_available(active):
    source, native, _ = _stores()
    facade = build_retrieval_facade(
        native_store=native if active else None, source_store=source, provider_resolver=_resolver(),
    )
    query = MemoryQuery(text="failure", site_id=None)
    assert {c.memory_id for c in facade.retrieve(query).candidates} == {"first", "second"}
    query.site_id = "Lab"
    assert [c.memory_id for c in facade.retrieve(query).candidates] == ["first"]


def test_filter_and_purpose_are_pinned_through_a_slow_provider():
    source, native, _ = _stores()
    query = MemoryQuery(text="failure", site_id="Lab", memory_types=["failure"])
    select = native.hybrid_search

    def update_query(*args, **kwargs):
        query.site_id = "lab"
        query.memory_types.clear()
        return select(*args, **kwargs)

    native.hybrid_search = update_query
    result = build_retrieval_facade(
        native_store=native, source_store=source, provider_resolver=_resolver(),
    ).retrieve(query)
    assert query.site_id == "lab"
    assert [c.memory_id for c in result.candidates] == ["first"]


@pytest.mark.parametrize("types", [None, "failure", [""], ["failure", "  "], False])
def test_bad_memory_type_filter_never_widens_into_all_types(types):
    source, native, _ = _stores()
    result = build_retrieval_facade(native_store=native, source_store=source).retrieve(
        MemoryQuery(text="failure", memory_types=types)
    )
    assert result.retrieval_mode == MODE_ABSTAIN
    assert not native.hybrid_calls and not result.allows_history_lookup


@pytest.mark.parametrize("field", [
    "task_id", "skill_id", "joint_name", "gesture_name", "failure_type", "policy_id"
])
def test_invalid_intervention_selector_never_reaches_a_backend(field):
    from rosclaw.memory.retrieval import InterventionScope

    source, native, _ = _stores()
    params = dict.fromkeys(("task_id", "skill_id", "joint_name", "gesture_name"))
    params[field] = ""
    result = build_retrieval_facade(native_store=native, source_store=source).retrieve(
        MemoryQuery(text="failure", intervention_scope=InterventionScope(**params)),
        purpose="how_intervention",
    )
    assert result.retrieval_mode == MODE_ABSTAIN and result.reranker_required
    assert not native.hybrid_calls and not result.allows_history_lookup


@pytest.mark.parametrize("bad", [
    {"time_range": []}, {"time_range": (1, float("inf"))}, {"time_range": (1, 0)},
    {"time_range": (False, 10)}, {"minimum_confidence": float("nan")},
    {"minimum_confidence": -0.1}, {"minimum_confidence": True},
    {"safety_filter": 0}, {"require_term_match": None}, {"limit": True},
    {"limit": "2"}, {"limit": 1.5}, {"time_range": (0, 10**1024)},
])
def test_invalid_window_abstains_before_any_search(bad):
    source, native, _ = _stores()
    query = MemoryQuery(text="failure", **bad)
    report = build_retrieval_facade(native_store=native, source_store=source).retrieve(query)
    assert report.retrieval_mode == MODE_ABSTAIN
    assert not native.hybrid_calls and not report.allows_history_lookup
    assert MemoryRetriever(MemoryRepository(source)).retrieve(query) == []


def test_retrieval_policy_normalizes_wire_names_before_comparison():
    from rosclaw.memory.runtime_retrieval.result import policy_for

    for purpose in RetrievalPurpose:
        assert policy_for(purpose.value) == policy_for(purpose)
    with pytest.raises(ValueError):
        policy_for("typo")


def test_absent_observation_time_and_confidence_cannot_be_imputed_on_read():
    import time

    from rosclaw.memory.models import MemoryEvidence

    row = _failure_row("unmeasured", "rh56_right_01")
    for field in ("event_time", "confidence"):
        del row[field]
    unknown = MemoryItem.from_record(row)
    for mem in (unknown, MemoryItem.from_record(unknown.to_record())):
        assert mem.event_time is None and mem.confidence is None
        assert MemoryQuery().accepts(mem)
        assert not MemoryQuery(time_range=(0, time.time() + 100)).accepts(mem)
        assert not MemoryQuery(minimum_confidence=0.1).accepts(mem)
    assert MemoryEvidence.from_record({"memory_id": "no-measurement"}).confidence is None
    zero = MemoryItem.from_record({**row, "event_time": 0, "confidence": 0})
    assert MemoryQuery(time_range=(0, 0)).accepts(zero)
    source = InMemoryStructuredStore()
    source.connect()
    source.insert("memory_items", row)
    retriever = MemoryRetriever(MemoryRepository(source))
    [item] = retriever.retrieve(MemoryQuery())
    assert item.explanation["age_days"] is None
    assert item.temporal_score == 0
    assert retriever.retrieve(MemoryQuery(minimum_confidence=0.1)) == []


@pytest.mark.parametrize("field", ["event_time", "confidence", "expires_at"])
@pytest.mark.parametrize("value", [True, float("inf"), float("-inf"), float("nan")])
def test_invalid_observation_number_cannot_grant_a_validity_window(field, value):
    row = {**_failure_row("bad", "rh56_right_01"), field: value}
    with pytest.raises(ValueError):
        MemoryItem.from_record(row)


def test_consolidation_cannot_pick_an_undated_successor_over_a_dated_record():
    from rosclaw.memory.consolidate import MemoryConsolidator

    source = InMemoryStructuredStore()
    source.connect()
    base = _failure_row("dated", "rh56_right_01")
    for key, stamp in [("dated", 0), ("undated", None)]:
        source.insert("memory_items", {**base, "id": key, "event_time": stamp})
    repo = MemoryRepository(source)
    result = MemoryConsolidator(repo).consolidate()
    assert not result.duplicates_marked
    assert repo.get("dated").status == repo.get("undated").status == "active"
    assert repo.get("undated").event_time is None
    assert repo.get("dated").event_time == 0
