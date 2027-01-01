"""Tests for Memory 2.0 retrieval and index lifecycle (PR-MEM-2)."""

from __future__ import annotations

import time

import pytest

from rosclaw.memory.models import MemoryItem
from rosclaw.memory.repository import MemoryRepository
from rosclaw.memory.retrieval import MemoryQuery, MemoryRetriever
from rosclaw.memory.seekdb_client import InMemoryKnowledgeStore


@pytest.fixture
def repo() -> MemoryRepository:
    client = InMemoryKnowledgeStore()
    client.connect()
    return MemoryRepository(client)


def _store_samples(repo: MemoryRepository) -> dict[str, str]:
    samples = [
        MemoryItem(
            memory_type="failure",
            robot_id="rh56_rps_robot",
            body_id="rh56_right",
            task_id="rh56_rps",
            title="right scissors failed: joint_not_reached",
            document="剪刀手势食指不到位，温度 42°C。",
            evidence_refs=["evt_1", "evt_2", "evt_3"],
            outcome="failure",
            confidence=0.9,
            event_time=time.time(),
        ),
        MemoryItem(
            memory_type="failure",
            robot_id="rh56_rps_robot",
            body_id="rh56_left",
            task_id="rh56_rps",
            title="left rock failed: serial timeout",
            document="CH340 串口超时 USB_TIMEOUT，EIO。",
            evidence_refs=["evt_4"],
            outcome="failure",
            confidence=0.8,
            event_time=time.time() - 10 * 86400,
        ),
        MemoryItem(
            memory_type="body",
            robot_id="rh56_rps_robot",
            body_id="rh56_right",
            task_id="rh56_rps",
            title="right hand thermal drift 36→42°C",
            document="右手连续运行 60 分钟温度上升。",
            evidence_refs=["evt_5", "evt_6"],
            confidence=0.85,
            event_time=time.time(),
        ),
        MemoryItem(
            memory_type="failure",
            robot_id="other_robot",
            body_id="other_body",
            task_id="painting",
            title="brush motor overcurrent",
            document="finger overcurrent on brush motor.",
            evidence_refs=["evt_7"],
            outcome="failure",
            event_time=time.time(),
        ),
    ]
    return {item.title: repo.store(item) for item in samples}


def test_cross_robot_isolation(repo: MemoryRepository) -> None:
    _store_samples(repo)
    retriever = MemoryRetriever(repo)
    results = retriever.retrieve(MemoryQuery(text="overcurrent 过流", robot_id="rh56_rps_robot"))
    assert results
    assert all(r.memory.robot_id == "rh56_rps_robot" for r in results)


def test_cross_tenant_isolation(repo: MemoryRepository) -> None:
    for tenant in ("alpha", "beta"):
        repo.store(
            MemoryItem(
                memory_type="failure",
                tenant_id=tenant,
                robot_id="shared_robot",
                title=f"{tenant} motor failure",
                document="motor overcurrent",
                evidence_refs=[f"evt_{tenant}"],
            )
        )
    retriever = MemoryRetriever(repo)
    results = retriever.retrieve(
        MemoryQuery(text="motor overcurrent", tenant_id="alpha", robot_id="shared_robot")
    )
    assert results
    assert {result.memory.tenant_id for result in results} == {"alpha"}


def test_lexical_chinese_english_recall(repo: MemoryRepository) -> None:
    ids = _store_samples(repo)
    retriever = MemoryRetriever(repo)
    zh = retriever.retrieve(MemoryQuery(text="剪刀 食指 不到位", robot_id="rh56_rps_robot"))
    assert zh and zh[0].memory_id == ids["right scissors failed: joint_not_reached"]
    en = retriever.retrieve(MemoryQuery(text="serial timeout EIO", robot_id="rh56_rps_robot"))
    assert en and en[0].memory_id == ids["left rock failed: serial timeout"]


def test_metadata_filters(repo: MemoryRepository) -> None:
    _store_samples(repo)
    retriever = MemoryRetriever(repo)
    results = retriever.retrieve(
        MemoryQuery(text="thermal", memory_types=["body"], body_id="rh56_right")
    )
    assert results
    assert all(r.memory.memory_type == "body" for r in results)
    assert all(r.memory.body_id == "rh56_right" for r in results)


def test_scores_are_explained(repo: MemoryRepository) -> None:
    ids = _store_samples(repo)
    retriever = MemoryRetriever(repo)
    results = retriever.retrieve(MemoryQuery(text="剪刀", robot_id="rh56_rps_robot"))
    top = results[0]
    assert top.score_type in {"lexical", "vector", "lexical+vector", "metadata"}
    explanation = top.explanation
    assert "fusion_weights" in explanation
    assert (
        abs(
            sum(
                explanation["fusion_weights"][k] * explanation["score_parts"][k]
                for k in explanation["fusion_weights"]
            )
            - top.fusion_score
        )
        < 1e-9
    )
    # memory explain API
    detail = retriever.explain(
        ids["right scissors failed: joint_not_reached"],
        MemoryQuery(text="剪刀", robot_id="rh56_rps_robot"),
    )
    assert detail["memory_id"] == ids["right scissors failed: joint_not_reached"]


def test_expired_memory_excluded(repo: MemoryRepository) -> None:
    repo.store(
        MemoryItem(
            memory_type="episodic",
            robot_id="rh56_rps_robot",
            title="expired note",
            document="should not appear",
            evidence_refs=["e1"],
            expires_at=time.time() - 1,
        )
    )
    retriever = MemoryRetriever(repo)
    results = retriever.retrieve(MemoryQuery(text="expired note", robot_id="rh56_rps_robot"))
    assert all(r.memory.title != "expired note" for r in results)


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


def test_retrieval_tie_break_prefers_more_specific_document() -> None:
    """MEM-02 acceptance regression: a saturated fusion cap must not rank the
    wrong joint first — the uncapped lexical score breaks same-batch ties."""
    from rosclaw.memory.models import MemoryItem
    from rosclaw.memory.repository import MemoryRepository
    from rosclaw.memory.retrieval import MemoryQuery, MemoryRetriever

    client = InMemoryKnowledgeStore()
    client.connect()
    repo = MemoryRepository(client)
    repo.store(
        MemoryItem(
            memory_type="failure",
            robot_id="r1",
            body_id="rh56_left_01",
            title="左手拇指旋转不到位 thumb_rot joint_not_reached",
            document="thumb_rot evidence",
            tags=["thumb_rot"],
            evidence_refs=["e1"],
        )
    )
    repo.store(
        MemoryItem(
            memory_type="failure",
            robot_id="r1",
            body_id="rh56_left_01",
            title="左手中指不到位 middle joint_not_reached",
            document="middle evidence",
            tags=["middle"],
            evidence_refs=["e2"],
        )
    )
    hits = MemoryRetriever(repo).retrieve(
        MemoryQuery(text="左手中指不到位", body_id="rh56_left_01", limit=2)
    )
    assert hits[0].memory.tags == ["middle"]
    assert hits[1].memory.tags == ["thumb_rot"]
    client.disconnect()


def test_explanation_is_per_result_and_only_requested_hit_is_explained(repo, monkeypatch):
    _store_samples(repo)
    retriever = MemoryRetriever(repo)
    query = MemoryQuery(text="左手 middle joint_not_reached")
    results = retriever.retrieve(query)
    first, second = results[:2]
    first.explanation["exact_terms"]["joints"].clear()
    first.explanation["query_tokens"].clear()
    assert second.explanation["exact_terms"]["joints"] == ["middle"]
    assert second.explanation["query_tokens"]
    explained = []
    original = retriever._explain

    def record(item, *args):
        explained.append(item.memory_id)
        return original(item, *args)

    monkeypatch.setattr(retriever, "_explain", record)
    assert retriever.explain(second.memory_id, query)["rank"] == second.rank
    assert explained == [second.memory_id]


def test_rare_observation_beats_common_background_in_same_scope(repo):
    for i, text in enumerate(
        [
            "motor driver status",
            "motor driver normal",
            "motor driver idle",
            "motor driver stopped",
            "encoder slip",
        ]
    ):
        repo.store(
            MemoryItem(
                memory_type="episodic",
                robot_id="lab",
                memory_id=f"m{i}",
                title="",
                document=text,
                event_time=1.0,
                evidence_refs=[f"event-{i}"],
            )
        )
    retriever = MemoryRetriever(repo)
    q = MemoryQuery(text="motor driver encoder slip", robot_id="lab")
    before = retriever.retrieve(q)
    assert before[0].memory_id == "m4"
    for i in range(8):
        repo.store(
            MemoryItem(
                memory_type="episodic",
                robot_id="private",
                memory_id=f"other{i}",
                title="",
                document=f"encoder slip {i}",
                event_time=1.0,
                evidence_refs=[f"event-{i}"],
            )
        )
    assert [(r.memory_id, r.lexical_score) for r in before] == [
        (r.memory_id, r.lexical_score) for r in retriever.retrieve(q)
    ]


def test_single_term_translation_has_no_frequency_penalty():
    from rosclaw.memory.retrieval import QueryTerms, lexical_overlap

    query = MemoryQuery(text="失败")
    terms = QueryTerms(query.text)
    items = [
        MemoryItem(memory_type="episodic", robot_id="lab", title="", document=text)
        for text in ("失败", "failure", "failed", "failed again")
    ]
    for _, parts, item in terms.rank(iter(items), query):
        assert parts["lexical_raw"] == lexical_overlap(terms.tokens, item.title, item.document)


def test_native_shortlist_does_not_reestimate_document_frequency():
    from rosclaw.memory.retrieval import QueryTerms
    from rosclaw.memory.runtime_retrieval.active_resolver import ActiveIndexDescriptor
    from rosclaw.memory.runtime_retrieval.native_retriever import ranked_candidates
    from rosclaw.memory.runtime_retrieval.result import RetrievalPurpose, policy_for

    query = MemoryQuery(text="motor driver encoder slip", robot_id="lab")
    items = [
        MemoryItem(
            memory_type="episodic", robot_id="lab", memory_id=str(i),
            title="", document=text, event_time=1.0,
        )
        for i, text in enumerate(
            ["motor driver normal", "motor driver status", "motor driver idle",
             "motor driver stopped", "encoder slip"]
        )
    ]
    index = ActiveIndexDescriptor(
        "memory", "generation", "profile", "model", "1", 32, "standard", True, "cosine", 1.0
    )
    policy = policy_for(RetrievalPurpose.HUMAN_SEARCH)
    terms = QueryTerms(query.text)
    native = ranked_candidates(items, query, terms, policy, semantics="native", descriptor=index)
    assert native[0].memory_id == "0"
    source = ranked_candidates(items, query, terms, policy, semantics="source")
    assert source[0].memory_id == "4"


def test_explicit_term_filter_keeps_scoped_translations(repo):
    for robot in ("private", "lab"):
        repo.store(MemoryItem(
            memory_type="episodic", robot_id=robot, title="camera",
            document="no frames", evidence_refs=["observation"],
        ))
    retriever = MemoryRetriever(repo)
    assert not retriever.retrieve(MemoryQuery(text="weather", require_term_match=True))
    query = MemoryQuery(text="相机", robot_id="lab", require_term_match=True)
    assert [hit.memory.robot_id for hit in retriever.retrieve(query)] == ["lab"]


def test_strict_fault_lookup_requires_codes_and_named_device_together(repo):
    for key, title, text in [
        ("match", "CH340 串口", "故障EIO，USB_TIMEOUT -110"),
        ("partial", "CH340 串口", "NOT_EIO USB_TIMEOUT_EXTRA -1100"),
        ("other", "FTDI 串口", "EIO USB_TIMEOUT -110"),
        ("missing", "CH340 串口", "EIO -110"),
    ]:
        repo.store(MemoryItem(
            memory_id=key, memory_type="failure", robot_id="lab", title=title,
            document=text, evidence_refs=["observation"],
        ))
    retriever = MemoryRetriever(repo)

    def hits(text):
        query = MemoryQuery(text=text, require_term_match=True)
        return {hit.memory_id for hit in retriever.retrieve(query)}

    assert hits("CH340 串口 EIO USB_TIMEOUT -110") == {"match"}
    assert hits("ch340 usb_timeout") == {"match"}
    assert hits("CH340 EIO") == {"match", "missing"}
    assert hits("CH340 -110") == {"match", "missing"}
    assert not hits("CH340 -111")
    assert not hits("CH340 ENOSPC")
    assert hits("FTDI -110") == {"other"}
    assert hits("EIO") == {"match", "other", "missing"}
    assert retriever.retrieve(MemoryQuery(text="CH340 ENOSPC"))


def test_long_observation_ranks_repeated_signal_over_incidental_mention():
    from rosclaw.memory.retrieval import QueryTerms

    query = MemoryQuery(text="encoder slip")
    terms = QueryTerms(query.text)
    items = [
        MemoryItem(
            memory_type="episodic", robot_id="lab", title="", memory_id=str(i),
            document="nominal " * 120 + "encoder slip " * count, event_time=1.0,
        )
        for i, count in enumerate((1, 4))
    ]
    ranked = terms.rank(iter(items), query)
    assert ranked[0][2].memory_id == "1"
    assert ranked[0][1]["lexical"] > ranked[1][1]["lexical"]
    assert terms.rank(items, query, preselected=True)[0][2].memory_id == "0"


def test_one_long_unrelated_log_does_not_switch_short_notes_to_length_scoring():
    from rosclaw.memory.retrieval import QueryTerms

    query = MemoryQuery(text="encoder slip")
    items = [
        MemoryItem(
            memory_type="episodic", robot_id="lab", title="", document=text, event_time=1.0,
        )
        for text in ["encoder slip stable", "encoder slip", "nominal " * 500]
    ]
    scores = QueryTerms(query.text).rank(items, query)
    assert scores[0][2] is items[0]
    assert scores[0][1]["lexical_raw"] == scores[1][1]["lexical_raw"] == 1.0


def test_length_weight_is_disclosed_and_does_not_transfer_to_native():
    from rosclaw.memory.retrieval import QueryTerms

    query = MemoryQuery(text="encoder slip")
    terms = QueryTerms(query.text)
    item = MemoryItem(
        memory_type="episodic", robot_id="lab", title="", document="encoder slip " * 40,
    )
    assert terms.rank([item], query)[0][1]["length_weight"] == 0.5
    assert terms.rank([item], query, preselected=True)[0][1]["length_weight"] == 0


@pytest.mark.parametrize("preselected", [False, True])
def test_strict_errno_and_negative_observations_do_not_cross_match(preselected):
    from rosclaw.memory.retrieval import QueryTerms

    items = [
        MemoryItem(
            memory_id=key,
            memory_type="failure",
            robot_id="lab",
            title="CH340",
            document=text,
            evidence_refs=["obs"],
        )
        for key, text in [
            ("errno", "串口错误 -110"),
            ("temp", "温度 -110°C"),
            ("current", "电流 -110 mA"),
            ("other", "电流 -1100 mA"),
            ("decimal", "温度 -110.5 °C"),
            ("both", "EIO -110, 电流 -110mA"),
        ]
    ]

    def hits(text):
        query = MemoryQuery(text=text, require_term_match=True)
        return {
            r.memory_id for _, _, r in QueryTerms(text).rank(items, query, preselected=preselected)
        }

    assert hits("CH340 -110") == {"errno", "both"}
    assert hits("CH340 -110 ℃") == {"temp"}
    assert hits("CH340 -110.5°C") == {"decimal"}
    assert hits("CH340 -110 mA") == {"current", "both"}
    assert hits("CH340 EIO -110 -110mA") == {"both"}
    assert not hits("FTDI -110 mA")
    assert not hits("CH340 -110 V")


@pytest.mark.parametrize("preselected", [True, False])
def test_semantic_lookup_preserves_unit_and_demotes_explicitly_superseded_notes(preselected):
    from rosclaw.memory.retrieval import QueryTerms

    def note(key, title, body):
        return MemoryItem(
            memory_id=key,
            title=title,
            document=body,
            robot_id="arm",
            memory_type="semantic",
            event_time=1700000000,
        )

    rows = [
        note(
            "prior", "motor limit mV", "motor voltage limit 30 mV (superseded by new calibration)"
        ),
        note("different", "motor voltage limit V", "motor voltage limit 30 V"),
        note("active", "motor limit mV", "motor 20mV"),
    ]
    q = MemoryQuery(text="motor voltage limit mV")
    results = QueryTerms(q.text).rank(rows, q, preselected=preselected)
    assert results[0][2].memory_id == "active"
    assert len(results) == 3
    assert next(p for _, p, r in results if r.memory_id == "prior")["historical_note"]
    assert not results[0][1]["historical_note"]


def test_multi_device_comparison_preserves_distinct_named_records(repo):
    for key, title in [
        ("first", "CH340 串口超时"),
        ("second", "FTDI"),
        ("other", "串口超时 adapter serial timeout failure"),
    ]:
        repo.store(
            MemoryItem(
                memory_id=key,
                memory_type="failure",
                robot_id="lab",
                title=title,
                document="串口超时",
                evidence_refs=["obs"],
            )
        )
    query = MemoryQuery(text="CH340 FTDI 串口超时 adapter serial timeout failure", limit=2)
    assert {r.memory_id for r in MemoryRetriever(repo).retrieve(query)} == {"first", "second"}


def test_successful_intervention_remains_eligible_for_recovery_retrieval() -> None:
    from rosclaw.memory.retrieval import QueryTerms

    terms = QueryTerms("grasp slip golden_grasp recovery close fingers fully")
    recovered = MemoryItem(
        memory_type="intervention",
        robot_id="golden_flywheel_bot",
        title="how.recovery.applied (success)",
        document=(
            "Intervention how.recovery.applied executed with outcome success: "
            '{"failure_signature": "grasp slip golden_grasp"}'
        ),
        outcome="success",
        evidence_refs=["evt_recovery"],
    )
    failed_attempt = MemoryItem(
        memory_type="intervention",
        robot_id="golden_flywheel_bot",
        title="how.recovery.applied (failure)",
        document=(
            "Intervention how.recovery.applied executed with outcome failure: "
            '{"failure_signature": "grasp slip golden_grasp"}'
        ),
        outcome="failure",
        evidence_refs=["evt_failed_recovery"],
    )
    unknown = MemoryItem(
        memory_type="intervention",
        robot_id="golden_flywheel_bot",
        title="how.recovery.applied (unknown)",
        document=(
            "Intervention how.recovery.applied executed with outcome unknown: "
            '{"failure_signature": "grasp slip golden_grasp"}'
        ),
        outcome="unknown",
        evidence_refs=["evt_unknown"],
    )
    successful_failure = MemoryItem(
        memory_type="failure",
        robot_id="golden_flywheel_bot",
        title="sim golden_grasp recovered",
        document="grasp slip golden_grasp",
        outcome="success",
        evidence_refs=["evt_failure"],
    )
    assert terms.supports_intervention(recovered)
    assert terms.supports_intervention(failed_attempt)
    assert not terms.supports_intervention(unknown)
    assert not terms.supports_intervention(successful_failure)


def test_declared_history_excluded_only_from_filtered_search(repo):
    for key, body in (("prior", "旧文档：motor 30mV"), ("current", "motor 20mV")):
        repo.store(MemoryItem(
            memory_id=key, memory_type="semantic", robot_id="arm",
            title="motor limit", document=body, evidence_refs=["report"],
        ))
    retriever = MemoryRetriever(repo)
    assert {r.memory_id for r in retriever.retrieve(MemoryQuery(text="motor"))} == {"prior", "current"}
    query = MemoryQuery(text="motor", safety_filter=True, require_term_match=True)
    assert [r.memory_id for r in retriever.retrieve(query)] == ["current"]
    assert repo.get("prior").status == "active"
