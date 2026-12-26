"""Selective intervention pipeline tests (PR-HOW-3, v4 §13)."""

from __future__ import annotations

from rosclaw.how.selective import (
    InterventionAction,
    SelectiveInterventionPipeline,
    SelectiveRiskLedger,
)
from rosclaw.how.selective.decision import (
    REASON_CONFLICTING_MEMORIES,
    REASON_CONTRAINDICATED,
    REASON_NO_PATCHPROOF,
    REASON_NO_SAME_BODY_MEMORY,
    REASON_NO_SAME_JOINT_MEMORY,
    REASON_PROVIDER_DEGRADED_HIGH_RISK,
    REASON_REGIME_SCORE_LOW,
    REASON_SUGGEST_BAND,
    REASON_VALIDATED_MATCH,
)
from rosclaw.memory.models import MemoryItem
from rosclaw.memory.regime import (
    ApplicabilityEnvelope,
    ApplicabilityStore,
    EnvelopeType,
    RegimeLabel,
    empty_regime,
)
from rosclaw.memory.runtime_retrieval import MODE_ACTIVE_BM25
from rosclaw.memory.runtime_retrieval.result import (
    RetrievalCandidate,
    RetrievalPurpose,
    RetrievalResponse,
)
from rosclaw.memory.seekdb_client import InMemoryKnowledgeStore

T0 = 1_700_000_000.0


def _candidate(
    memory_id: str,
    *,
    body: str = "rh56_right_01",
    joint: str = "middle",
    hint: str = "增加回合间冷却",
    rank: int = 1,
) -> RetrievalCandidate:
    item = MemoryItem(
        memory_id=memory_id,
        memory_type="failure",
        robot_id="r1",
        body_id=body,
        joint_name=joint,
        failure_type="joint_not_reached",
        title=f"{body} {joint} failure",
        document=f"{body} 的 {joint} 未达到目标位置",
        outcome="failure",
        evidence_refs=["evt_1"],
        metadata={"recovery_hint": hint},
    )
    return RetrievalCandidate(
        memory_id=memory_id,
        memory_type="failure",
        vector_rank=None,
        bm25_rank=None,
        fusion_rank=rank,
        rerank_score=None,
        exact_entity_match=True,
        body_match=True,
        joint_match=True,
        failure_type_match=True,
        physical_collection="memory_items__fake__ik__g1",
        embedding_profile_id="fake_8d_v1",
        score_semantics="test",
        item=item,
    )


def _response(
    candidates: list[RetrievalCandidate], *, mode: str = "fake_hybrid"
) -> RetrievalResponse:
    return RetrievalResponse(
        retrieval_mode=mode,
        logical_collection="memory_items",
        physical_collection="memory_items__fake__ik__g1",
        embedding_profile_id="fake_8d_v1",
        purpose=RetrievalPurpose.HOW_INTERVENTION,
        fallback=(mode != "fake_hybrid"),
        fallback_reason=None if mode == "fake_hybrid" else "embedding_provider_unavailable:test",
        candidates=candidates,
    )


class _StubFacade:
    def __init__(self, response: RetrievalResponse) -> None:
        self._response = response
        self.calls: list = []

    def retrieve(self, query, *, purpose):
        self.calls.append((query, purpose))
        return self._response


def _regime(**overrides):
    regime = empty_regime(robot_id="r1", body_id="rh56_right_01", task_id="rh56_rps", now=T0)
    regime.regime_label = RegimeLabel.THERMAL_TRACKING_DEGRADATION.value
    regime.temperature_c = 57.0
    regime.temperature_slope_c_per_min = 0.25
    regime.session_elapsed_sec = 5400.0
    regime.cumulative_action_count = 900
    regime.position_error_p95 = 22.0
    regime.recent_failure_rate = 0.12
    regime.recent_invalid_rate = 0.10
    regime.confidence = 0.85
    for key, value in overrides.items():
        setattr(regime, key, value)
    return regime


def _healthy_regime():
    return _regime(
        regime_label=RegimeLabel.COLD_HEALTHY.value,
        temperature_c=49.0,
        temperature_slope_c_per_min=0.01,
        session_elapsed_sec=600.0,
        cumulative_action_count=80,
        position_error_p95=5.0,
        recent_failure_rate=0.0,
        recent_invalid_rate=0.02,
    )


def _validated_envelope(memory_id: str, **overrides) -> ApplicabilityEnvelope:
    envelope = ApplicabilityEnvelope(
        memory_id=memory_id,
        body_ids=["rh56_right_01"],
        task_ids=["rh56_rps"],
        joints=["middle"],
        temperature_min=55.0,
        temperature_max=60.0,
        temperature_slope_min=0.1,
        temperature_slope_max=0.5,
        elapsed_sec_min=3600.0,
        elapsed_sec_max=7200.0,
        regime_labels=[RegimeLabel.THERMAL_TRACKING_DEGRADATION.value],
        envelope_type=EnvelopeType.VALIDATED.value,
        evidence_count=4,
        success_count=3,
        confidence=0.8,
        required_features=[],
    )
    for key, value in overrides.items():
        setattr(envelope, key, value)
    return envelope


def _pipeline(
    response: RetrievalResponse,
    envelopes: list[ApplicabilityEnvelope],
    *,
    choreography: object | None = None,
) -> tuple[SelectiveInterventionPipeline, ApplicabilityStore]:
    client = InMemoryKnowledgeStore()
    client.connect()
    store = ApplicabilityStore(client)
    for envelope in envelopes:
        store.upsert(envelope)
    pipeline = SelectiveInterventionPipeline(
        _StubFacade(response), store, choreography_validator=choreography
    )
    return pipeline, store


def test_abstain_on_low_applicability() -> None:
    """v4 §13: healthy regime + thermal memory → ABSTAIN (the PR #98 harm)."""
    pipeline, _ = _pipeline(_response([_candidate("mem_slow")]), [_validated_envelope("mem_slow")])
    decision = pipeline.decide("middle joint_not_reached", _healthy_regime())
    assert decision.action is InterventionAction.ABSTAIN
    assert REASON_REGIME_SCORE_LOW in decision.reason_codes
    assert decision.selected_memory_id == "mem_slow"
    assert decision.applicability_score < 0.70
    assert decision.abstention_considered is True


def test_abstain_on_cross_body_only() -> None:
    """v4 §13: only the other body's memories exist → ABSTAIN, never borrow."""
    pipeline, _ = _pipeline(_response([_candidate("mem_left", body="rh56_left_01")]), [])
    decision = pipeline.decide("middle joint_not_reached", _regime(), body_id="rh56_right_01")
    assert decision.action is InterventionAction.ABSTAIN
    assert REASON_NO_SAME_BODY_MEMORY in decision.reason_codes


def test_abstain_on_missing_joint_memory() -> None:
    pipeline, _ = _pipeline(_response([_candidate("mem_thumb", joint="thumb")]), [])
    decision = pipeline.decide("middle joint_not_reached", _regime(), joint_name="middle")
    assert decision.action is InterventionAction.ABSTAIN
    assert REASON_NO_SAME_JOINT_MEMORY in decision.reason_codes


def test_abstain_on_conflicting_memories() -> None:
    """v4 §13: top-1/top-2 close but different suggestions → ABSTAIN."""
    candidates = [
        _candidate("mem_a", hint="增加冷却", rank=1),
        _candidate("mem_b", hint="降低速度", rank=2),
    ]
    # Both applicable with close scores: no regime-label constraint so both
    # match, identical envelopes → identical scores.
    envelopes = [
        _validated_envelope("mem_a", regime_labels=[], envelope_id="env_a"),
        _validated_envelope("mem_b", regime_labels=[], envelope_id="env_b"),
    ]
    pipeline, _ = _pipeline(_response(candidates), envelopes)
    decision = pipeline.decide("middle joint_not_reached", _regime())
    assert decision.action is InterventionAction.ABSTAIN
    assert REASON_CONFLICTING_MEMORIES in decision.reason_codes


def test_apply_requires_validated_envelope() -> None:
    """v4 §13: high score without patch-proof evidence → SUGGEST, not APPLY.

    Uses the inconsistent-but-possible state VALIDATED type + zero success
    evidence (e.g. a hand-authored envelope): score reaches the APPLY band
    but the evidence gate downgrades to SUGGEST — never silent APPLY.
    (OBSERVED envelopes top out below the APPLY band by design.)
    """
    premature_validated = _validated_envelope(
        "mem_slow",
        envelope_type=EnvelopeType.VALIDATED.value,
        success_count=0,
        confidence=0.95,
        evidence_count=5,
    )
    pipeline, _ = _pipeline(
        _response([_candidate("mem_slow")]), [premature_validated], choreography=object()
    )
    decision = pipeline.decide("middle joint_not_reached", _regime())
    assert decision.action is InterventionAction.SUGGEST
    assert REASON_NO_PATCHPROOF in decision.reason_codes
    assert decision.suggested_patch is not None
    assert "sandbox_validation_required" not in decision.safety_requirements


def test_apply_with_validated_envelope_and_gates() -> None:
    pipeline, _ = _pipeline(
        _response([_candidate("mem_slow")]),
        [_validated_envelope("mem_slow")],
        choreography=object(),  # validator wired (SAFE-2 provides the real one)
    )
    decision = pipeline.decide("middle joint_not_reached", _regime())
    assert decision.action is InterventionAction.APPLY
    assert REASON_VALIDATED_MATCH in decision.reason_codes
    assert decision.suggested_patch is not None
    assert decision.suggested_patch["description"] == "增加回合间冷却"
    assert decision.safety_requirements == [
        "sandbox_validation_required",
        "choreography_validation_required",
    ]


def test_apply_blocked_when_choreography_unavailable() -> None:
    """v4 §7.3: APPLY without a choreography validator is forbidden."""
    pipeline, _ = _pipeline(
        _response([_candidate("mem_slow")]),
        [_validated_envelope("mem_slow")],
        choreography=None,
    )
    decision = pipeline.decide("middle joint_not_reached", _regime())
    assert decision.action is InterventionAction.ABSTAIN
    assert "choreography_validator_unavailable" in decision.reason_codes


def test_abstain_on_contraindicated_hit() -> None:
    contra = ApplicabilityEnvelope(
        memory_id="mem_slow",
        body_ids=["rh56_right_01"],
        task_ids=["rh56_rps"],
        regime_labels=[RegimeLabel.THERMAL_TRACKING_DEGRADATION.value],
        envelope_type=EnvelopeType.CONTRAINDICATED.value,
        reason="breaks_reveal_timing",
        evidence_refs=["run1"],
    )
    pipeline, _ = _pipeline(
        _response([_candidate("mem_slow")]),
        [_validated_envelope("mem_slow"), contra],
    )
    decision = pipeline.decide("middle joint_not_reached", _regime())
    assert decision.action is InterventionAction.ABSTAIN
    assert REASON_CONTRAINDICATED in decision.reason_codes
    assert decision.estimated_harm == 1.0


def test_apply_disabled_when_provider_degraded() -> None:
    """v4 §7.3: degraded retrieval disables the APPLY rung — validated and
    applicable still SUGGESTs with disclosure, never auto-applies."""
    pipeline, _ = _pipeline(
        _response([_candidate("mem_slow")], mode=MODE_ACTIVE_BM25),
        [_validated_envelope("mem_slow")],
        choreography=object(),
    )
    decision = pipeline.decide("middle joint_not_reached", _regime())
    assert decision.action is InterventionAction.SUGGEST
    assert decision.action is not InterventionAction.APPLY
    assert REASON_PROVIDER_DEGRADED_HIGH_RISK in decision.reason_codes


def test_suggest_band_decision() -> None:
    """Mid-band applicability (no hard rejections, moderate score) → SUGGEST."""
    # OBSERVED type factor with solid evidence/confidence lands in the band.
    envelope = _validated_envelope(
        "mem_slow",
        envelope_type=EnvelopeType.OBSERVED.value,
        confidence=0.85,
        evidence_count=3,
        success_count=2,
    )
    pipeline, _ = _pipeline(_response([_candidate("mem_slow")]), [envelope], choreography=object())
    decision = pipeline.decide("middle joint_not_reached", _regime())
    assert decision.action is InterventionAction.SUGGEST
    assert (
        REASON_SUGGEST_BAND in decision.reason_codes
        or REASON_NO_PATCHPROOF in decision.reason_codes
    )


def test_no_candidates_abstains() -> None:
    pipeline, _ = _pipeline(_response([]), [])
    decision = pipeline.decide("middle joint_not_reached", _regime())
    assert decision.action is InterventionAction.ABSTAIN
    assert "no_retrieval_candidate" in decision.reason_codes


# ---------------------------------------------------------------------------
# SelectiveRiskLedger
# ---------------------------------------------------------------------------


def _decide_n(pipeline, regime, n: int) -> list:
    return [pipeline.decide("middle joint_not_reached", regime) for _ in range(n)]


def test_selective_risk_metrics_and_gate() -> None:
    client = InMemoryKnowledgeStore()
    client.connect()
    ledger = SelectiveRiskLedger(client, domain="FIXTURE")

    from rosclaw.how.selective.decision import SelectiveInterventionDecision, new_decision_id

    def make_decision(action: InterventionAction):
        return SelectiveInterventionDecision(
            decision_id=new_decision_id(),
            action=action,
            failure_signature="f",
            selected_memory_id="mem_x",
            selected_rule_id=None,
            retrieval_confidence=0.9,
            applicability_score=0.9,
            regime_confidence=0.9,
            evidence_confidence=0.9,
            expected_benefit=0.8,
            estimated_harm=0.0,
            uncertainty=0.1,
        )

    # 90 decisions: 80 APPLY + 2 SUGGEST + 8 ABSTAIN.
    ids = []
    for action in (
        [InterventionAction.APPLY] * 80
        + [InterventionAction.SUGGEST] * 2
        + [InterventionAction.ABSTAIN] * 8
    ):
        decision = make_decision(action)
        ledger.record_decision(decision, body_id="rh56_right_01")
        ids.append(decision.decision_id)
    ledger.record_outcome(ids[0], "helpful")

    metrics = ledger.metrics()
    assert metrics["eligible"] == 90
    assert metrics["coverage"] == 80 / 90
    assert metrics["abstention_rate"] == 8 / 90
    assert metrics["apply_count"] == 80
    gate = ledger.gate_report()
    assert gate["wrong_apply_zero"] is True
    # 0/1 judged: the Wilson upper bound is huge — gate honestly fails.
    assert gate["passed"] is False

    # 80 clean applies: the Wilson upper falls below the 5% gate.
    for decision_id in ids[1:80]:
        ledger.record_outcome(decision_id, "helpful")
    gate = ledger.gate_report()
    assert gate["passed"] is True
    assert gate["metrics"]["selective_harm_risk"] == 0.0
    assert gate["metrics"]["helpful_apply_precision"] == 1.0


def test_apply_disabled_when_sqlite_lexical_fallback_serves() -> None:
    """Review finding: the lexical fallback path previously reached APPLY
    with zero vector retrieval — degraded modes disable APPLY (downgrade
    to SUGGEST), they do not silently abstain either."""
    pipeline, _ = _pipeline(
        _response([_candidate("mem_slow")], mode="source_memory_v2_lexical"),
        [_validated_envelope("mem_slow")],
        choreography=object(),
    )
    decision = pipeline.decide("middle joint_not_reached", _regime())
    assert decision.action is InterventionAction.SUGGEST
    assert decision.action is not InterventionAction.APPLY
    assert REASON_PROVIDER_DEGRADED_HIGH_RISK in decision.reason_codes


def test_success_evidence_only_from_matched_envelope() -> None:
    """Review finding: patch-proof evidence was accepted from ANY envelope;
    it must come from the matched VALIDATED envelope itself."""
    weak_validated = _validated_envelope(
        "mem_slow",
        envelope_type=EnvelopeType.VALIDATED.value,
        success_count=0,
        confidence=0.95,
        evidence_count=5,
    )
    unrelated_observed = _validated_envelope(
        "mem_slow",
        envelope_id="env_other",
        envelope_type=EnvelopeType.OBSERVED.value,
        evidence_count=9,
        success_count=9,
        confidence=0.6,
    )
    pipeline, _ = _pipeline(
        _response([_candidate("mem_slow")]),
        [weak_validated, unrelated_observed],
        choreography=object(),
    )
    decision = pipeline.decide("middle joint_not_reached", _regime())
    assert decision.action is InterventionAction.SUGGEST
    assert REASON_NO_PATCHPROOF in decision.reason_codes


def test_intervention_scores_only_the_target_joint_without_mutating_regime():
    regime = _regime()
    pipeline, _ = _pipeline(
        _response([_candidate("thumb", joint="thumb"), _candidate("middle")]),
        [_validated_envelope("thumb", joints=[]), _validated_envelope("middle")],
        choreography=object(),
    )
    result = pipeline.decide("middle joint_not_reached", regime)
    assert result.selected_memory_id == "middle"
    assert result.action is InterventionAction.APPLY
    assert regime.joint_name is None


def test_intervention_cannot_borrow_a_failure_from_another_context():
    for changes in (
        {"tenant_id": "foreign"}, {"project_id": "foreign"}, {"site_id": "foreign"},
        {"robot_id": "foreign"}, {"task_id": "other"}, {"skill_id": "other"},
        {"failure_type": "overcurrent"}, {"evidence_refs": []},
        {"status": "superseded"}, {"memory_id": "substituted"},
    ):
        candidate = _candidate("source")
        for key, value in changes.items():
            setattr(candidate.item, key, value)
        pipeline, _ = _pipeline(
            _response([candidate]), [_validated_envelope("source")], choreography=object()
        )
        result = pipeline.decide("middle joint_not_reached", _regime())
        assert result.action is InterventionAction.ABSTAIN, changes
        assert not result.suggested_patch and not result.selected_memory_id
        assert result.retrieval_confidence == 0


def test_intervention_rejects_conflicting_or_unrelated_failures():
    for signature, changes in (
        ("middle joint_not_reached", {"joint_name": "thumb"}),
        ("left hand middle joint_not_reached", {}),
        ("middle and thumb joint_not_reached", {}),
        ("middle overcurrent", {}),
        ("middle ENOSPC", {}),
        ("quantum entanglement protocol", {}),
        ("", {}),
    ):
        pipeline, _ = _pipeline(
            _response([_candidate("source")]), [_validated_envelope("source")], choreography=object()
        )
        result = pipeline.decide(signature, _regime(**changes))
        assert result.action is InterventionAction.ABSTAIN, signature
        assert result.suggested_patch is None


def test_intervention_cannot_apply_an_empty_or_malformed_patch():
    for extra in ({"recovery_hint": ""}, {"recovery_hint": {"log": "irrelevant"}},
                  {"patch_parameters": "invalid"}):
        candidate = _candidate("source")
        candidate.item.metadata.update(extra)
        pipeline, _ = _pipeline(
            _response([candidate]), [_validated_envelope("source")], choreography=object()
        )
        result = pipeline.decide("middle joint_not_reached", _regime())
        assert result.action is InterventionAction.ABSTAIN, extra
        assert result.suggested_patch is None


def test_intervention_blocks_a_third_conflicting_parameter_set():
    candidates = [_candidate(key) for key in ("a", "b", "c")]
    candidates[-1].item.metadata["patch_parameters"] = {"inter_round_cooldown_sec": 3}
    pipeline, _ = _pipeline(
        _response(candidates),
        [_validated_envelope(c.memory_id) for c in candidates],
        choreography=object(),
    )
    decision = pipeline.decide("middle joint_not_reached", _regime())
    assert decision.action is InterventionAction.ABSTAIN
    assert REASON_CONFLICTING_MEMORIES in decision.reason_codes


def test_degraded_response_cannot_apply_without_a_reason_or_required_reranker():
    for fallback in (True, False):
        response = _response([_candidate("source")])
        response.fallback = fallback
        response.reranker_required = not fallback
        pipeline, _ = _pipeline(response, [_validated_envelope("source")], choreography=object())
        result = pipeline.decide("middle joint_not_reached", _regime())
        assert result.action is InterventionAction.SUGGEST
        assert REASON_PROVIDER_DEGRADED_HIGH_RISK in result.reason_codes


def test_intervention_confidence_and_patch_come_only_from_selected_evidence():
    candidate = _candidate("source")
    candidate.item.metadata["recovery_hint"] = {"hint": "measured cooldown", "notes": "private"}
    candidate.exact_entity_match = False
    pipeline, _ = _pipeline(
        _response([_candidate("foreign", joint="thumb"), candidate]),
        [_validated_envelope("source"),
         _validated_envelope("source", envelope_id="other", task_ids=["foreign"], confidence=1)],
        choreography=object(),
    )
    result = pipeline.decide("middle joint_not_reached", _regime())
    assert result.suggested_patch["description"] == "measured cooldown"
    assert result.retrieval_confidence == 0.8
    assert result.evidence_confidence == 0.8


def test_operating_context_is_filtered_before_reranking_and_limit():
    from rosclaw.memory.runtime_retrieval import build_retrieval_facade
    from tests.memory.v2.runtime_retrieval.test_facade import PHYSICAL, _failure_row, _resolver
    from tests.memory.v2.runtime_retrieval.test_resolvers import (
        FakeNativeStore,
        _pointer_and_build_rows,
    )

    rows = []
    for key, context in [
        ("site", {"site_id": "elsewhere"}), ("task", {"task_id": "other"}),
        ("skill", {"skill_id": "other"}), ("valid", {"task_id": "rh56_rps"}),
    ]:
        row = _failure_row(key, "rh56_right_01", "middle")
        row.update(document=f"middle joint_not_reached {key}", metadata='{"recovery_hint":"cool"}', **context)
        rows.append(row)
    store = FakeNativeStore(
        collections={PHYSICAL: rows}, registry_rows=_pointer_and_build_rows(physical=PHYSICAL),
    )
    scored = []

    class Worker:
        def score(self, text, documents):
            scored.extend(documents)
            return [float(not d.endswith("valid")) for d in documents]

    pipeline, _ = _pipeline(_response([]), [_validated_envelope("valid")], choreography=object())
    pipeline._facade = build_retrieval_facade(
        native_store=store, provider_resolver=_resolver(), reranker=Worker(),
    )
    # The only eligible row describes rock. Its gesture is not evidence
    # of the current hand state, even under an unconstrained envelope.
    suggestion = pipeline.decide("middle joint_not_reached", _regime(), limit=1)
    assert suggestion.action is InterventionAction.SUGGEST
    assert "gesture_name" in suggestion.explanation
    assert scored == ["middle joint_not_reached valid"]
    scored.clear()
    decision = pipeline.decide("middle joint_not_reached", _regime(gesture_name="rock"), limit=1)
    assert scored == ["middle joint_not_reached valid"]
    assert decision.selected_memory_id == "valid"
    assert decision.action is InterventionAction.APPLY


def test_unverified_calibration_is_disclosed_and_cannot_apply():
    pipeline, _ = _pipeline(
        _response([_candidate("source")]),
        [_validated_envelope("source", calibration_hashes=["cal"])],
        choreography=object(),
    )
    result = pipeline.decide("middle joint_not_reached", _regime())
    assert result.action is InterventionAction.SUGGEST
    assert "calibration_hash" in result.explanation
    assert "unverified_identity" in result.reason_codes


def test_constrained_intervention_requires_aligned_gesture_skill_and_fault():
    for skill, gesture, fault, expected in (
        ("other", "rock", "joint_not_reached", InterventionAction.ABSTAIN),
        ("grip", "paper", "joint_not_reached", InterventionAction.ABSTAIN),
        ("grip", "rock", "overcurrent", InterventionAction.ABSTAIN),
        ("grip", "rock", "joint_not_reached", InterventionAction.APPLY),
    ):
        candidate = _candidate("source")
        candidate.item.gesture_name = "rock"
        env = _validated_envelope(
            "source", skill_ids=[skill], gestures=[gesture], failure_types=[fault],
        )
        pipeline, _ = _pipeline(_response([candidate]), [env], choreography=object())
        regime = _regime(skill_id="grip", gesture_name="rock")
        decision = pipeline.decide("middle joint_not_reached", regime)
        assert decision.action is expected, (skill, gesture, fault, decision)


def test_outside_contraindication_is_never_positive_evidence():
    env = _validated_envelope(
        "source", envelope_type=EnvelopeType.CONTRAINDICATED.value, temperature_min=57.001,
    )
    pipeline, _ = _pipeline(_response([_candidate("source")]), [env], choreography=object())
    result = pipeline.decide("middle joint_not_reached", _regime())
    assert result.action is InterventionAction.ABSTAIN
    assert not result.suggested_patch


def test_damaged_or_truncated_envelopes_never_relax_constraints():
    for damage in (
        {"skill_ids": "not json"}, {"gestures": '{"rock": true}'}, {"failure_types": "[null]"},
        {"temperature_min": "malformed"}, {"temperature_min": float("nan")},
        {"success_count": 8}, {"confidence": 1.1}, {"envelope_type": "unknown"},
        {"action_count_max": 4.6}, {"evidence_count": "broken"}, None,
    ):
        env = _validated_envelope("source")
        pipeline, store = _pipeline(_response([_candidate("source")]), [env], choreography=object())
        if damage:
            store._client.update("memory_applicability", env.envelope_id, damage)
        else:
            # A late veto must not disappear past the store's read window.
            for index in range(999):
                store.upsert(_validated_envelope("source", envelope_id=f"env_{index}"))
            store.upsert(_validated_envelope("source", envelope_type=EnvelopeType.CONTRAINDICATED.value))
        result = pipeline.decide("middle joint_not_reached", _regime())
        assert result.action is InterventionAction.ABSTAIN, damage
        assert not result.suggested_patch
        assert "incomplete_applicability_evidence" in result.reason_codes


def test_query_identity_is_local_and_never_inferred_from_candidate():
    candidate = _candidate("source")
    candidate.item.gesture_name = "rock"
    env = _validated_envelope("source", gestures=["rock"], failure_types=["joint_not_reached"])
    pipeline, _ = _pipeline(_response([candidate]), [env], choreography=object())
    regime = _regime()
    assert pipeline.decide("middle joint_not_reached", regime).action is InterventionAction.SUGGEST
    assert pipeline.decide("rock middle joint_not_reached", regime).action is InterventionAction.APPLY
    assert regime.gesture_name is None and regime.failure_type is None
    regime.failure_type = "overcurrent"
    assert pipeline.decide("rock middle joint_not_reached", regime).action is InterventionAction.ABSTAIN


def test_intervention_cannot_ignore_an_adjacent_or_second_joint():
    for text in (
        "右手thumb又不到位",
        "右手middle和thumb都不到位",
        "左手middle又不到位",
        "右手middle又overcurrent",
        "右手middle未到位并且overcurrent了",
    ):
        pipeline, _ = _pipeline(
            _response([_candidate("middle")]), [_validated_envelope("middle")], choreography=object()
        )
        result = pipeline.decide(text, _regime(joint_name="middle"))
        assert result.action is InterventionAction.ABSTAIN, (text, result)
        assert not result.suggested_patch and not result.selected_memory_id


def test_intervention_needs_observed_fault_for_automatic_patch():
    candidate = _candidate("middle")
    candidate.item.document = "middle 热漂移 误差增大 joint_not_reached"
    pipeline, _ = _pipeline(
        _response([candidate]), [_validated_envelope("middle")], choreography=object()
    )
    prompt = "middle 热漂移 误差增大"
    result = pipeline.decide(prompt, _regime())
    assert result.action is InterventionAction.SUGGEST
    assert "unverified_identity" in result.reason_codes
    assert "failure_type" in result.explanation
    assert pipeline.decide(prompt, _regime(failure_type="overcurrent")).action is InterventionAction.ABSTAIN
    assert pipeline.decide(
        prompt, _regime(failure_type="joint_not_reached")
    ).action is InterventionAction.APPLY


def test_joint_specific_memory_cannot_supply_its_own_missing_joint():
    pipeline, _ = _pipeline(
        _response([_candidate("middle")]),
        [_validated_envelope("middle", joints=[])],
        choreography=object(),
    )
    suggestion = pipeline.decide("joint_not_reached", _regime())
    assert suggestion.action is InterventionAction.SUGGEST
    assert "joint_name" in suggestion.explanation


def test_joint_symptoms_retrieve_history_without_inventing_a_fault():
    candidate = _candidate("source", joint="index")
    pipeline, _ = _pipeline(
        _response([candidate]), [_validated_envelope("source", joints=["index"])], choreography=object()
    )
    for prompt in (
        "index JNR",
        "右手食指jnr复现",
        "right index finger missing its target",
        "食指够不着目标位置",
        "index position error increasing",
        "右手食指又不到了",
        "right index finger 老是到不了位。",
        "食指关节又没到目标位置",
        "index反复够不到了！",
        "index finger 误差持续增大",
        "食指关节误差越来越大",
        "食指差一点到位",
        "index 指没到位",
    ):
        regime = _regime(joint_name="index")
        result = pipeline.decide(prompt, regime)
        assert result.action is InterventionAction.SUGGEST, prompt
        assert result.selected_memory_id == "source"
        assert result.reason_codes == ["unverified_identity"]
        assert "failure_type" in result.explanation
        assert result.failure_signature == prompt and regime.failure_type is None
        assert pipeline.decide(
            prompt, _regime(failure_type="overcurrent")
        ).action is InterventionAction.ABSTAIN


def test_joint_symptom_search_rejects_conflicts_and_missing_evidence():
    candidate = _candidate("source", joint="ring")
    pipeline, _ = _pipeline(
        _response([candidate]), [_validated_envelope("source", joints=["ring"])], choreography=object()
    )
    for prompt in (
        "no JNR on ring", "ring JNR 已排除", "ring NOT_JNR", "ring JNR2",
        "ring JNR ETIMEDOUT", "ring JNR -7mA", "ring JNR overcurrent", "thumb jnr",
        "left ring JNR", "left ring joint_not_reached", "ring and thumb JNR",
        "ring after cooldown", "ring position", "JNR", "ring finger missing",
        "ring 热机 冷却", "ring 又不到了，已经排除", "ring 附近的温度又不到了",
        "ring 又不到了 不是故障", "ring 又不到了误报", "ring 又不到了 10ms",
        "ring 又不到了 EBUSY", "ring 又不到了 thumb", "ring 不到 2 分钟",
        "ring 还没到截止时间", "ring 正常，快递又不到了", "left ring 又不到了",
        "spring 又不到了", "ring 又不到了，电流过大", "ring 和 thumb 又不到了",
    ):
        assert pipeline.decide(prompt, _regime()).action is InterventionAction.ABSTAIN, prompt
    for fault in ("overcurrent", None):
        candidate.item.failure_type = fault
        assert pipeline.decide("ring JNR", _regime()).action is InterventionAction.ABSTAIN
    candidate.item.failure_type = "joint_not_reached"
    candidate.item.document = "ring joint_not_reached ruled out"
    assert pipeline.decide("ring JNR", _regime()).action is InterventionAction.ABSTAIN
    candidate.item.document = "ring joint_not_reached"
    candidate.item.evidence_refs = []
    assert pipeline.decide("ring JNR", _regime()).action is InterventionAction.ABSTAIN


def test_shorthand_cannot_promote_a_contradictory_failure_or_a_false_alarm():
    candidate = _candidate("source", joint="index")
    pipeline, _ = _pipeline(
        _response([candidate]), [_validated_envelope("source", joints=["index"])], choreography=object()
    )
    for text in ("index JNR was a false alarm", "index JNR 未发生", "index jnr 误报"):
        assert pipeline.decide(text, _regime()).action is InterventionAction.ABSTAIN, text
    candidate.item.failure_type = "overcurrent"
    candidate.item.document = "index overcurrent"
    for text in ("index JNR and overcurrent", "index JNR overcurrent", "index jnr"):
        result = pipeline.decide(text, _regime(failure_type="overcurrent"))
        assert result.action is InterventionAction.ABSTAIN, text
    candidate.item.failure_type = "joint_not_reached"
    for description in ("index overcurrent", "left index joint_not_reached", "右手中指不到位"):
        candidate.item.document = description
        assert pipeline.decide("index JNR", _regime()).action is InterventionAction.ABSTAIN


def test_exact_failure_cannot_override_a_contradiction_in_the_source():
    candidate = _candidate("source", joint="middle")
    pipeline, _ = _pipeline(
        _response([candidate]), [_validated_envelope("source")], choreography=object()
    )
    for signature in ("middle joint_not_reached", "中指未到位", "middle JNR"):
        for description in (
            "middle overcurrent", "left middle joint_not_reached", "右手拇指不到位",
            "rh56_left_01 middle joint_not_reached", "RH56_RIGHT_02 middle joint_not_reached",
            "middle joint_not_reached and overcurrent",
        ):
            candidate.item.document = description
            result = pipeline.decide(signature, _regime())
            assert result.action is InterventionAction.ABSTAIN, (signature, description)
            assert not result.suggested_patch and not result.selected_memory_id


def test_canonical_hand_instance_in_prompt_is_a_constraint_not_a_hint():
    pipeline, _ = _pipeline(
        _response([_candidate("source")]), [_validated_envelope("source")], choreography=object()
    )
    for prompt in (
        "rh56_left_01 middle joint_not_reached",
        "RH56_RIGHT_02中指未到位",
        "rh56_right_01 rh56_left_01 middle joint_not_reached",
        "rh56_left_01 right middle JNR",
    ):
        result = pipeline.decide(prompt, _regime())
        assert result.action is InterventionAction.ABSTAIN, prompt
        assert not result.suggested_patch and not result.selected_memory_id
    for prompt in ("RH56_RIGHT_01中指不到位", "rh56_right_01 right middle joint_not_reached"):
        assert pipeline.decide(prompt, _regime()).action is InterventionAction.APPLY


def test_prompt_alone_cannot_supply_the_active_body():
    pipeline, _ = _pipeline(
        _response([_candidate("source")]), [_validated_envelope("source")], choreography=object()
    )
    for prompt in ("rh56_right_01 middle joint_not_reached", "right middle JNR"):
        result = pipeline.decide(prompt, _regime(body_id=None))
        assert result.action is InterventionAction.ABSTAIN
        assert result.reason_codes == [REASON_NO_SAME_BODY_MEMORY]
        assert not result.selected_memory_id and not result.suggested_patch
    assert not pipeline._facade.calls


def test_disputed_execution_evidence_stops_selective_intervention():
    import pytest

    env = _validated_envelope("source")
    pipeline, store = _pipeline(_response([_candidate("source")]), [env], choreography=object())
    assert pipeline.decide("middle joint_not_reached", _regime()).action is InterventionAction.APPLY
    key = env.envelope_id
    store.record_outcome(key, success=True, evidence_ref="trial")
    with pytest.raises(ValueError, match="conflict"):
        store.record_outcome(key, success=False, evidence_ref="trial")
    result = pipeline.decide("middle joint_not_reached", _regime())
    assert result.action is InterventionAction.ABSTAIN and not result.suggested_patch
    assert "incomplete_applicability_evidence" in result.reason_codes


def test_recovery_vocabulary_does_not_establish_a_joint_tracking_complaint():
    candidate = _candidate("thumb", joint="thumb")
    candidate.item.document = (
        "thumb joint_not_reached，温度上升，热漂移时有跟踪误差，回合间冷却间隔恢复。 "
        "High temperature, cooldown interval, rest between rounds."
    )
    pipeline, _ = _pipeline(
        _response([candidate]), [_validated_envelope("thumb", joints=["thumb"])], choreography=object()
    )
    for prompt in (
        "thumb 冷却间隔",
        "thumb 温度上升，增加冷却",
        "thumb 位置正常 换个冷却间隔",
        "thumb cooldown interval",
        "thumb high temperature",
        "thumb 位置误差正常",
        "thumb position error is normal",
        "thumb 温度误差越来越大",
        "thumb 误差正常",
        "thumb 对时误差增大",
        "thumb 误差增大已排除",
        "thumb 误差增大是假设",
        "假设 thumb 误差增大",
        "如果拇指又不到了",
        "排除拇指关节又不到了",
        "未观察到 thumb 误差持续增大",
        "thumb 误差变大了吗？",
        "thumb rest between rounds",
        "thumb 热漂移但位置正常，冷却间隔",
    ):
        result = pipeline.decide(prompt, _regime(joint_name="thumb"))
        assert result.action is InterventionAction.ABSTAIN, prompt
        assert result.selected_memory_id is None


def _drift_history():
    candidate = _candidate("prior", joint="index")
    candidate.item.document = "食指 57°C 热漂移，位置误差增大，joint_not_reached"
    return candidate, _validated_envelope("prior", joints=["index"])


def test_hot_tracking_history_requires_independent_conditions_and_never_offers_a_patch():
    candidate, envelope = _drift_history()
    pipeline, _ = _pipeline(_response([candidate]), [envelope], choreography=object())
    for prompt, joint in (
        ("食指热机，冷却间隔呢？", "index"),
        ("hot session index finger cooldown", "index"),
        ("cooldown following temperature drift at 57C", None),
        ("57°C 热漂移，回合间冷却", None),
    ):
        regime = _regime(joint_name=joint)
        before = regime.to_dict()
        result = pipeline.decide(prompt, regime)
        assert result.action is InterventionAction.SUGGEST, prompt
        assert result.selected_memory_id == "prior"
        assert result.matched_envelope_id == envelope.envelope_id
        assert "thermal_history_review" in result.reason_codes
        assert "unverified_identity" in result.reason_codes
        assert result.suggested_patch is None and result.selected_rule_id is None
        assert "failure_type" in result.explanation
        assert ("joint_name" in result.explanation) == (joint is None)
        assert regime.to_dict() == before


def test_thermal_history_requires_current_tracking_evidence_and_validated_scope():
    from dataclasses import replace

    candidate, envelope = _drift_history()
    prompt = "食指热机 冷却"
    regime = _regime(joint_name="index")
    pipeline, _ = _pipeline(_response([candidate]), [envelope], choreography=object())
    for changes in (
        {"position_error_p95": None}, {"position_error_p95": 4.5},
        {"position_error_p95": float("inf")}, {"position_error_p95": True},
        {"temperature_c": 52.0}, {"temperature_c": None}, {"temperature_c": 60.01},
        {"temperature_c": float("nan")}, {"regime_label": "THERMAL_DRIFT"},
        {"recent_failure_rate": 0}, {"recent_failure_rate": None},
        {"sensor_health": "bad"}, {"communication_error_rate": 0.5},
        {"session_elapsed_sec": 1.0}, {"joint_name": "middle"}, {"body_id": "rh56_left_01"},
        {"robot_id": "r2"}, {"task_id": "other"}, {"task_id": None}, {"confidence": 0},
        {"failure_type": "overcurrent"},
    ):
        result = pipeline.decide(prompt, replace(regime, **changes))
        assert result.action is InterventionAction.ABSTAIN, changes
    for changes in (
        {"envelope_type": EnvelopeType.OBSERVED.value}, {"success_count": 0},
        {"joints": []}, {"body_ids": []}, {"task_ids": []}, {"regime_labels": []},
        {"temperature_min": None}, {"calibration_hashes": ["other"]},
        {"failure_types": ["overcurrent"]},
    ):
        other, _ = _pipeline(_response([candidate]), [replace(envelope, **changes)])
        result = other.decide(prompt, regime)
        assert result.action is InterventionAction.ABSTAIN, changes
        assert result.suggested_patch is None
    veto = _validated_envelope("prior", joints=["index"], envelope_type="contraindicated")
    other, _ = _pipeline(_response([candidate]), [envelope, veto])
    result = other.decide(prompt, regime)
    assert result.action is InterventionAction.ABSTAIN
    assert REASON_CONTRAINDICATED in result.reason_codes


def test_thermal_review_cannot_invent_a_symptom_or_ignore_conflicting_evidence():
    candidate, envelope = _drift_history()
    pipeline, _ = _pipeline(_response([candidate]), [envelope], choreography=object())
    regime = _regime(joint_name="index")
    for prompt in (
        "食指热机 正常 冷却", "食指热机 39度 冷却", "食指热机", "食指冷却", "食指热机 冷却 位置正常", "食指热机 不要冷却",
        "假设食指热机 冷却", "食指热机 冷却只是预防", "食指热机 冷却 误差正常",
        "食指热机 冷却 过流", "left index hot session cooldown", "食指热机 冷却 CH340",
        "热机 冷却", "食指和中指热机冷却", "index hot session cooldown without errors",
        "cooldown for thermal drift, 59C", "cooldown for thermal drift, -57C",
        "cooldown for thermal drift, 57°F", "cooldown for thermal drift, 57C 58C",
        "no thermal drift at 57C, cooldown", "cooldown for thermal drift, 57C current spike",
    ):
        result = pipeline.decide(prompt, regime)
        assert result.action is InterventionAction.ABSTAIN, prompt
    for text in ("食指 未到位", "食指 热漂移已排除", "middle 热退化 未到位", "食指 温度正常"):
        candidate.item.document = text
        assert pipeline.decide("食指热机 冷却", regime).action is InterventionAction.ABSTAIN
    candidate, envelope = _drift_history()
    pipeline, _ = _pipeline(_response([candidate]), [envelope])
    for hint in ("禁止冷却", "increase current", "cooldown failed", "冷却无效"):
        candidate.item.metadata["recovery_hint"] = hint
        assert pipeline.decide("食指热机 冷却", regime).action is InterventionAction.ABSTAIN


def test_conditional_faults_have_no_intervention_authority():
    candidate = _candidate("prior")
    pipeline, _ = _pipeline(
        _response([candidate]), [_validated_envelope("prior")], choreography=object()
    )
    for prompt in (
        "如果 middle 未到位 需要冷却吗", "假设 middle JNR", "if middle joint_not_reached",
        "suppose middle joint not reached", "middle joint_not_reached 已经排除",
    ):
        result = pipeline.decide(prompt, _regime())
        assert result.action is InterventionAction.ABSTAIN, prompt
        assert result.selected_memory_id is None
    candidate.item.document = "if middle joint_not_reached, add a break"
    assert pipeline.decide("middle joint_not_reached", _regime()).action is InterventionAction.ABSTAIN


def test_thermal_review_respects_configured_thresholds_and_degraded_provider():
    from rosclaw.memory.regime import RegimeThresholds

    candidate, envelope = _drift_history()
    degraded = _response([candidate], mode="source_lexical")
    pipeline, store = _pipeline(degraded, [envelope])
    prompt = "食指热机 冷却"
    regime = _regime(joint_name="index")
    result = pipeline.decide(prompt, regime)
    assert REASON_PROVIDER_DEGRADED_HIGH_RISK in result.reason_codes
    assert result.suggested_patch is None
    for changes in (
        {"position_error_p95_warn": 30}, {"temperature_hot_c": 60}, {"failure_rate_warn": 0.5},
    ):
        pipeline = SelectiveInterventionPipeline(
            _StubFacade(_response([candidate])), store, thresholds=RegimeThresholds(**changes)
        )
        assert pipeline.decide(prompt, regime).action is InterventionAction.ABSTAIN
