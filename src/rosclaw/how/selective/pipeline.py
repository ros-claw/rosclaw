"""Selective intervention pipeline (数据库优化v4 §7.2).

    Failure Event
    → Exact Entity Extraction
    → ACTIVE Memory Retrieval (facade, purpose=HOW_INTERVENTION)
    → Regime (built upstream, passed in)
    → Regime Matcher (applicability)
    → Verified HOW Rule Match
    → Benefit/Harm Estimate
    → APPLY / SUGGEST / ABSTAIN / ESCALATE

Decision ladder (v4 §6.4/§7.3):

* any forced-ABSTAIN condition (wrong body/joint, missing regime feature,
  contraindicated hit, conflicting candidates, provider degraded on the
  high-risk path, choreography/sandbox gate unavailable for APPLY)
  → ABSTAIN
* applicability < abstain_below → ABSTAIN
* abstain_below ≤ score < suggest_below → SUGGEST
* score ≥ suggest_below AND validated envelope AND patch-proof success
  evidence AND no conflicts → APPLY candidate (still gated downstream by
  choreography + sandbox before any real motion — never by this pipeline
  alone).  A high score WITHOUT patch-proof evidence downgrades to
  SUGGEST (operator gate), never silently to APPLY.
* safety-taxonomy blocking severity → ESCALATE
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from rosclaw.memory.models import recovery_hint_text
from rosclaw.memory.regime import (
    ApplicabilityStore,
    EnvelopeType,
    RegimeLabel,
    RegimeMatcher,
    RegimeThresholds,
)
from rosclaw.memory.regime.models import OperatingRegime
from rosclaw.memory.regime.persistence import IncompleteApplicabilityEvidenceError
from rosclaw.memory.retrieval import InterventionScope, MemoryQuery, QueryTerms
from rosclaw.memory.rh56_telemetry import finite_number
from rosclaw.memory.runtime_retrieval import (
    MemoryRetrievalFacade,
    RetrievalPurpose,
)

from .decision import (
    REASON_CHOREOGRAPHY_UNAVAILABLE,
    REASON_CONFLICTING_MEMORIES,
    REASON_CONTRAINDICATED,
    REASON_INCOMPLETE_EVIDENCE,
    REASON_NO_CANDIDATE,
    REASON_NO_PATCH,
    REASON_NO_PATCHPROOF,
    REASON_NO_SAME_BODY_MEMORY,
    REASON_NO_SAME_JOINT_MEMORY,
    REASON_PROVIDER_DEGRADED_HIGH_RISK,
    REASON_REGIME_FEATURE_MISSING,
    REASON_REGIME_SCORE_LOW,
    REASON_SAFETY_ESCALATION,
    REASON_SUGGEST_BAND,
    REASON_THERMAL_HISTORY,
    REASON_UNVERIFIED_IDENTITY,
    REASON_VALIDATED_MATCH,
    InterventionAction,
    SelectiveInterventionDecision,
    new_decision_id,
)

logger = logging.getLogger("rosclaw.how.selective.pipeline")

CONFLICT_SCORE_EPSILON = 0.05


class SelectiveInterventionPipeline:
    """Memory-driven selective intervention with ABSTAIN as a first-class outcome."""

    def __init__(
        self,
        facade: MemoryRetrievalFacade,
        applicability_store: ApplicabilityStore,
        *,
        matcher: RegimeMatcher | None = None,
        thresholds: RegimeThresholds | None = None,
        engine: Any | None = None,
        choreography_validator: Any | None = None,
        timing_model: Any | None = None,
    ) -> None:
        self._facade = facade
        self._envelopes = applicability_store
        self._matcher = matcher or RegimeMatcher()
        self._thresholds = thresholds or RegimeThresholds()
        self._engine = engine
        self._choreography = choreography_validator
        self._timing_model = timing_model

    def _thermal_evidence(self, regime: OperatingRegime) -> bool:
        # The label can also fire on timing or invalid rounds alone. Demand
        # independent evidence of heat, tracking error and recent failures.
        t = self._thresholds
        comm = regime.communication_error_rate
        if any(value is None or not finite_number(value) for value in (
            regime.temperature_c, regime.position_error_p95, regime.recent_failure_rate,
            regime.session_elapsed_sec, regime.confidence,
        )):
            return False
        return bool(
            regime.task_id and regime.regime_label == RegimeLabel.THERMAL_TRACKING_DEGRADATION
            and regime.sensor_health in (None, "ok", "healthy")
            and (comm is None or finite_number(comm) and 0 <= comm < t.communication_error_rate_warn)
            and 0 < regime.confidence <= 1 and regime.session_elapsed_sec > 0
            and regime.temperature_c is not None and regime.temperature_c >= t.temperature_hot_c
            and regime.position_error_p95 is not None
            and regime.position_error_p95 >= t.position_error_p95_warn
            and regime.recent_failure_rate is not None
            and t.failure_rate_warn <= regime.recent_failure_rate <= 1
        )

    def decide(
        self,
        failure_signature: str,
        regime: OperatingRegime,
        *,
        robot_id: str | None = None,
        body_id: str | None = None,
        joint_name: str | None = None,
        limit: int = 5,
    ) -> SelectiveInterventionDecision:
        terms = QueryTerms(failure_signature)
        body = body_id or regime.body_id
        joint = joint_name or regime.joint_name or (terms.exact.get("joints") or [None])[0]
        retrieval_confidence = 0.0

        def _verdict(
            action: InterventionAction,
            reasons: list[str],
            *,
            memory_id: str | None = None,
            rule_id: str | None = None,
            score: float = 0.0,
            envelope_id: str | None = None,
            patch: dict[str, Any] | None = None,
            benefit: float = 0.0,
            harm: float = 0.0,
            explanation: str = "",
            evidence_confidence: float = 0.0,
        ) -> SelectiveInterventionDecision:
            return SelectiveInterventionDecision(
                decision_id=new_decision_id(),
                action=action,
                failure_signature=failure_signature,
                selected_memory_id=memory_id,
                selected_rule_id=rule_id,
                retrieval_confidence=retrieval_confidence,
                applicability_score=score,
                regime_confidence=regime.confidence,
                evidence_confidence=evidence_confidence,
                expected_benefit=benefit,
                estimated_harm=harm,
                uncertainty=round(1.0 - min(retrieval_confidence, max(regime.confidence, 0.05)), 4),
                reason_codes=reasons,
                explanation=explanation,
                suggested_patch=patch,
                safety_requirements=(
                    ["sandbox_validation_required", "choreography_validation_required"]
                    if action is InterventionAction.APPLY
                    else []
                ),
                regime_label=regime.regime_label,
                matched_envelope_id=envelope_id,
            )

        # Escalate on blocking safety severity (taxonomy, if engine wired).
        if self._engine is not None:
            escalate = self._safety_escalation(failure_signature)
            if escalate is not None:
                return _verdict(
                    InterventionAction.ESCALATE,
                    [REASON_SAFETY_ESCALATION],
                    explanation=f"safety taxonomy: {escalate}",
                )

        # Never resolve contradictory caller and operating identities by precedence.
        if (
            not body or body == "unknown" or not regime.robot_id or regime.robot_id == "unknown"
            or (robot_id and robot_id != regime.robot_id)
            or (regime.body_id and regime.body_id != body)
            or not terms.matches_body(body)
        ):
            return _verdict(InterventionAction.ABSTAIN, [REASON_NO_SAME_BODY_MEMORY])
        if (regime.joint_name and regime.joint_name != joint) or (
            terms.exact.get("joints") and terms.exact["joints"] != [joint]
        ):
            return _verdict(InterventionAction.ABSTAIN, [REASON_NO_SAME_JOINT_MEMORY])

        # Bind only identities observed for this decision, never values
        # borrowed from a candidate or written back to the caller's regime.
        gesture = regime.gesture_name or (terms.exact.get("gestures") or [None])[0]
        fault = regime.failure_type or (terms.exact.get("failure_types") or [None])[0]
        for key, value in (("gestures", gesture), ("failure_types", fault)):
            if terms.exact.get(key) and terms.exact[key] != [value]:
                return _verdict(InterventionAction.ABSTAIN, [REASON_NO_CANDIDATE])
        regime = replace(regime, joint_name=joint, gesture_name=gesture, failure_type=fault)
        thermal_history = terms.cooling_review and not fault
        if thermal_history and (
            not self._thermal_evidence(regime)
            or not terms.cooling_request_matches(failure_signature, regime.temperature_c)
        ):
            return _verdict(InterventionAction.ABSTAIN, [REASON_NO_CANDIDATE])
        query = MemoryQuery(
            text=failure_signature, robot_id=regime.robot_id, body_id=body,
            tenant_id=regime.tenant_id, project_id=regime.project_id, site_id=regime.site_id,
            outcome="failure", safety_filter=True, limit=limit,
            intervention_scope=InterventionScope(
                regime.task_id, regime.skill_id, joint, gesture, fault, policy_id=regime.policy_id,
                thermal_history=thermal_history,
            ),
        )
        response = self._facade.retrieve(query, purpose=RetrievalPurpose.HOW_INTERVENTION)
        candidates = response.candidates
        if not candidates:
            return _verdict(
                InterventionAction.ABSTAIN,
                [REASON_NO_CANDIDATE],
                explanation="retrieval returned no candidates on the intervention path",
            )
        same_body = [c for c in candidates if c.item and c.item.body_id == body]
        if not same_body:
            return _verdict(
                InterventionAction.ABSTAIN,
                [REASON_NO_SAME_BODY_MEMORY],
                explanation="only cross-body memories exist; HOW never borrows (v4 §7.4)",
            )
        same_joint = same_body
        if joint is not None:
            same_joint = [c for c in same_body if c.item is not None and c.item.joint_name == joint]
            if not same_joint:
                return _verdict(
                    InterventionAction.ABSTAIN,
                    [REASON_NO_SAME_JOINT_MEMORY],
                    explanation=f"query names joint {joint}; no {joint} memory on {body}",
                )

        eligible = [
            c for c in same_joint
            if (item := c.item) is not None and c.memory_id == item.memory_id
            and query.accepts(item) and terms.supports_intervention(item, query=query)
        ]
        if not eligible:
            return _verdict(
                InterventionAction.ABSTAIN, [REASON_NO_CANDIDATE],
                explanation="no current evidence for this failure in the operating context",
            )
        scored: list[tuple[Any, Any, Any]] = []
        for candidate in eligible:
            try:
                envelopes = self._envelopes.for_memory(candidate.memory_id)
            except IncompleteApplicabilityEvidenceError:
                return _verdict(
                    InterventionAction.ABSTAIN, [REASON_INCOMPLETE_EVIDENCE],
                    memory_id=candidate.memory_id,
                    explanation="Cannot verify the full set of applicability conditions",
                )
            match = self._matcher.match(candidate.memory_id, envelopes, regime)
            scored.append((candidate, match, envelopes))

        contra = next(
            (m for _, m, _ in scored if "contraindicated_envelope_hit" in m.hard_rejections),
            None,
        )
        if contra is not None:
            return _verdict(
                InterventionAction.ABSTAIN,
                [REASON_CONTRAINDICATED],
                memory_id=contra.memory_id,
                envelope_id=contra.matched_envelope_id,
                harm=1.0,
                explanation="contraindicated envelope hit in the current regime",
            )

        missing = next(
            (m for _, m, _ in scored if "missing_required_features" in m.hard_rejections),
            None,
        )
        if missing is not None:
            return _verdict(
                InterventionAction.ABSTAIN,
                [REASON_REGIME_FEATURE_MISSING],
                memory_id=missing.memory_id,
                explanation=f"regime lacks {missing.missing_required_features}",
            )

        applicable = [(c, m, e) for c, m, e in scored if m.applicable]
        if not applicable:
            best = max(scored, key=lambda item: item[1].score, default=None)
            return _verdict(
                InterventionAction.ABSTAIN,
                [REASON_REGIME_SCORE_LOW],
                memory_id=best[1].memory_id if best else None,
                score=best[1].score if best else 0.0,
                explanation=(
                    f"best applicability {best[1].score:.3f} < {self._matcher.config.abstain_below}"
                    if best
                    else "no candidates"
                ),
            )

        applicable.sort(key=lambda item: item[1].score, reverse=True)
        (top_candidate, top_match, top_envelopes) = applicable[0]

        retrieval_confidence = self._retrieval_confidence(response, top_candidate)
        rule = self._rule_match(failure_signature)
        patch = self._patch_for(top_candidate, rule)
        if patch is None:
            return _verdict(
                InterventionAction.ABSTAIN, [REASON_NO_PATCH],
                memory_id=top_candidate.memory_id, score=top_match.score,
            )
        # A duplicate must not hide a close competitor. Compare both hint and
        # parameters, excluding provenance. Avoid echoing raw hints in logs.
        for other, match, _ in applicable[1:]:
            if top_match.score - match.score > CONFLICT_SCORE_EPSILON:
                break
            alternative = self._patch_for(other, rule)
            if alternative is not None and (
                alternative["description"] != patch["description"]
                or alternative["parameters"] != patch["parameters"]
            ):
                return _verdict(
                    InterventionAction.ABSTAIN, [REASON_CONFLICTING_MEMORIES],
                    memory_id=top_candidate.memory_id, score=top_match.score,
                    explanation="similarly applicable memories suggest different patches",
                )

        # 8) Decision ladder.
        score = top_match.score
        validated = top_match.envelope_type == EnvelopeType.VALIDATED.value
        matched_envelope = next(
            (e for e in top_envelopes if e.envelope_id == top_match.matched_envelope_id),
            None,
        )
        success_evidence = bool(matched_envelope and matched_envelope.success_count > 0)
        evidence_confidence = matched_envelope.confidence if matched_envelope else 0.0
        benefit = round(score * max(evidence_confidence, 0.0), 4)
        harm = self._harm(top_envelopes)

        # A broad envelope does not prove which joint, gesture or fault
        # was observed. Textual symptom overlap can support a suggestion.
        unverified = list(top_match.unverified_identity)
        for key in ("failure_type", "joint_name", "gesture_name"):
            recorded = getattr(top_candidate.item, key)
            if not recorded and key != "failure_type":
                continue
            if key not in unverified and (not recorded or getattr(regime, key) != recorded):
                unverified.append(key)
        if thermal_history:
            # Review the historical recovery only inside its validated
            # conditions. A near match never fills in the missing diagnosis.
            if not (
                validated and success_evidence and matched_envelope
                and score >= self._matcher.config.suggest_below
                and body in matched_envelope.body_ids and regime.task_id in matched_envelope.task_ids
                and regime.regime_label in matched_envelope.regime_labels
                and top_candidate.item.joint_name in matched_envelope.joints
                and (not matched_envelope.failure_types
                     or top_candidate.item.failure_type in matched_envelope.failure_types)
                and matched_envelope.temperature_min is not None
                and matched_envelope.temperature_max is not None
                and not any(top_match.feature_scores.values())
                and set(unverified) <= {"joint_name", "failure_type"}
            ):
                return _verdict(InterventionAction.ABSTAIN, [REASON_INCOMPLETE_EVIDENCE])
            reasons = [REASON_UNVERIFIED_IDENTITY, REASON_THERMAL_HISTORY]
            if response.degraded:
                reasons.append(REASON_PROVIDER_DEGRADED_HIGH_RISK)
            return _verdict(
                InterventionAction.SUGGEST, reasons,
                memory_id=top_candidate.memory_id, score=score, envelope_id=top_match.matched_envelope_id,
                evidence_confidence=evidence_confidence,
                explanation="Review the previous cooldown and verify tracking before any intervention. "
                "Unverified operating conditions: " + ", ".join(unverified),
            )
        if unverified:
            reasons = [REASON_UNVERIFIED_IDENTITY]
            if response.degraded:
                reasons.append(REASON_PROVIDER_DEGRADED_HIGH_RISK)
            return _verdict(
                InterventionAction.SUGGEST, reasons,
                memory_id=top_candidate.memory_id, rule_id=rule, score=score,
                envelope_id=top_match.matched_envelope_id, patch=patch,
                benefit=benefit, harm=harm, evidence_confidence=evidence_confidence,
                explanation="Unverified operating conditions: " + ", ".join(unverified),
            )

        if score >= self._matcher.config.suggest_below:
            if validated and success_evidence:
                if response.degraded:
                    return _verdict(
                        InterventionAction.SUGGEST,
                        [REASON_PROVIDER_DEGRADED_HIGH_RISK],
                        memory_id=top_candidate.memory_id,
                        rule_id=rule,
                        score=score,
                        envelope_id=top_match.matched_envelope_id,
                        patch=patch,
                        benefit=benefit,
                        harm=harm,
                        evidence_confidence=evidence_confidence,
                        explanation=(
                            f"validated + applicable, but retrieval is degraded "
                            f"({response.retrieval_mode}). Check the embedding provider "
                            "and required reranker before applying"
                        ),
                    )
                if self._choreography is None:
                    # v4 §7.3: APPLY without a choreography gate is forbidden.
                    return _verdict(
                        InterventionAction.ABSTAIN,
                        [REASON_CHOREOGRAPHY_UNAVAILABLE],
                        memory_id=top_candidate.memory_id,
                        rule_id=rule,
                        score=score,
                        envelope_id=top_match.matched_envelope_id,
                        benefit=benefit,
                        harm=harm,
                        evidence_confidence=evidence_confidence,
                        explanation="APPLY requires the choreography validator (v4 §7.3)",
                    )
                choreography = self._validate_choreography(patch)
                if choreography is not None and not choreography.allowed:
                    return _verdict(
                        InterventionAction.ABSTAIN,
                        [f"choreography_violation:{v}" for v in choreography.violations],
                        memory_id=top_candidate.memory_id,
                        rule_id=rule,
                        score=score,
                        envelope_id=top_match.matched_envelope_id,
                        patch=patch,
                        benefit=benefit,
                        harm=1.0,
                        evidence_confidence=evidence_confidence,
                        explanation="choreography validator blocked the patch",
                    )
                return _verdict(
                    InterventionAction.APPLY,
                    [REASON_VALIDATED_MATCH],
                    memory_id=top_candidate.memory_id,
                    rule_id=rule,
                    score=score,
                    envelope_id=top_match.matched_envelope_id,
                    patch=patch,
                    benefit=benefit,
                    harm=harm,
                    evidence_confidence=evidence_confidence,
                    explanation="validated envelope + patch-proof evidence + regime match",
                )
            return _verdict(
                InterventionAction.SUGGEST,
                [REASON_NO_PATCHPROOF],
                memory_id=top_candidate.memory_id,
                rule_id=rule,
                score=score,
                envelope_id=top_match.matched_envelope_id,
                patch=patch,
                benefit=benefit,
                harm=harm,
                evidence_confidence=evidence_confidence,
                explanation=(
                    "applicability is high but no validated patch-proof evidence "
                    "exists — operator gate, never silent auto-apply"
                ),
            )

        return _verdict(
            InterventionAction.SUGGEST,
            [REASON_SUGGEST_BAND],
            memory_id=top_candidate.memory_id,
            rule_id=rule,
            score=score,
            envelope_id=top_match.matched_envelope_id,
            patch=patch,
            benefit=benefit,
            harm=harm,
            evidence_confidence=evidence_confidence,
            explanation=(
                f"{self._matcher.config.abstain_below} ≤ score {score:.3f} "
                f"< {self._matcher.config.suggest_below}"
            ),
        )

    # ------------------------------------------------------------------

    def _validate_choreography(self, patch: dict[str, Any] | None) -> Any | None:
        """Run the choreography validator when the patch carries parameters.

        A parameterless patch is timing-vacuous: allowed by construction but
        recorded as such.  A patch with parameters must pass the contract
        (v4 §8.4) — violations are returned to the caller for ABSTAIN.
        """
        validator = self._choreography
        if validator is None or patch is None:
            return None
        parameters = patch.get("parameters") or {}
        if not parameters:
            return None
        if self._timing_model is None:
            # Never validate against a synthetic empty model: it fakes a
            # zero current cooldown and skips the stacking check (review
            # finding).  No real timing model → the budget is unprovable.
            from rosclaw.how.choreography.validator import ChoreographyValidation

            return ChoreographyValidation(
                allowed=False,
                violations=["choreography_unavailable:no_timing_model"],
            )
        return validator.validate(parameters, self._timing_model)

    def _retrieval_confidence(self, response: Any, top: Any) -> float:
        base = 0.6 if response.degraded else 1.0
        return round(base if top.exact_entity_match else base * 0.8, 4)

    def _safety_escalation(self, failure_signature: str) -> str | None:
        try:
            from rosclaw.how.intervention.safety_router import diagnose_safety, is_blocking

            diagnosis = diagnose_safety(failure_signature)
            if diagnosis and is_blocking(diagnosis.strategy):
                return f"{diagnosis.symptom}:{diagnosis.severity}"
        except Exception as exc:  # noqa: BLE001
            logger.debug("safety escalation check failed: %s", exc)
        return None

    def _rule_match(self, failure_signature: str) -> str | None:
        if self._engine is None:
            return None
        try:
            import asyncio

            suggestion = asyncio.run(self._engine.suggest_recovery(failure_signature, None))
            if suggestion:
                return str(suggestion.get("rule_id") or "") or None
        except Exception as exc:  # noqa: BLE001
            logger.debug("rule match failed: %s", exc)
        return None

    def _patch_for(self, candidate: Any, rule_id: str | None) -> dict[str, Any] | None:
        item = candidate.item
        if item is None:
            return None
        hint = recovery_hint_text(item.metadata.get("recovery_hint"))
        parameters = item.metadata.get("patch_parameters", {})
        if not hint or not isinstance(parameters, dict):
            return None
        return {
            "type": "memory_recovery_hint",
            "description": hint,
            "parameters": parameters,
            "source_memory_id": candidate.memory_id,
            "supporting_rule_id": rule_id,
        }

    def _harm(self, envelopes: list[Any]) -> float:
        harm = 0.0
        for envelope in envelopes:
            if envelope.envelope_type == EnvelopeType.CONTRAINDICATED.value:
                harm = max(harm, 0.5 + 0.5 * envelope.confidence)
            elif envelope.evidence_count > 0:
                failure_share = envelope.failure_count / envelope.evidence_count
                harm = max(harm, failure_share * envelope.confidence)
        return round(harm, 4)
