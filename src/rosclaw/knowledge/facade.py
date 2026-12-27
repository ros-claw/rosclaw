"""Core orchestration facade over versioned Know and How protocols."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .contracts import (
    EvidenceRefV2,
    HowAdviceBundleV2,
    HowAdviceRequestV2,
    HowExplanationV1,
    KnowledgeUsageFeedbackV1,
    ReferenceContextV2,
    ReferencePackV2,
    ResearchRequestV2,
)
from .event_adapter import KnowledgeEventAdapter
from .feedback_adapter import feedback_ack
from .intent_router import KnowledgeIntentRouter, KnowledgeIntentRouteV1
from .know_client import KnowUnavailableError
from .policy import bounded_research_request
from .usage_tracker import KnowledgeUsageTracker, UsageRef, pack_snapshot
from .workspace import ActiveReferenceWorkspace


def _check_citations(
    pack: ReferencePackV2, unit_ids: list[str], citations: Sequence[EvidenceRefV2 | str]
) -> None:
    """Each claim must cover its own units and use only their evidence."""
    selected = set(unit_ids)
    if not citations:
        # V2 allows a recommendation to name a single unit without a citation.
        if not selected or (
            len(selected) == 1
            and any(selected.intersection(item.knowledge_unit_ids) for item in pack.items)
        ):
            return
        raise KnowUnavailableError("missing evidence or unknown knowledge unit")

    cited = {c if isinstance(c, str) else c.evidence_id for c in citations}
    unmatched = cited.copy()
    unsupported = selected.copy()
    sources: dict[str, EvidenceRefV2] = {}
    for item in pack.items:
        units = selected.intersection(item.knowledge_unit_ids)
        for ref in item.evidence_refs:
            key = ref.evidence_id
            if key not in cited:
                continue
            # Explanations carry only IDs. A cited ID must resolve to the same
            # source, snapshot and excerpt everywhere in the pack.
            if sources.setdefault(key, ref) != ref:
                raise KnowUnavailableError("ambiguous evidence identity")
            if units:
                unmatched.discard(key)
                unsupported.difference_update(units)
    if unsupported or unmatched:
        raise KnowUnavailableError("incomplete knowledge and evidence binding")
    if any(isinstance(c, EvidenceRefV2) and sources[c.evidence_id] != c for c in citations):
        raise KnowUnavailableError("advice cites unavailable evidence")


class KnowledgeFacade:
    def __init__(self, manager: Any, *, event_bus: Any | None = None) -> None:
        self.manager = manager
        self.events = KnowledgeEventAdapter(event_bus)
        self.intent_router = KnowledgeIntentRouter()
        self.workspace = ActiveReferenceWorkspace()
        self.usage_tracker: KnowledgeUsageTracker | None = None

    def attach_usage_tracker(self, tracker: KnowledgeUsageTracker) -> None:
        if self.usage_tracker is not None and self.usage_tracker is not tracker:
            raise RuntimeError("usage tracker already attached")
        self.usage_tracker = tracker

    def detach_usage_tracker(self, tracker: KnowledgeUsageTracker) -> None:
        if self.usage_tracker is tracker:
            self.usage_tracker = None

    def health(self) -> dict[str, Any]:
        return self.manager.health()

    def research(self, request: ResearchRequestV2 | dict[str, Any]) -> dict[str, Any]:
        validated = (
            request
            if isinstance(request, ResearchRequestV2)
            else ResearchRequestV2.model_validate(request)
        )
        request = bounded_research_request(validated)
        self.events.publish("know.research.requested", {"request_id": request.request_id})
        try:
            result = self.manager.know.research(request)
        except Exception as exc:
            self.events.publish(
                "know.research.failed",
                {"request_id": request.request_id, "error_type": type(exc).__name__},
            )
            raise
        self.events.publish(
            "know.research.completed",
            {
                "request_id": request.request_id,
                "status": str(result.get("status", "completed")),
            },
        )
        return result

    def reference_pack(
        self,
        *,
        query: str,
        context: ReferenceContextV2 | dict[str, Any],
        top_k: int = 10,
        token_budget: int = 8_000,
    ) -> ReferencePackV2:
        pack, _ = self.tracked_reference_pack(
            query=query,
            context=context,
            top_k=top_k,
            token_budget=token_budget,
            scope="",
            attempt="",
            role="",
        )
        return pack

    def tracked_reference_pack(
        self,
        *,
        query: str,
        context: ReferenceContextV2 | dict[str, Any],
        scope: str,
        attempt: str,
        role: str,
        required_packs: tuple[ReferencePackV2, ...] = (),
        top_k: int = 10,
        token_budget: int = 8_000,
    ) -> tuple[ReferencePackV2, UsageRef | None]:
        """Private host entry point. Never serialize the usage handle into an agent tool."""
        context = (
            context
            if isinstance(context, ReferenceContextV2)
            else ReferenceContextV2.model_validate(context)
        )
        tracker = self.usage_tracker
        through = tracker.checkpoint() if tracker else 0
        displayed = self.workspace.checkpoint()
        pack = self.manager.know.reference_pack(
            query=query, context=context, top_k=top_k, token_budget=token_budget
        )
        accepted = self.workspace.observe_pack(pack, through=displayed)
        if tracker and (accepted or pack.stale):
            tracker.observe_source(
                pack.reference_pack_id,
                None if pack.stale else pack_snapshot(pack),
                through=through,
                stale=pack.stale,
            )
        if not accepted:
            raise KnowUnavailableError("stale reference response")
        ref = None
        if tracker is not None and tracker is self.usage_tracker:
            try:
                ref = tracker.present(
                    pack, scope=scope, attempt=attempt, role=role, required_packs=required_packs
                )
            except Exception:
                tracker.stats["presentation_failed"] += 1
        self.events.publish("know.reference_pack.created", {"count": len(pack.items)})
        return pack, ref

    def get_reference_pack(self, reference_pack_id: str) -> ReferencePackV2 | None:
        return self._read_reference(reference_pack_id, self.workspace.checkpoint())

    def _read_reference(self, reference_pack_id: str, displayed: int) -> ReferencePackV2 | None:
        tracker = self.usage_tracker
        through = tracker.checkpoint() if tracker else 0
        try:
            pack = self.manager.know.get_reference_pack(reference_pack_id)
        except (ValueError, OSError) as exc:
            raise KnowUnavailableError("reference read unavailable") from exc
        wrong_id = pack is not None and pack.reference_pack_id != reference_pack_id
        stale = pack is not None and pack.stale
        digest = None if pack is None or wrong_id or stale else pack_snapshot(pack)
        accepted = self.workspace.observe_source(reference_pack_id, digest, through=displayed)
        if tracker and (accepted or digest is None):
            tracker.observe_source(reference_pack_id, digest, through=through, stale=stale)
        if not accepted and digest is not None:
            raise KnowUnavailableError("superseded reference response")
        if wrong_id:
            raise KnowUnavailableError("reference response identity mismatch")
        return pack

    def advise(
        self, request: HowAdviceRequestV2 | dict[str, Any], *, usage: UsageRef | None = None
    ) -> HowAdviceBundleV2:
        request = (
            request
            if isinstance(request, HowAdviceRequestV2)
            else HowAdviceRequestV2.model_validate(request)
        )
        # How can buffer a response across a withdrawal or a new presentation.
        # Start the conflict check before either service runs.
        displayed = self.workspace.checkpoint()
        advice = self.manager.how.advise(request)
        if (
            advice.mode != request.mode
            or advice.context_hash != request.context.context_hash()
            or advice.reference_pack_stale
        ):
            raise KnowUnavailableError("advice does not match the current request")
        if advice.reference_pack_id or not advice.abstained or advice.recommendations:
            pack = self._advice_source(advice.reference_pack_id, displayed)
            rejected = (
                self._check_explanation(advice.advice_id, advice.explanation, pack, advice.mode)
                if advice.explanation is not None
                else set()
            )
            for suggestion in advice.recommendations:
                if advice.abstained and suggestion.action_type in {"implement", "configure"}:
                    raise KnowUnavailableError("abstention contains a change recommendation")
                if suggestion.action_type != "abstain" and rejected.intersection(
                    suggestion.knowledge_unit_ids
                ):
                    raise KnowUnavailableError("recommendation relies on rejected knowledge")
                _check_citations(pack, suggestion.knowledge_unit_ids, suggestion.evidence_refs)
            if usage is not None:
                # A scoped use already has a presentation. Its dependencies
                # can outlive or exceed the bounded recent-reference view.
                tracker = self.usage_tracker
                if tracker is None or not tracker.advised(usage, advice, request=request):
                    raise KnowUnavailableError("advice usage unavailable")
            elif not self.workspace.observe_pack(pack, through=displayed):
                raise KnowUnavailableError("superseded advice source")
        elif advice.explanation is not None and (
            advice.explanation.reference_pack_id is not None
            or advice.explanation.knowledge_used
            or advice.explanation.knowledge_rejected
            or advice.explanation.advice_id != advice.advice_id
            or advice.explanation.mode != advice.mode
        ):
            raise KnowUnavailableError("unbound advice explanation")
        topic = "how.advice.abstained" if advice.abstained else "how.advice.created"
        self.events.publish(
            topic,
            {
                "request_id": request.request_id,
                "advice_id": advice.advice_id,
                "mode": advice.mode,
                "status": "abstained" if advice.abstained else "created",
            },
        )
        return advice

    def route_intent(self, intent: str) -> KnowledgeIntentRouteV1:
        return self.intent_router.route(intent)

    def active_references(self) -> dict[str, Any]:
        timeout = getattr(self.manager.know, "timeout", 15.0)
        return self.workspace.snapshot(self.get_reference_pack, timeout=timeout).model_dump(
            mode="json"
        )

    def know_doctor(self) -> dict[str, Any]:
        return self.manager.know.doctor()

    def know_explain(
        self, *, query: str, context: ReferenceContextV2 | dict[str, Any], top_k: int = 10
    ) -> dict[str, Any]:
        validated = (
            context
            if isinstance(context, ReferenceContextV2)
            else ReferenceContextV2.model_validate(context)
        )
        return self.manager.know.explain(query=query, context=validated, top_k=top_k)

    def know_diff(self, *, project_id: str, from_snapshot: str, to_snapshot: str) -> dict[str, Any]:
        return self.manager.know.project_diff(
            project_id=project_id,
            from_snapshot=from_snapshot,
            to_snapshot=to_snapshot,
        )

    def know_refresh(self, *, source_id: str, apply: bool = False) -> dict[str, Any]:
        return self.manager.know.refresh_source(source_id=source_id, apply=apply)

    def know_freeze(self, *, label: str) -> dict[str, Any]:
        return self.manager.know.freeze(label=label)

    def how_doctor(self) -> dict[str, Any]:
        return self.manager.how.doctor()

    def _advice_source(self, key: str | None, displayed: int) -> ReferencePackV2:
        pack = self._read_reference(key, displayed) if key else None
        if pack is None or pack.stale:
            raise KnowUnavailableError("advice source unavailable")
        return pack

    @staticmethod
    def _check_explanation(
        advice_id: str, explanation: HowExplanationV1, pack: ReferencePackV2, mode: str
    ) -> set[str]:
        """Validate both decision lists and return units excluded from advice."""
        if (
            explanation.advice_id != advice_id
            or explanation.mode != mode
            or explanation.reference_pack_id != pack.reference_pack_id
        ):
            raise KnowUnavailableError("explanation does not match its source")
        used: set[str] = set()
        rejected: set[str] = set()
        for decision in explanation.knowledge_used:
            if not decision.accepted or decision.compatibility == "incompatible":
                raise KnowUnavailableError("inconsistent accepted decision")
            _check_citations(pack, decision.knowledge_unit_ids, decision.evidence_ids)
            used.update(decision.knowledge_unit_ids)
        for decision in explanation.knowledge_rejected:
            if decision.accepted or used.intersection(decision.knowledge_unit_ids):
                raise KnowUnavailableError("inconsistent rejected decision")
            _check_citations(pack, decision.knowledge_unit_ids, decision.evidence_ids)
            rejected.update(decision.knowledge_unit_ids)
        return rejected

    def how_explain(self, advice_id: str) -> dict[str, Any]:
        displayed = self.workspace.checkpoint()
        explanation = HowExplanationV1.model_validate(self.manager.how.explain(advice_id))
        pack = self._advice_source(explanation.reference_pack_id, displayed)
        self._check_explanation(advice_id, explanation, pack, explanation.mode)
        return explanation.model_dump(mode="json")

    def feedback(
        self, feedback: KnowledgeUsageFeedbackV1 | dict[str, Any], *, via_how: bool = True
    ) -> bool:
        feedback = (
            feedback
            if isinstance(feedback, KnowledgeUsageFeedbackV1)
            else KnowledgeUsageFeedbackV1.model_validate(feedback)
        )
        if feedback.verdict == "useful" and feedback.origin != "user":
            raise ValueError("automated useful feedback requires host adoption and verification")
        return self._submit_feedback(feedback, via_how=via_how)

    def _submit_feedback(self, feedback: KnowledgeUsageFeedbackV1, *, via_how: bool = True) -> bool:
        """Send a manual report or the tracker's frozen, host-verified payload."""
        if feedback.knowledge_unit_id == "unknown_unit":
            raise ValueError("feedback requires an identified knowledge unit")
        receiver = self.manager.how if via_how else self.manager.know
        submit = getattr(receiver, "submit_feedback", None)
        if not callable(submit):
            raise RuntimeError("feedback unsupported by selected receiver")
        created = feedback_ack(submit(feedback))
        self.events.publish(
            "how.feedback.recorded" if via_how else "know.feedback.recorded",
            {"verdict": feedback.verdict, "status": "created" if created else "duplicate"},
        )
        return created
