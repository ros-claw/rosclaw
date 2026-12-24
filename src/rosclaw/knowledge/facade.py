"""Core orchestration facade over versioned Know and How protocols."""

from __future__ import annotations

from typing import Any

from .contracts import (
    HowAdviceBundleV2,
    HowAdviceRequestV2,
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
from .usage_tracker import KnowledgeUsageTracker, UsageRef
from .workspace import ActiveReferenceWorkspace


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
        pack = self.manager.know.reference_pack(
            query=query, context=context, top_k=top_k, token_budget=token_budget
        )
        self.workspace.observe_pack(pack)
        ref = None
        tracker = self.usage_tracker
        if tracker is not None:
            try:
                ref = tracker.present(
                    pack, scope=scope, attempt=attempt, role=role, required_packs=required_packs
                )
            except Exception:
                tracker.stats["presentation_failed"] += 1
        self.events.publish("know.reference_pack.created", {"count": len(pack.items)})
        return pack, ref

    def get_reference_pack(self, reference_pack_id: str) -> ReferencePackV2 | None:
        pack = self.manager.know.get_reference_pack(reference_pack_id)
        if pack is not None and pack.reference_pack_id != reference_pack_id:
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
        advice = self.manager.how.advise(request)
        self.workspace.observe_advice(advice)
        if usage is not None and self.usage_tracker is not None:
            self.usage_tracker.advised(usage, advice)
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
        return self.workspace.snapshot().model_dump(mode="json")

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

    def how_explain(self, advice_id: str) -> dict[str, Any]:
        return self.manager.how.explain(advice_id)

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
