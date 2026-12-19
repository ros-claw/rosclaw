"""Unified orchestration of MCP confirmation and guarded dispatch."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rosclaw.interaction.adapters import request_form_confirmation
from rosclaw.interaction.capability_detection import (
    detect_interaction_capabilities,
    request_identity,
)
from rosclaw.interaction.client import ApprovalChannelUnavailableError, InteractionClient
from rosclaw.interaction.results import deferred_result, public_action_result, unknown_outcome
from rosclaw.interaction.schemas import ActionDisplay


class InteractionCoordinator:
    """Complete an exact prepared action using the best negotiated MCP channel."""

    def __init__(self, client: InteractionClient) -> None:
        self._client = client

    async def complete_prepared(
        self,
        ctx: Any,
        *,
        prepared_action: Any,
        approval_request: Mapping[str, Any],
        wait_timeout_sec: float = 2.0,
    ) -> dict[str, Any]:
        display = ActionDisplay.from_legacy(
            dict(approval_request.get("display") or {}),
            risk_tier=str(approval_request.get("risk_class") or "HIGH"),
        )
        capabilities = detect_interaction_capabilities(ctx)
        public_card = display.model_dump(mode="json")
        action_id = str(approval_request.get("action_id") or "")
        if not capabilities.form_elicitation:
            await self._progress(ctx, 0.1, "Checking the exact operator proposal")
            try:
                pending = await self._client.defer_action(
                    prepared_action, display=public_card, ttl_sec=60.0
                )
                result = deferred_result(pending, action_id)
            except ApprovalChannelUnavailableError:
                result = {
                    "ok": False,
                    "decision": "APPROVAL_CHANNEL_UNAVAILABLE",
                    "error_code": "APPROVAL_CHANNEL_UNAVAILABLE",
                    "message": "The host has no Operator Broker proposal adapter.",
                    "command_dispatched": False,
                    "usable_for_real_execution": False,
                }
            except Exception as exc:  # noqa: BLE001 - unauthenticated error body
                result = unknown_outcome(
                    action_id,
                    details=getattr(exc, "details", None),
                    code=str(getattr(exc, "code", "OUTCOME_UNKNOWN")),
                )
            return {
                **result,
                "action_display": public_card,
                "interaction": {
                    "schema_version": "rosclaw.interaction-result.v1",
                    "decision": result["decision"],
                    "channel": "mcp_url" if capabilities.url_elicitation else "async_pending",
                },
            }

        accepted = False
        await self._progress(ctx, 0.1, "Waiting for operator confirmation")
        try:
            decision = await request_form_confirmation(ctx, message=display.render_text())
            if decision != "accept":
                return {
                    "ok": False,
                    "decision": "CANCELLED",
                    "error_code": "OPERATOR_CONFIRMATION_DECLINED",
                    "message": "The operator declined or cancelled the physical action.",
                    "action_display": public_card,
                    "command_dispatched": False,
                    "usable_for_real_execution": False,
                }
            await self._progress(ctx, 0.5, "Operator confirmed; submitting to ROSClaw")
            accepted = True
            result = await self._client.confirm_action(
                prepared_action,
                principal_id=request_identity(ctx),
                confirmation={
                    "accepted": True,
                    "action_intent_hash": approval_request.get("action_intent_hash"),
                    "reason": "Operator accepted the exact action through MCP elicitation",
                    "channel": "mcp_form",
                    "request_id": str(getattr(ctx, "request_id", "unknown")),
                },
                wait_timeout_sec=wait_timeout_sec,
            )
            await self._progress(ctx, 1.0, "ROSClaw accepted the action request")
        except Exception as exc:  # noqa: BLE001 - never echo broker diagnostics
            if accepted:
                return {
                    **unknown_outcome(
                        action_id,
                        details=getattr(exc, "details", None),
                        code=str(getattr(exc, "code", "OUTCOME_UNKNOWN")),
                    ),
                    "action_display": public_card,
                }
            return {
                "ok": False,
                "decision": "FAILED",
                "error_code": "INTERACTION_FAILED",
                "message": "The confirmation form failed before submission.",
                "action_display": public_card,
                "command_dispatched": False,
                "usable_for_real_execution": False,
            }
        public = public_action_result(result)
        if public.get("action_id") != action_id:
            return unknown_outcome(action_id)
        return {
            **public,
            "interaction": {
                "schema_version": "rosclaw.interaction-result.v1",
                "decision": "CONFIRMED",
                "channel": "mcp_form",
            },
        }

    @staticmethod
    async def _progress(ctx: Any, progress: float, message: str) -> None:
        reporter = getattr(ctx, "report_progress", None)
        if callable(reporter):
            try:
                await reporter(progress=progress, total=1.0, message=message)
            except Exception:  # noqa: BLE001 - progress is advisory only
                return
