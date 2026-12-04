"""Host-facing projections of daemon action and evidence records."""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class AdmissionState(StrEnum):
    """What the daemon has admitted for the requested action."""

    ADMITTED = "ADMITTED"
    PENDING_APPROVAL = "PENDING_APPROVAL"
    NOT_ADMITTED = "NOT_ADMITTED"
    UNKNOWN = "UNKNOWN"


class DispatchState(StrEnum):
    """What the available evidence establishes about dispatch."""

    NOT_DISPATCHED = "NOT_DISPATCHED"
    DISPATCHED = "DISPATCHED"
    UNKNOWN = "UNKNOWN"


_PENDING_PROPOSAL_STATES = {"CREATED", "PRESENTED", "ACCEPTED", "PERMIT_ISSUED"}
_CLOSED_PROPOSAL_STATES = {"CANCELLED", "DECLINED", "EXPIRED"}
_ADMITTED_PROPOSAL_STATES = {"SUBMITTED", "TERMINAL"}
_TRANSPORT_UNAVAILABLE = {"REAL_TRANSPORT_REQUIRES_WAIT", "INTERACTION_REQUIRED"}
_PRE_DISPATCH_ERRORS = {
    "ACTION_CANCELLED_BEFORE_DISPATCH",
    "AUTHORIZATION_REQUIRED",
    "BACKEND_UNAVAILABLE",
    "NO_EXECUTOR",
}


def as_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _dispatch_state(
    result: dict[str, Any],
    action: dict[str, Any],
    receipt: dict[str, Any],
    admission: AdmissionState,
) -> DispatchState:
    explicit = action.get("dispatch_state", result.get("dispatch_state"))
    if explicit in tuple(DispatchState):
        return DispatchState(explicit)
    if action.get("state") == "QUEUED" or admission in {
        AdmissionState.PENDING_APPROVAL,
        AdmissionState.NOT_ADMITTED,
    }:
        return DispatchState.NOT_DISPATCHED
    if as_mapping(receipt.get("dispatch_result")).get("accepted") is True:
        return DispatchState.DISPATCHED
    transitions = receipt.get("transitions") or []
    if any(
        as_mapping(item).get("state") in {"COMMAND_DISPATCHED", "DISPATCHED"}
        for item in transitions
    ):
        return DispatchState.DISPATCHED
    if any(
        as_mapping(item).get("code") in _PRE_DISPATCH_ERRORS for item in receipt.get("errors") or []
    ):
        return DispatchState.NOT_DISPATCHED
    return DispatchState.UNKNOWN


def action_result(result: dict[str, Any]) -> dict[str, Any]:
    """Preserve the canonical result and add host-facing admission and dispatch facts."""

    action = as_mapping(result.get("action")) or result
    receipt = as_mapping(action.get("receipt"))
    proposal_state = as_mapping(result.get("proposal")).get("state")
    decision = result.get("decision")
    error_code = result.get("error_code") or action.get("error_code") or action.get("code")
    if (
        action.get("state") in {"QUEUED", "RUNNING", "FINISHED", "CANCELLED"}
        or receipt
        or proposal_state in _ADMITTED_PROPOSAL_STATES
    ):
        admission = AdmissionState.ADMITTED
    elif decision == "APPROVAL_PENDING" or proposal_state in _PENDING_PROPOSAL_STATES:
        admission = AdmissionState.PENDING_APPROVAL
    elif (
        decision == "CANCELLED"
        or error_code in _TRANSPORT_UNAVAILABLE
        or proposal_state in _CLOSED_PROPOSAL_STATES
    ):
        admission = AdmissionState.NOT_ADMITTED
    else:
        admission = AdmissionState.UNKNOWN
    dispatch = _dispatch_state(result, action, receipt, admission)
    metadata = {
        "admission_state": admission.value,
        "dispatch_state": dispatch.value,
        "command_dispatched": (
            None if dispatch is DispatchState.UNKNOWN else dispatch is DispatchState.DISPATCHED
        ),
        "needs_human": admission is AdmissionState.PENDING_APPROVAL
        or decision == "APPROVAL_CHANNEL_UNAVAILABLE"
        or error_code
        in {
            "ACTIVE_ACTION_REQUIRES_EMERGENCY_STOP",
            "OUTCOME_UNKNOWN",
            "OPERATOR_DECISION_UNKNOWN",
            "RECOVERY_REVIEW_REQUIRED",
        },
        "retryable": False,
        "evidence": {
            field: receipt[field]
            for field in ("evidence_level", "acknowledgement_stage")
            if field in receipt
        },
    }
    if action.get("action_id"):
        metadata["action_id"] = action["action_id"]
    return {**result, **metadata}
