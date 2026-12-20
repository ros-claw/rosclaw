"""Check terminal facts at both publication and consumption boundaries."""

from datetime import UTC, datetime
from typing import Any

from rosclaw.kernel.contracts import (
    RECEIPT_SCHEMA_VERSION,
    TERMINAL_ACTION_STATES,
    AcknowledgementStage,
    ActionEnvelope,
    ActionState,
    EvidenceLevel,
    ExecutionMode,
    ExecutionReceipt,
    valid_goal_id,
)


def parse_record_time(value: Any, field: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"persisted {field} must be an ISO timestamp")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"persisted {field} must be timezone-aware")
    return parsed.astimezone(UTC)


def valid_publication_attempt(action: ActionEnvelope, attempt: dict[str, Any]) -> bool:
    if not isinstance(attempt, dict):
        return False
    generation = attempt.get("daemon_generation")
    return (
        action.execution_mode is ExecutionMode.REAL
        and attempt.get("capability_id") == action.capability_id
        and set(attempt) == {"daemon_generation", "ros_goal_id", "capability_id"}
        and valid_goal_id(attempt.get("ros_goal_id"))
        and isinstance(generation, str)
        and generation.startswith("daemon_")
        and len(generation) == 39
        and all(c in "0123456789abcdef" for c in generation[7:])
    )


def validate_terminal_receipt(
    action: ActionEnvelope,
    receipt: dict[str, Any],
    scheduler_state: str,
    publication_attempt: dict[str, Any] | None = None,
) -> None:
    """Check the exact same evidence for durable recovery and downstream consumers."""
    if scheduler_state not in {"FINISHED", "CANCELLED"}:
        raise ValueError("Action is not terminal")
    expected = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "action_id": action.action_id,
        "mode": action.execution_mode.value,
        "execution_mode": action.execution_mode.value,
        "body_id": action.body_id,
        "body_snapshot_hash": action.body_snapshot_hash,
        "capability_id": action.capability_id,
    }
    if any(receipt.get(field) != value for field, value in expected.items()):
        raise ValueError("Execution receipt does not match its immutable action")
    try:
        raw_final_state = receipt.get("final_state")
        raw_evidence_level = receipt.get("evidence_level")
        if not isinstance(raw_final_state, str) or not isinstance(raw_evidence_level, str):
            raise ValueError("receipt enum fields must be strings")
        final_state = ActionState(raw_final_state)
        evidence_level = EvidenceLevel(raw_evidence_level)
        AcknowledgementStage(receipt.get("acknowledgement_stage", ""))
        started_at = parse_record_time(receipt.get("started_at"), "receipt.started_at")
        finished_at = parse_record_time(receipt.get("finished_at"), "receipt.finished_at")
    except (TypeError, ValueError) as exc:
        raise ValueError("Execution receipt has invalid typed fields") from exc
    if final_state not in TERMINAL_ACTION_STATES:
        raise ValueError("Execution receipt is not terminal")
    if scheduler_state == "CANCELLED" and final_state is not ActionState.CANCELLED:
        raise ValueError("Execution cancellation receipt is inconsistent")
    if finished_at < started_at:
        raise ValueError("Execution receipt timestamps are inconsistent")
    if (
        not isinstance(receipt.get("trace_id"), str)
        or not receipt["trace_id"].strip()
        or (action.parent_trace_id and action.parent_trace_id != receipt["trace_id"])
        or not isinstance(receipt.get("dispatch_result"), dict)
        or any(
            not isinstance(receipt.get(key), list)
            or not all(isinstance(item, dict) for item in receipt[key])
            for key in ("observations", "transitions", "errors")
        )
        or (
            receipt.get("verification_result") is not None
            and not isinstance(receipt["verification_result"], dict)
        )
    ):
        raise ValueError("Execution receipt evidence fields are invalid")

    if publication_attempt is not None and not valid_publication_attempt(
        action, publication_attempt
    ):
        raise ValueError("Invalid publication attempt")
    dispatch = receipt["dispatch_result"]
    accepted = dispatch.get("accepted")
    if accepted is not None and not isinstance(accepted, bool):
        raise ValueError("receipt dispatch acceptance is invalid")
    if (
        publication_attempt is not None
        and accepted is True
        and final_state in {ActionState.COMPLETED, ActionState.CANCELLED}
        and dispatch.get("ros_goal_id") != publication_attempt["ros_goal_id"]
    ):
        raise ValueError("terminal receipt does not match the admitted goal")
    if final_state is ActionState.COMPLETED:
        ExecutionReceipt.check_completion(
            action,
            evidence_level,
            receipt["dispatch_result"],
            receipt.get("verification_result"),
        )
    canonical = ExecutionReceipt(
        action_id=action.action_id,
        trace_id=receipt.get("trace_id", ""),
        mode=action.execution_mode,
        body_id=action.body_id,
        body_snapshot_hash=action.body_snapshot_hash,
        capability_id=action.capability_id,
        final_state=final_state,
        evidence_level=evidence_level,
    )
    if (
        receipt.get("verified") is not canonical.verified
        or receipt.get("trust_level") != canonical.trust_level
        or receipt.get("usable_for_real_execution") is not canonical.usable_for_real_execution
        or receipt.get("valid_for_promotion") is not canonical.valid_for_promotion
        or receipt.get("evidence_domain") != canonical.evidence_domain
    ):
        raise ValueError("Execution receipt trust fields are inconsistent")
