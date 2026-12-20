"""Complete immutable fields returned by an App transport double."""

from typing import Any

from rosclaw.kernel.contracts import ActionEnvelope, action_intent_hash


def action_ticket(action: ActionEnvelope, state: str = "QUEUED") -> dict[str, Any]:
    return {
        "action_id": action.action_id,
        "session_id": action.session_id,
        "body_id": action.body_id,
        "execution_mode": action.execution_mode.value,
        "capability_id": action.capability_id,
        "action_intent_hash": action_intent_hash(action),
        "required_evidence": action.verification_policy.required_evidence.value,
        "deadline_at": action.to_dict()["deadline_at"],
        "orphan_policy": action.orphan_policy.value,
        "action_lease": {
            "ttl_ms": action.lease_ttl_ms,
            "renew_interval_ms": action.renew_interval_ms,
        },
        "state": state,
        "scheduler_state": state,
    }
