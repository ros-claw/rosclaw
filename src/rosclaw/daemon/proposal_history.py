"""Read-only projection of authenticated operator events. Never restores a live grant."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from rosclaw.contracts.common import fact_json
from rosclaw.daemon.ledger import LedgerEvent
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.kernel import ActionEnvelope, AuthorizationContext
from rosclaw.kernel.contracts import action_intent_hash
from rosclaw.operator.protocol import OperatorProposal, signed_proposal_decision
from rosclaw.operator.protocol import ProposalState as State

_NEXT = {
    State.CREATED: {
        State.PRESENTED,
        State.ACCEPTED,
        State.DECLINED,
        State.CANCELLED,
        State.EXPIRED,
        State.INVALIDATED,
    },
    State.ACCEPTED: {State.PERMIT_ISSUED, State.INVALIDATED},
    State.PERMIT_ISSUED: {State.SUBMITTED, State.INVALIDATED},
    State.SUBMITTED: {State.TERMINAL, State.INVALIDATED},
}
_NEXT[State.PRESENTED] = _NEXT[State.CREATED] - {State.PRESENTED}


def _time(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("Missing timezone in operator history")
    return stamp.astimezone(UTC)


def _created(event: LedgerEvent) -> OperatorProposal:
    raw = event.payload["proposal"]
    origin = raw["origin"]
    action = ActionEnvelope.from_dict(event.payload["action"])
    proposal = OperatorProposal(
        request_id=event.entity_id,
        action=action,
        action_intent_hash=action_intent_hash(action),
        display=raw["display"],
        origin_peer=PeerCredentials(pid=origin["pid"], uid=origin["uid"], gid=-1),
        created_at=_time(raw["created_at"]),
        expires_at=_time(raw["expires_at"]),
        challenge_nonce=raw["challenge_nonce"],
        daemon_instance_id=raw["daemon_instance_id"],
        client_reference=raw["client_reference"],
        bound_review=raw.get("bound_review") is True,
        transitions=[{"state": State.CREATED.value, "at": raw["created_at"]}],
    )
    if (
        event.event_type != "OPERATOR_PROPOSAL_CREATED"
        or type(origin["uid"]) is not int
        or origin["uid"] < 0
        or action.authorization != AuthorizationContext()
        or action.deadline_at is None
        or not proposal.created_at < proposal.expires_at <= action.deadline_at
        or fact_json(proposal.operator_dict()) != fact_json(raw)
    ):
        raise ValueError("Invalid operator proposal origin")
    return proposal


def _receipt(proposal: OperatorProposal, row: dict[str, Any], public_key: str) -> None:
    if (
        proposal.state not in {State.SUBMITTED, State.DECLINED}
        or not proposal.operator_principal
        or row["decision"] != ("DECLINE" if proposal.state is State.DECLINED else "ACCEPT")
    ):
        raise ValueError("Unexpected decision receipt")
    if "decision_receipt" not in row:
        return  # Legacy events recorded only the digest. Never fabricate a signature.
    receipt = signed_proposal_decision(
        proposal.public_dict(),
        row["decision_receipt"],
        row["decision"],
        proposal.operator_principal,
        public_key,
    )
    if (
        receipt.receipt_id != row["receipt_id"]
        or receipt.challenge_nonce != proposal.challenge_nonce
    ):
        raise ValueError("Mismatched historical decision")
    proposal.decision_receipt = receipt.to_dict()


def read_history(events: list[LedgerEvent], public_key: str) -> tuple[OperatorProposal, str | None]:
    proposal = _created(events[0])
    permit_id = None
    decided = False
    for event in events[1:]:
        row = event.payload
        state = State(row["state"])
        restarted = (
            state is State.INVALIDATED and row.get("failure_code") == "PROPOSAL_DAEMON_RESTARTED"
        )
        if (
            row["request_id"] != proposal.request_id
            or row["action_id"] != proposal.action.action_id
            or (
                not restarted
                and (
                    row["daemon_instance_id"] != proposal.daemon_instance_id
                    or row["action_intent_hash"] != proposal.action_intent_hash
                )
            )
        ):
            raise ValueError("Inconsistent proposal binding")
        if event.event_type == "OPERATOR_DECISION_RECEIPT_ISSUED":
            if state != proposal.state or decided:
                raise ValueError("Invalid decision sequence")
            _receipt(proposal, row, public_key)
            decided = True
            continue
        if event.event_type != f"OPERATOR_PROPOSAL_{state.value}" or state not in _NEXT.get(
            proposal.state, set()
        ):
            raise ValueError("Invalid proposal transition")
        if state in {State.ACCEPTED, State.DECLINED}:
            proposal.operator_principal = row["operator_principal"]
            proposal.decision_channel = row["decision_channel"]
            proposal.decision_reason = row["decision_reason"]
        if state is State.PERMIT_ISSUED:
            permit_id = row["permit_id"]
            if not isinstance(permit_id, str) or not permit_id:
                raise ValueError("Missing proposal permit")
        if row.get("decided_at"):
            proposal.decided_at = _time(row["decided_at"])
        if state in {State.INVALIDATED, State.EXPIRED}:
            proposal.failure_code = row.get("failure_code") or f"PROPOSAL_{state.value}"
            proposal.failure_message = row.get("failure_message")
        proposal.state = state
        proposal.transitions.append(
            {"state": state.value, "at": row.get("transition_at", event.created_at)}
        )
    if proposal.state is not State.SUBMITTED and not proposal.terminal:
        raise ValueError("Missing daemon generation boundary")
    return proposal, permit_id
