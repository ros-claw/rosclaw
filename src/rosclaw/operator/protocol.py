"""Versioned, transport-neutral Operator Broker proposal contracts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from rosclaw.contracts.operator.decision import (
    DecisionChallengeV1,
    DecisionReceiptV1,
    OperatorDecisionProofV1,
    compute_display_hash,
    verify_decision,
)
from rosclaw.kernel import ActionEnvelope, AuthorizationContext
from rosclaw.kernel.contracts import action_intent_hash

if TYPE_CHECKING:
    from rosclaw.daemon.protocol import PeerCredentials

OPERATOR_PROPOSAL_SCHEMA_VERSION = "rosclaw.operator.proposal.v1"


class ProposalState(StrEnum):
    """Durable lifecycle states for one exact operator proposal."""

    CREATED = "CREATED"
    PRESENTED = "PRESENTED"
    ACCEPTED = "ACCEPTED"
    PERMIT_ISSUED = "PERMIT_ISSUED"
    SUBMITTED = "SUBMITTED"
    TERMINAL = "TERMINAL"
    DECLINED = "DECLINED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"
    INVALIDATED = "INVALIDATED"


class OperatorDecision(StrEnum):
    ACCEPT = "ACCEPT"
    DECLINE = "DECLINE"


_TERMINAL_PROPOSAL_STATES = frozenset(
    {
        ProposalState.TERMINAL,
        ProposalState.DECLINED,
        ProposalState.CANCELLED,
        ProposalState.EXPIRED,
        ProposalState.INVALIDATED,
    }
)


@dataclass
class OperatorProposal:
    """One exact action awaiting a decision from a trusted operator process."""

    request_id: str
    action: ActionEnvelope
    action_intent_hash: str
    display: dict[str, Any]
    origin_peer: PeerCredentials
    created_at: datetime
    expires_at: datetime
    challenge_nonce: str
    daemon_instance_id: str
    state: ProposalState = ProposalState.CREATED
    operator_principal: str | None = None
    decision_channel: str | None = None
    decision_reason: str | None = None
    decided_at: datetime | None = None
    failure_code: str | None = None
    failure_message: str | None = None
    transitions: list[dict[str, Any]] = field(default_factory=list)
    audited_transition_count: int = 0
    # 二次复核 R1/P0-6：创建方（agentd）携带的不透明绑定引用
    # {agent_request_id, mission_id}——daemon 不解释，原样进入
    # challenge/receipt，agentd 侧精确比对。
    client_reference: dict[str, str] = field(default_factory=dict)
    # daemon 签名的 DecisionReceiptV1（决定后填充，公开可读）。
    decision_receipt: dict[str, Any] | None = None
    # Ephemeral cleanup authority. Excluded from public views, proofs and recovery.
    owned_session_creation_id: str | None = field(default=None, repr=False)
    # A recovered proposal is historical and can never dispatch again.
    bound_review: bool = False
    # Assigned only after admission. Not part of the pre-dispatch decision.
    action_ref: str | None = None

    @property
    def terminal(self) -> bool:
        return self.state in _TERMINAL_PROPOSAL_STATES

    def public_dict(self) -> dict[str, Any]:
        """Return Agent-readable state without the decision challenge or Permit."""

        return self._to_dict(include_operator_challenge=False)

    def operator_dict(self) -> dict[str, Any]:
        """Return the trusted Operator Broker view including the one-time challenge."""

        return self._to_dict(include_operator_challenge=True)

    def _to_dict(self, *, include_operator_challenge: bool) -> dict[str, Any]:
        result = {
            "schema_version": OPERATOR_PROPOSAL_SCHEMA_VERSION,
            **({"bound_review": True} if self.bound_review else {}),
            "request_id": self.request_id,
            "action_id": self.action.action_id,
            "action_intent_hash": self.action_intent_hash,
            "body_id": self.action.body_id,
            "body_snapshot_hash": self.action.body_snapshot_hash,
            "capability_id": self.action.capability_id,
            "execution_mode": self.action.execution_mode.value,
            "risk_class": self.action.risk_class,
            "deadline_at": self.action.to_dict()["deadline_at"],
            "display": deepcopy(self.display),
            "origin": {
                "uid": self.origin_peer.uid,
                "pid": self.origin_peer.pid,
            },
            "daemon_instance_id": self.daemon_instance_id,
            "state": self.state.value,
            "created_at": _iso(self.created_at),
            "expires_at": _iso(self.expires_at),
            "operator_principal": self.operator_principal,
            "decision_channel": self.decision_channel,
            "decision_reason": self.decision_reason,
            "decided_at": _iso(self.decided_at),
            "failure": (
                {"code": self.failure_code, "message": self.failure_message}
                if self.failure_code
                else None
            ),
            "transitions": [dict(item) for item in self.transitions],
            "client_reference": dict(self.client_reference),
            "decision_receipt": (dict(self.decision_receipt) if self.decision_receipt else None),
        }
        if self.action_ref is not None and self.state in {ProposalState.SUBMITTED, ProposalState.TERMINAL}:
            result["action_ref"] = self.action_ref
        if include_operator_challenge:
            result["challenge_nonce"] = self.challenge_nonce
        return result


def check_proposal_key(proposal: dict[str, Any], *, allow_historical: bool) -> ProposalState:
    """Keep pre-index lookup keys readable only for closed records."""
    import re

    from rosclaw.operator.store import proposal_id

    action_id = proposal["action_id"]
    if not isinstance(action_id, str) or not action_id.strip():
        raise ValueError("Missing proposal action ID")
    state = ProposalState(proposal["state"])
    # UUID proposals predate indexed admission. Only a terminal, unowned
    # record can use a legacy lookup key. It can never restart supervision.
    request_id = proposal["request_id"]
    if request_id != proposal_id(action_id) and not (
        allow_historical
        and state in _TERMINAL_PROPOSAL_STATES
        and re.fullmatch(r"proposal_[0-9a-f]{32}", request_id)
    ):
        raise ValueError("Unrelated proposal ID")
    return state


def check_proposal(
    proposal: dict[str, Any],
    action: ActionEnvelope,
    *,
    uid: int,
    display: dict[str, Any],
    reference: dict[str, str],
    ttl_sec: float | None = None,
    allow_historical: bool = False,
) -> None:
    """Match a public approval status to its exact submitted parameters."""
    from rosclaw.contracts.common import fact_json

    check_proposal_key(proposal, allow_historical=allow_historical)
    expected = {
        "schema_version": OPERATOR_PROPOSAL_SCHEMA_VERSION,
        "action_id": action.action_id,
        "action_intent_hash": action_intent_hash(action),
        "body_id": action.body_id,
        "body_snapshot_hash": action.body_snapshot_hash,
        "capability_id": action.capability_id,
        "execution_mode": action.execution_mode.value,
        "risk_class": action.risk_class,
        "deadline_at": action.to_dict()["deadline_at"],
        "client_reference": reference,
    }
    created = datetime.fromisoformat(proposal["created_at"])
    expires = datetime.fromisoformat(proposal["expires_at"])
    if (
        created.tzinfo is None
        or expires.tzinfo is None
        or action.deadline_at is None
        or not created < expires <= action.deadline_at
        or (
            ttl_sec is not None
            and expires != min(created + timedelta(seconds=ttl_sec), action.deadline_at)
        )
        or any(proposal[key] != value for key, value in expected.items())
        or type(proposal["origin"]["uid"]) is not int
        or proposal["origin"]["uid"] != uid
        or fact_json(proposal["display"]) != fact_json(display)
        or not isinstance(proposal["daemon_instance_id"], str)
        or not proposal["daemon_instance_id"]
    ):
        raise ValueError("Mismatched operator proposal")


def form_review_digest(action: ActionEnvelope, display: dict[str, Any]) -> str:
    """Bind the exact host submission, mirroring daemon removal of approval claims."""
    from rosclaw.contracts.common import fact_digest

    data = action.to_dict()
    data["authorization"] = AuthorizationContext().to_dict()
    return fact_digest({"action": data, "display": display})


def proposal_challenge(proposal: dict[str, Any], nonce: str) -> DecisionChallengeV1:
    """Reconstruct the bound display and physical intent from public proposal fields."""
    reference = proposal["client_reference"]
    display = proposal["display"]
    digest = compute_display_hash(
        request_id=reference.get("agent_request_id") or proposal["request_id"],
        title=str(display.get("title", "")),
        summary=str(display.get("summary", "")),
        risk_tier=str(display.get("risk_tier", "")),
        parameters=dict(display.get("parameters", {})),
        body_hash=proposal["body_snapshot_hash"],
        expires_at=proposal["expires_at"],
    )
    return DecisionChallengeV1(
        proposal_id=proposal["request_id"],
        challenge_nonce=nonce,
        display_hash=digest,
        execution_mode=proposal["execution_mode"],
        capability_id=proposal["capability_id"],
        canonical_args_hash=proposal["action_intent_hash"],
        issued_at=proposal["created_at"],
        expires_at=proposal["expires_at"],
        daemon_instance_id=proposal["daemon_instance_id"],
        agent_request_id=reference.get("agent_request_id", ""),
        mission_id=reference.get("mission_id", ""),
    )


def _decision_proof(
    proposal: dict[str, Any], data: dict[str, Any], decision: str
) -> OperatorDecisionProofV1:
    challenge = proposal_challenge(proposal, data["challenge_nonce"])
    return OperatorDecisionProofV1(
        enrollment_id=data["operator_enrollment_id"],
        challenge=challenge,
        decision=decision,
        decided_at=data["decided_at"],
        human_confirmation_method=data["human_confirmation_method"],
    )


def check_public_decision(proposal: dict[str, Any], state: ProposalState) -> None:
    """Check internal consistency only. Lease transfer still needs signature verification."""
    data = proposal["decision_receipt"]
    if data is None:
        # A crash can separate durable admission from receipt issuance.
        return
    if state not in {ProposalState.SUBMITTED, ProposalState.TERMINAL, ProposalState.DECLINED}:
        raise ValueError("Unexpected decision receipt")
    decision = "DECLINE" if state is ProposalState.DECLINED else "ACCEPT"
    proof = _decision_proof(proposal, data, decision)
    expected = DecisionReceiptV1.for_proof(proof, proposal["operator_principal"], data["daemon_key_id"])
    if not isinstance(data["signature_b64"], str) or not data["signature_b64"] or data != {
        **expected.to_dict(include_signature=False), "signature_b64": data["signature_b64"]
    }:
        raise ValueError("Mismatched proposal decision")


def signed_proposal_decision(
    proposal: dict[str, Any], data: dict[str, Any], decision: str, principal: str, public_key: str
) -> DecisionReceiptV1:
    """Validate the daemon's signed historical statement against the original card."""
    proof = _decision_proof(proposal, data, decision)
    challenge = proof.challenge
    receipt = verify_decision(data, proof, principal, public_key)
    created = datetime.fromisoformat(challenge.issued_at)
    decided = datetime.fromisoformat(receipt.decided_at)
    expires = datetime.fromisoformat(challenge.expires_at)
    if (
        proposal["operator_principal"] != principal
        or any(stamp.tzinfo is None for stamp in (created, decided, expires))
        or not created <= decided < expires
    ):
        raise ValueError("Mismatched historical decision")
    return receipt


def checked_acceptance(
    proposal: dict[str, Any],
    identity: dict[str, Any],
    action: ActionEnvelope,
    *,
    request_id: str,
    intent_hash: str,
    generation: str | None,
    principal: str,
) -> DecisionReceiptV1:
    """Only history under the same daemon key may outlive a generation."""
    receipt = signed_proposal_decision(
        proposal, proposal["decision_receipt"], "ACCEPT", principal, identity["public_key_pem"]
    )
    if not (
        generation
        and proposal["request_id"] == request_id
        and proposal["action_id"] == action.action_id
        and proposal["body_id"] == action.body_id
        and proposal["body_snapshot_hash"] == action.body_snapshot_hash
        and proposal["deadline_at"] == action.to_dict()["deadline_at"]
        and proposal["risk_class"] == action.risk_class
        and receipt.canonical_args_hash == intent_hash == action_intent_hash(action)
        and receipt.daemon_instance_id == generation
        and receipt.capability_id == action.capability_id
        and receipt.execution_mode == action.execution_mode.value
        and receipt.daemon_key_id == identity["daemon_key_id"]
        and (
            proposal["state"] == "TERMINAL"
            or (proposal["state"] == "SUBMITTED" and generation == identity["daemon_instance_id"])
        )
    ):
        raise ValueError("Unrelated operator acceptance")
    return receipt


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    normalized = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return normalized.astimezone(UTC).isoformat().replace("+00:00", "Z")


__all__ = [
    "OPERATOR_PROPOSAL_SCHEMA_VERSION",
    "OperatorDecision",
    "OperatorProposal",
    "ProposalState",
]
