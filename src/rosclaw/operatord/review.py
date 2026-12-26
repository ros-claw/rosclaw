"""Independent foreground review. No signing method on the compatibility socket."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from rosclaw.contracts.common import fact_json
from rosclaw.contracts.operator.decision import (
    ACCEPT,
    DECLINE,
    DecisionChallengeV1,
    OperatorDecisionProofV1,
    key_fingerprint,
    public_key_from_pem,
    verify_decision,
)
from rosclaw.daemon.client import DaemonClient, DaemonClientError
from rosclaw.kernel import ActionEnvelope, AuthorizationContext
from rosclaw.operator.protocol import check_proposal, proposal_challenge
from rosclaw.operatord import human
from rosclaw.operatord.enrollment import OperatorIdentity


@dataclass(frozen=True)
class Card:
    challenge: DecisionChallengeV1
    public_key: str
    action_id: str
    text: str
    expires: datetime


def checked_challenge(
    response: dict[str, Any], daemon: dict[str, Any], request_id: str
) -> tuple[DecisionChallengeV1, ActionEnvelope]:
    """Verify the pending daemon record and exact action before either review channel signs."""
    proposal = response["proposal"]
    challenge = DecisionChallengeV1.from_dict(response["challenge"])
    envelope = ActionEnvelope.from_dict(response["action"])
    public = daemon["public_key_pem"]
    public_key_from_pem(public)
    origin = proposal["origin"]["uid"]
    issued = datetime.fromisoformat(challenge.issued_at)
    expires = datetime.fromisoformat(challenge.expires_at)
    check_proposal(
        proposal, envelope, uid=origin, display=proposal["display"],
        reference=proposal["client_reference"],
    )
    if (
        origin < 0
        or proposal["request_id"] != request_id
        or proposal["state"] not in {"CREATED", "PRESENTED"}
        or proposal["decision_receipt"] is not None
        or response["challenge"] != challenge.payload()
        or not re.fullmatch("[a-zA-Z0-9_-]{43}", challenge.challenge_nonce)
        or challenge != proposal_challenge(proposal, challenge.challenge_nonce)
        or challenge.execution_mode not in ("SHADOW", "REAL")
        or daemon["daemon_key_id"] != key_fingerprint(public)
        or challenge.daemon_instance_id != daemon["daemon_instance_id"]
        or not issued <= datetime.now(UTC) < expires
        or envelope.authorization != AuthorizationContext()
        or fact_json(envelope.to_dict()) != fact_json(response["action"])
    ):
        raise ValueError("Mismatched or expired operator challenge")
    return challenge, envelope


def _card(client: DaemonClient, request_id: str, uid: int) -> Card:
    daemon_uid = client.expected_daemon_uid
    if daemon_uid is None or uid == daemon_uid:
        raise ValueError("Pin ROSCLAW_DAEMON_UID to the separate daemon service account")
    daemon = client.daemon_identity()
    response = client.get_operator_challenge(request_id)
    challenge, envelope = checked_challenge(response, daemon, request_id)
    public = daemon["public_key_pem"]
    origin = response["proposal"]["origin"]["uid"]
    if origin in {daemon_uid, uid}:
        raise ValueError("Independent operator required")
    expires = datetime.fromisoformat(challenge.expires_at)
    data = envelope.to_dict()
    # Never present caller-written display strings as a description of the command.
    del data["authorization"]
    body = json.dumps(
        {
            "proposal_id": request_id,
            "requester_uid": origin,
            "operator_uid": uid,
            "daemon_uid": daemon_uid,
            "daemon_instance_id": challenge.daemon_instance_id,
            "action_intent_hash": challenge.canonical_args_hash,
            "display_hash": challenge.display_hash,
            "challenge_prefix": challenge.challenge_nonce[:12],
            "expires_at": challenge.expires_at,
            "action": data,
        },
        ensure_ascii=True,
        allow_nan=False,
        indent=2,
        sort_keys=True,
    )
    if len(body) > 16384 or body.count("\n") > 240:
        raise ValueError("Action too large for a terminal review")
    text = (
        f"ROSClaw OPERATOR DECISION / {challenge.execution_mode}\n"
        f"{body}\n"
        f"{challenge.execution_mode} / Y accepts this exact action. N declines.\n"
        "Other input leaves the request undecided. Enter Y or N"
    )
    return Card(challenge, public, envelope.action_id, text, expires)


def sign_decision(
    identity: OperatorIdentity, challenge: DecisionChallengeV1, decision: str, method: str
) -> OperatorDecisionProofV1:
    proof = OperatorDecisionProofV1(
        enrollment_id=identity.enrollment_id,
        challenge=challenge,
        decision=decision,
        decided_at=datetime.now(UTC).isoformat(),
        human_confirmation_method=method,
    )
    return replace(proof, signature_b64=identity.sign(proof.signing_payload()))


def _outcome(
    response: dict[str, Any],
    card: Card,
    proof: OperatorDecisionProofV1,
    principal: str,
    *,
    reconciled: bool,
) -> dict[str, Any]:
    proposal = response["proposal"]
    receipt = verify_decision(proposal["decision_receipt"], proof, principal, card.public_key)
    accepted = proof.decision == ACCEPT
    allowed = {"SUBMITTED", "TERMINAL"} if accepted else {"DECLINED"}
    if (
        proposal["action_id"] != card.action_id
        or proposal["state"] not in allowed
        or proposal_challenge(proposal, receipt.challenge_nonce) != card.challenge
        or proposal["operator_principal"] != principal
        or proposal["decision_channel"] != "tty"
        or response["permit_exposed"] is not False
        or (not reconciled and response["decision_receipt"] != proposal["decision_receipt"])
    ):
        raise ValueError("Inconsistent daemon decision")
    return {
        "request_id": receipt.proposal_id,
        "action_id": card.action_id,
        "execution_mode": receipt.execution_mode,
        "decision": receipt.decision,
        "receipt_id": receipt.receipt_id,
        "decision_receipt_verified": True,
        "action_submitted": accepted,
        "execution_verified": False,
        "reconciled": reconciled,
    }


_REVIEW_FAILURES = (
    RuntimeError,
    ValueError,
    TypeError,
    KeyError,
    OSError,
    ArithmeticError,
    AttributeError,
    RecursionError,
)


def review(client: DaemonClient, identity: OperatorIdentity, request_id: str) -> dict[str, Any]:
    """Display once, recheck, send at most once and reconcile any uncertain reply by ID."""
    try:
        if not human.requester_is_foreground(os.getpid()):
            raise ValueError("Foreground terminal required")
        card = _card(client, request_id, identity.uid)
        seconds = min(human.CONFIRM_TIMEOUT_SEC, (card.expires - datetime.now(UTC)).total_seconds())
        if seconds <= 0:
            raise ValueError("Proposal expired")
        answer = human.confirm_on_tty(card.text, timeout_sec=seconds)
        if (
            type(answer.decision) is not bool
            or answer.method != "tty-yn"
            or not human.requester_is_foreground(os.getpid())
            or _card(client, request_id, identity.uid) != card
        ):
            raise ValueError("No valid confirmation for the original challenge")
    except DaemonClientError:
        raise
    except _REVIEW_FAILURES as exc:
        raise DaemonClientError(
            "OPERATOR_REVIEW_UNAVAILABLE",
            "Review failed. Check terminal, UID, enrollment and proposal status",
        ) from exc

    principal = f"user:local:{identity.uid}"
    decision = ACCEPT if answer.decision else DECLINE
    proof = sign_decision(identity, card.challenge, decision, "tty-yn")
    try:
        response = client.decide_operator_proposal(
            request_id,
            decision=decision,
            principal_id=principal,
            channel="tty",
            reason="Exact action reviewed on operator terminal",
            proof=proof.to_dict(),
        )
        return _outcome(response, card, proof, principal, reconciled=False)
    except (*_REVIEW_FAILURES, KeyboardInterrupt):
        pass
    try:
        return _outcome(
            client.get_operator_proposal(request_id), card, proof, principal, reconciled=True
        )
    except (*_REVIEW_FAILURES, KeyboardInterrupt) as exc:
        raise DaemonClientError(
            "OPERATOR_DECISION_UNKNOWN",
            f"Check proposal {request_id} and action {card.action_id}. Do not resubmit.",
        ) from exc
