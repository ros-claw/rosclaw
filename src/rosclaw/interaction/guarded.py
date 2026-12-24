"""Generation-bound operator review shared by foreground and MCP clients."""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from time import monotonic, sleep
from typing import Any

from rosclaw.daemon.client import (
    DaemonClient,
    DaemonClientError,
    DaemonRequestError,
    DaemonResponseLostError,
    check_action_ticket,
)
from rosclaw.daemon.protocol import valid_action_ref
from rosclaw.interaction.inventory import ActionInventory
from rosclaw.interaction.results import safe_arguments
from rosclaw.kernel import (
    ActionEnvelope,
    AuthorizationContext,
    EvidenceLevel,
    ExecutionMode,
    OrphanPolicy,
)
from rosclaw.kernel.contracts import PackContractError, action_intent_hash
from rosclaw.kernel.receipt import validate_terminal_receipt
from rosclaw.operator.protocol import check_proposal, checked_acceptance, signed_proposal_decision
from rosclaw.operator.store import proposal_id

REVIEW_SECONDS = 60.0
_PENDING = {"CREATED", "PRESENTED"}
_NEGATIVE = {"CANCELLED", "EXPIRED", "DECLINED"}


def check_guarded_action(
    client: DaemonClient,
    action: ActionEnvelope,
    generation: str,
    *,
    binding: ActionInventory | None = None,
) -> None:
    """Check the peer, supervisor and exact capability before inviting an operator."""
    real = action.execution_mode is ExecutionMode.REAL
    if (
        action.execution_mode not in (ExecutionMode.SHADOW, ExecutionMode.REAL)
        or not isinstance(generation, str)
        or not generation.strip()
        or not action.body_snapshot_hash.strip()
        or action.authorization != AuthorizationContext()
        or not safe_arguments(action.arguments)
        or action.orphan_policy is not OrphanPolicy.STOP_ON_CLIENT_LOSS
        or action.deadline_at is None
        or action.deadline_at <= datetime.now(UTC)
        or not action.verification_policy.fail_closed
        or action.renew_interval_ms * 2 > action.lease_ttl_ms
        or real
        and not action.verification_policy.required_evidence.meets(
            EvidenceLevel.PHYSICALLY_OBSERVED
        )
    ):
        raise DaemonRequestError("INVALID_ARGUMENT", "Invalid guarded action or budget")
    if not real:
        return
    status = client.get_runtime_status()
    if status.get("daemon_instance_id") != generation:
        raise DaemonRequestError(
            "PROPOSAL_DAEMON_GENERATION_MISMATCH", "Refresh the Body inventory"
        )
    watchdog = status.get("watchdog")
    recovery = status.get("recovery")
    if (
        type(client.expected_daemon_uid) is not int
        or client.expected_daemon_uid == os.geteuid()
        or status.get("daemon_uid") != client.expected_daemon_uid
        or status.get("privilege_separated") is not True
        or status.get("southbound_owner") != "rosclawd"
        or status.get("running") is not True
        or status.get("supervision_state") != "ARMED"
        or status.get("observe_only") is not None
        or status.get("emergency_stop_latched") is not False
        or status.get("emergency_stop_in_flight") != 0
        or not isinstance(recovery, dict)
        or recovery.get("required") is not False
        or not isinstance(watchdog, dict)
        or watchdog.get("running") is not True
        or watchdog.get("healthy") is not True
        or watchdog.get("failures") != 0
        or client.security_check(status).get("boundary_ready") is not True
    ):
        raise DaemonRequestError(
            "GUARDED_BOUNDARY_UNAVAILABLE", "Check the pinned daemon and operator preflight"
        )
    try:
        if binding is None:
            inventory = client.get_capability_inventory()
            binding = ActionInventory.select(
                inventory, action.body_id, action.body_snapshot_hash, require_configured=True
            )
        if binding is None or binding.daemon_instance_id != generation:
            raise DaemonRequestError(
                "PROPOSAL_DAEMON_GENERATION_MISMATCH", "Refresh the Body inventory"
            )
        binding.bind(action)
        binding.require_ready(action.capability_id)
    except PackContractError as exc:
        raise DaemonRequestError(exc.code, "Check the configured Body and capability") from exc


def read_response(fn: Callable[..., dict[str, Any]], *args: str) -> dict[str, Any]:
    """One retry of a read only. Creation has its own reconciliation protocol."""
    try:
        return fn(*args)
    except DaemonResponseLostError:
        return fn(*args)


def submitted_ref(proposal: dict[str, Any]) -> str:
    """Require the admission link before a separate status RPC or lease transfer."""
    ref = proposal.get("action_ref")
    if not isinstance(ref, str) or not valid_action_ref(ref):
        raise ValueError("Missing admission reference for reviewed action")
    return ref


@dataclass(frozen=True)
class BoundReview:
    """Facts retained by the creator of a proposal while an operator reviews it."""

    generation: str
    display: dict[str, Any]
    created_at: str
    ttl_sec: float

    def check(self, client: DaemonClient, action: ActionEnvelope, proposal: dict[str, Any]) -> str:
        """Verify ownership and signed decisions before any lease can transfer."""
        rid = proposal_id(action.action_id)
        check_proposal(
            proposal,
            action,
            uid=os.geteuid(),
            display=self.display,
            reference={},
            ttl_sec=self.ttl_sec,
        )
        if (
            proposal.get("bound_review") is not True
            or proposal["daemon_instance_id"] != self.generation
            or proposal["created_at"] != self.created_at
        ):
            raise ValueError("Mismatched approval record")
        state = str(proposal["state"])
        if state in _PENDING:
            if proposal["decision_receipt"] is not None:
                raise ValueError("Contradictory decision")
            return state
        if state in {"EXPIRED", "CANCELLED"} and proposal["decision_receipt"] is None:
            return state
        identity = read_response(client.daemon_identity)
        principal = proposal["operator_principal"]
        if state == "DECLINED":
            receipt = signed_proposal_decision(
                proposal,
                proposal["decision_receipt"],
                "DECLINE",
                principal,
                identity["public_key_pem"],
            )
            if receipt.daemon_key_id != identity["daemon_key_id"]:
                raise ValueError("Different signing key")
        else:
            receipt = checked_acceptance(
                proposal,
                identity,
                action,
                request_id=rid,
                intent_hash=action_intent_hash(action),
                generation=self.generation,
                principal=principal,
            )
        if action.execution_mode is ExecutionMode.REAL and (
            not re.fullmatch(r"user:local:(0|[1-9][0-9]*)", principal)
            or int(principal.split(":")[-1]) in {os.geteuid(), client.expected_daemon_uid}
            or receipt.human_confirmation_method != "tty-yn"
            or proposal["decision_channel"] != "tty"
        ):
            raise ValueError("Missing independent review")
        return state

    def renewal_ticket(self, client: DaemonClient, action: ActionEnvelope) -> dict[str, Any] | None:
        """Return None while pending, an empty result when done, or the verified live ticket."""
        response = read_response(client.get_operator_proposal, proposal_id(action.action_id))
        if response["permit_exposed"] is not False:
            raise ValueError("Unexpected review response")
        state = self.check(client, action, response["proposal"])
        if state in _PENDING:
            return None
        if state != "SUBMITTED":
            return {}
        ref = submitted_ref(response["proposal"])
        ticket = read_response(
            lambda: client.get_action_status(action.action_id, expected_action_ref=ref)
        )
        check_action_ticket(ticket, action)
        return ticket if ticket["state"] in {"QUEUED", "RUNNING"} else {}


def _await_review(
    client: DaemonClient,
    action: ActionEnvelope,
    generation: str,
    display: dict[str, Any],
    proposal: dict[str, Any],
    until: float,
    notify: Callable[[str, str], None] | None,
) -> dict[str, Any]:
    rid = proposal_id(action.action_id)
    review = BoundReview(generation, display, proposal["created_at"], REVIEW_SECONDS)
    while True:
        state = review.check(client, action, proposal)
        if state in _PENDING:
            if notify is not None:
                try:
                    notify(action.action_id, rid)
                except BaseException:
                    # Local interruption before waiting. Never repeat a withdrawal
                    # after an ambiguous reply or a signed decision.
                    with suppress(DaemonClientError, OSError):
                        client.cancel_operator_proposal(rid, expected_daemon_instance_id=generation)
                    raise
                notify = None
            remaining = until - monotonic()
            if remaining <= 0:
                try:
                    response = client.cancel_operator_proposal(rid, expected_daemon_instance_id=generation)
                except DaemonClientError as exc:
                    if exc.code not in {"PROPOSAL_NOT_PENDING", "OPERATOR_DECISION_UNKNOWN"}:
                        raise
                    response = read_response(client.get_operator_proposal, rid)
                if response["proposal"]["state"] in _PENDING:
                    raise ValueError("Unconfirmed cancellation")
            else:
                sleep(min(0.1, remaining))
                response = read_response(client.get_operator_proposal, rid)
            proposal = response["proposal"]
            if response["permit_exposed"] is not False:
                raise ValueError("Unexpected response")
            continue
        return proposal


def request_guarded_action(
    client: DaemonClient,
    action: ActionEnvelope,
    generation: str,
    on_pending: Callable[[str, str], None] | None,
) -> dict[str, Any]:
    action = action.detached()
    check_guarded_action(client, action, generation)
    assert action.deadline_at is not None
    aid = action.action_id
    rid = proposal_id(aid)
    creation_id = uuid.uuid4().hex
    display = {
        "title": action.capability_id,
        "risk_tier": action.risk_class.upper(),
        "parameters": action.arguments,
    }
    until = monotonic() + min(
        REVIEW_SECONDS, (action.deadline_at - datetime.now(UTC)).total_seconds()
    )
    owned = False
    tracked_ref = None
    state = ""
    try:
        response = client.create_operator_proposal(
            action,
            display=display,
            ttl_sec=REVIEW_SECONDS,
            session_creation_id=creation_id,
            expected_daemon_instance_id=generation,
        )
        if response["session_created_by_request"] is not True:
            raise ValueError("Another invocation owns this review")
        owned = True
        proposal = _await_review(
            client, action, generation, display, response["proposal"], until, on_pending
        )
        state = proposal["state"]
        if state not in _NEGATIVE:
            ref = submitted_ref(proposal)
            # Check the entire ticket before adopting a lease. The read is owner-checked.
            if state == "SUBMITTED":
                status = read_response(
                    lambda: client.track_action_lease(aid, expected=action, expected_action_ref=ref)
                )
                tracked_ref = status.get("action_ref")
            else:
                status = read_response(
                    lambda: client.get_action_status(aid, expected_action_ref=ref)
                )
            check_action_ticket(status, action)
            if status["state"] in {"QUEUED", "RUNNING"}:
                if state != "SUBMITTED":
                    raise ValueError("A terminal review cannot transfer a lease")
                end = monotonic() + action.verification_policy.timeout_sec + 1
                status = read_response(
                    lambda: client.wait_for_action(
                        aid, timeout_sec=max(0.0, end - monotonic()), expected_action_ref=tracked_ref
                    )
                )
                check_action_ticket(status, action)
            validate_terminal_receipt(
                action, status["receipt"], status["state"], status.get("publication_attempt")
            )
            return status
    except Exception as exc:
        if (
            not owned
            and isinstance(exc, DaemonRequestError)
            and exc.code
            in {
                "DAEMON_UPGRADE_REQUIRED",
                "RUNTIME_DISARMED",
                "PROPOSAL_DAEMON_GENERATION_MISMATCH",
                "PROPOSAL_LEDGER_REQUIRED",
                "INVALID_PROPOSAL_DISPLAY",
            }
        ):
            raise
        raise DaemonRequestError(
            "OPERATOR_DECISION_UNKNOWN",
            "Inspect the original proposal and action before proceeding.",
            details={"action_id": aid, "request_id": rid, "dispatch_state": "UNKNOWN"},
        ) from exc
    finally:
        if tracked_ref is not None:
            client.stop_tracking_action_lease(aid, expected_action_ref=tracked_ref)
        with suppress(DaemonClientError, OSError):
            client.close_owned_session(
                action.session_id, creation_id=creation_id, reason="foreground_review_finished"
            )
    raise DaemonRequestError(
        "PROPOSAL_" + state,
        "Review ended without authorization",
        details={"action_id": aid, "request_id": rid, "dispatch_state": "NOT_SUBMITTED"},
    )
