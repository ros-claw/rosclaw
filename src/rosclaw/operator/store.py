"""Bounded in-memory store for daemon-owned pending operator proposals."""

from __future__ import annotations

import copy
import json
import secrets
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from math import isfinite
from typing import TYPE_CHECKING, Any

from rosclaw.contracts.common import fact_digest, fact_json
from rosclaw.kernel import ActionEnvelope, AuthorizationContext, ExecutionMode
from rosclaw.kernel.contracts import action_intent_hash
from rosclaw.operator.protocol import OperatorProposal, ProposalState
from rosclaw.utils.files import check_json_fields

if TYPE_CHECKING:
    from rosclaw.daemon.protocol import PeerCredentials

MIN_PROPOSAL_TTL_SEC = 5.0
MAX_PROPOSAL_TTL_SEC = 300.0
MAX_DISPLAY_BYTES = 32_768


def proposal_id(action_id: str) -> str:
    """Index approval history by action without another mutable lookup table."""
    return "proposal_" + fact_digest({"action_id": action_id})


class OperatorProposalError(ValueError):
    """Structured proposal lifecycle validation failure."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class OperatorProposalStore:
    """Retain a bounded set of exact, UID-bound proposals for one daemon generation."""

    def __init__(self, *, capacity: int = 256) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self._proposals: dict[str, OperatorProposal] = {}
        self._action_requests: dict[str, str] = {}
        self._creating: dict[str, str] = {}
        self._lock = threading.RLock()

    def create(
        self,
        action: ActionEnvelope,
        *,
        display: dict[str, Any],
        origin_peer: PeerCredentials,
        daemon_instance_id: str,
        ttl_sec: float,
        now: datetime | None = None,
        client_reference: dict[str, str] | None = None,
        commit_new: Callable[[OperatorProposal], None] | None = None,
        lookup: Callable[[str], OperatorProposal | None] | None = None,
    ) -> OperatorProposal:
        """Create one immutable proposal and strip all caller approval claims."""

        ttl = self.validate_ttl(ttl_sec)
        if action.execution_mode not in {ExecutionMode.REAL, ExecutionMode.SHADOW}:
            raise OperatorProposalError(
                "PROPOSAL_REAL_ACTION_REQUIRED",
                "Operator proposals may contain only explicit REAL or SHADOW actions "
                "(FTC-100: SHADOW proposals exercise the full permission chain "
                "with actuation hard-blocked)",
            )
        if not action.body_snapshot_hash.strip():
            raise OperatorProposalError(
                "PROPOSAL_BODY_SNAPSHOT_REQUIRED",
                "REAL/SHADOW operator proposals require a body snapshot hash",
            )
        normalized_display = self.validate_display(display)
        current = (now or datetime.now(UTC)).astimezone(UTC)
        if action.deadline_at is None:
            raise OperatorProposalError(
                "ACTION_DEADLINE_EXPIRED",
                "Action deadline expired before proposal creation",
            )
        expires_at = min(current + timedelta(seconds=ttl), action.deadline_at)
        normalized_action = action.detached()
        normalized_action.authorization = AuthorizationContext()
        reference = self._client_reference(client_reference)
        intent = action_intent_hash(normalized_action)
        action_id = normalized_action.action_id

        def reconcile(existing: OperatorProposal) -> OperatorProposal:
            if (
                existing.origin_peer.uid != origin_peer.uid
                or existing.action_intent_hash != intent
                or existing.action != normalized_action
                or existing.client_reference != reference
                or fact_json(existing.display) != fact_json(normalized_display)
            ):
                raise OperatorProposalError(
                    "PROPOSAL_ACTION_ID_CONFLICT",
                    "action_id is already bound to a different operator proposal",
                )
            return existing

        with self._lock:
            existing_request = self._action_requests.get(action_id)
            if existing_request is not None:
                existing = self._proposals[existing_request]
                if existing.daemon_instance_id != daemon_instance_id:
                    raise OperatorProposalError(
                        "PROPOSAL_ACTION_ID_CONFLICT",
                        "action_id is already bound to a different operator proposal",
                    )
                self._expire_locked(existing, current)
                return reconcile(existing)
            if action_id in self._creating:
                raise OperatorProposalError(
                    "PROPOSAL_CREATION_PENDING",
                    "Admission is still pending. Reconcile using the original action ID.",
                )
            if len(self._creating) >= self.capacity:
                raise OperatorProposalError("PROPOSAL_STORE_FULL", "Proposal admissions busy")
            request_id = proposal_id(action_id)
            self._creating[action_id] = request_id
        try:
            # No I/O under the store lock. Historical reads consume no live slot
            # and cannot repopulate the decision/challenge map.
            prior = lookup(action_id) if lookup is not None else None
            if prior is not None:
                return reconcile(prior)
            if expires_at <= (now or datetime.now(UTC)):
                raise OperatorProposalError(
                    "ACTION_DEADLINE_EXPIRED", "Action deadline expired before proposal creation"
                )
            with self._lock:
                if len(self._proposals) + len(self._creating) > self.capacity:
                    self._evict_terminal_locked(require_audit=commit_new is not None)
                if len(self._proposals) + len(self._creating) > self.capacity:
                    raise OperatorProposalError(
                        "PROPOSAL_STORE_FULL", "Operator proposal store is full"
                    )
            proposal = OperatorProposal(
                request_id=request_id,
                action=normalized_action,
                action_intent_hash=intent,
                display=normalized_display,
                origin_peer=origin_peer,
                created_at=current,
                expires_at=expires_at,
                challenge_nonce=secrets.token_urlsafe(32),
                daemon_instance_id=daemon_instance_id,
                transitions=[{"state": ProposalState.CREATED.value, "at": _iso(current)}],
                client_reference=reference,
            )
            if commit_new is not None:
                commit_new(proposal)
            with self._lock:
                self._proposals[request_id] = proposal
                self._action_requests[action_id] = request_id
            return proposal
        finally:
            with self._lock:
                del self._creating[action_id]

    def creating(self, request_id: str) -> bool:
        with self._lock:
            return request_id in self._creating.values()

    def reserved(self, action_id: str) -> bool:
        with self._lock:
            return action_id in self._creating or action_id in self._action_requests

    def under_pressure(self) -> bool:
        with self._lock:
            return len(self._proposals) + len(self._creating) > self.capacity

    def get(
        self,
        request_id: str,
        *,
        now: datetime | None = None,
    ) -> OperatorProposal:
        with self._lock:
            proposal = self._proposals.get(request_id)
            if proposal is None:
                raise OperatorProposalError(
                    "PROPOSAL_NOT_FOUND", f"No operator proposal {request_id!r} exists"
                )
            self._expire_locked(proposal, now or datetime.now(UTC))
            return proposal

    def pending(self, *, now: datetime | None = None) -> list[OperatorProposal]:
        current = now or datetime.now(UTC)
        with self._lock:
            for proposal in self._proposals.values():
                self._expire_locked(proposal, current)
            return [
                proposal
                for proposal in self._proposals.values()
                if proposal.state in {ProposalState.CREATED, ProposalState.PRESENTED}
            ]

    def all(self, *, now: datetime | None = None) -> list[OperatorProposal]:
        """Return a stable snapshot after applying lazy expiry transitions."""

        current = now or datetime.now(UTC)
        with self._lock:
            for proposal in self._proposals.values():
                self._expire_locked(proposal, current)
            return list(self._proposals.values())

    def transition(
        self,
        proposal: OperatorProposal,
        state: ProposalState,
        *,
        now: datetime | None = None,
        operator_principal: str | None = None,
        decision_channel: str | None = None,
        decision_reason: str | None = None,
        failure_code: str | None = None,
        failure_message: str | None = None,
    ) -> OperatorProposal:
        current = (now or datetime.now(UTC)).astimezone(UTC)
        with self._lock:
            stored = self._proposals.get(proposal.request_id)
            if stored is not proposal:
                raise OperatorProposalError(
                    "PROPOSAL_NOT_FOUND", "Operator proposal no longer belongs to this store"
                )
            stored.state = ProposalState(state)
            stored.operator_principal = operator_principal or stored.operator_principal
            stored.decision_channel = decision_channel or stored.decision_channel
            stored.decision_reason = decision_reason or stored.decision_reason
            if state in {
                ProposalState.ACCEPTED,
                ProposalState.DECLINED,
                ProposalState.CANCELLED,
                ProposalState.INVALIDATED,
            }:
                stored.decided_at = current
            stored.failure_code = failure_code
            stored.failure_message = failure_message
            stored.transitions.append({"state": state.value, "at": _iso(current)})
            return stored

    def status(self, *, now: datetime | None = None) -> dict[str, int]:
        current = now or datetime.now(UTC)
        with self._lock:
            for proposal in self._proposals.values():
                self._expire_locked(proposal, current)
            counts = {state.value.lower(): 0 for state in ProposalState}
            for proposal in self._proposals.values():
                counts[proposal.state.value.lower()] += 1
            return {"total": len(self._proposals), "capacity": self.capacity, **counts}

    @staticmethod
    def validate_ttl(value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise OperatorProposalError("INVALID_PROPOSAL_TTL", "ttl_sec must be numeric")
        ttl = float(value)
        if not isfinite(ttl) or not MIN_PROPOSAL_TTL_SEC <= ttl <= MAX_PROPOSAL_TTL_SEC:
            raise OperatorProposalError(
                "INVALID_PROPOSAL_TTL",
                f"ttl_sec must be between {MIN_PROPOSAL_TTL_SEC:g} and {MAX_PROPOSAL_TTL_SEC:g}",
            )
        return ttl

    @staticmethod
    def validate_display(value: dict[str, Any]) -> dict[str, Any]:
        """Bound and detach the operator card before presentation or admission."""
        if not isinstance(value, dict):
            raise OperatorProposalError("INVALID_PROPOSAL_DISPLAY", "display must be an object")
        if not isinstance(value.get("parameters", {}), dict) or any(
            not isinstance(value.get(key, ""), str) for key in ("title", "summary", "risk_tier")
        ):
            raise OperatorProposalError(
                "INVALID_PROPOSAL_DISPLAY", "Review text must be strings and parameters an object"
            )
        try:
            check_json_fields(value)
            encoded = json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise OperatorProposalError(
                "INVALID_PROPOSAL_DISPLAY", "display must be finite JSON"
            ) from exc
        if len(encoded) > MAX_DISPLAY_BYTES:
            raise OperatorProposalError(
                "INVALID_PROPOSAL_DISPLAY",
                f"display exceeds {MAX_DISPLAY_BYTES} bytes",
            )
        return copy.deepcopy(value)

    @staticmethod
    def _client_reference(value: dict[str, str] | None) -> dict[str, str]:
        """agentd 绑定引用：不透明字符串对，白名单键 + 长度上限。"""
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise OperatorProposalError(
                "INVALID_CLIENT_REFERENCE", "client_reference must be an object"
            )
        allowed = {"agent_request_id", "mission_id"}
        result: dict[str, str] = {}
        for key, item in value.items():
            if key not in allowed:
                raise OperatorProposalError(
                    "INVALID_CLIENT_REFERENCE", f"unsupported client_reference key {key!r}"
                )
            if not isinstance(item, str) or not item.strip() or len(item) > 128:
                raise OperatorProposalError(
                    "INVALID_CLIENT_REFERENCE", f"client_reference.{key} must be 1..128 chars"
                )
            result[key] = item
        return result

    def _expire_locked(self, proposal: OperatorProposal, now: datetime) -> None:
        current = now.astimezone(UTC)
        if proposal.state in {ProposalState.CREATED, ProposalState.PRESENTED} and (
            current >= proposal.expires_at
            or proposal.action.deadline_at is None
            or current >= proposal.action.deadline_at
        ):
            proposal.state = ProposalState.EXPIRED
            proposal.decided_at = current
            proposal.failure_code = "PROPOSAL_EXPIRED"
            proposal.failure_message = "Operator proposal expired before a trusted decision"
            proposal.transitions.append({"state": ProposalState.EXPIRED.value, "at": _iso(current)})

    def _evict_terminal_locked(self, *, require_audit: bool) -> None:
        for request_id, proposal in tuple(self._proposals.items()):
            if not proposal.terminal or (
                require_audit and proposal.audited_transition_count < len(proposal.transitions)
            ):
                continue
            self._proposals.pop(request_id, None)
            self._action_requests.pop(proposal.action.action_id, None)
            if len(self._proposals) + len(self._creating) <= self.capacity:
                return


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


__all__ = [
    "MAX_PROPOSAL_TTL_SEC",
    "MIN_PROPOSAL_TTL_SEC",
    "OperatorProposalError",
    "OperatorProposalStore",
]
