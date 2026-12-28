"""Single truthful facade for action submission."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rosclaw.contracts.common import fact_digest
from rosclaw.kernel.contracts import (
    AcknowledgementStage,
    ActionEnvelope,
    ActionExecutionResult,
    ActionState,
    EvidenceDomain,
    EvidenceLevel,
    ExecutionMode,
    ExecutionReceipt,
    StateTransition,
    evidence_domain_for_mode,
    utc_now,
)
from rosclaw.kernel.preflight_evidence import (
    STALE_EVIDENCE,
    PreflightEvidenceGuard,
    PreflightWindow,
)
from rosclaw.kernel.resource_manager import ResourceManager
from rosclaw.utils.files import check_json_fields

ActionExecutor = Callable[[ActionEnvelope], ActionExecutionResult]
DispatchAdmission = Callable[[], tuple[ActionState, str, str] | None]


@dataclass(frozen=True)
class _InFlight:
    """Pin the executor and original (pre-authorization) wire identity together."""

    envelope_digest: str
    executor: ActionExecutor | None
    ready: threading.Event = field(default_factory=threading.Event)


@dataclass
class PendingReceipt:
    """A single supervised submission. Only the daemon may publish its outcome."""

    owner: object
    envelope_digest: str
    receipt: ExecutionReceipt | None = None
    path: Path | None = None
    flight: _InFlight | None = None


@dataclass(frozen=True)
class _CachedReceipt:
    receipt: ExecutionReceipt
    envelope_digest: str


class ActionGateway:
    """Dispatch standalone actions or stage outcomes for one owning daemon."""

    def __init__(
        self,
        *,
        event_bus: Any | None = None,
        resource_manager: ResourceManager | None = None,
        tracer: Any | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._resources = resource_manager or ResourceManager()
        self._executors: dict[tuple[str, ExecutionMode], ActionExecutor] = {}
        self._preflight_guards: dict[str, PreflightEvidenceGuard] = {}
        self._receipts: dict[str, _CachedReceipt] = {}
        self._inflight: dict[str, _InFlight] = {}
        self._lock = threading.RLock()
        self._supervisor: object | None = None
        if tracer is None:
            from rosclaw.observability.tracer import get_tracer

            tracer = get_tracer(event_bus)
        self._tracer = tracer

    def bind_supervisor(self) -> object:
        """Exclusively attach this runtime for the lifetime of one daemon."""
        with self._lock:
            if self._supervisor is not None or self._inflight:
                raise RuntimeError("Cannot attach an active action gateway")
            self._supervisor = object()
            return self._supervisor

    def has_receipt(self, action_id: str) -> bool:
        with self._lock:
            return action_id in self._receipts

    def holds_action_resource(self, action: ActionEnvelope) -> bool:
        lease = self._resources.active_lease(action.body_id)
        return lease is not None and lease.action_id == action.action_id

    def register_executor(
        self,
        capability_id: str,
        mode: ExecutionMode,
        executor: ActionExecutor,
    ) -> None:
        if not capability_id.strip():
            raise ValueError("capability_id is required")
        if not callable(executor):
            raise TypeError("executor must be callable")
        with self._lock:
            self._executors[(capability_id, ExecutionMode(mode))] = executor

    def require_preflight_evidence(self, capability_id: str, guard: PreflightEvidenceGuard) -> None:
        """Install the daemon-owned verification requirement for a REAL capability."""
        with self._lock:
            self._preflight_guards[capability_id] = guard

    @property
    def registered_executors(self) -> tuple[str, ...]:
        """Return non-sensitive executor identifiers for status reporting."""

        with self._lock:
            return tuple(
                sorted(f"{capability_id}:{mode.value}" for capability_id, mode in self._executors)
            )

    def get_receipt(self, action_id: str) -> ExecutionReceipt | None:
        """Return an already-terminal receipt without exposing mutable storage."""

        with self._lock:
            cached = self._receipts.get(action_id)
        return deepcopy(cached.receipt) if cached else None

    def _snapshot(self, action: ActionEnvelope) -> tuple[ActionEnvelope, str] | ExecutionReceipt:
        """Validate and hash outside the scheduler and gateway locks."""
        try:
            snapshot = action.detached()
            return snapshot, fact_digest(snapshot.to_dict())
        except (TypeError, ValueError, AttributeError, KeyError, OverflowError, RecursionError):
            return self.failure_receipt(
                action, ActionState.BLOCKED, "INVALID_ACTION", "Invalid action envelope."
            )

    def _cached_result(self, action: ActionEnvelope, digest: str) -> ExecutionReceipt | None:
        cached = self._receipts.get(action.action_id)
        bound = cached or self._inflight.get(action.action_id)
        if bound is not None and bound.envelope_digest != digest:
            return self.failure_receipt(
                action, ActionState.BLOCKED, "ACTION_ID_CONFLICT", "Action ID already bound."
            )
        return deepcopy(cached.receipt) if cached is not None else None

    def request_executor_cancel(self, action: ActionEnvelope) -> bool:
        """Request cancellation only from the executor handling this exact action."""
        snapshot = self._snapshot(action)
        if isinstance(snapshot, ExecutionReceipt):
            return False
        request, digest = snapshot
        return self.cancel_admitted(request.action_id, digest) is True

    def cancel_admitted(self, action_id: str, envelope_digest: str) -> bool | None:
        """Use the daemon's already bound digest without serializing under its lock."""
        with self._lock:
            flight = self._inflight.get(action_id)
            if (
                flight is None
                or action_id in self._receipts
                or flight.envelope_digest != envelope_digest
            ):
                return False
        cancel = getattr(flight.executor, "request_cancel", None)
        if not callable(cancel):
            return False
        response = cancel(action_id)
        return response if isinstance(response, bool) else None

    def discard_receipt(self, action_id: str) -> bool:
        """Discard one terminal in-memory receipt after external retention."""

        with self._lock:
            if action_id in self._inflight:
                return False
            return self._receipts.pop(action_id, None) is not None

    def submit(
        self,
        action: ActionEnvelope,
        *,
        admit_dispatch: DispatchAdmission | None = None,
        pending: PendingReceipt | None = None,
    ) -> ExecutionReceipt:
        """Submit one action and return an idempotent evidence receipt."""

        snapshot = self._snapshot(action)
        if isinstance(snapshot, ExecutionReceipt):
            return snapshot
        action, dispatch_digest = snapshot
        with self._lock:
            if pending is not None and (
                self._supervisor is None
                or pending.owner is not self._supervisor
                or pending.flight is not None
                or admit_dispatch is None
            ):
                return self.failure_receipt(
                    action, ActionState.BLOCKED, "DAEMON_REQUIRED", "Invalid submission owner."
                )
            # The daemon augments authorization for the executor only. A retry
            # or cancellation is always identified by the caller's exact input.
            digest = pending.envelope_digest if pending is not None else dispatch_digest
            existing = self._cached_result(action, digest)
            if existing is not None:
                return existing
            flight = self._inflight.get(action.action_id)
            owner = flight is None
            if flight is None:
                if self._supervisor is not None and pending is None:
                    return self.failure_receipt(
                        action, ActionState.BLOCKED, "DAEMON_REQUIRED", "Submit through rosclawd."
                    )
                flight = _InFlight(
                    digest, self._executors.get((action.capability_id, action.execution_mode))
                )
                self._inflight[action.action_id] = flight

        if not owner:
            timeout = self._remaining_timeout(action)
            if flight.ready.wait(timeout=timeout):
                with self._lock:
                    existing = self._cached_result(action, digest)
                if existing is not None:
                    return existing
                return self.failure_receipt(
                    action,
                    ActionState.FAILED,
                    "INFLIGHT_ACTION_LOST",
                    "The in-flight action ended without producing a receipt.",
                )
            return self.failure_receipt(
                action,
                ActionState.TIMED_OUT,
                "DUPLICATE_ACTION_TIMEOUT",
                "Timed out waiting for the in-flight action with the same action_id.",
            )

        deferred = False
        try:
            try:
                receipt = self._execute(
                    action, admit_dispatch, pending, flight.executor, dispatch_digest
                )
                cached = deepcopy(receipt)
            except Exception as exc:  # noqa: BLE001
                receipt = self.failure_receipt(
                    action,
                    ActionState.FAILED,
                    "GATEWAY_INTERNAL_ERROR",
                    str(exc),
                )
                cached = deepcopy(receipt)
            if pending is not None:
                pending.receipt = cached
                pending.flight = flight
                deferred = True
                return receipt
            with self._lock:
                self._receipts[action.action_id] = _CachedReceipt(cached, digest)
            self._publish_receipt(receipt)
            return receipt
        finally:
            if not deferred:
                with self._lock:
                    self._inflight.pop(action.action_id).ready.set()

    def commit_receipt(
        self, pending: PendingReceipt, action: ActionEnvelope, receipt: ExecutionReceipt
    ) -> None:
        """Release duplicate callers only after the daemon determined the terminal fact."""
        with self._lock:
            if (
                self._supervisor is None
                or pending.owner is not self._supervisor
                or receipt.action_id != action.action_id
                or self._inflight.get(receipt.action_id) is not pending.flight
                or receipt.action_id in self._receipts
            ):
                raise RuntimeError("Submission no longer owns the receipt")
            self._receipts[receipt.action_id] = _CachedReceipt(
                deepcopy(receipt), pending.envelope_digest
            )
            if pending.flight is not None:
                self._inflight.pop(receipt.action_id).ready.set()

    def publish_receipt(self, pending: PendingReceipt, receipt: ExecutionReceipt) -> bool:
        """Mirror a committed fact without holding the scheduler or gateway lock."""
        copied = True
        if pending.path is not None and pending.path.as_uri() in receipt.artifacts:
            try:
                self._write_receipt(receipt, pending.path)
            except (OSError, ValueError, TypeError):
                copied = False
                logging.getLogger(__name__).exception("Could not mirror committed action receipt")
        return self._publish_receipt(receipt) and copied

    def reject(
        self,
        action: ActionEnvelope,
        *,
        code: str,
        message: str,
        state: ActionState = ActionState.BLOCKED,
    ) -> ExecutionReceipt:
        """Record a rejection only when no daemon owns the gateway."""

        snapshot = self._snapshot(action)
        if isinstance(snapshot, ExecutionReceipt):
            return snapshot
        action, digest = snapshot
        with self._lock:
            existing = self._cached_result(action, digest)
            if existing is not None:
                return existing
            if self._supervisor is not None:
                return self.failure_receipt(
                    action, ActionState.BLOCKED, "DAEMON_REQUIRED", "Submit through rosclawd."
                )
            if action.action_id in self._inflight:
                return self.failure_receipt(
                    action, ActionState.BLOCKED, "ACTION_IN_PROGRESS", "Await the original action."
                )
            receipt = self.failure_receipt(action, state, code, message)
            self._receipts[action.action_id] = _CachedReceipt(deepcopy(receipt), digest)
        self._publish_receipt(receipt)
        return receipt

    def _execute(
        self,
        action: ActionEnvelope,
        admit_dispatch: DispatchAdmission | None,
        pending: PendingReceipt | None,
        executor: ActionExecutor | None,
        dispatch_digest: str,
    ) -> ExecutionReceipt:
        started_at = utc_now()
        trace_id = action.parent_trace_id or f"trace_{uuid.uuid4().hex[:24]}"
        transitions = [
            StateTransition(ActionState.PROPOSED, reason="action_submitted"),
            StateTransition(ActionState.REQUEST_ACCEPTED, reason="request_accepted"),
        ]
        window = PreflightWindow.capture(action) if action.execution_mode is ExecutionMode.REAL else None

        with self._tracer.start_span(
            "kernel.submit_action",
            "SKILL",
            source="action_gateway",
            operation=action.capability_id,
            trace_id=trace_id,
            attributes={
                "action.id": action.action_id,
                "execution.mode": action.execution_mode.value,
                "risk.class": action.risk_class,
            },
            robot_id=action.body_id,
            session_id=action.session_id,
        ) as span:
            span.set_input(deepcopy(action.to_dict()))
            if (
                action.execution_mode in {ExecutionMode.SHADOW, ExecutionMode.REAL}
                and not action.body_snapshot_hash
            ):
                receipt = self.failure_receipt(
                    action,
                    ActionState.BLOCKED,
                    "BODY_SNAPSHOT_REQUIRED",
                    "Shadow and real actions require an immutable body snapshot hash.",
                    trace_id=trace_id,
                    started_at=started_at,
                    transitions=transitions,
                )
                span.set_output(receipt.to_dict())
                span.set_status("BLOCKED", "body snapshot required")
                return receipt

            if action.execution_mode is ExecutionMode.REAL and not action.authorization.approved:
                transitions.append(
                    StateTransition(
                        ActionState.AUTHORIZATION_REQUIRED,
                        reason="real_execution_requires_approval",
                    )
                )
                receipt = self.failure_receipt(
                    action,
                    ActionState.BLOCKED,
                    "AUTHORIZATION_REQUIRED",
                    "Real execution requires an approved AuthorizationContext.",
                    trace_id=trace_id,
                    started_at=started_at,
                    transitions=transitions,
                )
                span.set_output(receipt.to_dict())
                span.set_status("BLOCKED", "authorization required")
                return receipt

            if action.execution_mode is ExecutionMode.REAL and (
                not action.authorization.principal_id.strip()
                or not str(action.authorization.approval_id or "").strip()
            ):
                transitions.append(
                    StateTransition(
                        ActionState.AUTHORIZATION_REQUIRED,
                        reason="authorization_evidence_incomplete",
                    )
                )
                receipt = self.failure_receipt(
                    action,
                    ActionState.BLOCKED,
                    "AUTHORIZATION_EVIDENCE_INVALID",
                    "Real execution requires a principal_id and approval_id.",
                    trace_id=trace_id,
                    started_at=started_at,
                    transitions=transitions,
                )
                span.set_output(receipt.to_dict())
                span.set_status("BLOCKED", "authorization evidence invalid")
                return receipt

            if (
                action.execution_mode is ExecutionMode.REAL
                and action.capability_id not in action.authorization.scopes
                and "*" not in action.authorization.scopes
            ):
                transitions.append(
                    StateTransition(
                        ActionState.AUTHORIZATION_REQUIRED,
                        reason="capability_scope_not_approved",
                    )
                )
                receipt = self.failure_receipt(
                    action,
                    ActionState.BLOCKED,
                    "AUTHORIZATION_SCOPE_MISMATCH",
                    (
                        f"Approval '{action.authorization.approval_id}' does not include "
                        f"capability scope '{action.capability_id}'."
                    ),
                    trace_id=trace_id,
                    started_at=started_at,
                    transitions=transitions,
                )
                span.set_output(receipt.to_dict())
                span.set_status("BLOCKED", "authorization scope mismatch")
                return receipt

            if executor is None:
                receipt = self.failure_receipt(
                    action,
                    ActionState.FAILED,
                    "EXECUTOR_UNAVAILABLE",
                    (
                        f"No executor registered for capability '{action.capability_id}' "
                        f"in mode {action.execution_mode.value}."
                    ),
                    trace_id=trace_id,
                    started_at=started_at,
                    transitions=transitions,
                )
                span.set_output(receipt.to_dict())
                span.set_status("ERROR", "executor unavailable")
                return receipt

            if action.deadline_at is not None and action.deadline_at <= datetime.now(UTC):
                receipt = self.failure_receipt(
                    action,
                    ActionState.TIMED_OUT,
                    "ACTION_DEADLINE_EXPIRED",
                    "Action deadline expired before execution.",
                    trace_id=trace_id,
                    started_at=started_at,
                    transitions=transitions,
                )
                span.set_output(receipt.to_dict())
                span.set_status("ERROR", "deadline expired")
                return receipt

            transitions.extend(
                [
                    StateTransition(ActionState.GROUNDED, reason="executor_resolved"),
                    StateTransition(ActionState.WAITING_RESOURCE, reason=action.body_id),
                ]
            )
            lease_timeout = min(
                action.verification_policy.timeout_sec,
                self._remaining_timeout(action),
            )
            lease_handle = self._resources.acquire(
                action.body_id,
                action.action_id,
                timeout_sec=lease_timeout,
            )
            if lease_handle is None:
                receipt = self.failure_receipt(
                    action,
                    ActionState.TIMED_OUT,
                    "RESOURCE_LEASE_TIMEOUT",
                    f"Timed out waiting for exclusive resource '{action.body_id}'.",
                    trace_id=trace_id,
                    started_at=started_at,
                    transitions=transitions,
                )
                span.set_output(receipt.to_dict())
                span.set_status("ERROR", "resource lease timeout")
                return receipt

            with lease_handle:
                transitions.append(StateTransition(ActionState.SCHEDULED, reason="lease_acquired"))
                checked_evidence = {}
                if action.execution_mode is ExecutionMode.REAL:
                    preflight_guard = self._preflight_guards.get(action.capability_id)
                    if preflight_guard is not None:
                        check = preflight_guard.check(deepcopy(action))
                        if isinstance(check, tuple):
                            code, message = check
                            receipt = self.failure_receipt(
                                action,
                                ActionState.BLOCKED,
                                code,
                                message,
                                trace_id=trace_id,
                                started_at=started_at,
                                transitions=transitions,
                                resource_lease=lease_handle.lease.to_dict(),
                            )
                            span.set_output(receipt.to_dict())
                            span.set_status("BLOCKED", message)
                            return receipt
                        checked_evidence = check
                # P0-5: explicit ROBOT_ACTION / ROBOT_STATE child spans under
                # the SKILL span so a REAL trace proves physical actuation
                # (command + ACK) and physical observation (positions, forces,
                # temps, status bits) instead of only "command submitted".
                physical = action.execution_mode is ExecutionMode.REAL
                with self._tracer.start_span(
                    "kernel.robot_action",
                    "ROBOT_ACTION",
                    source="action_gateway",
                    operation=action.capability_id,
                    attributes={
                        "action.id": action.action_id,
                        "execution.mode": action.execution_mode.value,
                        "physical_actuation": physical,
                    },
                    robot_id=action.body_id,
                    session_id=action.session_id,
                ) as action_span:
                    action_span.set_input(deepcopy(self._action_command_summary(action)))
                    request = deepcopy(action)
                    # Commit executor ownership after all potentially blocking
                    # preflight and tracing setup. The daemon arbitrates this
                    # handoff against cancellation under its scheduler lock.
                    rejection: tuple[ActionState, str, str] | None = None
                    if admit_dispatch is not None:
                        if checked_evidence and window is not None and window.stale():
                            rejection = (ActionState.BLOCKED, *STALE_EVIDENCE)
                        else:
                            rejection = admit_dispatch()
                    # Standalone callbacks can block. For supervised dispatch the
                    # daemon owns this last check and the atomic transfer above.
                    if rejection is None and self._supervisor is None:
                        if checked_evidence and window is not None and window.stale():
                            rejection = (ActionState.BLOCKED, *STALE_EVIDENCE)
                        elif action.deadline_at is not None and action.deadline_at <= datetime.now(
                            UTC
                        ):
                            rejection = (
                                ActionState.TIMED_OUT,
                                "ACTION_DEADLINE_EXPIRED",
                                "Action deadline expired before execution.",
                            )
                    if rejection is not None:
                        state, code, message = rejection
                        receipt = self.failure_receipt(
                            action,
                            state,
                            code,
                            message,
                            trace_id=trace_id,
                            started_at=started_at,
                            transitions=transitions,
                            resource_lease=lease_handle.lease.to_dict(),
                        )
                        # Dispatch verdicts belong to executors. Preserve the separate
                        # scheduler observation even when no executor ran.
                        receipt.verification_result = {"executor_dispatch_started": False}
                        action_span.set_output({"code": code, "command_sent": False})
                        action_span.set_status("BLOCKED", message)
                        span.set_output(receipt.to_dict())
                        span.set_status("BLOCKED", message)
                        return receipt
                    try:
                        result = executor(request)
                        if request != action or fact_digest(request.to_dict()) != dispatch_digest:
                            raise ValueError("Executor changed the admitted action")
                        # A driver may reuse its buffers as soon as it returns.
                        result = deepcopy(result)
                    except Exception as exc:  # noqa: BLE001
                        action_span.set_output({"error": str(exc), "command_sent": "unknown"})
                        action_span.set_status("ERROR", str(exc))
                        receipt = self.failure_receipt(
                            action,
                            ActionState.FAILED,
                            "EXECUTOR_ERROR",
                            str(exc),
                            trace_id=trace_id,
                            started_at=started_at,
                            transitions=transitions,
                            resource_lease=lease_handle.lease.to_dict(),
                        )
                        span.set_output(receipt.to_dict())
                        span.set_status("ERROR", str(exc))
                        return receipt

                    expected_domain = evidence_domain_for_mode(action.execution_mode)
                    errors = list(result.errors)
                    final_state = result.final_state
                    try:
                        evidence = EvidenceLevel(result.evidence_level)
                    except (TypeError, ValueError):
                        evidence = EvidenceLevel.REQUESTED
                        final_state = ActionState.FAILED
                        errors.append(
                            {
                                "code": "INVALID_EVIDENCE_LEVEL",
                                "message": "Executor returned an unknown evidence level.",
                            }
                        )
                    try:
                        evidence_domain = (
                            EvidenceDomain(result.evidence_domain)
                            if result.evidence_domain is not None
                            else expected_domain
                        )
                    except (TypeError, ValueError):
                        evidence_domain = expected_domain
                        evidence = EvidenceLevel.REQUESTED
                        final_state = ActionState.FAILED
                        errors.append(
                            {
                                "code": "INVALID_EVIDENCE_DOMAIN",
                                "message": "Executor returned an unknown evidence domain.",
                            }
                        )
                    if evidence_domain is not expected_domain:
                        evidence_domain = expected_domain
                        evidence = EvidenceLevel.REQUESTED
                        final_state = ActionState.FAILED
                        errors.append(
                            {
                                "code": "EVIDENCE_DOMAIN_MISMATCH",
                                "message": (
                                    "Executor evidence domain does not match action execution "
                                    f"mode; expected {expected_domain.value}."
                                ),
                            }
                        )
                    if action.execution_mode is ExecutionMode.FIXTURE:
                        evidence = EvidenceLevel.SYNTHETIC
                        if final_state is ActionState.COMPLETED:
                            final_state = ActionState.DEGRADED

                    if (
                        action.execution_mode is not ExecutionMode.FIXTURE
                        and final_state is ActionState.COMPLETED
                        and not evidence.meets(action.verification_policy.required_evidence)
                    ):
                        final_state = (
                            ActionState.FAILED
                            if action.verification_policy.fail_closed
                            else ActionState.DEGRADED
                        )
                        errors.append(
                            {
                                "code": "VERIFICATION_REQUIREMENT_NOT_MET",
                                "message": (
                                    f"Executor produced {evidence.value}; action requires "
                                    f"{action.verification_policy.required_evidence.value}."
                                ),
                            }
                        )

                    if final_state is ActionState.COMPLETED:
                        try:
                            ExecutionReceipt.check_completion(
                                action, evidence, result.dispatch_result, result.verification_result
                            )
                        except ValueError as exc:
                            # Retain dispatch facts even when the success claim is impossible.
                            final_state = ActionState.FAILED
                            evidence = EvidenceLevel.REQUESTED
                            errors.append({"code": "INVALID_EXECUTOR_RESULT", "message": str(exc)})
                    action_span.set_output(
                        {
                            "dispatch_result": result.dispatch_result,
                            "driver_ack": result.driver_ack,
                            "final_state": final_state.value,
                            "evidence_level": evidence.value,
                            "evidence_domain": evidence_domain.value,
                            "executor_reported_evidence_level": str(
                                getattr(result.evidence_level, "value", result.evidence_level)
                            ),
                            "executor_reported_evidence_domain": (
                                str(
                                    getattr(result.evidence_domain, "value", result.evidence_domain)
                                )
                                if result.evidence_domain is not None
                                else None
                            ),
                            "errors": errors,
                        }
                    )
                    for artifact in result.artifacts:
                        action_span.add_evidence(artifact)
                    if final_state is ActionState.BLOCKED:
                        action_span.set_status("BLOCKED", self._result_reason(result))
                    elif final_state not in {ActionState.COMPLETED, ActionState.DEGRADED}:
                        action_span.set_status("ERROR", self._result_reason(result))

                if result.dispatch_result.get("accepted") or result.observations:
                    observed = physical and evidence in {
                        EvidenceLevel.PHYSICALLY_OBSERVED,
                        EvidenceLevel.TASK_VERIFIED,
                    }
                    with self._tracer.start_span(
                        "kernel.robot_state",
                        "ROBOT_STATE",
                        source="action_gateway",
                        operation=action.capability_id,
                        attributes={
                            "action.id": action.action_id,
                            "execution.mode": action.execution_mode.value,
                            "physical_observation": observed,
                        },
                        robot_id=action.body_id,
                        session_id=action.session_id,
                    ) as state_span:
                        state_span.set_output(
                            {
                                "observations": result.observations,
                                "verification_result": result.verification_result,
                                "evidence_level": evidence.value,
                                "evidence_domain": evidence_domain.value,
                            }
                        )
                        for artifact in result.artifacts:
                            state_span.add_evidence(artifact)
                        if final_state not in {ActionState.COMPLETED, ActionState.DEGRADED}:
                            state_span.set_status("ERROR", self._result_reason(result))

                transitions.extend(self._evidence_transitions(result, evidence))
                transitions.append(StateTransition(final_state, reason="executor_completed"))
                acknowledgement_stage = self._acknowledgement_stage(result, evidence)
                authorization_decision = dict(result.authorization_decision)
                if action.authorization.provenance:
                    authorization_decision["provenance"] = dict(action.authorization.provenance)
                policy_decision = result.policy_decision
                if checked_evidence:
                    policy_decision = {**policy_decision, "preflight_evidence": checked_evidence}
                receipt = ExecutionReceipt(
                    action_id=action.action_id,
                    trace_id=trace_id,
                    mode=action.execution_mode,
                    body_id=action.body_id,
                    body_snapshot_hash=action.body_snapshot_hash,
                    capability_id=action.capability_id,
                    policy_decision=policy_decision,
                    authorization_decision=authorization_decision,
                    resource_lease=lease_handle.lease.to_dict(),
                    simulation_result=result.simulation_result,
                    dispatch_result=result.dispatch_result,
                    driver_ack=result.driver_ack,
                    acknowledgement_stage=acknowledgement_stage,
                    observations=result.observations,
                    verification_result=result.verification_result,
                    final_state=final_state,
                    evidence_level=evidence,
                    evidence_domain=evidence_domain,
                    artifacts=list(result.artifacts),
                    errors=errors,
                    transitions=transitions,
                    started_at=started_at,
                    finished_at=utc_now(),
                )
                # Validate before either an artifact or a cached success escapes.
                check_json_fields(receipt.to_dict())
                if result.artifact_directory:
                    path = Path(result.artifact_directory).resolve() / "receipt.json"
                    if path.as_uri() not in receipt.artifacts:
                        receipt.artifacts.append(path.as_uri())
                    if pending is None:
                        self._write_receipt(receipt, path)
                    else:
                        pending.path = path
                span.set_output(receipt.to_dict())
                for artifact in receipt.artifacts:
                    span.add_evidence(artifact)
                if final_state is ActionState.BLOCKED:
                    span.set_status("BLOCKED", self._result_reason(result))
                elif final_state not in {ActionState.COMPLETED, ActionState.DEGRADED}:
                    span.set_status("ERROR", self._result_reason(result))
                return receipt

    @staticmethod
    def _evidence_transitions(
        result: ActionExecutionResult,
        evidence: EvidenceLevel,
    ) -> list[StateTransition]:
        transitions: list[StateTransition] = []
        if result.policy_decision.get("allowed") is True:
            transitions.append(
                StateTransition(ActionState.POLICY_VALIDATED, reason="policy_allowed")
            )
        if result.simulation_result and result.simulation_result.get("has_physics") is True:
            transitions.append(
                StateTransition(
                    ActionState.SIMULATION_VALIDATED,
                    reason="physics_simulation_completed",
                )
            )
        if result.authorization_decision.get("authorized") is True:
            transitions.append(
                StateTransition(ActionState.AUTHORIZED, reason="authorization_granted")
            )
        if result.dispatch_result.get("accepted") is True:
            transitions.append(
                StateTransition(ActionState.COMMAND_DISPATCHED, reason="command_dispatched")
            )
        acknowledgement = ActionGateway._driver_acknowledgement_stage(result)
        if acknowledgement is AcknowledgementStage.PROTOCOL_ACKNOWLEDGED:
            transitions.append(
                StateTransition(
                    ActionState.PROTOCOL_ACKNOWLEDGED,
                    reason="protocol_acknowledged",
                )
            )
        elif acknowledgement is AcknowledgementStage.DELIVERY_INFERRED:
            transitions.append(
                StateTransition(ActionState.DELIVERY_INFERRED, reason="delivery_inferred")
            )
        if evidence in {EvidenceLevel.PHYSICALLY_OBSERVED, EvidenceLevel.TASK_VERIFIED}:
            transitions.append(
                StateTransition(ActionState.EFFECT_OBSERVED, reason="effect_observed")
            )
        if evidence is EvidenceLevel.TASK_VERIFIED:
            transitions.append(
                StateTransition(ActionState.TASK_VERIFIED, reason="predicate_verified")
            )
        return transitions

    @staticmethod
    def _driver_acknowledgement_stage(
        result: ActionExecutionResult,
    ) -> AcknowledgementStage | None:
        if result.acknowledgement_stage in {
            AcknowledgementStage.PROTOCOL_ACKNOWLEDGED,
            AcknowledgementStage.DELIVERY_INFERRED,
        }:
            return AcknowledgementStage(result.acknowledgement_stage)
        if result.driver_ack:
            raw_stage = result.driver_ack.get("stage")
            if isinstance(raw_stage, str):
                try:
                    parsed = AcknowledgementStage(raw_stage.upper())
                except ValueError:
                    parsed = None
                if parsed in {
                    AcknowledgementStage.PROTOCOL_ACKNOWLEDGED,
                    AcknowledgementStage.DELIVERY_INFERRED,
                }:
                    return parsed
            if result.driver_ack.get("acknowledged") is True:
                return AcknowledgementStage.PROTOCOL_ACKNOWLEDGED
            if result.driver_ack.get("delivery_inferred") is True:
                return AcknowledgementStage.DELIVERY_INFERRED
        return None

    @staticmethod
    def _acknowledgement_stage(
        result: ActionExecutionResult,
        evidence: EvidenceLevel,
    ) -> AcknowledgementStage:
        if evidence is EvidenceLevel.TASK_VERIFIED:
            return AcknowledgementStage.TASK_VERIFIED
        if evidence is EvidenceLevel.PHYSICALLY_OBSERVED:
            return AcknowledgementStage.EFFECT_OBSERVED
        driver_stage = ActionGateway._driver_acknowledgement_stage(result)
        if driver_stage is not None:
            return driver_stage
        if result.acknowledgement_stage is not None:
            return AcknowledgementStage(result.acknowledgement_stage)
        if result.dispatch_result.get("accepted") is True:
            return AcknowledgementStage.COMMAND_DISPATCHED
        return AcknowledgementStage.REQUEST_ACCEPTED

    @staticmethod
    def _result_reason(result: ActionExecutionResult) -> str:
        if result.errors:
            return str(result.errors[0].get("message", result.errors[0]))
        return str(result.policy_decision.get("reason", result.final_state.value))

    @staticmethod
    def _action_command_summary(action: ActionEnvelope) -> dict[str, Any]:
        """Bounded command summary for the ROBOT_ACTION span input.

        Full joint-value payloads are NOT inlined: the span records a hash and
        count here, while the complete envelope lives on the SKILL span input
        and (when the executor provides an artifact directory) in the
        persisted receipt referenced via span evidence.
        """
        args = action.arguments or {}
        names = list(args.get("names") or [])
        values = list(args.get("values") or [])
        summary: dict[str, Any] = {
            "capability_id": action.capability_id,
            "representation": args.get("representation"),
            "units": args.get("units"),
            "joint_count": len(names),
            "names": names[:12],
            "permit_id": args.get("permit_id"),
            "speed": args.get("speed"),
            "force_limit_g": args.get("force_limit_g"),
            "observation_timestamp_ns": args.get("observation_timestamp_ns"),
        }
        if values:
            summary["values_count"] = len(values)
            summary["values_sha256"] = hashlib.sha256(
                json.dumps(values).encode("utf-8")
            ).hexdigest()
        return summary

    @staticmethod
    def _remaining_timeout(action: ActionEnvelope) -> float:
        if action.deadline_at is None:
            return max(0.0, action.verification_policy.timeout_sec)
        return max(0.0, (action.deadline_at - datetime.now(UTC)).total_seconds())

    def failure_receipt(
        self,
        action: ActionEnvelope,
        state: ActionState,
        code: str,
        message: str,
        *,
        trace_id: str | None = None,
        started_at: datetime | None = None,
        transitions: list[StateTransition] | None = None,
        resource_lease: dict[str, Any] | None = None,
    ) -> ExecutionReceipt:
        state_transitions = list(transitions or [StateTransition(ActionState.PROPOSED)])
        state_transitions.append(StateTransition(state, reason=code))
        return ExecutionReceipt(
            action_id=action.action_id,
            trace_id=trace_id or action.parent_trace_id or f"trace_{uuid.uuid4().hex[:24]}",
            mode=action.execution_mode,
            body_id=action.body_id,
            body_snapshot_hash=action.body_snapshot_hash,
            capability_id=action.capability_id,
            final_state=state,
            evidence_level=(
                EvidenceLevel.SYNTHETIC
                if action.execution_mode is ExecutionMode.FIXTURE
                else EvidenceLevel.REQUESTED
            ),
            evidence_domain=evidence_domain_for_mode(action.execution_mode),
            acknowledgement_stage=AcknowledgementStage.REQUEST_ACCEPTED,
            resource_lease=resource_lease,
            errors=[{"code": code, "message": message}],
            transitions=state_transitions,
            started_at=started_at or utc_now(),
            finished_at=utc_now(),
        )

    @staticmethod
    def _write_receipt(receipt: ExecutionReceipt, receipt_path: Path) -> None:
        from rosclaw.utils.files import publish_private

        publish_private(
            receipt_path,
            json.dumps(
                receipt.to_dict(), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
            ).encode(),
        )

    def _publish_receipt(self, receipt: ExecutionReceipt) -> bool:
        if self._event_bus is None:
            return True
        try:
            from rosclaw.core.event_bus import Event, EventPriority

            priority = (
                EventPriority.HIGH
                if receipt.final_state in {ActionState.BLOCKED, ActionState.FAILED}
                else EventPriority.NORMAL
            )
            self._event_bus.publish(
                Event(
                    topic="rosclaw.runtime.action.receipt",
                    payload=receipt.to_dict(),
                    source="action_gateway",
                    priority=priority,
                    trace_id=receipt.trace_id,
                )
            )
            return True
        except Exception:
            return False


__all__ = ["ActionExecutor", "ActionGateway"]
