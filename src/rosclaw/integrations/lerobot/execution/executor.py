"""Single-step receding-horizon executor (plan §7.1, §8.1).

Pipeline for every step::

    mapped action candidate
      → verify permit (hashes, representation, unit, expiry)
      → build request with freshness deadline (max_action_age_ms)
      → executor boundary checks (fresh, dim, range, step delta)
      → send exactly one command
      → read feedback
      → verify returned feedback (position/force/temp/status)
      → Practice events

Open-loop chunks, background motion and multi-step dispatch are forbidden by
construction: one call = one step = one command.
"""

from __future__ import annotations

import math
import time
import uuid
from collections.abc import Callable
from typing import Any

from rosclaw.body.execution.interface import (
    BodyExecutor,
    ExecutorCommunicationError,
    ExecutorSafetyError,
)
from rosclaw.body.rh56.transport import CommandDelivery
from rosclaw.body.rh56.transport_profile import TransportProfile
from rosclaw.integrations.lerobot.execution.arming import ArmingController
from rosclaw.integrations.lerobot.execution.feedback_verifier import FeedbackVerifier
from rosclaw.integrations.lerobot.execution.permit import PermitError, PermitManager
from rosclaw.integrations.lerobot.execution.schema import (
    ActionExecutionRequest,
    ActionExecutionResult,
    ExecutionPermit,
)
from rosclaw.integrations.lerobot.execution.state import ExecutionState
from rosclaw.integrations.lerobot.execution.watchdog import (
    ExecutionWatchdog,
    WatchdogTrip,
)
from rosclaw.kernel import ExecutionMode

# Plan §8.2: observation→command freshness budget.
DEFAULT_MAX_ACTION_AGE_MS = 300.0


class SingleStepExecutor:
    """Execute one action candidate under permit + watchdog supervision."""

    def __init__(
        self,
        *,
        executor: BodyExecutor,
        profile: TransportProfile,
        permit_manager: PermitManager,
        arming: ArmingController,
        verifier: FeedbackVerifier,
        execution_mode: ExecutionMode,
        watchdog: ExecutionWatchdog | None = None,
        max_action_age_ms: float = DEFAULT_MAX_ACTION_AGE_MS,
        event_sink: Callable[[str, dict[str, Any]], None] | None = None,
    ):
        self.executor = executor
        self.profile = profile
        self.permit_manager = permit_manager
        self.arming = arming
        self.verifier = verifier
        self.execution_mode = ExecutionMode(execution_mode)
        self.watchdog = watchdog or ExecutionWatchdog()
        self.max_action_age_ms = max_action_age_ms
        self._event_sink = event_sink or (lambda etype, payload: None)
        self.commands_executed = 0
        self.fixture_actions_executed = 0
        self.hardware_actions_executed = 0

    # ------------------------------------------------------------------

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        self._event_sink(event_type, payload)

    def execute_candidate(
        self,
        *,
        permit_id: str,
        proposal_id: str,
        names: list[str],
        values: list[float],
        representation: str,
        units: str,
        hashes: dict[str, str],
        speed: int,
        force_limit_g: float,
        observation_timestamp_ns: int,
        settle_ms: float = 0.0,
        body_id: str | None = None,
    ) -> ActionExecutionResult:
        """Execute one mapped candidate.  Never sends more than one command."""
        if not self.arming.step_slot.acquire(blocking=False):
            return self._result(
                status="blocked", error_code="step_busy", message="Previous step still in progress"
            )
        try:
            return self._run_step(
                permit_id=permit_id,
                proposal_id=proposal_id,
                names=names,
                values=values,
                representation=representation,
                units=units,
                hashes=hashes,
                speed=speed,
                force_limit_g=force_limit_g,
                observation_timestamp_ns=observation_timestamp_ns,
                settle_ms=settle_ms,
                body_id=body_id,
            )
        finally:
            self.arming.step_slot.release()

    def _run_step(
        self,
        *,
        permit_id: str,
        proposal_id: str,
        names: list[str],
        values: list[float],
        representation: str,
        units: str,
        hashes: dict[str, str],
        speed: int,
        force_limit_g: float,
        observation_timestamp_ns: int,
        settle_ms: float = 0.0,
        body_id: str | None = None,
    ) -> ActionExecutionResult:
        transport = getattr(self.executor, "transport", None)
        transport_mode = str(getattr(transport, "execution_mode", "UNKNOWN")).upper()
        # Mode must match the transport exactly: FIXTURE drives only synthetic
        # transports; REAL drives only a verified real transport registered
        # behind the Runtime ActionGateway.  Every other pairing fails closed
        # so a fixture can never act as hardware (or vice versa).
        mode_ok = (
            self.execution_mode is ExecutionMode.FIXTURE and transport_mode == "FIXTURE"
        ) or (self.execution_mode is ExecutionMode.REAL and transport_mode == "REAL")
        if not mode_ok:
            return self._result(
                status="blocked",
                error_code="RUNTIME_ACTION_GATEWAY_REQUIRED",
                message=(
                    "RH56 physical execution requires a verified REAL executor registered "
                    "with Runtime.submit_action(); no command was dispatched."
                ),
            )

        # 1. State machine: must be ARMED.
        if not self.arming.machine.can_execute:
            return self._result(
                status="blocked",
                error_code="not_armed",
                message=f"state {self.arming.machine.state.value} cannot execute",
            )

        if not permit_id or permit_id != self.arming.armed_permit_id:
            return self._result(
                status="blocked", error_code="permit_not_armed", message="Permit is not armed"
            )
        if names != self.profile.action_order or len(set(names)) != len(names):
            return self._result(
                status="blocked",
                error_code="actuator_order_mismatch",
                message="Names must match the exact actuator order",
            )

        low, high = self.profile.position_range
        if (
            not isinstance(values, list)
            or len(values) != self.profile.actuator_count
            or any(type(v) not in (int, float) or not low <= v <= high for v in values)
            or type(speed) is not int
            or speed < 0
            or type(force_limit_g) not in (int, float)
            or not 0 <= force_limit_g < math.inf
            or type(settle_ms) not in (int, float)
            or not 0 <= settle_ms <= self.verifier.position_timeout_ms
            or not isinstance(hashes, dict)
        ):
            return self._result(
                status="blocked", error_code="invalid_step", message="Invalid step arguments"
            )

        # 2. Watchdog: transport + abort before doing anything.
        try:
            self.watchdog.check_abort()
            self.watchdog.check_transport(self.executor_transport())
        except WatchdogTrip as trip:
            return self._fault_result(trip, proposal_id)

        # 3. Permit validation (hashes, representation, unit, expiry).
        bound_body = self.arming_permit_body(hashes) if body_id is None else body_id

        def validated_permit() -> ExecutionPermit:
            if self.arming.armed_permit_id != permit_id:
                raise PermitError("permit_not_armed: authority changed during the step")
            return self.permit_manager.validate(
                permit_id,
                body_id=bound_body,
                policy_contract_hash=hashes.get("policy_contract_hash", ""),
                body_hash=hashes.get("body_hash", ""),
                calibration_hash=hashes.get("calibration_hash", ""),
                mapping_hash=hashes.get("mapping_hash", ""),
                transport_profile_hash=hashes.get("transport_profile_hash", ""),
                representation=representation,
                units=units,
                execution_mode=self.execution_mode.value,
            )

        try:
            permit = validated_permit()
        except PermitError as exc:
            self._emit("execution.step.blocked", {"reason": str(exc), "proposal_id": proposal_id})
            return self._result(
                status="blocked",
                error_code=str(exc).split(":", 1)[0],
                message=str(exc),
            )

        # 4. Freshness: observation → command must fit the age budget.
        now = time.monotonic_ns()
        if (
            type(observation_timestamp_ns) is not int
            or not 0 < observation_timestamp_ns <= now
            or not math.isfinite(self.max_action_age_ms)
            or self.max_action_age_ms <= 0
        ):
            return self._result(
                status="blocked",
                error_code="invalid_observation_time",
                message="Expected a local nonfuture monotonic capture time and a positive age budget",
            )
        deadline = observation_timestamp_ns + int(self.max_action_age_ms * 1e6)
        age_ms = (now - observation_timestamp_ns) / 1e6
        if now >= deadline:
            self._emit(
                "execution.step.blocked",
                {"reason": "stale_action", "age_ms": age_ms, "proposal_id": proposal_id},
            )
            return self._result(
                status="stale_action",
                error_code="stale_action",
                message=f"observation age {age_ms:.1f} ms > {self.max_action_age_ms} ms",
            )

        # 5. Build the request with an absolute freshness deadline.
        request = ActionExecutionRequest(
            proposal_id=proposal_id,
            candidate_id=f"cand_{uuid.uuid4().hex[:10]}",
            permit_id=permit_id,
            body_id=permit.body_id,
            representation=representation,
            units=units,
            names=list(names),
            values=[float(v) for v in values],
            speed=min(int(speed), permit.max_speed),
            force_limit_g=min(float(force_limit_g), permit.max_force_g),
            valid_until_monotonic_ns=min(deadline, permit.expires_at_monotonic_ns),
        )
        self._emit(
            "execution.command.requested",
            {"proposal_id": proposal_id, "request": request.to_dict()},
        )

        # 6. Executor boundary: freshness/dim/range/step-delta + one command.
        # Setpoint hold band (exp3 real-hardware finding): the firmware coasts
        # one servo cycle when a setpoint CHANGES to ≈ the current position
        # (zero error → ~15-17 raw dip on gravity-loaded joints).  Rewriting
        # an UNCHANGED setpoint does not re-plan.  The band therefore covers
        # only near-zero deltas (5 raw — the dip was measured at |Δ|<=2);
        # anything larger is real motion and must re-plan.  This is a device
        # constant, deliberately NOT the position tolerance: using the
        # tolerance as the band starves small deliberate steps.
        hold_tolerance: list[float] | None = None
        calibration = getattr(self.verifier, "calibration", None)
        if calibration is not None:
            hold_tolerance = [5.0] * len(self.profile.action_order)

        def check_authority() -> None:
            self.watchdog.check_abort()
            if validated_permit() is not permit:
                raise PermitError("permit_not_armed: permit replaced during the step")

        try:
            check_authority()
            with self.arming.state_lock:
                if self.arming.armed_permit_id != permit_id:
                    raise PermitError("permit_not_armed: step interrupted")
                self.arming.machine.transition(ExecutionState.EXECUTING_STEP, proposal_id)
            acknowledged, feedback = self.executor.execute_step(
                request,
                settle_ms=settle_ms,
                max_step_delta_raw=permit.max_step_delta_raw,
                hold_tolerance_raw=hold_tolerance,
                check_authority=check_authority,
            )
        except WatchdogTrip as trip:
            return self._fault_result(trip, proposal_id)
        except PermitError as exc:
            with self.arming.state_lock:
                if self.arming.machine.state is ExecutionState.EXECUTING_STEP:
                    self.arming.fault(ExecutionState.FAULT, str(exc))
            self._emit("execution.step.blocked", {"reason": str(exc), "proposal_id": proposal_id})
            return self._result(
                status="blocked", error_code=str(exc).split(":", 1)[0], message=str(exc)
            )
        except ExecutorSafetyError as exc:
            with self.arming.state_lock:
                if self.arming.armed_permit_id == permit_id:
                    self.arming.machine.transition(
                        ExecutionState.VERIFYING_FEEDBACK, "safety refusal"
                    )
                    self.arming.machine.transition(ExecutionState.ARMED, "resume armed")
            self._emit("execution.step.blocked", {"reason": str(exc), "proposal_id": proposal_id})
            return self._result(
                status="blocked",
                error_code=str(exc).split(":", 1)[0],
                message=str(exc),
            )
        except ExecutorCommunicationError as exc:
            return self._communication_lost(exc, proposal_id, permit_id)

        self.commands_executed += 1
        if self.execution_mode is ExecutionMode.FIXTURE:
            self.fixture_actions_executed += 1
        else:
            self.hardware_actions_executed += 1
        self._emit(
            "execution.command.sent",
            {
                "proposal_id": proposal_id,
                "acknowledged": acknowledged,
                "delivery": (delivery := self._command_delivery(acknowledged)),
            },
        )
        if acknowledged:
            delivery_event = "execution.command.protocol_acknowledged"
        elif delivery == "DELIVERY_INFERRED":
            delivery_event = "execution.command.delivery_inferred"
        else:
            delivery_event = "execution.command.not_acknowledged"
        self._emit(delivery_event, {"proposal_id": proposal_id, "delivery": delivery})

        # 7. Verify transport feedback. In the currently allowed path this is
        # synthetic fixture feedback, as recorded on the result envelope.
        with self.arming.state_lock:
            if self.arming.machine.state is ExecutionState.EXECUTING_STEP:
                self.arming.machine.transition(ExecutionState.VERIFYING_FEEDBACK, "feedback")
        verification = self.verifier.verify(
            target=request.values,
            feedback=feedback,
            force_limit_g=request.force_limit_g,
        )
        self._emit(
            "execution.feedback.verified",
            {
                "proposal_id": proposal_id,
                "verification": verification.to_dict(),
                "feedback": {
                    "position": feedback.position,
                    "force_g": feedback.force_g,
                    "current_ma": feedback.current_ma,
                    "status_bits": feedback.status_bits,
                    "temperature_c": feedback.temperature_c,
                },
            },
        )

        position_error = [
            abs(float(feedback.position[i]) - float(request.values[i]))
            if i < len(feedback.position)
            else float("nan")
            for i in range(len(request.values))
        ]
        delivery_supported = acknowledged or delivery == "DELIVERY_INFERRED"
        # An interrupt after a write cannot erase the dispatch. Preserve its
        # ACK and observations, but do not re-arm or certify a revoked step.
        interrupted = None
        try:
            check_authority()
        except (WatchdogTrip, PermitError) as exc:
            interrupted = str(exc).split(":", 1)[0]
            verification.details.append(str(exc))
        verified = self.verifier.is_step_ok(verification) and delivery_supported
        with self.arming.state_lock:
            if (
                self.arming.armed_permit_id != permit_id
                or self.permit_manager.get(permit_id) is not permit
            ):
                interrupted = interrupted or "permit_not_armed"
            ok = not interrupted and verified
            if ok:
                self.arming.machine.transition(ExecutionState.HOLD, "step ok")
                self.arming.machine.transition(ExecutionState.ARMED, "resume armed")
            elif self.arming.armed_permit_id == permit_id:
                self.arming.fault(
                    ExecutionState.OPERATOR_ABORT
                    if interrupted == "operator_abort"
                    else ExecutionState.FAULT,
                    f"feedback verification failed: {verification.details}",
                )
        result = self._result(
            status="completed" if ok else "fault",
            command_sent=True,
            command_acknowledged=acknowledged,
            command_delivery=delivery,
            error_code=interrupted,
            target=list(request.values),
            actual=[float(p) for p in feedback.position],
            position_error=position_error,
            force=list(feedback.force_g),
            current=list(feedback.current_ma),
            temperature=list(feedback.temperature_c),
            status_bits=list(feedback.status_bits),
            verification=verification,
            message="; ".join(verification.details),
        )
        if ok:
            self._emit(
                "execution.step.completed",
                {"proposal_id": proposal_id, "result": result.to_dict()},
            )
        else:
            if not self.permit_manager.is_revoked(permit_id):
                self.permit_manager.revoke(permit_id, interrupted or "feedback_verification_failed")
            self._emit(
                "execution.step.blocked",
                {"proposal_id": proposal_id, "verification": verification.to_dict()},
            )
        return result

    def _command_delivery(self, acknowledged: bool) -> str:
        if acknowledged:
            return "PROTOCOL_ACKNOWLEDGED"
        transport = getattr(self.executor, "transport", None)
        raw = getattr(transport, "last_command_delivery", CommandDelivery.UNCERTAIN)
        if raw == CommandDelivery.DELIVERY_INFERRED:
            return "DELIVERY_INFERRED"
        if raw == CommandDelivery.REJECTED:
            return "REJECTED"
        return "UNCERTAIN"

    # ------------------------------------------------------------------

    def executor_transport(self):
        transport = getattr(self.executor, "transport", None)
        if transport is None:
            raise WatchdogTrip("executor_invalid", "executor exposes no transport")
        return transport

    def arming_permit_body(self, hashes: dict[str, str]) -> str:
        permit = self.permit_manager.get(self.arming.armed_permit_id or "")
        return permit.body_id if permit is not None else hashes.get("body_id", "")

    def _fault_result(self, trip: WatchdogTrip, proposal_id: str) -> ActionExecutionResult:
        state = (
            ExecutionState.OPERATOR_ABORT
            if trip.code == "operator_abort"
            else ExecutionState.COMMUNICATION_LOST
        )
        # Capture the armed permit BEFORE faulting (fault() clears the reference).
        permit_id = self.arming.armed_permit_id
        self.arming.fault(state, str(trip))
        if permit_id:
            self.permit_manager.revoke(permit_id, trip.code)
        self._emit(
            "execution.communication_lost"
            if state == ExecutionState.COMMUNICATION_LOST
            else "execution.estop",
            {"proposal_id": proposal_id, "reason": str(trip)},
        )
        return self._result(
            status="aborted" if state == ExecutionState.OPERATOR_ABORT else "fault",
            error_code=trip.code,
            message=str(trip),
        )

    def _communication_lost(
        self, exc: ExecutorCommunicationError, proposal_id: str, permit_id: str
    ) -> ActionExecutionResult:
        with self.arming.state_lock:
            stopping = self.arming.armed_permit_id != permit_id
            if not stopping:
                self.arming.fault(ExecutionState.COMMUNICATION_LOST, str(exc))
        if not self.permit_manager.is_revoked(permit_id):
            self.permit_manager.revoke(permit_id, "communication_lost")
        self._emit(
            "execution.communication_lost",
            {"proposal_id": proposal_id, "reason": str(exc)},
        )
        if not stopping:
            self.executor.emergency_stop()
        # A fault after dispatch is not "never sent": carry the driver's
        # dispatch/acknowledge state into the result so the receipt and the
        # trace can distinguish command-sent-observation-lost (TRACE-03).
        command_sent = getattr(exc, "command_sent", False)
        if command_sent:
            self.commands_executed += 1
            if self.execution_mode is ExecutionMode.FIXTURE:
                self.fixture_actions_executed += 1
            else:
                self.hardware_actions_executed += 1
        return self._result(
            status="fault",
            error_code="communication_lost",
            message=str(exc),
            command_sent=command_sent,
            command_acknowledged=exc.driver_acknowledged,
            command_delivery=(
                self._command_delivery(exc.driver_acknowledged)
                if command_sent
                else "NOT_DISPATCHED"
            ),
        )

    def emergency_stop(self) -> bool:
        # Fence an in-flight worker before waiting for a slow port or audit.
        with self.arming.state_lock:
            permit_id = self.arming.armed_permit_id
            self.arming.fault(ExecutionState.ESTOP, "software emergency stop")
        try:
            acknowledged = self.executor.emergency_stop()
        finally:
            if permit_id:
                self.permit_manager.revoke(permit_id, "emergency_stop")
        self._emit(
            "execution.estop",
            {
                "request_dispatched": True,
                "driver_acknowledged": acknowledged,
                "physical_stop_observed": False,
                "stopped": False,
                "execution_mode": self.execution_mode.value,
                "trust_level": "SYNTHETIC",
            },
        )
        return acknowledged

    def _result(self, **values: Any) -> ActionExecutionResult:
        fixture = self.execution_mode is ExecutionMode.FIXTURE
        return ActionExecutionResult(
            execution_mode=self.execution_mode.value,
            evidence_level="SYNTHETIC" if fixture else "REQUESTED",
            verified=False,
            trust_level="SYNTHETIC" if fixture else "UNAVAILABLE",
            usable_for_real_execution=False,
            **values,
        )
