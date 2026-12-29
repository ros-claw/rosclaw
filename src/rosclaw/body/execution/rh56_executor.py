"""RH56 single-step executor over an ``RH56Transport`` (mock or serial).

Enforces the P5 execution safety rules at the executor boundary (plan §8):

- request freshness (``valid_until_monotonic_ns``); stale → not sent
- action dimension == transport actuator count
- values clamped into the transport profile position range
- per-step delta from the current position bounded by the caller-supplied
  ``max_step_delta_raw`` (from the permit)
- exactly one command per call; then feedback is read back
- any transport I/O failure raises :class:`ExecutorCommunicationError`

This is a low-level adapter. REAL use must be registered behind the Runtime
ActionGateway; the current legacy rollout accepts only explicit fixtures.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from rosclaw.body.execution.interface import (
    ExecutorCommunicationError,
    ExecutorSafetyError,
    request_is_stale,
)
from rosclaw.body.rh56.transport import (
    RH56Feedback,
    RH56Transport,
    TransportIOError,
    validate_feedback,
)
from rosclaw.body.rh56.transport_profile import TransportProfile
from rosclaw.integrations.lerobot.execution.schema import ActionExecutionRequest


class RH56Executor:
    """Single-step executor for the RH56 RS485/CAN hand."""

    def __init__(
        self,
        transport: RH56Transport,
        profile: TransportProfile,
    ):
        self.transport = transport
        self.profile = profile

    # ------------------------------------------------------------------

    def is_connected(self) -> bool:
        return self.transport.is_connected()

    def read_feedback(self) -> RH56Feedback:
        try:
            started = time.monotonic_ns()
            sample = self.transport.read_state()
            validate_feedback(sample, self.profile.actuator_count, since_ns=started)
            low, high = self.profile.position_range
            if any(not low <= value <= high for value in sample.position):
                raise TransportIOError("invalid_feedback: position out of range")
            return sample
        except TransportIOError as exc:
            raise ExecutorCommunicationError(f"feedback_read_failed: {exc}") from exc

    def execute_step(
        self,
        request: ActionExecutionRequest,
        *,
        settle_ms: float = 0.0,
        max_step_delta_raw: float | None = None,
        hold_tolerance_raw: list[float] | None = None,
        check_authority: Callable[[], None] | None = None,
    ) -> tuple[bool, RH56Feedback]:
        if request_is_stale(request):
            raise ExecutorSafetyError("stale_action: request validity window expired")

        if len(request.values) != self.profile.command.actuator_count:
            raise ExecutorSafetyError(
                f"actuator_count_mismatch: {len(request.values)} values for "
                f"{self.profile.command.actuator_count} actuators"
            )

        # Read current position for the step-delta check.
        current = self.read_feedback()
        hold_tolerance = hold_tolerance_raw
        setpoints: list[int] | None = None
        if hold_tolerance is not None:
            if len(hold_tolerance) != self.profile.command.actuator_count:
                raise ExecutorSafetyError(
                    "hold_tolerance_count_mismatch: "
                    f"{len(hold_tolerance)} values for "
                    f"{self.profile.command.actuator_count} actuators"
                )
            try:
                setpoints = self.transport.read_angle_setpoints()
                low, high = self.profile.position_range
                if (
                    not isinstance(setpoints, list)
                    or len(setpoints) != self.profile.actuator_count
                    or any(type(v) is not int or not low <= v <= high for v in setpoints)
                ):
                    raise TransportIOError(
                        "invalid_setpoints: expected one valid target per actuator"
                    )
            except TransportIOError as exc:
                raise ExecutorCommunicationError(f"setpoint_read_failed: {exc}") from exc

        targets: list[int] = []
        for i, value in enumerate(request.values):
            target = self.profile.clamp_position(value)
            # Setpoint hysteresis (real-hardware behavior, exp3): changing a
            # joint's setpoint to ≈ its current position makes the firmware
            # coast for one servo cycle (~15-17 raw dip on gravity-loaded
            # joints).  When the requested value is already within the
            # calibrated tolerance of the actual position, keep the EXISTING
            # setpoint — rewriting an unchanged setpoint does not re-plan, so
            # the joint simply keeps holding.
            if (
                setpoints is not None
                and hold_tolerance is not None
                and abs(target - float(current.position[i])) <= hold_tolerance[i]
            ):
                target = setpoints[i]
            # Enforce the bound on the actual outgoing register value, including a hold.
            delta = abs(target - current.position[i])
            if max_step_delta_raw is not None and not delta <= max_step_delta_raw:
                raise ExecutorSafetyError(
                    f"step_delta_exceeded: actuator {i} delta {delta:.1f} > {max_step_delta_raw}"
                )
            targets.append(target)

        def before_write() -> None:
            if check_authority is not None:
                check_authority()
            if request_is_stale(request):
                raise ExecutorSafetyError("stale_action: request validity window expired")

        try:
            acknowledged = self.transport.write_position(
                targets,
                speed=int(request.speed),
                force_limit=int(request.force_limit_g),
                before_write=before_write,
            )
        except TransportIOError as exc:
            raise ExecutorCommunicationError(f"command_send_failed: {exc}") from exc

        if settle_ms > 0:
            time.sleep(settle_ms / 1000.0)

        try:
            feedback = self.read_feedback()
        except ExecutorCommunicationError as exc:
            # The command was already dispatched (and possibly ACKed) — this
            # is a post-dispatch observation loss, not a never-sent fault.
            raise ExecutorCommunicationError(
                f"post_dispatch_feedback_failed: {exc}",
                command_sent=True,
                driver_acknowledged=bool(acknowledged),
            ) from exc
        return acknowledged, feedback

    def emergency_stop(self) -> bool:
        try:
            return self.transport.emergency_stop()
        except TransportIOError:
            return False
