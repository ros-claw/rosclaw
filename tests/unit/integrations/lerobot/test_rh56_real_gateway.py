"""REAL-mode RH56 execution through the Runtime ActionGateway (P5-D).

Uses the loopback fake serial (mini device model) so the *real*
SerialModbusTransport (execution_mode="REAL") drives the full pipeline:

    ActionEnvelope → ActionGateway → RH56RealStepExecutor
      → SingleStepExecutor (permit/watchdog/freshness)
      → RH56Executor → device → feedback verify → ExecutionReceipt

Fail-closed pairings (FIXTURE executor on REAL transport and vice versa)
must block without dispatching.
"""

from __future__ import annotations

import struct
import time

import pytest

from rosclaw.body.execution.rh56_executor import RH56Executor
from rosclaw.body.rh56 import modbus
from rosclaw.body.rh56.transport import MockModbusTransport, SerialModbusTransport
from rosclaw.body.rh56.transport_profile import (
    CommandConfig,
    TransportConfig,
    TransportProfile,
)
from rosclaw.integrations.lerobot.execution import (
    ArmingController,
    FeedbackVerifier,
    PermitManager,
    SingleStepExecutor,
)
from rosclaw.integrations.lerobot.execution.rh56_real_executor import (
    CAPABILITY_ID,
    RH56RealStepExecutor,
)
from rosclaw.kernel.action_gateway import ActionGateway
from rosclaw.kernel.contracts import (
    ActionEnvelope,
    ActionState,
    AuthorizationContext,
    EvidenceLevel,
    ExecutionMode,
    VerificationPolicy,
)

HASHES = {
    "policy_contract_hash": "sha256:policy",
    "body_hash": "sha256:body",
    "calibration_hash": "sha256:calibration",
    "mapping_hash": "sha256:mapping",
    "transport_profile_hash": "sha256:profile",
}


def _profile() -> TransportProfile:
    return TransportProfile(
        id="test_profile",
        transport=TransportConfig(
            type="serial_modbus_rtu", device="/dev/null", baudrate=115200, slave_id=1
        ),
        command=CommandConfig(
            actuator_count=6,
            position_range=[0, 1000],
            position_convention={"closed": 0, "open": 1000},
        ),
        action_order=["little", "ring", "middle", "index", "thumb", "thumb_rot"],
    )


class _FakeDevice:
    """Mini register file; ANGLE_ACT snaps to ANGLE_SET on read (instant move)."""

    def __init__(self, slave_id: int = 1):
        self.slave_id = slave_id
        self.registers = {modbus.Register.HAND_ID: [slave_id]}
        for base in (
            modbus.Register.ANGLE_ACT,
            modbus.Register.FORCE_ACT,
            modbus.Register.CURRENT,
            modbus.Register.STATUS,
            modbus.Register.TEMP,
            modbus.Register.ANGLE_SET,
            modbus.Register.SPEED_SET,
            modbus.Register.FORCE_SET,
        ):
            self.registers[base] = [1000] * 6
        self.registers[modbus.Register.FORCE_ACT] = [0] * 6
        self.registers[modbus.Register.CURRENT] = [0] * 6
        self.registers[modbus.Register.STATUS] = [2] * 6
        self.registers[modbus.Register.TEMP] = [35] * 6

    def handle(self, request: bytes) -> bytes:
        slave, fc = request[0], request[1]
        assert slave == self.slave_id
        if fc == 0x03:
            start, qty = struct.unpack(">HH", request[2:6])
            if start == modbus.Register.ANGLE_ACT:
                self.registers[modbus.Register.ANGLE_ACT] = list(
                    self.registers[modbus.Register.ANGLE_SET]
                )
            values = self.registers.get(start, [0] * qty)[:qty]
            body = bytes([slave, 0x03, qty * 2]) + b"".join(
                struct.pack(">H", v & 0xFFFF) for v in values
            )
        elif fc == 0x10:
            start, qty = struct.unpack(">HH", request[2:6])
            data = request[7 : 7 + qty * 2]
            self.registers[start] = [
                struct.unpack(">H", data[i : i + 2])[0] for i in range(0, qty * 2, 2)
            ]
            body = bytes([slave, 0x10]) + request[2:6]
        else:
            body = bytes([slave, fc | 0x80, 0x02])
        return body + struct.pack("<H", modbus.crc16_modbus(body))


class _FakeSerial:
    def __init__(self, device: _FakeDevice):
        self._device = device
        self.is_open = True
        self.timeout = 0.05
        self._rx = bytearray()

    def write(self, data: bytes) -> int:
        self._rx += self._device.handle(bytes(data))
        return len(data)

    def flush(self) -> None:
        pass

    def read(self, n: int) -> bytes:
        if not self._rx:
            time.sleep(0.001)
            return b""
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out

    def reset_input_buffer(self) -> None:
        self._rx.clear()

    def close(self) -> None:
        self.is_open = False

    def open(self) -> None:
        self.is_open = True


def _armed_stack(
    *,
    mode: ExecutionMode = ExecutionMode.REAL,
    transport=None,
    calibration=None,
    max_step_delta_raw: float = 30.0,
):
    profile = _profile()
    if transport is None:
        transport = SerialModbusTransport(profile, existing_serial=_FakeSerial(_FakeDevice()))
        transport.connect()
    permit_manager = PermitManager()
    arming = ArmingController(permit_manager)
    arming.begin_preflight()
    arming.mark_shadow_validated(**HASHES)
    permit = permit_manager.issue(
        body_id="rh56_left_01",
        **HASHES,
        max_step_delta_raw=max_step_delta_raw,
        max_speed=100,
        max_force_g=100.0,
        expires_in_sec=120.0,
        operator_armed=True,
        physical_estop_confirmed=True,
        execution_mode=mode.value,
    )
    arming.arm(permit.permit_id)
    step = SingleStepExecutor(
        executor=RH56Executor(transport, profile),
        profile=profile,
        permit_manager=permit_manager,
        arming=arming,
        verifier=FeedbackVerifier(profile, calibration),
        execution_mode=mode,
    )
    return step, permit, transport


def _envelope(permit_id: str, values: list[float], **overrides) -> ActionEnvelope:
    args = {
        "permit_id": permit_id,
        "names": ["little", "ring", "middle", "index", "thumb", "thumb_rot"],
        "values": values,
        "representation": "joint_position",
        "units": "raw_device_unit",
        "hashes": HASHES,
        "speed": 100,
        "force_limit_g": 100.0,
        "observation_timestamp_ns": time.monotonic_ns(),
    }
    args.update(overrides.pop("arguments", {}))
    envelope = ActionEnvelope(
        actor_id="pytest",
        agent_framework="pytest",
        session_id="session_test",
        body_id="rh56_left_01",
        capability_id=CAPABILITY_ID,
        arguments=args,
        execution_mode=ExecutionMode.REAL,
        body_snapshot_hash="sha256:snapshot",
        authorization=AuthorizationContext(
            principal_id="operator",
            approved=True,
            approval_id="approval_1",
            scopes=[CAPABILITY_ID],
        ),
        verification_policy=VerificationPolicy(
            required_evidence=EvidenceLevel.PHYSICALLY_OBSERVED,
            fail_closed=True,
        ),
    )
    for key, value in overrides.items():
        setattr(envelope, key, value)
    return envelope


def test_real_step_through_gateway_completes() -> None:
    step, permit, _ = _armed_stack()
    gateway = ActionGateway()
    gateway.register_executor(CAPABILITY_ID, ExecutionMode.REAL, RH56RealStepExecutor(step))

    receipt = gateway.submit(_envelope(permit.permit_id, [990.0] * 6))

    assert receipt.final_state is ActionState.COMPLETED
    assert receipt.evidence_level is EvidenceLevel.PHYSICALLY_OBSERVED
    assert receipt.driver_ack == {
        "acknowledged": True,
        "delivery": "PROTOCOL_ACKNOWLEDGED",
        "stage": "PROTOCOL_ACKNOWLEDGED",
    }


def test_lost_modbus_ack_is_delivery_inferred_not_protocol_acknowledged() -> None:
    step, permit, transport = _armed_stack()
    device = transport._ser._device
    original = device.handle

    def _drop_angle_ack(request: bytes) -> bytes:
        if request[1] == 0x10 and struct.unpack(">H", request[2:4])[0] == modbus.Register.ANGLE_SET:
            start, quantity = struct.unpack(">HH", request[2:6])
            data = request[7 : 7 + quantity * 2]
            device.registers[start] = [
                struct.unpack(">H", data[index : index + 2])[0]
                for index in range(0, quantity * 2, 2)
            ]
            return b""
        return original(request)

    device.handle = _drop_angle_ack
    gateway = ActionGateway()
    gateway.register_executor(CAPABILITY_ID, ExecutionMode.REAL, RH56RealStepExecutor(step))

    receipt = gateway.submit(_envelope(permit.permit_id, [990.0] * 6))
    transitions = [transition.state for transition in receipt.transitions]

    assert receipt.final_state is ActionState.COMPLETED
    assert receipt.driver_ack == {
        "acknowledged": False,
        "delivery": "DELIVERY_INFERRED",
        "stage": "DELIVERY_INFERRED",
        "delivery_inferred": True,
    }
    assert receipt.acknowledgement_stage.value == "EFFECT_OBSERVED"
    assert ActionState.DELIVERY_INFERRED in transitions
    assert ActionState.EFFECT_OBSERVED in transitions
    assert ActionState.PROTOCOL_ACKNOWLEDGED not in transitions
    assert receipt.verified
    assert receipt.trust_level == "VERIFIED"
    assert receipt.usable_for_real_execution
    assert step.commands_executed == 1
    assert step.hardware_actions_executed == 1
    assert step.fixture_actions_executed == 0


def test_real_step_without_authorization_blocked() -> None:
    step, permit, _ = _armed_stack()
    gateway = ActionGateway()
    gateway.register_executor(CAPABILITY_ID, ExecutionMode.REAL, RH56RealStepExecutor(step))
    envelope = _envelope(permit.permit_id, [990.0] * 6)
    envelope.authorization = AuthorizationContext()

    receipt = gateway.submit(envelope)

    assert receipt.final_state is ActionState.BLOCKED
    assert receipt.errors[0]["code"] == "AUTHORIZATION_REQUIRED"
    assert step.commands_executed == 0


def test_stale_observation_blocks_before_dispatch() -> None:
    step, permit, _ = _armed_stack()
    gateway = ActionGateway()
    gateway.register_executor(CAPABILITY_ID, ExecutionMode.REAL, RH56RealStepExecutor(step))
    envelope = _envelope(
        permit.permit_id,
        [990.0] * 6,
        arguments={"observation_timestamp_ns": time.monotonic_ns() - int(2e9)},
    )

    receipt = gateway.submit(envelope)

    assert receipt.final_state is ActionState.BLOCKED
    assert receipt.errors[0]["code"] == "stale_action"
    assert step.commands_executed == 0


def test_missing_executor_fails_closed() -> None:
    gateway = ActionGateway()
    step, permit, _ = _armed_stack()
    receipt = gateway.submit(_envelope(permit.permit_id, [990.0] * 6))
    assert receipt.final_state is ActionState.FAILED
    assert receipt.errors[0]["code"] == "EXECUTOR_UNAVAILABLE"
    assert step.commands_executed == 0


def test_mode_mismatch_fails_closed_both_directions() -> None:
    # REAL executor wrapping a FIXTURE transport must not dispatch.
    profile = _profile()
    mock_transport = MockModbusTransport(profile)
    mock_transport.connect()
    step, permit, _ = _armed_stack(mode=ExecutionMode.REAL, transport=mock_transport)
    result = step.execute_candidate(
        permit_id=permit.permit_id,
        proposal_id="p1",
        names=list(profile.action_order),
        values=[1000.0] * 6,
        representation="joint_position",
        units="raw_device_unit",
        hashes=HASHES,
        speed=100,
        force_limit_g=100.0,
        observation_timestamp_ns=time.monotonic_ns(),
    )
    assert result.status == "blocked"
    assert result.error_code == "RUNTIME_ACTION_GATEWAY_REQUIRED"

    # FIXTURE executor wrapping a REAL transport must not dispatch either.
    real_transport = SerialModbusTransport(profile, existing_serial=_FakeSerial(_FakeDevice()))
    real_transport.connect()
    step2, permit2, _ = _armed_stack(mode=ExecutionMode.FIXTURE, transport=real_transport)
    result2 = step2.execute_candidate(
        permit_id=permit2.permit_id,
        proposal_id="p2",
        names=list(profile.action_order),
        values=[1000.0] * 6,
        representation="joint_position",
        units="raw_device_unit",
        hashes=HASHES,
        speed=100,
        force_limit_g=100.0,
        observation_timestamp_ns=time.monotonic_ns(),
    )
    assert result2.status == "blocked"
    assert result2.error_code == "RUNTIME_ACTION_GATEWAY_REQUIRED"


def test_step_delta_refusal_faults_and_revokes_permit() -> None:
    step, permit, _ = _armed_stack()
    gateway = ActionGateway()
    gateway.register_executor(CAPABILITY_ID, ExecutionMode.REAL, RH56RealStepExecutor(step))
    # 1000 -> 800 exceeds the permit's max_step_delta_raw=30.
    receipt = gateway.submit(_envelope(permit.permit_id, [800.0] * 6))

    assert receipt.final_state is ActionState.BLOCKED
    assert "step_delta_exceeded" in receipt.errors[0]["code"]
    assert step.commands_executed == 0


def _calibration(tolerance: int = 25):
    from rosclaw.body.rh56.calibration import (
        ActuatorCalibration,
        CalibrationValidation,
        RH56Calibration,
    )

    names = ["little", "ring", "middle", "index", "thumb", "thumb_rot"]
    return RH56Calibration(
        body_id="rh56_left_01",
        transport_profile="test_profile",
        actuators={name: ActuatorCalibration(position_tolerance_raw=tolerance) for name in names},
        validation=CalibrationValidation(status="validated"),
    )


def test_setpoint_hysteresis_keeps_static_joint_setpoints() -> None:
    # thumb_rot sits mid-range (actual == setpoint 900 after the first move).
    # A follow-up command that moves ONLY the index must not re-plan thumb_rot
    # (a setpoint rewrite to ≈current would coast the servo on real hardware).
    from rosclaw.body.rh56 import modbus

    device = _FakeDevice()
    transport = SerialModbusTransport(_profile(), existing_serial=_FakeSerial(device))
    transport.connect()
    step, permit, _ = _armed_stack(
        calibration=_calibration(tolerance=25),
        transport=transport,
        max_step_delta_raw=60.0,
    )

    # First: move thumb_rot to 900 (its setpoint becomes 900, actual snaps to 900).
    transport.write_position([1000] * 5 + [900], speed=100, force_limit=100)
    time.sleep(0.01)
    assert transport.read_state().position[5] == 900

    # Now request index=950 (moving) with thumb_rot=905 (within 25 of actual 900).
    values = [1000.0, 1000.0, 1000.0, 950.0, 1000.0, 905.0]
    result = step.execute_candidate(
        permit_id=permit.permit_id,
        proposal_id="hyst_1",
        names=["little", "ring", "middle", "index", "thumb", "thumb_rot"],
        values=values,
        representation="joint_position",
        units="raw_device_unit",
        hashes=HASHES,
        speed=100,
        force_limit_g=100.0,
        observation_timestamp_ns=time.monotonic_ns(),
    )
    assert result.status == "completed", result.message
    angle_set = device.registers[modbus.Register.ANGLE_SET]
    assert angle_set[3] == 950  # index moved as requested
    assert angle_set[5] == 900  # thumb_rot setpoint preserved (no re-plan)


def test_setpoint_hysteresis_does_not_apply_beyond_tolerance() -> None:
    # thumb_rot target 940 is 40 raw away (beyond tolerance 25): must re-plan.
    from rosclaw.body.rh56 import modbus

    device = _FakeDevice()
    transport = SerialModbusTransport(_profile(), existing_serial=_FakeSerial(device))
    transport.connect()
    step, permit, _ = _armed_stack(
        calibration=_calibration(tolerance=25),
        transport=transport,
        max_step_delta_raw=60.0,
    )
    transport.write_position([1000] * 5 + [900], speed=100, force_limit=100)
    time.sleep(0.01)

    values = [1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 940.0]
    result = step.execute_candidate(
        permit_id=permit.permit_id,
        proposal_id="hyst_2",
        names=["little", "ring", "middle", "index", "thumb", "thumb_rot"],
        values=values,
        representation="joint_position",
        units="raw_device_unit",
        hashes=HASHES,
        speed=100,
        force_limit_g=100.0,
        observation_timestamp_ns=time.monotonic_ns(),
    )
    assert result.status == "completed", result.message
    assert device.registers[modbus.Register.ANGLE_SET][5] == 940


def _gateway_receipt(step, permit, **updates):
    gateway = ActionGateway()
    gateway.register_executor(CAPABILITY_ID, ExecutionMode.REAL, RH56RealStepExecutor(step))
    return gateway.submit(_envelope(permit.permit_id, [990.0] * 6, **updates))


@pytest.mark.parametrize("stage", ["initial", "feedback", "speed", "force", "flush", "unchanged"])
def test_observation_deadline_precedes_each_serial_write(monkeypatch, stage):
    step, permit, transport = _armed_stack()
    device = transport._ser._device
    captured = time.monotonic_ns()
    now = captured + 285_000_000
    monkeypatch.setattr(time, "monotonic_ns", lambda: now)
    writes = []
    original = device.handle
    reset = transport._ser.reset_input_buffer

    def expire():
        nonlocal now
        now = captured + 301_000_000

    def handle(request):
        address = int.from_bytes(request[2:4], "big")
        if request[1] == 0x10:
            writes.append(address)
        result = original(request)
        if address == {
            "feedback": modbus.Register.TEMP,
            "speed": modbus.Register.SPEED_SET,
            "force": modbus.Register.FORCE_SET,
        }.get(stage):
            expire()
        return result

    def flush():
        if stage == "flush" and len(writes) == 2:
            expire()
        reset()

    monkeypatch.setattr(device, "handle", handle)
    monkeypatch.setattr(transport._ser, "reset_input_buffer", flush)
    if stage == "initial":
        expire()
    receipt = _gateway_receipt(step, permit, arguments={"observation_timestamp_ns": captured})
    ordered = [modbus.Register.SPEED_SET, modbus.Register.FORCE_SET, modbus.Register.ANGLE_SET]
    count = {"initial": 0, "feedback": 0, "speed": 1, "force": 2, "flush": 2, "unchanged": 3}[stage]
    assert writes == ordered[:count]
    if stage == "unchanged":
        assert receipt.final_state is ActionState.COMPLETED
        assert step.commands_executed == 1
    else:
        assert receipt.final_state is ActionState.BLOCKED
        assert receipt.errors[0]["code"] == "stale_action"
        assert step.commands_executed == 0


@pytest.mark.parametrize(
    "update", ["future", "text", "body", "order", "duplicate", "permit", "fixture"]
)
def test_rh56_gateway_refuses_unbound_step(update):
    if update == "fixture":
        mock = MockModbusTransport(_profile())
        mock.connect()
        step, permit, _ = _armed_stack(mode=ExecutionMode.FIXTURE, transport=mock)
    else:
        step, permit, _ = _armed_stack()
    args = {}
    if update == "future":
        args["observation_timestamp_ns"] = time.monotonic_ns() + 5_000_000_000
    elif update == "text":
        args["observation_timestamp_ns"] = str(time.monotonic_ns())
    elif update in {"order", "duplicate"}:
        names = step.profile.action_order
        args["names"] = names[::-1] if update == "order" else [names[0]] * 6
    elif update == "permit":
        other = step.permit_manager.issue(
            body_id=permit.body_id, **HASHES, operator_armed=True, physical_estop_confirmed=True
        )
        args["permit_id"] = other.permit_id
    body_id = "different-body" if update == "body" else permit.body_id
    receipt = _gateway_receipt(step, permit, body_id=body_id, arguments=args)
    assert receipt.final_state is ActionState.BLOCKED
    assert step.commands_executed == 0
    assert not receipt.verified


@pytest.mark.parametrize("change", ["revoke", "abort", "expire", "disarm"])
def test_serial_writes_recheck_authority_after_slow_io(monkeypatch, change):
    step, permit, transport = _armed_stack()
    device = transport._ser._device
    original = device.handle
    writes = []

    def handle(request):
        address = int.from_bytes(request[2:4], "big")
        if request[1] == 0x10:
            writes.append(address)
        if address == modbus.Register.SPEED_SET:
            if change == "revoke":
                step.permit_manager.revoke(permit.permit_id, "cancel")
            elif change == "expire":
                monkeypatch.setattr(
                    time, "monotonic_ns", lambda: permit.expires_at_monotonic_ns + 1
                )
            elif change == "abort":
                step.watchdog.request_abort()
            else:
                step.arming.disarm()
        return original(request)

    monkeypatch.setattr(device, "handle", handle)
    receipt = _gateway_receipt(step, permit)
    assert writes == [modbus.Register.SPEED_SET]
    assert receipt.final_state in (ActionState.BLOCKED, ActionState.FAILED)
    assert step.commands_executed == 0
    assert not step.arming.machine.can_execute


@pytest.mark.parametrize("failed", [modbus.Register.SPEED_SET, modbus.Register.FORCE_SET])
def test_no_inferred_delivery_when_control_write_failed_before_angle(monkeypatch, failed):
    step, permit, transport = _armed_stack()
    device = transport._ser._device
    original = device.handle
    writes = []

    def handle(request):
        address = int.from_bytes(request[2:4], "big")
        if request[1] == 0x10:
            writes.append((address, list(struct.unpack(">6H", request[7:19]))))
            if address == failed:
                raise OSError("control write failed")
        return original(request)

    monkeypatch.setattr(device, "handle", handle)
    gateway = ActionGateway()
    gateway.register_executor(CAPABILITY_ID, ExecutionMode.REAL, RH56RealStepExecutor(step))
    receipt = gateway.submit(_envelope(permit.permit_id, [1000.0] * 6))
    assert receipt.final_state is ActionState.FAILED
    assert not receipt.verified
    assert step.commands_executed == 0
    register = modbus.Register
    # Communication loss requests stop independently. A zero-speed hold at
    # the observed position must not count as delivery of the failed step.
    attempts = [(register.SPEED_SET, [100] * 6)]
    if failed == register.FORCE_SET:
        attempts.append((register.FORCE_SET, [100] * 6))
    stop = [(register.SPEED_SET, [0] * 6)]
    if failed != register.SPEED_SET:
        stop.append((register.ANGLE_SET, [1000] * 6))
    assert writes == attempts + stop
    assert not step.arming.machine.can_execute


def test_lost_angle_ack_nearby_unchanged_position_is_not_delivery(monkeypatch):
    step, permit, transport = _armed_stack()
    device = transport._ser._device
    original = device.handle
    attempts = []

    def drop_angle(request):
        if request[1] == 0x10 and int.from_bytes(request[2:4], "big") == modbus.Register.ANGLE_SET:
            attempts.append(request)
            return b""
        return original(request)

    monkeypatch.setattr(device, "handle", drop_angle)
    receipt = _gateway_receipt(step, permit)
    assert receipt.final_state is ActionState.FAILED
    assert not receipt.verified
    assert receipt.driver_ack["delivery"] == "UNCERTAIN"
    assert len(attempts) == 1
    assert step.commands_executed == 1
    assert step.permit_manager.is_revoked(permit.permit_id)


@pytest.mark.parametrize("case", ["bad_count", "bad_address", "bad_quantity"])
def test_mismatched_response_does_not_progress_to_angle(monkeypatch, case):
    step, permit, transport = _armed_stack()
    device = transport._ser._device
    original = device.handle
    writes = []

    def handle(request):
        address = int.from_bytes(request[2:4], "big")
        if request[1] == 0x10:
            writes.append(address)
        if case == "bad_count" and address == modbus.Register.ANGLE_ACT:
            frame = bytes([request[0], 3, 9]) + b"\x03\xe8" * 4 + b"\x03"
        elif case != "bad_count" and address == modbus.Register.SPEED_SET:
            address = address + 2 if case == "bad_address" else address
            count = 5 if case == "bad_quantity" else 6
            frame = struct.pack(">BBHH", request[0], request[1], address, count)
        else:
            return original(request)
        return frame + struct.pack("<H", modbus.crc16_modbus(frame))

    monkeypatch.setattr(device, "handle", handle)
    receipt = _gateway_receipt(step, permit)
    assert receipt.final_state is ActionState.FAILED
    assert step.permit_manager.is_revoked(permit.permit_id)
    assert modbus.Register.ANGLE_SET not in writes
    assert step.commands_executed == 0


def test_estop_during_io_prevents_the_original_step(monkeypatch):
    step, permit, transport = _armed_stack()
    device = transport._ser._device
    original = device.handle
    writes = []

    def handle(request):
        address = int.from_bytes(request[2:4], "big")
        if request[1] == 0x10:
            writes.append((address, list(struct.unpack(">6H", request[7:19]))))
        return original(request)

    def intercept(direction, frame):
        if direction == "rx" and len(writes) == 1:
            transport._trace_hook = None
            assert step.emergency_stop()

    monkeypatch.setattr(device, "handle", handle)
    monkeypatch.setattr(transport, "_trace_hook", intercept)
    receipt = _gateway_receipt(step, permit)
    assert receipt.final_state in (ActionState.BLOCKED, ActionState.FAILED)
    assert not receipt.verified
    assert writes == [
        (modbus.Register.SPEED_SET, [100] * 6),
        (modbus.Register.SPEED_SET, [0] * 6),
        (modbus.Register.ANGLE_SET, [1000] * 6),
    ]
    assert step.arming.machine.state.value == "ESTOP"
    assert step.permit_manager.is_revoked(permit.permit_id)
    assert step.commands_executed == 0


@pytest.mark.parametrize("phase", ["before", "after"])
@pytest.mark.parametrize(
    "fault",
    [
        "invalid",
        "future",
        "missing_force",
        "missing_status",
        "bad_temp",
        "short",
        "late",
        "not_finite",
        "old",
    ],
)
def test_unusable_feedback_cannot_certify_an_rh56_step(monkeypatch, phase, fault):
    step, permit, transport = _armed_stack()
    original = transport.read_state
    captured = time.monotonic_ns()
    calls = []

    def sample():
        state = original()
        calls.append(state)
        if len(calls) == (1 if phase == "before" else 2):
            if fault == "invalid":
                state.ok = False
            elif fault == "future":
                state.timestamp_monotonic_ns += 2_000_000_000
            elif fault == "missing_force":
                state.force_g = []
            elif fault == "missing_status":
                state.status_bits.pop()
            elif fault == "bad_temp":
                state.temperature_c[-1] = float("nan")
            elif fault == "not_finite":
                state.position[0] = float("nan")
            elif fault == "short":
                state.position.pop()
            elif fault == "late":
                state.timestamp_monotonic_ns -= 1_000_000_000
            elif fault == "old":
                state.timestamp_monotonic_ns = captured
        return state

    monkeypatch.setattr(transport, "read_state", sample)
    receipt = _gateway_receipt(step, permit)
    assert receipt.final_state is ActionState.FAILED
    assert not receipt.verified
    assert step.permit_manager.is_revoked(permit.permit_id)
    assert not step.arming.machine.can_execute
    sent = phase == "after"
    assert step.commands_executed == int(sent)
    assert receipt.dispatch_result["accepted"] is sent
    assert receipt.observations == []
    if sent:
        assert receipt.driver_ack["delivery"] == "PROTOCOL_ACKNOWLEDGED"
        assert receipt.driver_ack["acknowledged"]
        assert receipt.evidence_level is EvidenceLevel.DISPATCH_CONFIRMED
    else:
        assert receipt.driver_ack is None
    assert receipt.errors[0]["code"] == "communication_lost"


@pytest.mark.parametrize("case", ["excess_delta", "short", "out_of_range"])
def test_invalid_hold_setpoint_is_rejected_even_when_the_post_read_is_good(monkeypatch, case):
    step, permit, transport = _armed_stack(calibration=_calibration())
    read = transport.read_angle_setpoints

    def setpoints():
        if case == "excess_delta":
            # A held target cannot jump beyond the step limit.
            return [300] * 6
        if case == "short":
            return [1000] * 5
        return [1001] * 6

    monkeypatch.setattr(transport, "read_angle_setpoints", setpoints)
    gateway = ActionGateway()
    gateway.register_executor(CAPABILITY_ID, ExecutionMode.REAL, RH56RealStepExecutor(step))
    receipt = gateway.submit(_envelope(permit.permit_id, [1000.0] * 6))
    assert receipt.final_state in (ActionState.FAILED, ActionState.BLOCKED)
    assert not receipt.verified
    assert step.commands_executed == 0
    assert read() == [1000] * 6


@pytest.mark.parametrize("change", ["estop", "disarm", "abort", "revoke"])
@pytest.mark.parametrize("phase", ["after_send", "after_verify"])
def test_late_feedback_must_preserve_dispatch_and_cannot_rearm(change, phase):
    step, permit, _transport = _armed_stack()
    trigger = "execution.command.sent" if phase == "after_send" else "execution.feedback.verified"
    seen = []

    def interrupt(event, payload):
        seen.append(event)
        if event != trigger:
            return
        if change == "estop":
            step.emergency_stop()
        elif change == "disarm":
            step.arming.disarm()
        elif change == "revoke":
            step.permit_manager.revoke(permit.permit_id, "review revoked")
        else:
            step.watchdog.request_abort()

    step._event_sink = interrupt
    receipt = _gateway_receipt(step, permit)
    assert trigger in seen and "execution.step.completed" not in seen
    assert receipt.final_state is ActionState.FAILED
    assert not receipt.verified
    assert step.commands_executed == 1
    assert receipt.dispatch_result["command_sent"] is True
    assert receipt.driver_ack["acknowledged"] is True
    assert receipt.observations[0]["position"] == [990.0] * 6
    assert not step.arming.machine.can_execute
    if change == "estop":
        assert step.arming.machine.state.value == "ESTOP"
    if change == "disarm":
        assert step.arming.machine.state.value == "DISARMED"


@pytest.mark.parametrize(
    "field,value",
    [
        ("speed", True),
        ("speed", 0.8),
        ("speed", -5),
        ("force_limit_g", False),
        ("force_limit_g", "50"),
        ("settle_ms", -0.01),
        ("values", ["990"] * 6),
        ("values", [1001.0] * 6),
        ("values", [1000.0] * 5 + [True]),
    ],
)
def test_malformed_step_arguments_do_not_reach_transport(field, value):
    step, permit, _transport = _armed_stack()
    receipt = _gateway_receipt(step, permit, arguments={field: value})
    assert receipt.final_state is ActionState.BLOCKED
    assert step.commands_executed == 0
    assert receipt.errors[0]["code"] == "invalid_step"


def test_operator_abort_is_checked_before_step_transition():
    step, permit, transport = _armed_stack()

    def interrupt(event, payload):
        if event == "execution.command.requested":
            step.emergency_stop()

    step._event_sink = interrupt
    receipt = _gateway_receipt(step, permit)
    assert receipt.final_state is ActionState.BLOCKED
    assert receipt.errors[0]["code"] == "permit_not_armed"
    assert step.commands_executed == 0
    assert step.arming.machine.state.value == "ESTOP"
    assert transport.read_angle_setpoints() == [1000] * 6


def test_stop_and_rearm_cannot_race_a_pending_serial_result(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from rosclaw.body.rh56.transport import TransportIOError
    from rosclaw.integrations.lerobot.execution.arming import ArmingError

    step, permit, transport = _armed_stack()
    entered, release = threading.Event(), threading.Event()
    original = transport.read_state
    calls = []

    def delayed_feedback():
        calls.append(1)
        if len(calls) == 2:
            entered.set()
            assert release.wait(5)
            raise TransportIOError("post-command feedback unavailable")
        return original()

    monkeypatch.setattr(transport, "read_state", delayed_feedback)
    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(_gateway_receipt, step, permit)
        try:
            assert entered.wait(2)
            assert pool.submit(step.emergency_stop).result(timeout=2)
            assert step.permit_manager.is_revoked(permit.permit_id)
            assert step.arming.machine.state.value == "ESTOP"
            step.arming.disarm()
            step.arming.begin_preflight()
            step.arming.mark_shadow_validated(**HASHES)
            other = step.permit_manager.issue(
                body_id=permit.body_id, **HASHES, operator_armed=True, physical_estop_confirmed=True
            )
            with pytest.raises(ArmingError, match="in progress"):
                step.arming.arm(other.permit_id)
        finally:
            release.set()
        failed = future.result(timeout=2)
    assert failed.final_state is ActionState.FAILED
    assert failed.dispatch_result["command_sent"] is True
    assert failed.driver_ack["acknowledged"] is True
    assert not step.permit_manager.is_revoked(other.permit_id)
    assert step.arming.machine.state.value == "SHADOW_VALIDATED"
    step.arming.arm(other.permit_id)
    assert _gateway_receipt(step, other).final_state is ActionState.COMPLETED
