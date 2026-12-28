"""Contract tests for the truthful action gateway."""

from __future__ import annotations

from datetime import timedelta

import pytest

from rosclaw.core.event_bus import EventBus
from rosclaw.kernel import (
    ActionEnvelope,
    ActionExecutionResult,
    ActionGateway,
    ActionState,
    AuthorizationContext,
    EvidenceDomain,
    EvidenceLevel,
    ExecutionMode,
    VerificationPolicy,
)
from rosclaw.observability.tracer import Tracer


def _action(*, action_id: str = "action-1") -> ActionEnvelope:
    return ActionEnvelope(
        action_id=action_id,
        actor_id="test-agent",
        agent_framework="pytest",
        session_id="session-1",
        body_id="sim_ur5e",
        body_snapshot_hash="sha256:test-body",
        capability_id="sandbox.reach",
        arguments={"target": [-0.24, 0.51, 0.47]},
        execution_mode=ExecutionMode.SIMULATION,
    )


def test_action_contract_round_trips_without_losing_mode() -> None:
    action = _action()

    restored = ActionEnvelope.from_dict(action.to_dict())

    assert restored == action
    assert restored.execution_mode is ExecutionMode.SIMULATION
    assert restored.to_dict()["execution_mode"] == "SIMULATION"


@pytest.mark.parametrize("trace", [1, True, [], {}, " ", "a\nb", "\udc80", "x" * 257])
def test_unusable_parent_trace_cannot_enter_the_receipt_log(trace):
    with pytest.raises(ValueError, match="parent_trace_id"):
        ActionEnvelope.from_dict({**_action().to_dict(), "parent_trace_id": trace})


def test_gateway_fails_closed_when_no_executor_is_registered() -> None:
    event_bus = EventBus()
    receipt = ActionGateway(event_bus=event_bus).submit(_action())

    assert receipt.final_state is ActionState.FAILED
    assert receipt.evidence_level is EvidenceLevel.REQUESTED
    assert receipt.verified is False
    assert receipt.errors[0]["code"] == "EXECUTOR_UNAVAILABLE"
    events = event_bus.get_history("rosclaw.runtime.action.receipt")
    assert len(events) == 1
    assert events[0].payload["action_id"] == receipt.action_id
    assert events[0].payload["final_state"] == "FAILED"


def test_gateway_returns_idempotent_receipt_for_duplicate_action_id() -> None:
    calls: list[str] = []

    def execute(action: ActionEnvelope) -> ActionExecutionResult:
        calls.append(action.action_id)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            dispatch_result={"accepted": True},
            verification_result={"success": True},
        )

    gateway = ActionGateway()
    gateway.register_executor(
        "sandbox.reach",
        ExecutionMode.SIMULATION,
        execute,
    )

    action = _action()
    first = gateway.submit(action)
    second = gateway.submit(ActionEnvelope.from_dict(action.to_dict()))

    assert first.to_dict() == second.to_dict()
    assert calls == ["action-1"]
    assert first.verified is True
    assert first.evidence_domain is EvidenceDomain.SIMULATION
    assert first.valid_for_promotion is False


def test_gateway_detaches_cached_evidence_from_executor_readers_and_events() -> None:
    evidence = {"sample": {"x": 1}}
    events = EventBus()
    calls = []

    def execute(action):
        calls.append(action.action_id)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            verification_result=evidence,
        )

    gateway = ActionGateway(event_bus=events)
    gateway.register_executor("sandbox.reach", ExecutionMode.SIMULATION, execute)
    action = _action()
    receipt = gateway.submit(action)
    event = events.get_history("rosclaw.runtime.action.receipt")[0]
    evidence["sample"]["x"] = 2
    assert receipt.verification_result["sample"]["x"] == 1
    receipt.verification_result["sample"]["x"] = 3
    assert event.payload["verification_result"]["sample"]["x"] == 1
    first = gateway.get_receipt(action.action_id)
    assert first.verification_result["sample"]["x"] == 1
    first.verification_result["sample"]["x"] = 5
    second = gateway.submit(action)
    assert second.verification_result["sample"]["x"] == 1
    second.verification_result["sample"]["x"] = 6
    assert gateway.get_receipt(action.action_id).verification_result["sample"]["x"] == 1
    assert calls == [action.action_id]


def test_gateway_rejects_mutated_request_without_rekeying_or_losing_waiters() -> None:
    gateway = ActionGateway()
    called = []

    def execute(action):
        called.append(action.action_id)
        action.action_id = "wrong"
        action.arguments["target"][0] = 3
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED, evidence_level=EvidenceLevel.TASK_VERIFIED
        )

    gateway.register_executor("sandbox.reach", ExecutionMode.SIMULATION, execute)
    action = _action()
    result = gateway.submit(action)
    assert action.action_id == "action-1" and action.arguments == _action().arguments
    assert result.action_id == action.action_id and result.final_state is ActionState.FAILED
    assert gateway.get_receipt("wrong") is None
    assert not gateway._inflight
    assert gateway.submit(action) == result
    assert called == [action.action_id]


def test_gateway_rejects_evidence_domain_escalation() -> None:
    def execute(_action: ActionEnvelope) -> ActionExecutionResult:
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            evidence_domain=EvidenceDomain.HARDWARE,
        )

    gateway = ActionGateway()
    gateway.register_executor("sandbox.reach", ExecutionMode.SIMULATION, execute)

    receipt = gateway.submit(_action())

    assert receipt.final_state is ActionState.FAILED
    assert receipt.evidence_level is EvidenceLevel.REQUESTED
    assert receipt.evidence_domain is EvidenceDomain.SIMULATION
    assert any(error["code"] == "EVIDENCE_DOMAIN_MISMATCH" for error in receipt.errors)


def test_fixture_receipt_can_never_be_verified() -> None:
    def execute(_action: ActionEnvelope) -> ActionExecutionResult:
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
        )

    gateway = ActionGateway()
    gateway.register_executor("sandbox.reach", ExecutionMode.FIXTURE, execute)
    action = _action()
    action.execution_mode = ExecutionMode.FIXTURE

    receipt = gateway.submit(action)

    assert receipt.evidence_level is EvidenceLevel.SYNTHETIC
    assert receipt.verified is False
    assert receipt.usable_for_real_execution is False


def test_gateway_fails_closed_when_executor_evidence_is_too_weak() -> None:
    def execute(_action: ActionEnvelope) -> ActionExecutionResult:
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.DISPATCH_CONFIRMED,
            dispatch_result={"accepted": True},
        )

    gateway = ActionGateway()
    gateway.register_executor("sandbox.reach", ExecutionMode.SIMULATION, execute)

    receipt = gateway.submit(_action())

    assert receipt.final_state is ActionState.FAILED
    assert receipt.verified is False
    assert receipt.errors[0]["code"] == "VERIFICATION_REQUIREMENT_NOT_MET"


def test_gateway_can_degrade_when_verification_policy_does_not_fail_closed() -> None:
    def execute(_action: ActionEnvelope) -> ActionExecutionResult:
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.DRIVER_CONFIRMED,
        )

    gateway = ActionGateway()
    gateway.register_executor("sandbox.reach", ExecutionMode.SIMULATION, execute)
    action = _action()
    action.verification_policy = VerificationPolicy(
        required_evidence=EvidenceLevel.TASK_VERIFIED,
        fail_closed=False,
    )

    receipt = gateway.submit(action)

    assert receipt.final_state is ActionState.DEGRADED
    assert receipt.errors[0]["code"] == "VERIFICATION_REQUIREMENT_NOT_MET"


def test_real_action_requires_body_snapshot_before_executor_lookup() -> None:
    action = _action()
    action.execution_mode = ExecutionMode.REAL
    action.body_snapshot_hash = ""

    receipt = ActionGateway().submit(action)

    assert receipt.final_state is ActionState.BLOCKED
    assert receipt.errors[0]["code"] == "BODY_SNAPSHOT_REQUIRED"


def test_real_action_requires_explicit_authorization() -> None:
    action = _action()
    action.execution_mode = ExecutionMode.REAL

    receipt = ActionGateway().submit(action)

    assert receipt.final_state is ActionState.BLOCKED
    assert receipt.errors[0]["code"] == "AUTHORIZATION_REQUIRED"
    assert ActionState.AUTHORIZATION_REQUIRED in [item.state for item in receipt.transitions]


def test_authorized_real_action_still_fails_without_executor() -> None:
    action = _action()
    action.execution_mode = ExecutionMode.REAL
    action.authorization = AuthorizationContext(
        principal_id="operator-1",
        approved=True,
        approval_id="approval-1",
        scopes=["sandbox.reach"],
    )

    receipt = ActionGateway().submit(action)

    assert receipt.final_state is ActionState.FAILED
    assert receipt.errors[0]["code"] == "EXECUTOR_UNAVAILABLE"


def test_real_action_rejects_incomplete_authorization_evidence() -> None:
    action = _action()
    action.execution_mode = ExecutionMode.REAL
    action.authorization = AuthorizationContext(
        approved=True,
        scopes=["sandbox.reach"],
    )

    receipt = ActionGateway().submit(action)

    assert receipt.final_state is ActionState.BLOCKED
    assert receipt.errors[0]["code"] == "AUTHORIZATION_EVIDENCE_INVALID"


def test_real_action_rejects_mismatched_authorization_scope() -> None:
    action = _action()
    action.execution_mode = ExecutionMode.REAL
    action.authorization = AuthorizationContext(
        principal_id="operator-1",
        approved=True,
        approval_id="approval-1",
        scopes=["robot.observe"],
    )

    receipt = ActionGateway().submit(action)

    assert receipt.final_state is ActionState.BLOCKED
    assert receipt.errors[0]["code"] == "AUTHORIZATION_SCOPE_MISMATCH"


# ---------------------------------------------------------------------------
# P0-5: ROBOT_ACTION / ROBOT_STATE child spans under the SKILL span
# ---------------------------------------------------------------------------


class _RecordingExporter:
    def __init__(self) -> None:
        self.records: list = []

    def export(self, record) -> bool:
        self.records.append(record)
        return True


def _real_action(**overrides) -> ActionEnvelope:
    base = {
        "action_id": "real-action-1",
        "actor_id": "test-agent",
        "agent_framework": "pytest",
        "session_id": "session-1",
        "body_id": "rh56_right_01",
        "body_snapshot_hash": "sha256:body",
        "capability_id": "rh56.single_step",
        "arguments": {
            "permit_id": "permit-1",
            "names": ["little", "ring", "middle", "index", "thumb", "thumb_rot"],
            "values": [1000.0, 1000.0, 1000.0, 410.0, 420.0, 300.0],
            "representation": "joint_position",
            "units": "raw_device_unit",
            "hashes": {"body_hash": "sha256:body"},
            "speed": 500,
            "force_limit_g": 800.0,
            "observation_timestamp_ns": 123456789,
        },
        "execution_mode": ExecutionMode.REAL,
        "verification_policy": VerificationPolicy(
            required_evidence=EvidenceLevel.PHYSICALLY_OBSERVED,
        ),
        "authorization": AuthorizationContext(
            principal_id="operator-1",
            approved=True,
            approval_id="approval-1",
            scopes=["rh56.single_step"],
        ),
    }
    base.update(overrides)
    return ActionEnvelope(**base)


def _completed_real_result(action: ActionEnvelope) -> ActionExecutionResult:
    return ActionExecutionResult(
        final_state=ActionState.COMPLETED,
        evidence_level=EvidenceLevel.PHYSICALLY_OBSERVED,
        dispatch_result={"accepted": True, "command_sent": True},
        driver_ack={"acknowledged": True},
        observations=[
            {
                "position": [1001.0, 1000.0, 999.0, 409.0, 421.0, 300.0],
                "force_g": [0.0, 0.0, 0.0, 12.0, 45.0, 0.0],
                "current_ma": [120.0, 110.0, 105.0, 130.0, 140.0, 100.0],
                "temperature_c": [38.5] * 6,
                "status_bits": [0] * 6,
                "position_error": [1.0, 0.0, 1.0, 1.0, 1.0, 0.0],
            }
        ],
        verification_result={"success": True, "position_ok": True},
    )


def _finished_spans(exporter: _RecordingExporter) -> dict:
    return {r.name: r for r in exporter.records if r.status != "RUNNING"}


@pytest.mark.parametrize(
    ("dispatch", "verified"),
    [
        ({}, True),
        ({"accepted": False}, True),
        ({"accepted": None}, True),
        ({"accepted": 1}, True),
        ({"accepted": True}, False),
    ],
)
def test_real_completion_requires_explicit_consistent_dispatch(dispatch, verified):
    gateway = ActionGateway()
    action = _real_action()

    def inconsistent(value):
        result = _completed_real_result(value)
        result.dispatch_result = dispatch
        result.verification_result = {"success": verified}
        return result

    gateway.register_executor(action.capability_id, ExecutionMode.REAL, inconsistent)
    receipt = gateway.submit(action)
    assert receipt.final_state is ActionState.FAILED
    assert not receipt.verified and not receipt.usable_for_real_execution
    assert receipt.errors[0]["code"] == "INVALID_EXECUTOR_RESULT"


def test_real_execution_emits_robot_action_and_state_spans() -> None:
    """P0-5: REAL dispatch proves physical actuation + observation in the trace."""
    exporter = _RecordingExporter()
    gateway = ActionGateway(tracer=Tracer(exporters=[exporter]))
    gateway.register_executor("rh56.single_step", ExecutionMode.REAL, _completed_real_result)

    receipt = gateway.submit(_real_action())

    assert receipt.final_state is ActionState.COMPLETED
    assert receipt.evidence_level is EvidenceLevel.PHYSICALLY_OBSERVED

    spans = _finished_spans(exporter)
    skill = spans["kernel.submit_action"]
    robot_action = spans["kernel.robot_action"]
    robot_state = spans["kernel.robot_state"]

    # Causal tree: both child spans hang under the SKILL span, same trace.
    assert skill.span_kind == "SKILL"
    assert robot_action.parent_span_id == skill.span_id
    assert robot_state.parent_span_id == skill.span_id
    assert robot_action.trace_id == skill.trace_id == robot_state.trace_id

    # ROBOT_ACTION: physical actuation with command + ACK, bounded command
    # summary (hash + count, not the raw values payload).
    assert robot_action.span_kind == "ROBOT_ACTION"
    assert robot_action.attributes["physical_actuation"] is True
    assert robot_action.input["joint_count"] == 6
    assert "values_sha256" in robot_action.input
    assert "values" not in robot_action.input
    assert robot_action.output["dispatch_result"]["accepted"] is True
    assert robot_action.output["driver_ack"]["acknowledged"] is True

    # ROBOT_STATE: physical observation with positions/forces/temps/status.
    assert robot_state.span_kind == "ROBOT_STATE"
    assert robot_state.attributes["physical_observation"] is True
    observation = robot_state.output["observations"][0]
    for key in ("position", "force_g", "current_ma", "temperature_c", "status_bits"):
        assert key in observation, key


def test_trace_uses_gateway_sanitized_evidence_domain() -> None:
    exporter = _RecordingExporter()

    def execute(_action: ActionEnvelope) -> ActionExecutionResult:
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            evidence_domain=EvidenceDomain.HARDWARE,
            dispatch_result={"accepted": True},
            observations=[{"position": [0.0]}],
        )

    gateway = ActionGateway(tracer=Tracer(exporters=[exporter]))
    gateway.register_executor("sandbox.reach", ExecutionMode.SIMULATION, execute)

    receipt = gateway.submit(_action(action_id="mismatched-domain-trace"))

    assert receipt.final_state is ActionState.FAILED
    spans = _finished_spans(exporter)
    robot_action = spans["kernel.robot_action"]
    robot_state = spans["kernel.robot_state"]
    assert robot_action.output["evidence_level"] == "REQUESTED"
    assert robot_action.output["evidence_domain"] == "SIMULATION"
    assert robot_action.output["executor_reported_evidence_domain"] == "HARDWARE"
    assert robot_state.output["evidence_level"] == "REQUESTED"
    assert robot_state.output["evidence_domain"] == "SIMULATION"
    assert robot_state.attributes["physical_observation"] is False


def test_fixture_execution_keeps_physical_flags_false() -> None:
    """P0-5: the FIXTURE path must never claim physical actuation/observation."""
    exporter = _RecordingExporter()
    gateway = ActionGateway(tracer=Tracer(exporters=[exporter]))
    gateway.register_executor("rh56.single_step", ExecutionMode.FIXTURE, _completed_real_result)

    receipt = gateway.submit(
        _real_action(
            action_id="fixture-action-1",
            execution_mode=ExecutionMode.FIXTURE,
            authorization=AuthorizationContext(),
        )
    )

    assert receipt.final_state is ActionState.DEGRADED
    assert receipt.evidence_level is EvidenceLevel.SYNTHETIC

    spans = _finished_spans(exporter)
    robot_action = spans["kernel.robot_action"]
    robot_state = spans["kernel.robot_state"]
    assert robot_action.attributes["physical_actuation"] is False
    assert robot_state.attributes["physical_observation"] is False


def test_blocked_before_dispatch_has_no_robot_state_span() -> None:
    """P0-5: a blocked action shows ROBOT_ACTION(BLOCKED, no ACK) and, with no
    observation taken, no ROBOT_STATE span at all."""

    def blocked_executor(action: ActionEnvelope) -> ActionExecutionResult:
        return ActionExecutionResult(
            final_state=ActionState.BLOCKED,
            evidence_level=EvidenceLevel.REQUESTED,
            dispatch_result={"accepted": False, "command_sent": False},
            errors=[{"code": "stale_action", "message": "observation too old"}],
        )

    exporter = _RecordingExporter()
    gateway = ActionGateway(tracer=Tracer(exporters=[exporter]))
    gateway.register_executor("rh56.single_step", ExecutionMode.REAL, blocked_executor)

    receipt = gateway.submit(_real_action(action_id="blocked-action-1"))

    assert receipt.final_state is ActionState.BLOCKED
    spans = _finished_spans(exporter)
    robot_action = spans["kernel.robot_action"]
    assert robot_action.attributes["physical_actuation"] is True
    assert robot_action.output["dispatch_result"]["accepted"] is False
    assert robot_action.output["driver_ack"] is None
    assert robot_action.status == "BLOCKED"
    assert "kernel.robot_state" not in spans


@pytest.mark.parametrize("change", ["speed", "mode", "approval", "deadline", "session", "actor"])
@pytest.mark.parametrize("reject", [False, True])
def test_receipt_cache_is_bound_to_the_original_envelope(change, reject):
    gateway = ActionGateway()
    calls = []

    def execute(request):
        calls.append(request.action_id)
        return _completed_real_result(request)

    action = _real_action()
    gateway.register_executor(action.capability_id, action.execution_mode, execute)
    replay = ActionEnvelope.from_dict(action.to_dict())
    if reject:
        first = gateway.reject(action, code="DENIED", message="Denied")
    else:
        first = gateway.submit(action)
        assert first.final_state is ActionState.COMPLETED

    if change == "speed":
        action.arguments["speed"] = 500.0
    elif change == "mode":
        action.execution_mode = ExecutionMode.SHADOW
    elif change == "approval":
        action.authorization.approval_id = "other"
    elif change == "deadline":
        action.deadline_at += timedelta(seconds=1)
    elif change == "session":
        action.session_id = "other"
    else:
        action.actor_id = "other"
    for result in [
        gateway.submit(action),
        gateway.reject(action, code="OTHER", message="Other"),
    ]:
        assert result.final_state is ActionState.BLOCKED
        assert result.errors[0]["code"] == "ACTION_ID_CONFLICT"
    assert gateway.get_receipt(action.action_id) == first == gateway.submit(replay)
    assert calls == ([] if reject else [action.action_id])


def test_simulation_deadline_is_also_part_of_request_identity():
    action = _action()
    gateway = ActionGateway()
    original = gateway.submit(action)
    action.deadline_at += timedelta(seconds=1)
    assert gateway.submit(action).errors[0]["code"] == "ACTION_ID_CONFLICT"
    assert gateway.get_receipt(action.action_id) == original


@pytest.mark.parametrize("invalid", [float("nan"), {1: True}, {"not_json": {1, 2}}])
def test_invalid_request_neither_dispatches_nor_claims_an_action_id(invalid):
    action = _real_action()
    gateway = ActionGateway()
    calls = []

    def execute(request):
        calls.append(request.action_id)
        return _completed_real_result(request)

    gateway.register_executor(action.capability_id, action.execution_mode, execute)
    action.arguments["extension"] = invalid
    result = gateway.submit(action)
    assert not calls
    assert result.final_state is ActionState.BLOCKED
    assert result.errors[0]["code"] == "INVALID_ACTION"
    assert gateway.get_receipt(action.action_id) is None
    del action.arguments["extension"]
    assert gateway.submit(action).final_state is ActionState.COMPLETED
    assert calls == [action.action_id]


def test_executor_cannot_relabel_a_numeric_parameter_as_a_boolean():
    action = _real_action()
    action.arguments["speed"] = 1
    gateway = ActionGateway()

    def execute(request):
        request.arguments["speed"] = True
        return _completed_real_result(request)

    gateway.register_executor(action.capability_id, action.execution_mode, execute)
    assert gateway.submit(action).final_state is ActionState.FAILED
    assert action.arguments["speed"] is not True


def test_cancellation_targets_the_admitted_executor_even_if_registry_changes():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    entered = threading.Event()
    resume = threading.Event()
    calls = []

    class Executor:
        def __init__(self, name):
            self.name = name

        def __call__(self, request):
            entered.set()
            assert resume.wait(3)
            return _completed_real_result(request)

        def request_cancel(self, action_id):
            calls.append((self.name, action_id))
            return True

    action = _real_action()
    gateway = ActionGateway()
    gateway.register_executor(action.capability_id, action.execution_mode, Executor("original"))
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(gateway.submit, action)
        try:
            assert entered.wait(2)
            gateway.register_executor(action.capability_id, action.execution_mode, Executor("new"))
            assert gateway.request_executor_cancel(action)
            assert calls == [("original", action.action_id)]
            wrong = action.detached()
            wrong.arguments["speed"] = 500.0
            assert not gateway.request_executor_cancel(wrong)
            assert calls == [("original", action.action_id)]
            conflict = gateway.submit(wrong)
            assert conflict.errors[0]["code"] == "ACTION_ID_CONFLICT"
            assert not running.done()
        finally:
            resume.set()
        assert running.result().final_state is ActionState.COMPLETED
    assert not gateway.request_executor_cancel(action)


def test_foreign_pending_receipt_does_not_reserve_standalone_action():
    from rosclaw.kernel.action_gateway import PendingReceipt

    action = _real_action()
    gateway = ActionGateway()
    gateway.register_executor(action.capability_id, action.execution_mode, _completed_real_result)
    receipt = gateway.submit(action, pending=PendingReceipt(object(), "unowned"))
    assert receipt.final_state is ActionState.BLOCKED
    assert not gateway._inflight and not gateway.has_receipt(action.action_id)
    assert gateway.submit(action).final_state is ActionState.COMPLETED


@pytest.mark.parametrize("bad", [float("nan"), {1: 1}, {"value": {1, 2}}])
def test_invalid_measurement_cannot_reach_cache_or_evidence_file(tmp_path, bad):
    gateway = ActionGateway()
    action = _real_action()

    def execute(request):
        result = _completed_real_result(request)
        result.verification_result["measurement"] = bad
        result.artifact_directory = str(tmp_path)
        return result

    gateway.register_executor(action.capability_id, action.execution_mode, execute)
    result = gateway.submit(action)
    assert result.final_state is ActionState.FAILED
    assert not result.verified and not (tmp_path / "receipt.json").exists()
    assert gateway.get_receipt(action.action_id) == result
