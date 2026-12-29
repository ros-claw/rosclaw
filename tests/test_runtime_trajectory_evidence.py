"""The legacy Runtime.execute path is a simulation consumer, never an actuator."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rosclaw.core.runtime import Runtime, RuntimeConfig


@pytest.fixture
def preview(tmp_path):
    runtime = Runtime(
        RuntimeConfig(
            workspace_home=str(tmp_path),
            robot_id="ur5e",
            seekdb_backend="memory",
            enable_memory=False,
            enable_practice=False,
            enable_knowledge=False,
            enable_firewall=False,
            enable_provider=False,
            enable_how=False,
            enable_sandbox=False,
            enable_event_persistence=False,
            enable_tracing=False,
        )
    )
    runtime.initialize()
    runtime._sandbox = SimpleNamespace(
        has_physics=True,
        validate_trajectory=Mock(return_value={"is_safe": True}),
        simulate_step=Mock(return_value={"qpos": [0.02] * 6, "time": 0.002}),
    )
    try:
        yield runtime
    finally:
        runtime.stop()


def _rejected(runtime, result):
    assert result["status"] in ("blocked", "error")
    assert not result.get("trajectory_data")
    assert not result.get("final_position")
    assert result["physical_actuation"] is False
    events = runtime.event_bus.get_history(limit=200)
    topics = [event.topic for event in events]
    assert "rosclaw.sandbox.action.allowed" not in topics
    assert "praxis.completed" not in topics
    assert topics.count("firewall.action_blocked") == topics.count("praxis.failed") == 1
    assert not next(e for e in events if e.topic == "rosclaw.critic.success.detected").payload[
        "success"
    ]


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"is_safe": False},
        {"is_safe": 1},
        {"is_safe": "false"},
        {"is_safe": None},
        {"is_safe": True, "physics_executed": False},
        None,
        {"is_safe": True, "replay_report": {"verified": False}},
        {"is_safe": True, "simulation_receipt": {}},
        RuntimeError("no validation"),
        TypeError("event_context caused an internal error"),
    ],
)
def test_validator_failure_has_no_step_no_retry_and_no_success(preview, bad):
    validator = preview.sandbox.validate_trajectory
    if isinstance(bad, Exception):
        validator.side_effect = bad
    else:
        validator.return_value = bad
    result = preview.execute({"trajectory": [[0.1] * 6]})
    validator.assert_called_once()
    preview.sandbox.simulate_step.assert_not_called()
    _rejected(preview, result)


@pytest.mark.parametrize(
    "state",
    [
        None,
        {},
        {"time": 0.2},
        {"qpos": [0.2] * 6},
        {"qpos": [0.2] * 5, "time": 0.002},
        {"qpos": [0.2] * 7, "time": 0.002},
        {"qpos": [float("nan")] * 6, "time": 0.002},
        {"qpos": [0.2] * 6, "time": False},
        {"qpos": [0.2] * 6, "time": -1.0},
        {"qpos": [0.2] * 6, "time": float("inf")},
        {"qpos": [0.2] * 6, "time": 0.001},
        {"qpos": [0.2] * 6, "time": 0.0001},
    ],
)
def test_incomplete_physics_response_cannot_be_filled_with_commanded_coordinates(preview, state):
    preview.sandbox.simulate_step.side_effect = [{"qpos": [0.1] * 6, "time": 0.001}, state]
    result = preview.execute({"trajectory": [[0.1] * 6, [0.3] * 6]})
    _rejected(preview, result)


def test_missing_validator_never_turns_into_mock_success(preview):
    preview._sandbox = None
    _rejected(preview, preview.execute({"trajectory": [[0.1] * 6]}))


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {"action": {"trajectory": [[0.1] * 6]}, "status": "ok"},
        {"type": "reach", "trajectory": [], "parameters": {"target": [0.4, 0, 0.3]}},
        {"trajectory": None},
        {"trajectory": [[]]},
        {"trajectory": [[True]]},
        {"trajectory": [[0], [0, 0]]},
        {"trajectory": [[float("nan")]]},
        {"capability": "skill.reach", "trajectory": [[0.1] * 6], "target": [0.4, 0, 0.3]},
        {"type": "navigate", "trajectory": [[0.1] * 6]},
        {"type": "pick", "trajectory": [[0.1] * 6], "target_pose": [0.1, 0, 0.2]},
        {"type": "unknown", "parameters": {"target": [1, 2, 3]}},
        {"type": "reach", "parameters": {"target": [1, True, 0.4]}},
        {"type": "reach", "parameters": None},
        {"skill_name": "reach", "type": "navigate", "target": [0.4, 0, 0.3]},
    ],
)
def test_unsupported_or_empty_input_never_gets_a_default_path(preview, invalid):
    result = preview.execute(invalid)
    preview.sandbox.validate_trajectory.assert_not_called()
    preview.sandbox.simulate_step.assert_not_called()
    _rejected(preview, result)


def test_legacy_validator_sees_same_plan_and_reports_observed_final_position(preview):
    requested = [[0.1] * 6]
    checked = []

    def check(trajectory):
        checked.append(deepcopy(trajectory))
        return {"is_safe": True}

    preview.sandbox.validate_trajectory = check
    result = preview.execute({"trajectory": requested})
    assert result["status"] == "ok" and result["trajectory"] == requested
    assert checked == [requested]
    assert (
        result["trajectory_data"][-1]["joint_positions"] == result["final_position"] == [0.02] * 6
    )
    assert result["physical_actuation"] is False
    assert result["valid_for_promotion"] is False


@pytest.mark.parametrize("stage", ["firewall", "validator"])
def test_validator_cannot_swap_coordinates_under_a_successful_check(preview, stage):
    requested = [[0.1] * 6]

    def swap(trajectory, **kwargs):
        trajectory[0][0] = 200
        return {"is_safe": True}

    def change(action):
        swap(action["trajectory"])
        return {"decision": "ALLOW"}

    if stage == "firewall":
        preview.sandbox_check = change
    else:
        preview.sandbox.validate_trajectory = swap
    result = preview.execute({"trajectory": requested})
    assert requested == [[0.1] * 6]
    preview.sandbox.simulate_step.assert_not_called()
    _rejected(preview, result)


def test_disabled_physics_can_only_report_a_labeled_fixture(preview):
    preview.sandbox.has_physics = False
    result = preview.execute({"trajectory": [[0.2] * 6]})
    assert result["status"] == "ok"
    assert result["evidence_domain"] == "FIXTURE"
    assert result["physical_actuation"] is result["valid_for_promotion"] is False
    assert result["trajectory_data"][0]["phase"] == "fixture"
    assert "final_position" not in result
    preview.sandbox.simulate_step.assert_not_called()


@pytest.fixture
def ur5e(tmp_path):
    pytest.importorskip("rosclaw_sandbox_mujoco")
    runtime = Runtime(
        RuntimeConfig(
            workspace_home=str(tmp_path),
            robot_id="ur5e",
            seekdb_backend="memory",
            enable_memory=False,
            enable_provider=False,
            enable_how=False,
            enable_practice=False,
            enable_event_persistence=False,
            enable_tracing=False,
        )
    )
    runtime.initialize()
    try:
        assert runtime.sandbox.has_physics
        yield runtime
    finally:
        runtime.stop()


@pytest.mark.parametrize(
    "parameters",
    [
        {"target": [0.4, 0, 0.3]},
        {"target": [0.4, 0, 0.3], "orientation": [0, 0, 0, 1]},
        {"target_pose": [0.5, 0, 0.3, 0, 0, 0]},
    ],
)
def test_reach_compiles_before_firewall_and_reads_the_verified_rollout(
    ur5e, parameters, monkeypatch
):
    import hashlib
    import json
    import math
    from pathlib import Path
    from urllib.parse import urlsplit

    import mujoco

    request = {"type": "reach", "parameters": parameters}
    original = deepcopy(request)
    checked = []
    gate = ur5e.sandbox_check
    assert gate(request)["decision"] == "BLOCK"

    def capture(action):
        checked.append(deepcopy(action["trajectory"]))
        return gate(action)

    def extra_step(*args, **kwargs):
        pytest.fail("runtime re-stepped the trajectory after verified rollout")

    monkeypatch.setattr(ur5e, "sandbox_check", capture)
    monkeypatch.setattr(ur5e.sandbox, "simulate_step", extra_step)
    result = ur5e.execute(request)
    assert request == original
    assert result["status"] == "ok", result.get("reason")
    assert result["evidence_domain"] == "SIMULATION"
    assert result["physical_actuation"] is result["valid_for_promotion"] is False
    validation = result["validation"]
    receipt = validation["simulation_receipt"]
    assert checked == [receipt["request"]["trajectory"]] == [result["trajectory"]]
    assert validation["physics_executed"] and validation["replay_report"]["verified"]
    assert receipt["is_safe"]
    assert (
        result["final_position"]
        == result["trajectory_data"][-1]["joint_positions"]
        == receipt["final_qpos"]
    )
    state_path = Path(urlsplit(validation["replay_id"]).path).with_name("trajectory_states.json")
    raw = state_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == receipt["artifact_hashes"][state_path.name]
    samples = {row["time"]: row for row in json.loads(raw)["states"]}
    assert len(result["trajectory_data"]) >= 2
    for row in result["trajectory_data"]:
        assert samples[row["timestamp"]]["qpos"] == row["joint_positions"]
    model = ur5e.sandbox._sandbox_service.physics_model
    data = mujoco.MjData(model)
    data.qpos[:] = receipt["final_qpos"]
    mujoco.mj_forward(model, data)
    target = parameters.get("target", parameters.get("target_pose"))[:3]
    error = math.dist(target, data.site("attachment_site").xpos)
    assert error <= 0.008
    assert result["goal"]["position_error_m"] == pytest.approx(error)
    assert result["goal"]["orientation_error_rad"] <= 0.02
    assert result["goal"]["reached"] is True
    assert receipt["request"]["scenario"]["metadata"]["goal"] == result["goal"]["requested"]


@pytest.mark.parametrize(
    "parameters",
    [
        {"target": [1.7, 0, 0.3]},
        {"target": [0.4, 0, -0.1]},
        {"target": [0.4, 0, 0.3], "orientation": [0, 0, 0, 0]},
        {"target_pose": [0.4, 0, 0.3, False, 0, 0]},
        {"target": [0.4, 0, 0.3], "target_pose": [0.5, 0, 0.3]},
        {"target": [0.4, 0, 0.3], "trajectory": []},
    ],
)
def test_no_rollout_for_bad_reach_input(ur5e, parameters, monkeypatch):
    validate = Mock(side_effect=AssertionError("invalid request reached physics"))
    monkeypatch.setattr(ur5e.sandbox, "validate_trajectory", validate)
    _rejected(ur5e, ur5e.execute({"type": "reach", "parameters": parameters}))
    validate.assert_not_called()


def test_joint_safe_path_that_misses_the_cartesian_goal_is_not_a_reach(ur5e):
    request = {
        "type": "reach",
        "parameters": {"target": [0.4, 0.0, 0.3]},
        "trajectory": [[-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]],
    }
    result = ur5e.execute(request)
    _rejected(ur5e, result)
    assert result["validation"]["simulation_receipt"]["is_safe"] is True
    assert result["reason"] == "CARTESIAN_TARGET_MISSED"
    assert result["goal"]["reached"] is False
    assert result["goal"]["position_error_m"] > 0.1


@pytest.mark.parametrize(
    "tamper",
    [
        "missing",
        "bytes",
        "final_qpos",
        "missing_replay",
        "hashes",
        "replay",
        "body",
        "scenario",
        "metrics",
        "safety",
    ],
)
def test_bad_replay_cannot_erase_completed_physics_or_authorize_a_trajectory(
    ur5e, monkeypatch, tamper
):
    from dataclasses import replace
    from pathlib import Path
    from urllib.parse import urlsplit

    from rosclaw_sandbox_mujoco.rollout import MujocoCpuBackend

    replay = MujocoCpuBackend.replay

    def altered(self, receipt, **options):
        report = replay(self, receipt, **options)
        assert receipt.physics_executed and report.verified
        if tamper == "final_qpos":
            receipt.final_qpos[0] += 0.02
        elif tamper == "body":
            receipt.body_snapshot_hash = "foreign-body"
        elif tamper == "scenario":
            receipt.scenario_id = "different-rollout"
        elif tamper == "metrics":
            receipt.metrics["steps"] += 1
        elif tamper == "safety":
            receipt.is_safe = False
        elif tamper == "hashes":
            return replace(report, hashes_verified=False)
        elif tamper == "missing_replay":
            raise OSError("replay unavailable")
        elif tamper == "replay":
            return replace(report, verified=False)
        else:
            state = Path(urlsplit(receipt.artifacts[1]).path)
            if tamper == "bytes":
                state.write_bytes(state.read_bytes() + b" ")
            else:
                state.unlink()
        return report

    monkeypatch.setattr(MujocoCpuBackend, "replay", altered)
    result = ur5e.execute({"trajectory": [[-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]]})
    _rejected(ur5e, result)
    assert result["validation"]["physics_executed"] is True
    assert result["validation"]["is_safe"] is False
    original = result["validation"]["simulation_receipt"]
    assert original["physics_executed"] is original["is_safe"] is True
    assert result["validation"]["metrics"] == original["metrics"]
    assert result["validation"]["valid_for_promotion"] is False
    assert "firewall.action_allowed" not in [e.topic for e in ur5e.event_bus.get_history(limit=200)]


@pytest.mark.parametrize(
    "firewall",
    [
        None,
        SimpleNamespace(
            validate=lambda _: SimpleNamespace(
                is_safe="no",
                violations=[],
            )
        ),
    ],
)
def test_requested_but_missing_or_ambiguous_firewall_fails_closed(preview, firewall):
    preview.config.enable_firewall = True
    preview._firewall = firewall
    request = {"trajectory": [[0.1] * 6]}
    assert preview.sandbox_check(request)["decision"] == "BLOCK"
    _rejected(preview, preview.execute(request))
    preview.sandbox.validate_trajectory.assert_not_called()


@pytest.mark.parametrize("tamper", ["wrong_mode", "bad_time", "trajectory", "goal", "authority"])
def test_legacy_adapter_cannot_claim_a_simulation_receipt_without_observations(preview, tamper):
    requested = [[0.1] * 6]
    preview.sandbox.validate_trajectory.return_value = {
        "is_safe": True,
        "physics_executed": True,
        "replay_report": {"verified": True},
        "simulation_receipt": {
            "request": {"trajectory": requested},
            "is_safe": True,
            "physics_executed": True,
        },
        "observations": [{"timestamp": 0.02, "joint_positions": [0.12] * 6}],
    }
    value = preview.sandbox.validate_trajectory.return_value
    if tamper == "wrong_mode":
        value["evidence_domain"] = "REAL"
    elif tamper == "bad_time":
        value["observations"][0]["timestamp"] = -1
    elif tamper == "trajectory":
        value["simulation_receipt"]["request"]["trajectory"] = [[0.12] * 6]
    elif tamper == "goal":
        value["goal"] = {"reached": False}
    else:
        value["valid_for_promotion"] = True
    _rejected(preview, preview.execute({"trajectory": requested}))
    preview.sandbox.simulate_step.assert_not_called()


def test_validator_cannot_swap_cartesian_target_after_planning(ur5e, monkeypatch):
    from rosclaw_sandbox_mujoco.rollout import MujocoCpuBackend

    rollout = Mock(side_effect=AssertionError("changed goal reached backend"))
    monkeypatch.setattr(MujocoCpuBackend, "rollout", rollout)
    verify = ur5e.sandbox.validate_trajectory

    def substitute(*args, **kwargs):
        kwargs["goal"]["position_m"][0] += 0.001
        return verify(*args, **kwargs)

    monkeypatch.setattr(ur5e.sandbox, "validate_trajectory", substitute)
    _rejected(ur5e, ur5e.execute({"type": "reach", "parameters": {"target": [0.4, 0, 0.3]}}))
    rollout.assert_not_called()
    assert "firewall.action_allowed" not in {e.topic for e in ur5e.event_bus.get_history(limit=200)}


def test_simulation_session_cannot_reset_or_step_while_replay_is_reading(ur5e, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from rosclaw_sandbox_mujoco.rollout import MujocoCpuBackend

    inside = threading.Event()
    unblock = threading.Event()
    started = threading.Event()
    step_called = threading.Event()
    replay = MujocoCpuBackend.replay
    session = ur5e.sandbox._sandbox_service
    actual = session.step

    def hold_replay(self, receipt, **options):
        inside.set()
        assert unblock.wait(5)
        return replay(self, receipt, **options)

    def step(row):
        step_called.set()
        return actual(row)

    def concurrent_step():
        started.set()
        return ur5e.sandbox.simulate_step([0.1] * 6)

    monkeypatch.setattr(MujocoCpuBackend, "replay", hold_replay)
    monkeypatch.setattr(session, "step", step)
    with ThreadPoolExecutor(max_workers=2) as workers:
        future = workers.submit(
            ur5e.execute, {"type": "reach", "parameters": {"target": [0.4, 0, 0.3]}}
        )
        try:
            assert inside.wait(5)
            result = workers.submit(concurrent_step)
            assert started.wait(2)
            assert not step_called.wait(0.1)
        finally:
            unblock.set()
        assert future.result(timeout=5)["status"] == "ok"
        assert result.result(timeout=5)["qpos"]


@pytest.mark.parametrize(
    "declaration",
    [
        {"mode": "REAL"},
        {"execution_mode": "REAL"},
        {"execution_mode": "SHADOW"},
        {"execution_mode": "SIMULATION", "mode": "real"},
        {"execution_mode": "FIXTURE"},
        {"evidence_domain": "REAL"},
        {"physical_actuation": True},
        {"parameters": {"execution_mode": "REAL"}},
        {"robot_id": "another-body"},
    ],
)
def test_preview_cannot_downgrade_explicit_authority_or_change_body(preview, declaration):
    preview.capability_invoke = Mock()
    result = preview.execute({"trajectory": [[0.1] * 6], **declaration})
    assert result["status"] == "blocked"
    assert result["physical_actuation"] is result["valid_for_promotion"] is False
    preview.capability_invoke.assert_not_called()
    preview.sandbox.validate_trajectory.assert_not_called()
    preview.sandbox.simulate_step.assert_not_called()
    assert "praxis.completed" not in {e.topic for e in preview.event_bus.get_history(limit=200)}


@pytest.mark.parametrize(
    "physics, claims",
    [
        (False, {"evidence_domain": "SIMULATION"}),
        (False, {"physics_executed": True}),
        (False, {"simulation_executed": True}),
        (False, {"valid_for_promotion": True}),
        (True, {"evidence_domain": "FIXTURE"}),
        (True, {"valid_for_promotion": True}),
        (True, {"simulation_executed": False}),
    ],
)
def test_legacy_validator_cannot_upgrade_or_contradict_the_preview(preview, physics, claims):
    preview.sandbox.has_physics = physics
    preview.sandbox.validate_trajectory.return_value = {"is_safe": True, **claims}
    _rejected(preview, preview.execute({"trajectory": [[0.1] * 6]}))
    preview.sandbox.simulate_step.assert_not_called()


@pytest.mark.parametrize("ok", [True, False])
def test_preview_provenance_survives_every_outcome_event(preview, ok):
    preview.sandbox.validate_trajectory.return_value = {"is_safe": ok}
    result = preview.execute({"trajectory": [[0.1] * 6], "mode": "SIMULATION"})
    expected = {
        "skill.execution.start",
        "skill.execution.complete",
        "rosclaw.critic.success.detected",
        "rosclaw.dashboard.trace.updated",
        "praxis.completed" if ok else "praxis.failed",
        "rosclaw.sandbox.action.allowed" if ok else "firewall.action_blocked",
    }
    events = [e for e in preview.event_bus.get_history(limit=200) if e.topic in expected]
    assert {e.topic for e in events} == expected
    for event in events:
        assert event.payload["evidence_domain"] == result["evidence_domain"] == "SIMULATION"
        assert event.payload["physical_actuation"] is event.payload["valid_for_promotion"] is False


def test_request_cannot_change_between_start_and_validation(preview):
    def mutate(event):
        event.payload["agent_request"]["trajectory"][0][1] = 999

    preview.event_bus.subscribe("skill.execution.start", mutate)
    result = preview.execute({"trajectory": [[0.1] * 6]})
    assert result["status"] == "ok" and result["trajectory"] == [[0.1] * 6]
    assert preview.sandbox.validate_trajectory.call_args.args[0] == [[0.1] * 6]


def test_planner_object_label_does_not_claim_a_verified_grasp(ur5e):
    plan = ur5e.plan_action("pick cup", {"result": {"objects": [{"label": "cup"}]}})
    assert plan["action"]["target"] == "cup"
    result = ur5e.execute(plan["action"])
    assert result["status"] == "ok" and result["verified_property"] == "joint_trajectory"
    assert "goal" not in result and result["physical_actuation"] is False
    praxis = next(e for e in ur5e.event_bus.get_history(limit=200) if e.topic == "praxis.completed")
    assert praxis.payload["verified_property"] == "joint_trajectory"


def test_preview_cannot_relabel_an_initialized_profile(ur5e, monkeypatch):
    assert ur5e.config.robot_id == "ur5e"
    assert ur5e.sandbox._robot_id == "universal_robots_ur5e"
    monkeypatch.setattr(ur5e.config, "robot_id", "another-robot")
    validator = Mock(wraps=ur5e.sandbox.validate_trajectory)
    monkeypatch.setattr(ur5e.sandbox, "validate_trajectory", validator)
    result = ur5e.execute({"trajectory": [[-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]]})
    assert result["status"] == "blocked"
    validator.assert_not_called()
