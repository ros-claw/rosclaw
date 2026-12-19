"""Physical coordinates and actuators need not share the same index."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rosclaw.sandbox.sandbox_api import Sandbox

mujoco = pytest.importorskip("mujoco")


@pytest.fixture
def layout(tmp_path):
    # Free + ball + hinge + slide. Actuator order differs from joint order.
    path = tmp_path / "floating" / "scene.xml"
    path.parent.mkdir()
    path.write_text("""
    <mujoco>
      <compiler angle="radian"/>
      <default><joint armature=".002"/></default>
      <worldbody>
        <body><freejoint name="base"/><geom type="sphere" size=".02"/>
          <body pos="0 0 .1"><joint name="wrist" type="ball" range="0 0.5"/>
            <geom type="sphere" size=".01"/>
            <body pos="0 0 .1">
              <joint name="elbow" type="hinge" range="-0.5 0.5"/>
              <joint name="rail" type="slide" range="-0.1 0.1"/>
              <geom type="sphere" size=".01"/>
            </body>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position name="slide" joint="rail" kp="1"/>
        <position name="bend" joint="elbow" kp="1"/>
      </actuator>
    </mujoco>
    """)
    return str(path)


@pytest.fixture
def firewall(layout):
    from rosclaw.firewall.decorator import DigitalTwinFirewall

    return DigitalTwinFirewall(layout, torque_limits={"elbow": 0.3}, sim_steps_per_check=1)


def test_normalized_coordinates_follow_scalar_addresses(layout, monkeypatch, tmp_path):
    session = pytest.importorskip("rosclaw_sandbox_mujoco.session")
    monkeypatch.setattr(session, "model_zoo_path", lambda: tmp_path)
    box = Sandbox("floating", "empty")
    assert box.has_physics, box.load_error
    box.reset()
    box.physics_data.qpos[-2:] = [0.25, -0.05]
    obs = box.get_observation()
    np.testing.assert_allclose(obs["joint_positions_normalized"], [0.0] * 11 + [0.5, -0.5])
    assert obs["joint_position_normalization_mask"] == [False] * 11 + [True, True]
    assert obs["joint_positions"] == box.physics_data.qpos.tolist()
    assert (
        box.get_observation(normalize=False)["joint_positions_normalized"] == obs["joint_positions"]
    )
    assert not any(box.get_observation(normalize=False)["joint_position_normalization_mask"])


def test_actuated_force_and_hinge_limits_do_not_read_the_base(firewall):
    firewall.data.qpos[2] = 10.0
    firewall.data.qfrc_actuator[2] = 10.0
    assert not firewall.check_joint_limits()[0]
    assert not firewall.check_torque_limits()[0]
    firewall.data.qpos[-1] = 0.15
    firewall.data.qfrc_actuator[-2] = 0.6
    bad, reasons = firewall.check_joint_limits()
    assert bad and "rail" in reasons[0]
    bad, peak, reasons = firewall.check_torque_limits()
    assert bad and peak == 10.0 and "elbow" in reasons[0]


def test_ball_limit_uses_rotation_magnitude_not_quaternion_component(firewall):
    firewall.data.qpos[7:11] = [-1.0, 0, 0, 0]
    assert not firewall.check_joint_limits()[0]
    firewall.data.qpos[7:11] = [math.cos(0.4), 0, math.sin(0.4), 0]
    bad, reasons = firewall.check_joint_limits()
    assert bad and "wrist" in reasons[0]


def test_actuator_order_controls_preflight_even_on_floating_body(firewall):
    result = firewall.validate_trajectory([np.array([0.11, 0.0])])
    assert not result.is_safe and result.joint_limit_violated
    assert "rail" in result.violation_details[0] and result.simulation_steps == 0
    good = firewall.validate_trajectory([np.array([0.0, 0.2])])
    assert not good.joint_limit_violated and good.simulation_steps == 1


def test_explicit_controls_validate_poses_at_full_qpos_addresses(firewall):
    pose = firewall.model.qpos0.copy()
    pose[-2] = 0.7
    result = firewall.validate_trajectory([pose], control_inputs=[np.zeros(2)])
    assert not result.is_safe and "elbow" in result.violation_details[0]
    assert result.simulation_steps == 0


@pytest.mark.parametrize(
    "target", [[0.01], [0.0] * 13, [0, float("nan")], [True, False], [[0], [0]]]
)
def test_malformed_control_is_never_silently_skipped(firewall, target):
    with pytest.raises(ValueError):
        firewall.validate_trajectory([np.array(target)])


@pytest.mark.parametrize("controls", [[], [np.array([np.inf, 0])], [np.zeros(2)] * 2])
def test_explicit_controls_are_complete_and_finite(firewall, controls):
    with pytest.raises(ValueError):
        firewall.validate_trajectory([firewall.model.qpos0], control_inputs=controls)


def test_nonfinite_state_cannot_certify_limits(firewall):
    firewall.data.qpos[-1] = np.nan
    firewall.data.qfrc_actuator[-2] = np.nan
    assert firewall.check_joint_limits()[0]
    assert firewall.check_torque_limits()[0]


@pytest.mark.parametrize(
    "setter,field",
    [
        ("set_joint_positions", "qpos"),
        ("set_joint_velocities", "qvel"),
        ("apply_control", "ctrl"),
    ],
)
def test_nonfinite_write_does_not_change_physics(firewall, setter, field):
    before = getattr(firewall.data, field).copy()
    invalid = before.copy()
    invalid[-1] = np.nan
    with pytest.raises(ValueError):
        getattr(firewall, setter)(invalid)
    np.testing.assert_array_equal(getattr(firewall.data, field), before)


def test_partial_limits_do_not_disable_other_joint_limits(layout):
    from rosclaw.firewall.decorator import DigitalTwinFirewall

    guard = DigitalTwinFirewall(layout, joint_limits={"elbow": (-0.3, 0.3)})
    result = guard.validate_trajectory([np.array([0.11, 0.0])])
    assert not result.is_safe and result.simulation_steps == 0
    assert "rail" in result.violation_details[0]


def test_explicit_pose_rejects_degenerate_free_joint_orientation(firewall):
    pose = firewall.model.qpos0.copy()
    pose[3:7] = 0
    with pytest.raises(ValueError, match="quaternion"):
        firewall.validate_trajectory([pose], control_inputs=[np.zeros(2)])


def test_each_physics_step_contributes_to_peak_force(firewall):
    # A fast servo brakes before the end of this hold. The initial load matters.
    firewall.sim_steps_per_check = 25
    firewall.torque_limits["elbow"] = 0.195
    result = firewall.validate_trajectory([np.array([0.0, 0.2])])
    assert not result.is_safe and result.torque_limit_exceeded
    assert result.simulation_steps == 1
    assert result.max_predicted_torque == pytest.approx(0.2)


def test_no_contact_serializes_as_unknown_in_standard_json(firewall):
    import json

    result = firewall.validate_trajectory([np.zeros(2)])
    data = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert data["min_distance_to_collision"] is None


def test_declared_position_target_cannot_be_clipped_silently(firewall):
    firewall.model.actuator_ctrllimited[1] = True
    firewall.model.actuator_ctrlrange[1] = [-0.1, 0.1]
    with pytest.raises(ValueError, match="control"):
        firewall.validate_trajectory([np.array([0.0, 0.2])])


@pytest.mark.parametrize(
    "points", [[], [[True, 0.0, 0.0, 0.0, 0.0, 0.0]], [[0.0] * 5], [[0.0] * 7]]
)
async def test_legacy_preview_rejects_incomplete_waypoints(points):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from rosclaw.mcp.ur5_server import UR5MCPServer

    guard = Mock()
    response = await UR5MCPServer._handle_validate_trajectory(
        SimpleNamespace(firewall=guard), {"waypoints": points}
    )
    assert "error" in response[0].text.lower()
    guard.validate_trajectory.assert_not_called()


async def test_legacy_preview_explicitly_limits_its_claim_to_simulation():
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock

    from rosclaw.firewall.decorator import ValidationResult
    from rosclaw.mcp.ur5_server import UR5MCPServer

    guard = Mock()
    guard.validate_trajectory.return_value = ValidationResult(
        True, False, False, False, 1.0, math.inf, 10, []
    )
    response = await UR5MCPServer._handle_validate_trajectory(
        SimpleNamespace(firewall=guard), {"waypoints": [[0.0] * 6]}
    )
    result = json.loads(response[0].text)
    assert result["execution_mode"] == "SIMULATION"
    assert result["execution_authorized"] is False and result["no_command_dispatched"] is True
    assert "SAFE for execution" not in response[0].text
