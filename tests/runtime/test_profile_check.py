"""The static profile check can never approve physical dispatch."""

import json
import subprocess
import sys

import pytest

from rosclaw.runtime.profile_check import check_profile


@pytest.mark.parametrize(
    "robot,target,expected",
    [
        ("ur5e", [0.3, 0.2, 0.4], "ALLOW"),
        ("ur5e", [0.8, 0.8, 0.4], "BLOCK"),
        ("ur5e", [0, 0, -0.01], "BLOCK"),
        ("limo", [0, 0, 0], "BLOCK"),
        ("mock_mobile_base", [2.5, -2.5, 0], "ALLOW"),
        ("mock_mobile_base", [0, 0, 0.01], "BLOCK"),
        ("fetch_robot", [1, 1, 0.8], "BLOCK"),
        ("fetch_robot", [0, 0, 0.8], "ALLOW"),
        ("crazyflie_2", [0, 0, 0], "BLOCK"),
    ],
)
def test_profile_intersects_declared_limits(robot, target, expected):
    result = check_profile(robot, {"target": target})
    assert result["decision"] == expected
    assert result["usable_for_real_execution"] is False


@pytest.mark.parametrize(
    "action",
    [
        '{"target":[0,0,0],"target":[0,0,0.2]}',
        '{"target":[true,0,0]}',
        '{"target":[0,NaN,0]}',
        '{"type":"unknown"}',
        "{",
        "[]",
        ' {"target":[0,0,0.2]} ',
    ],
)
def test_cli_checks_agree(action, tmp_path, monkeypatch):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    reports = []
    for group in ("sandbox", "firewall"):
        run = subprocess.run(
            [
                sys.executable,
                "-m",
                "rosclaw.entrypoint",
                group,
                "check",
                "--robot",
                "ur5e",
                "--action",
                action,
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        expected = 0 if action.startswith(" ") else 1
        assert run.returncode == expected, run.stderr + run.stdout
        report = json.loads(run.stdout)
        assert report["decision"] == ("ALLOW" if not expected else "BLOCK")
        assert report["usable_for_real_execution"] is False
        reports.append(report)
    assert reports[0] == reports[1]


@pytest.mark.parametrize(
    "action",
    [
        {"type": "move_arm", "target": [0, 0, 0]},
        {"type": "ros_topic_pub", "topic": "/arm_controller/joint_trajectory"},
        {"type": "capture_rgbd", "service": "/actuate"},
        {"type": "capture_rgb", "arguments": {"cmd_vel": 1}},
        {"type": ["capture_rgb"]},
    ],
)
def test_read_only_body_requires_exact_sensor_operation(action):
    assert check_profile("realsense_d405", action)["decision"] == "BLOCK"


@pytest.mark.parametrize(
    "target",
    [[0, 0], [0, 0, 0, 1], [0, 0, True], ["0", 0, 0], [0, 0, float("nan")], [0, 0, 10**400]],
)
def test_no_implicit_target_conversion(target):
    assert check_profile("ur5e", {"type": "reach", "target": target})["decision"] == "BLOCK"


def test_read_only_operation_requires_known_body():
    assert check_profile("realsense_d405", {"type": "capture_rgb"})["decision"] == "ALLOW"
    assert check_profile("missing_robot", {"type": "capture_rgb"})["decision"] == "BLOCK"
