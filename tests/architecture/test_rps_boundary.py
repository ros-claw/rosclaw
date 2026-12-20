"""All public RH56 example launchers must share a software-only runner."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

DEMO = Path(__file__).resolve().parents[2] / "examples/rh56_rps"


def test_demo_sources_have_no_physical_transport():
    violations = []
    for path in DEMO.rglob("*.py"):
        if "tests" in path.parts:
            continue
        tree = ast.parse(path.read_bytes())
        for node in ast.walk(tree):
            roots = []
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                roots = [(node.module or "").split(".")[0]]
            if set(roots) & {"serial", "rosclaw_rh56", "pyrealsense2", "rclpy", "socket"}:
                violations.append(path.name)
            if isinstance(node, ast.Attribute) and node.attr in {"VideoCapture", "hardware_reset"}:
                violations.append(path.name)
    assert not violations


def test_legacy_shell_does_not_probe_launch_or_signal_devices():
    for path in DEMO.rglob("*.sh"):
        text = path.read_text()
        for command in (
            "ros2 launch",
            "kill ",
            "pkill",
            "/sys/",
            "sudo ",
            "--mode full",
            "/dev/tty",
        ):
            assert command not in text, (path, command)


@pytest.mark.parametrize("module", ["rosclaw_rps", "rosclaw_rps.cli", "rosclaw_rps.rosclaw_cli"])
def test_every_python_entrypoint_only_advertises_mock(module, tmp_path):
    p = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(DEMO / "src"), *sys.path])},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert p.returncode == 0, p.stderr
    assert "--mode {mock}" in p.stdout and "hand-test" not in p.stdout
