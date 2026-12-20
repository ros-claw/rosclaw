"""A failed camera start cannot trigger a recovery attempt from an archive."""

from importlib.util import find_spec
from pathlib import Path

import pytest


@pytest.mark.parametrize("module", ["camera", "session_driver"])
def test_archive_has_no_direct_device_driver(module):
    assert find_spec("rosclaw.evolution.hardware." + module) is None


def test_no_raw_hardware_sessions_or_recovery_in_acceptance_scripts():
    root = Path("scripts/acceptance")
    for group in ("evo_rps", "handcam", "twintouch"):
        for script in (root / group).glob("*.py"):
            for token in (
                "D435iCapture",
                "hardware_reset",
                "pyrealsense2",
                "serial.Serial",
                "pkill",
                "Rh56RpsWorkspaceDriver",
                "RH56Controller",
                "ttyUSB",
                "/home/nvidia",
            ):
                assert token not in script.read_text(), script


@pytest.mark.parametrize(
    "overrides",
    [
        {"reset": True},
        {"serial": "usb"},
        {"start": True},
        {"timeout_ms": 60000},
    ],
)
def test_capture_skill_never_starts_resets_or_retries(monkeypatch, overrides):
    from rosclaw.daemon.client import DaemonClient, DaemonClientError
    from rosclaw.skill.builtins.realsense_capture_rgbd.runner import run

    calls = []

    def unavailable(self, action):
        calls.append(action)
        raise DaemonClientError("NO_FRAMES", "No fresh frames")

    monkeypatch.setattr(DaemonClient, "get_execution_receipt", unavailable)
    monkeypatch.setattr(DaemonClient, "verify_rgbd", lambda *a: pytest.fail("no receipt"))
    params = {"action_id": "a", "body_id": "b"}
    assert run(params | overrides)["status"] == "blocked"
    assert run({})["status"] == "blocked"
    assert run(params)["reason"] == "NO_FRAMES"
    assert calls == ["a"]
