"""The camera skill and CLI share rosclawd's read-only recheck operation."""

from __future__ import annotations

import json

import pytest

from rosclaw.core.event_bus import EventBus
from rosclaw.daemon.client import DaemonClient
from rosclaw.skill.builtins import load_builtins
from rosclaw.skill.builtins.realsense_capture_rgbd import runner
from rosclaw.skill.builtins.realsense_capture_rgbd.cli import dispatch
from rosclaw.skill_manager.executor import SkillExecutor


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "other"))
    monkeypatch.setenv("ROSCLAW_DAEMON_SOCKET", str(tmp_path / "ignored"))
    params = {"workspace": str(tmp_path), "action_id": "snap", "body_id": "d405"}
    report = {
        "verified": True,
        "action_id": "snap",
        "receipt_sha256": "c" * 64,
        "body_id": "d405",
        "capability_id": "camera.capture_rgbd",
        "evidence_level": "PHYSICALLY_OBSERVED",
        "artifacts": {key: f"file:///private/{key}.png" for key in ("color", "depth")},
        "artifact_hashes": {"color": "sha256:" + "a" * 64, "depth": "sha256:" + "b" * 64},
        "captured_at": "2026-12-20T00:00:00Z",
        "metrics": {"width": 640, "height": 480, "aligned": True},
    }
    calls = []

    def call(self, method, arguments):
        assert self.socket_path == tmp_path / "run" / "rosclawd.sock"
        assert method == "action.verify_rgbd"
        assert arguments == {"action_id": "snap", "body_id": "d405"}
        calls.append(method)
        return dict(report)

    monkeypatch.setattr(DaemonClient, "call", call)
    return params, report, calls


def test_skill_executor_and_cli_verify_same_observation(evidence, capsys):
    params, report, calls = evidence
    registry, _ = load_builtins()
    executor = SkillExecutor(event_bus=EventBus(), registry=registry)
    result = executor.execute("realsense_capture_rgbd", parameters=params)
    assert result["status"] == "success"
    observed = result["handler_result"]
    assert observed["artifacts"] == observed["frames"] == report["artifacts"]
    assert observed["artifact_hashes"] == report["artifact_hashes"]
    assert observed["skill"] == "realsense_capture_rgbd"
    assert (
        dispatch(
            [
                "test",
                "realsense",
                "--workspace",
                params["workspace"],
                "--body",
                "d405",
                "--action-id",
                "snap",
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == observed
    assert len(calls) == 2


@pytest.mark.parametrize(
    "fault",
    [
        {"metrics": None},
        {"metrics": {"width": 0, "height": 400, "aligned": True}},
        {"metrics": {"width": 600, "height": 400, "aligned": 1}},
        {"captured_at": "not a timestamp"},
        {"artifacts": {"color": "file:///one/color.png", "depth": "file:///two/depth.png"}},
        {"receipt_sha256": "invalid"},
        {"action_id": "other"},
        {"body_id": "other"},
        {"capability_id": "other"},
        {"verified": "false"},
        {"artifacts": {}},
        {"artifact_hashes": {"color": "bad"}},
        {"evidence_level": "REQUESTED"},
        {"verified": 1},
    ],
)
def test_invalid_daemon_evidence_never_becomes_success(evidence, fault):
    params, report, calls = evidence
    report.update(fault)
    result = runner.run(params)
    assert result["status"] == "error" and result["reason"] == "INVALID_RESPONSE"
    assert "artifacts" not in result
    assert len(calls) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"serial": "other"},
        {"camera_name": "d435i"},
        {"server_name": "realsense-ros-mcp"},
        {"output_dir": "elsewhere"},
        {"body_id": ""},
        {"action_id": None},
        {"body": "other"},
        {"reset_before_start": True},
        {"permission": "approved"},
    ],
)
def test_unsupported_capture_controls_never_call_daemon(evidence, overrides):
    params, _, calls = evidence
    assert runner.run({**params, **overrides})["status"] == "blocked"
    assert not calls


def test_missing_daemon_never_invents_a_frame_or_launches_camera(tmp_path):
    result = runner.run({"workspace": str(tmp_path), "action_id": "snap", "body_id": "d405"})
    assert result["status"] == "error"
    assert result["reason"] == "DAEMON_UNAVAILABLE"
    assert not list(tmp_path.iterdir())
