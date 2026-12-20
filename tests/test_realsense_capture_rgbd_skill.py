"""The camera skill and CLI share rosclawd's read-only recheck operation."""

from __future__ import annotations

import json

import pytest

from rosclaw.contracts.common import fact_digest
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
        "body_id": "d405",
        "capability_id": "camera.capture_rgbd",
        "evidence_level": "PHYSICALLY_OBSERVED",
        "artifacts": {key: f"file:///private/{key}.png" for key in ("color", "depth")},
        "artifact_hashes": {"color": "sha256:" + "a" * 64, "depth": "sha256:" + "b" * 64},
        "captured_at": "2026-12-20T00:00:00Z",
        "metrics": {"width": 640, "height": 480, "aligned": True},
    }
    receipt = {
        **{
            k: report[k]
            for k in ("action_id", "body_id", "capability_id", "evidence_level", "verified")
        },
        "execution_mode": "REAL",
        "evidence_domain": "HARDWARE",
        "final_state": "COMPLETED",
        "observations": [
            {
                "kind": "rgbd_capture",
                **{
                    k: report[k] for k in ("artifacts", "artifact_hashes", "captured_at", "metrics")
                },
            }
        ],
    }
    report["receipt_sha256"] = fact_digest(receipt)
    calls = []

    def call(self, method, arguments):
        assert self.socket_path == tmp_path / "run" / "rosclawd.sock"
        if method == "action.receipt":
            assert arguments == {"action_id": "snap"}
            calls.append(method)
            return {"action_id": "snap", "receipt": receipt}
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
    assert sorted(calls) == sorted(["action.verify_rgbd", "action.receipt"] * 2)


@pytest.mark.parametrize(
    "changes",
    [
        {"receipt_sha256": "a" * 64},
        {"captured_at": "2026-12-20T00:01:00Z"},
        {"metrics": {"width": 320, "height": 240, "aligned": True}},
        {"artifacts": {"color": "file:///wrong/color.png", "depth": "file:///wrong/depth.png"}},
    ],
)
def test_well_formed_report_cannot_replace_receipt(evidence, changes):
    params, report, calls = evidence
    report.update(changes)
    result = runner.run(params)
    assert result["status"] == "error" and result["reason"] == "RGBD_EVIDENCE_MISMATCH"
    assert "frames" not in result
    assert sorted(calls) == ["action.receipt", "action.verify_rgbd"]


@pytest.mark.parametrize("name", ["realsense_capture_rgbd", "realsense_capture_rgbd@1.0.0"])
def test_invoke_uses_exact_historical_body_without_a_local_body_link(
    evidence, name, capsys, monkeypatch
):
    import sys

    from rosclaw.entrypoint import _dispatch

    params, report, calls = evidence
    argv = [
        "skill",
        "invoke",
        name,
        json.dumps({**params, "trace_id": "t123"}),
        "--body",
        "d405",
        "--workspace",
        params["workspace"],
        "--trace-id",
        "t123",
        "--json",
    ]
    monkeypatch.setattr(sys, "argv", ["rosclaw", *argv])
    assert _dispatch(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["trace_id"] == "t123" and result["usable_for_real_execution"] is False
    assert result["handler_result"]["receipt_sha256"] == report["receipt_sha256"]
    assert sorted(calls) == ["action.receipt", "action.verify_rgbd"]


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
    assert calls == ["action.receipt", "action.verify_rgbd"]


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
