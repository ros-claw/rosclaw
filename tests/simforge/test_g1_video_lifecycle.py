"""Recorded evidence must stay consistent across the G1 video exporters."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

from rosclaw.simforge import g1_hat_trick_video as hat
from rosclaw.simforge import g1_video as video


def _trajectory():
    pose = np.array([[0, 0, 0, 1, 0, 0, 0]] * 2, dtype=float)
    return {
        "time": np.array([0.0, 1.0]),
        "pelvis_pose": pose,
        "ball_pose": pose.copy(),
        "joint_position": np.zeros((2, 29)),
    }


@pytest.mark.parametrize("fault", ["alignment", "quaternion", "nonfinite", "decreasing"])
@pytest.mark.parametrize("exporter", ["goalforge", "hat"])
def test_exporters_reject_same_invalid_trajectory(tmp_path, fault, exporter):
    channels = _trajectory()
    if fault == "alignment":
        channels["joint_position"] = np.zeros((1, 29))
    elif fault == "quaternion":
        channels["ball_pose"][1, 3:] = 0
    elif fault == "nonfinite":
        channels["pelvis_pose"][1, 2] = np.nan
    else:
        channels["time"] = np.array([1, 0], dtype=np.uint64)
    path = tmp_path / "trajectory.npz"
    np.savez(path, **channels)
    with pytest.raises(ValueError):
        if exporter == "hat":
            hat._load_trajectory(path)
        else:
            video._validate_trajectory(channels)


def test_bad_timeline_cannot_change_process_renderer(tmp_path, monkeypatch):
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.setattr(shutil, "which", lambda _: "ffmpeg")
    report = tmp_path / "evidence.json"
    report.write_text(json.dumps({"passed": True}))
    monkeypatch.setattr(hat, "_load_sources", lambda *_: (object(),))

    def fail(*args, **kwargs):
        raise ValueError("missing timeline")

    monkeypatch.setattr(hat, "_timeline", fail)
    with pytest.raises(ValueError, match="missing timeline"):
        hat.render_goalforge_hat_trick_video(
            evidence_path=report,
            asset_root=tmp_path,
            output_path=tmp_path / "out.mp4",
            source_checkout=tmp_path / "src",
        )
    assert "MUJOCO_GL" not in os.environ


def test_encoder_failure_keeps_original_error_and_reaps_child(tmp_path):
    pid = tmp_path / "pid"
    program = "import os,sys,time;open(sys.argv[1],'w').write(str(os.getpid()));time.sleep(60)"
    with (
        pytest.raises(ValueError, match="bad frame"),
        video._encode_frames([sys.executable, "-c", program, str(pid)]) as stream,
    ):
        for _ in range(500):
            if pid.exists() and pid.read_text():
                break
            time.sleep(0.01)
        stream.write(b"frame")
        raise ValueError("bad frame")
    with pytest.raises(ChildProcessError):
        os.waitpid(int(pid.read_text()), os.WNOHANG)


def test_encoder_drains_large_diagnostics_without_deadlock(tmp_path):
    program = "import sys;sys.stderr.write('x'*300000+'END');sys.stdin.buffer.read();sys.exit(9)"
    with (
        pytest.raises(RuntimeError, match="END") as exc,
        video._encode_frames([sys.executable, "-c", program]) as stream,
    ):
        stream.write(bytes(300000))
    assert len(str(exc.value)) < 2100


def test_exported_mp4_can_be_decoded_with_original_dimensions(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not installed")
    destination = tmp_path / "video.mp4"
    command = video._video_command(ffmpeg, destination, 10, ["null"], size="64x48", crf=20)
    with video._encode_frames(command) as stream:
        stream.write(bytes([140]) * (64 * 48 * 3 * 2))
    decoded = subprocess.run(
        [
            ffmpeg,
            "-loglevel",
            "error",
            "-i",
            str(destination),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    assert len(decoded.stdout) == 64 * 48 * 3 * 2


def test_encoder_launch_failure_closes_renderer_and_restores_environment(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    monkeypatch.delenv("MUJOCO_GL", raising=False)
    renderer = Mock()
    backend = SimpleNamespace(MjModel=Mock(), Renderer=Mock(return_value=renderer))
    monkeypatch.setitem(sys.modules, "mujoco", backend)
    with (
        pytest.raises(FileNotFoundError),
        video._mujoco_gl() as mujoco,
        video._render_scene(mujoco, tmp_path, height=440) as (model, _),
        video._encode_frames([str(tmp_path / "missing")]),
    ):
        pytest.fail("missing encoder started")
    backend.Renderer.assert_called_once_with(model, height=440, width=640)
    renderer.close.assert_called_once_with()
    assert "MUJOCO_GL" not in os.environ


def test_trajectory_roundtrip_keeps_all_recorded_channels(tmp_path):
    channels = _trajectory()
    channels["contacts"] = np.array([0, 1])
    path = tmp_path / "valid.npz"
    np.savez_compressed(path, **channels)
    for read in (video._load_trajectory, hat._load_trajectory):
        loaded = read(path)
        assert loaded.keys() == channels.keys()
        for name, channel in channels.items():
            np.testing.assert_array_equal(loaded[name], channel)
