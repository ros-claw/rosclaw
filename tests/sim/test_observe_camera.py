"""多模态观测测试（MH13，0916 优化 §十六，红→绿）。

camera_rgb/depth/segmentation 返回 artifact_ref + intrinsics +
extrinsics + simulation_time——不把图像数组塞进 JSON。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CAM_MODEL = """<mujoco model="cam_world">
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="box" pos="0 0 0.05">
      <freejoint name="bf"/>
      <geom name="box_g" type="box" size="0.05 0.05 0.05" mass="0.5" rgba="1 0 0 1"/>
    </body>
    <camera name="top" pos="0 0 1.5" fovy="60"/>
    <camera name="side" pos="1 0 0.2" fovy="45"/>
  </worldbody>
</mujoco>
"""


@pytest.fixture
def backend(tmp_path):
    from rosclaw.sim.backends.mujoco.backend import MujocoBackend

    (tmp_path / "cam.xml").write_text(CAM_MODEL, encoding="utf-8")
    b = MujocoBackend(tmp_path)
    return b, b.load_model("cam.xml")


def _observe_or_skip(backend, model_ref, state_ref, channels):
    try:
        return backend.observe(model_ref, state_ref, channels)
    except ValueError as exc:
        if "SIM_RENDER_UNAVAILABLE" in str(exc):
            pytest.skip(f"GL backend unavailable on this machine: {exc}")
        raise


def test_camera_rgb_returns_artifact(backend) -> None:
    b, ref = backend
    state = b.initial_state_v2(ref.model_ref)
    result = _observe_or_skip(b, ref.model_ref, state, ["camera_rgb:top"])
    value = result.values["camera_rgb:top"]

    assert value["artifact_ref"].startswith("simrnd_")
    assert value["width"] == 640 and value["height"] == 480
    assert value["dtype"] == "uint8"
    assert value["camera"] == "top"
    assert value["intrinsics"]["fovy_deg"] == pytest.approx(60.0)
    assert value["intrinsics"]["focal_px"] > 0
    assert value["intrinsics"]["principal_point"] == [320.0, 240.0]
    assert len(value["extrinsics"]["pos"]) == 3
    assert value["extrinsics"]["pos"] == pytest.approx([0, 0, 1.5])
    assert value["simulation_time"] == pytest.approx(0.0)
    allowed_backends = ("cgl",) if sys.platform == "darwin" else ("egl", "osmesa")
    assert value["renderer_backend"] in allowed_backends

    blob = b.store.get(value["artifact_ref"])
    assert isinstance(blob, bytes)
    assert blob[:8] == b"\x89PNG\r\n\x1a\n"  # PNG magic


def test_camera_depth_dtype_and_artifact(backend) -> None:
    b, ref = backend
    state = b.initial_state_v2(ref.model_ref)
    result = _observe_or_skip(b, ref.model_ref, state, ["camera_depth:side"])
    value = result.values["camera_depth:side"]
    assert value["dtype"] == "uint16"
    assert value["artifact_ref"].startswith("simrnd_")
    assert b.store.get(value["artifact_ref"])[:8] == b"\x89PNG\r\n\x1a\n"


def test_camera_segmentation_artifact(backend) -> None:
    b, ref = backend
    state = b.initial_state_v2(ref.model_ref)
    result = _observe_or_skip(b, ref.model_ref, state, ["camera_segmentation:top"])
    value = result.values["camera_segmentation:top"]
    assert value["dtype"] == "uint8"
    assert value["artifact_ref"].startswith("simrnd_")


def test_camera_unknown_channel_rejected(backend) -> None:
    b, ref = backend
    state = b.initial_state_v2(ref.model_ref)
    with pytest.raises(ValueError, match="OBSERVE_CHANNEL_UNKNOWN"):
        b.observe(ref.model_ref, state, ["camera_rgb:ghost"])


def test_mixed_channels_in_one_call(backend) -> None:
    b, ref = backend
    state = b.initial_state_v2(ref.model_ref)
    result = _observe_or_skip(
        b, ref.model_ref, state, ["joint_positions", "camera_rgb:top", "contact_summary"]
    )
    assert "joint_positions" in result.values
    assert "camera_rgb:top" in result.values
    assert "contact_summary" in result.values


@pytest.fixture(scope="module")
def require_egl() -> None:
    """Probe the host independently of the ROSClaw renderer workers."""
    if sys.platform != "linux":
        pytest.skip("This regression requires a Linux EGL runtime")
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "from mujoco.egl import GLContext; "
            "context = GLContext(64, 64); context.make_current(); context.free()",
        ],
        env={**os.environ, "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    if probe.returncode != 0:
        pytest.skip(f"EGL context unavailable: {probe.stderr.strip()}")


@pytest.mark.usefixtures("require_egl")
def test_camera_worker_uses_selected_platform(backend, monkeypatch) -> None:
    b, ref = backend
    state = b.initial_state_v2(ref.model_ref)
    monkeypatch.setenv("PYOPENGL_PLATFORM", "osmesa")

    observed = b.observe(ref.model_ref, state, ["camera_rgb:top"])

    value = observed.values["camera_rgb:top"]
    assert value["renderer_backend"] == "egl"
    assert b.store.get(value["artifact_ref"]).startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.usefixtures("require_egl")
def test_gif_worker_uses_selected_platform(backend, monkeypatch) -> None:
    b, ref = backend
    trace = b.rollout(ref.model_ref, controller={"hold": True}, steps=5)
    monkeypatch.setenv("PYOPENGL_PLATFORM", "osmesa")

    rendered = b.render(trace.trace_ref, camera="top", width=64, height=64)

    assert rendered["renderer_backend"] == "egl"
    assert b.store.get(rendered["artifact_ref"]).startswith(b"GIF")


@pytest.mark.parametrize("worker", ["camera", "gif"])
def test_darwin_workers_select_cgl_and_override_inherited_opengl(worker, backend, monkeypatch):
    b, ref = backend
    calls = []

    def run_worker(command, *, env=None, **_):
        output = Path(json.loads(Path(command[-1]).read_text(encoding="utf-8"))["out"])
        output.write_bytes(b"rendered")
        calls.append((env["MUJOCO_GL"], env["PYOPENGL_PLATFORM"]) if env else None)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("PYOPENGL_PLATFORM", "osmesa")
    monkeypatch.setattr(subprocess, "run", run_worker)
    monkeypatch.setattr(sys, "platform", "darwin")
    if worker == "camera":
        state = b.initial_state_v2(ref.model_ref)
        render_backend = b.observe(ref.model_ref, state, ["camera_rgb:top"]).values[
            "camera_rgb:top"
        ]["renderer_backend"]
    else:
        manifest = {"mjcf_xml": CAM_MODEL, "assets": {}}
        _, render_backend = b._render_gif_subprocess(
            manifest, [], camera="top", width=64, height=64
        )
    assert render_backend == "cgl"
    assert calls == [("cgl", "darwin")]
    assert os.environ["MUJOCO_GL"] == "egl"
    assert os.environ["PYOPENGL_PLATFORM"] == "osmesa"


def test_linux_renderer_does_not_reuse_a_failed_workers_output(backend, monkeypatch):
    b, _ = backend
    calls = []

    def run_worker(command, *, env=None, **_):
        output = Path(json.loads(Path(command[-1]).read_text(encoding="utf-8"))["out"])
        if not calls:
            calls.append("failed")
            output.write_bytes(b"stale")
            return SimpleNamespace(returncode=1, stderr="failed")
        calls.append("missing")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(subprocess, "run", run_worker)
    with pytest.raises(ValueError, match="SIM_RENDER_UNAVAILABLE"):
        b._render_gif_subprocess(
            {"mjcf_xml": CAM_MODEL, "assets": {}}, [], camera="top", width=64, height=64
        )
    assert calls == ["failed", "missing"]


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple CGL runtime required")
def test_darwin_cgl_produces_camera_and_trace_artifacts(backend, monkeypatch):
    b, ref = backend
    monkeypatch.setenv("PYOPENGL_PLATFORM", "osmesa")
    state = b.initial_state_v2(ref.model_ref)
    image = b.observe(ref.model_ref, state, ["camera_rgb:top"]).values["camera_rgb:top"]
    trace = b.rollout(ref.model_ref, controller={"hold": True}, steps=5)
    gif = b.render(trace.trace_ref, camera="top", width=64, height=64)

    assert image["renderer_backend"] == gif["renderer_backend"] == "cgl"
    assert b.store.get(image["artifact_ref"]).startswith(b"\x89PNG\r\n\x1a\n")
    assert b.store.get(gif["artifact_ref"]).startswith(b"GIF")


@pytest.mark.skipif(sys.platform != "linux", reason="Linux OSMesa runtime required")
def test_linux_camera_falls_back_to_real_osmesa(backend, monkeypatch):
    run = subprocess.run
    candidate_env = {**os.environ, "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}
    probe = run(
        [
            sys.executable,
            "-c",
            "from mujoco.osmesa import GLContext; "
            "ctx = GLContext(64, 64); ctx.make_current(); ctx.free()",
        ],
        env=candidate_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if probe.returncode and os.environ.get("ROSCLAW_REQUIRE_OSMESA") != "1":
        pytest.skip(f"OSMesa context unavailable: {probe.stderr.strip()}")
    assert probe.returncode == 0, probe.stderr

    def fail_egl(command, *, env, **kwargs):
        if env["MUJOCO_GL"] == "egl":
            return SimpleNamespace(returncode=1, stderr="injected EGL failure")
        return run(command, env=env, **kwargs)

    b, ref = backend
    state = b.initial_state_v2(ref.model_ref)
    monkeypatch.setattr(subprocess, "run", fail_egl)
    image = b.observe(ref.model_ref, state, ["camera_rgb:top"]).values["camera_rgb:top"]
    assert image["renderer_backend"] == "osmesa"
    assert b.store.get(image["artifact_ref"]).startswith(b"\x89PNG\r\n\x1a\n")
