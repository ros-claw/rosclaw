"""One-off diagnosis of the V03 plane depth discrepancy."""
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.harnessbench.tasks_v2 import V03_MODEL
from benchmarks.harnessbench.vision_oracle import _independent_pixels
from rosclaw.sim.backends.mujoco.backend import MujocoBackend
from rosclaw.sim.backends.mujoco.owned_renderer import create_renderer

CAMERA = "cam_b"
BODY = "cube"


def capture(root, loader, restore, label):
    import mujoco
    from OpenGL import GL

    request = json.loads((root / "request.json").read_text())
    xml_path = root / "model.xml"
    if loader == "string":
        model = mujoco.MjModel.from_xml_string(xml_path.read_text())
    else:
        model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    if restore == "set":
        mujoco.mj_setState(model, data, np.asarray(request["vector"]), spec)
    else:
        mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    with create_renderer(model, 480, 640) as renderer:
        renderer.update_scene(data, camera=CAMERA)
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
        context = renderer._mjr_context
        metadata = {
            "format": getattr(renderer._gl_context, "candidate_index", None),
            "samples": context.offSamples,
            "near": float(model.vis.map.znear * model.stat.extent),
            "far": float(model.vis.map.zfar * model.stat.extent),
            "cam_pos": data.cam_xpos.tolist(),
            "cam_mat": data.cam_xmat.tolist(),
        }
        try:
            metadata["draw_framebuffer"] = int(GL.glGetIntegerv(GL.GL_DRAW_FRAMEBUFFER_BINDING))
            metadata["read_framebuffer"] = int(GL.glGetIntegerv(GL.GL_READ_FRAMEBUFFER_BINDING))
            metadata["depth_bits"] = int(GL.glGetIntegerv(GL.GL_DEPTH_BITS))
        except Exception as exc:
            metadata["gl_error"] = type(exc).__name__
        metadata["off_framebuffer"] = context.offFBO
    print(json.dumps({"label": label, **metadata}, sort_keys=True), flush=True)
    np.save(root / (label + ".npy"), depth)


def diff(reference, candidate, scale, label):
    mismatch = ~np.isclose(reference, candidate, atol=1e-6, rtol=1e-6)
    difference = np.abs(reference.astype(np.float64) - candidate)
    gl_units = np.abs(scale / reference.astype(np.float64) - scale / candidate.astype(np.float64))
    gl_units *= (1 << 24) - 1
    print(json.dumps({
        "compare": label,
        "shape": reference.shape,
        "failed": int(np.count_nonzero(mismatch)),
        "max_metre": float(np.max(difference)),
        "gl_units_quantiles": np.quantile(gl_units[mismatch], [.0, .5, .95, 1]).tolist()
        if np.any(mismatch) else [],
        "first": [float(reference[mismatch][0]), float(candidate[mismatch][0])]
        if np.any(mismatch) else [],
    }), flush=True)


def main():
    with TemporaryDirectory(prefix="rosclaw-depth-") as temporary:
        root = Path(temporary)
        backend = MujocoBackend(root / "store")
        ref = backend.load_model_xml(V03_MODEL, source={"kind": "fixture"}).model_ref
        state_ref = backend.initial_state_v2(ref)
        state = backend.store.get(state_ref)
        vector = np.frombuffer(backend.store.get(state["state_vector_ref"]), dtype=np.float64)
        (root / "model.xml").write_text(V03_MODEL)
        (root / "request.json").write_text(json.dumps({"vector": vector.tolist()}))
        producer = []
        for iteration in range(3):
            observed = backend.observe(ref, state_ref, ["camera_depth:" + CAMERA]).values
            manifest = backend.store.get(observed["camera_depth:" + CAMERA]["observation_manifest_ref"])
            producer.append(np.load(io.BytesIO(backend.store.get(manifest["raw_artifact_ref"]))))
        selected = manifest["renderer_backend"]
        platform = "darwin" if selected == "cgl" else selected
        pixels, _ = _independent_pixels(V03_MODEL, vector, CAMERA, BODY, selected, kind="depth")
        import mujoco
        model = mujoco.MjModel.from_xml_string(V03_MODEL)
        near = np.float32(model.vis.map.znear * model.stat.extent)
        far = np.float32(model.vis.map.zfar * model.stat.extent)
        scale = float(far * near / (far - near))
        for index, frame in enumerate(producer):
            diff(producer[0], frame, scale, f"producer-{index}")
        diff(producer[0], pixels["depth"], scale, "independent-current")
        for loader, restore in [("path", "set"), ("path", "reset"), ("string", "set"), ("string", "reset")]:
            for iteration in range(2):
                label = f"{loader}-{restore}-{iteration}"
                subprocess.run(
                    [sys.executable, __file__, str(root), loader, restore, label],
                    check=True,
                    env={**os.environ, "MUJOCO_GL": selected, "PYOPENGL_PLATFORM": platform},
                    timeout=25,
                )
                diff(producer[0], np.load(root / (label + ".npy")), scale, label)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        capture(Path(sys.argv[1]), *sys.argv[2:])
    else:
        main()
