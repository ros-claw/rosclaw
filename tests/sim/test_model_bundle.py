"""A simulation reference must survive removal or replacement of its source."""

import json

import pytest

from rosclaw.sim import api
from rosclaw.sim.backends.mujoco.backend import MujocoBackend
from rosclaw.sim.model_inspect import inspect_mjcf

pytest.importorskip("mujoco")

SCENE = '<mujoco><include file="arm.xml"/></mujoco>'
BODY = """<mujocoinclude><worldbody><body name="tip">
<joint name="hinge" type="hinge"/>
<geom type="sphere" size="0.01" mass="1"/></body></worldbody></mujocoinclude>"""


def test_snapshot_nested_includes_remains_replayable_without_source(tmp_path):
    scene = tmp_path / "scene.xml"
    arm = tmp_path / "arm.xml"
    link = tmp_path / "link.xml"
    scene.write_text(SCENE)
    arm.write_text('<mujocoinclude><include file="link.xml"/></mujocoinclude>')
    link.write_text(BODY)
    backend = MujocoBackend(tmp_path)
    first = backend.load_model("scene.xml")
    assert set(backend.store.get(first.model_ref)["assets"]) == {"arm.xml", "link.xml"}
    assert first.model_digest == first.body_description["model_digest"]
    assert inspect_mjcf(scene).model_digest == first.model_digest
    link.write_text(BODY.replace('mass="1"', 'mass="2"'))
    second = backend.load_model("scene.xml")
    assert first.model_digest != second.model_digest
    for path in (scene, arm, link):
        path.unlink()
    state = backend.initial_state(first.model_ref)
    model, _ = backend.restore_state(first.model_ref, state)
    assert model.body("tip").mass[0] == 1
    with pytest.raises(ValueError, match="CROSS_MODEL_REF"):
        backend.restore_state(second.model_ref, state)


def test_api_reuses_the_immutable_model_and_never_overwrites_equal_named_inputs(tmp_path):
    refs = []
    ops = []
    for index in (1, 2):
        src = tmp_path / f"r{index}" / "arm.xml"
        src.parent.mkdir()
        src.write_text(
            BODY.replace("mujocoinclude", "mujoco").replace('mass="1"', f'mass="{index}"')
        )
        expected = MujocoBackend(tmp_path).load_model(f"r{index}/arm.xml")
        ref, desc = api.load_model(f"r{index}/arm.xml", task_root=tmp_path)
        assert (ref, desc["model_digest"]) == (expected.model_ref, expected.model_digest)
        src.unlink()
        refs.append(ref)
        ops.append(api.submit_simulation(ref, None, {"hold": True}, 0.02, task_root=tmp_path))
    assert ops[0] != ops[1]
    for ref, op in zip(refs, ops, strict=True):
        assert api.read_trace(op, task_root=tmp_path)["model_ref"] == ref
        key = api.observe(ref, ["joint_positions"], task_root=tmp_path)
        assert json.loads((tmp_path / "models" / f"{key}.json").read_text())["joint_positions"] == [
            0.0
        ]


@pytest.mark.parametrize("link", [False, True])
def test_xml_is_confined_before_native_loading(tmp_path, link):
    root = tmp_path / "run"
    root.mkdir()
    outside = tmp_path / "outside.xml"
    outside.write_text(BODY)
    if link:
        (root / "arm.xml").symlink_to(outside)
    path = root / "scene.xml"
    path.write_text(SCENE if link else SCENE.replace("arm.xml", "../outside.xml"))
    backend = MujocoBackend(root)
    with pytest.raises(ValueError, match="MODEL_PATH_ESCAPE"):
        backend.load_model("scene.xml")
    with pytest.raises(ValueError, match="MODEL_PATH_ESCAPE"):
        api.load_model(path, task_root=root)
    assert not backend.store.list_children("models")


def test_api_only_loads_inside_the_task_or_zoo(tiny_task_root):
    with pytest.raises(ValueError, match="MODEL_PATH_ESCAPE"):
        api.load_model(tiny_task_root / "arm.xml", task_root=tiny_task_root / "nested")


def test_embedded_xml_cannot_fall_back_to_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "arm.xml").write_text(BODY)
    with pytest.raises(ValueError, match="MODEL_NOT_FOUND"):
        MujocoBackend(tmp_path).load_model_xml(SCENE, source={"kind": "test"})


@pytest.mark.parametrize(
    "ctrl",
    [
        {"ctrl_series": []},
        {"ctrl_series": [[float("nan"), 0]]},
        {"ctrl_series": [[0, True]]},
        {"hold": True, "ctrl_series": [[0, 0]]},
    ],
)
def test_no_experiment_on_invalid_controls(tiny_task_root, ctrl):
    key, _ = api.load_model("arm.xml", task_root=tiny_task_root)
    with pytest.raises(ValueError, match="CONTROLLER_INVALID"):
        api.submit_simulation(key, None, ctrl, 0.02, task_root=tiny_task_root)
    assert not list((tiny_task_root / "models").glob("op_*.json"))


def test_experiment_can_resume_native_snapshots_but_never_change_bodies(tiny_task_root):
    from rosclaw.sim.store import SimStore

    backend = MujocoBackend(tiny_task_root)
    key, _ = api.load_model("arm.xml", task_root=tiny_task_root)
    snap = backend.initial_state(key)
    values = SimStore(tiny_task_root).get(snap)
    values["ctrl"] = [0.12, 0.31]
    state = backend.snapshot_state(key, values)
    op = api.submit_simulation(key, state, {"hold": True}, 0.02, task_root=tiny_task_root)
    assert api.read_trace(op, task_root=tiny_task_root)["states"][-1]["ctrl"] == [0.12, 0.31]
    path = tiny_task_root / "arm.xml"
    path.write_text(path.read_text().replace('kp="10"', 'kp="11"'))
    other, _ = api.load_model("arm.xml", task_root=tiny_task_root)
    with pytest.raises(ValueError, match="CROSS_MODEL_REF"):
        api.submit_simulation(other, state, {"hold": True}, 0.02, task_root=tiny_task_root)


def test_tampering_with_trace_cannot_relabel_or_change_the_physics(tiny_task_root):
    key, _ = api.load_model("arm.xml", task_root=tiny_task_root)
    op = api.submit_simulation(key, None, {"hold": True}, 0.02, task_root=tiny_task_root)
    path = tiny_task_root / "models" / f"{op}.json"
    obj = json.loads(path.read_text())
    for k, v in (("model_ref", "simmdl_" + "a" * 16), ("model_digest", "other"), ("states", [])):
        path.write_text(json.dumps({**obj, k: v}))
        with pytest.raises(ValueError, match="DIGEST_MISMATCH"):
            api.read_trace(op, task_root=tiny_task_root)


def test_legacy_shortcut_cannot_replace_fingerprinted_model(tiny_task_root):
    import hashlib

    path = tiny_task_root / "arm.xml"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    model = "model_" + sha[:16]
    models = tiny_task_root / "models"
    models.mkdir()
    record = {"path": str(path), "model_digest": "sha256:" + sha, "model_ref": model}
    (models / f"{model}.json").write_text(json.dumps(record))
    assert api.observe(model, ["joint_positions"], task_root=tiny_task_root)
    path.write_text(path.read_text().replace('kp="10"', 'kp="11"'))
    with pytest.raises(ValueError, match="DIGEST_MISMATCH"):
        api.observe(model, ["joint_positions"], task_root=tiny_task_root)


def test_oversized_control_cannot_reset_physics_and_claim_success(tmp_path):
    (tmp_path / "bad.xml").write_text("""<mujoco><worldbody>
    <body name="b"><joint name="j"/><geom type="sphere" size="0.1"/></body>
    </worldbody><actuator><motor joint="j"/></actuator></mujoco>""")
    backend = MujocoBackend(tmp_path)
    ref = backend.load_model("bad.xml").model_ref
    with pytest.raises(ValueError, match="SIM_DIVERGED"):
        backend.rollout(ref, controller={"ctrl_series": [[1e14]]}, steps=5)
    assert backend.store.list_children("traces") == []


def test_no_partial_record_if_publication_is_interrupted(tiny_task_root, monkeypatch):
    import os

    key, _ = api.load_model("arm.xml", task_root=tiny_task_root)
    replace = os.replace

    def fail_publish(src, dst):
        if dst.name.startswith("op_"):
            raise OSError("publication interrupted")
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_publish)
    with pytest.raises(OSError, match="publication interrupted"):
        api.submit_simulation(key, None, {"hold": True}, 0.01, task_root=tiny_task_root)
    assert not list((tiny_task_root / "models").glob("*"))


def test_hold_and_explicit_commands_cannot_be_mixed(loaded_backend):
    backend, ref = loaded_backend
    with pytest.raises(ValueError, match="CONTROLLER_INVALID"):
        backend.rollout(
            ref.model_ref, controller={"hold": True, "ctrl_series": [[0.1, 0.1]]}, steps=2
        )


def test_partial_record_cannot_implicitly_restart_with_zero_velocity(tiny_task_root):
    key, _ = api.load_model("arm.xml", task_root=tiny_task_root)
    obs = api.observe(key, ["joint_positions"], task_root=tiny_task_root)
    with pytest.raises(ValueError, match="STATE_INCOMPLETE"):
        api.submit_simulation(key, obs, {"hold": True}, 0.01, task_root=tiny_task_root)


def test_ambiguous_legacy_state_is_not_a_checkpoint(tiny_task_root):
    key, _ = api.load_model("arm.xml", task_root=tiny_task_root)
    name = "obs_" + "b" * 16
    folder = tiny_task_root / "models"
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps({"qpos": [0.0, 0.0]}))
    with pytest.raises(ValueError, match="STATE_INCOMPLETE"):
        api.submit_simulation(key, name, {"hold": True}, 0.01, task_root=tiny_task_root)


def test_portable_snapshot_recompiles_after_include_disappears(tmp_path):
    import mujoco

    path = tmp_path / "scene.xml"
    path.write_text(SCENE)
    include = tmp_path / "arm.xml"
    include.write_text(BODY)
    backend = MujocoBackend(tmp_path)
    ref = backend.load_model("scene.xml")
    include.unlink()
    exported = backend.export_model_mjz(ref.model_ref)
    bundle = tmp_path / "captured.mjz"
    bundle.write_bytes(backend.store.get(exported["artifact_ref"]))
    assert mujoco.MjSpec.from_zip(str(bundle)).compile().body("tip").mass[0] == 1
    assert exported["model_digest"] == ref.model_digest


def test_native_plugin_is_never_requested_by_a_scene(tmp_path):
    root = tmp_path / "scene.xml"
    root.write_text('<mujoco><extension><plugin plugin="local"/></extension></mujoco>')
    with pytest.raises(ValueError, match="native plugins are unsupported"):
        MujocoBackend(tmp_path).load_model("scene.xml")


def test_v2_snapshots_share_the_same_identity_across_interfaces(loaded_backend, tiny_task_root):
    backend, ref = loaded_backend
    snap = backend.initial_state_v2(ref.model_ref)
    op = api.submit_simulation(ref.model_ref, snap, {"hold": True}, 0.01, task_root=tiny_task_root)
    assert api.read_trace(op, task_root=tiny_task_root)["model_digest"] == ref.model_digest
