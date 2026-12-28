"""ContactPush stress qualification, with no CUDA or hardware dependencies."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from rosclaw.simforge.contact_push_stress import stress_groups
from rosclaw.simforge.models import Partition
from rosclaw.simforge.tasks.contact_push_v3 import (
    ContactPushPolicy,
    ContactPushScenario,
    _command_velocity,
    build_contact_push_model_xml,
)
from scripts.simforge import contact_push_mjwarp_worker as worker


def _groups(shard: int, worlds: int):
    return stress_groups(
        total=worlds,
        group_size=10,
        seed=20260723 + shard,
        world_offset=shard * worlds,
    )


@pytest.mark.parametrize("worlds", [4, 250])
def test_stress_plan_is_reproducible_and_disjoint(worlds: int) -> None:
    scenarios = []
    for shard in range(4):
        groups = _groups(shard, worlds)
        assert groups == _groups(shard, worlds)
        scenarios.extend(s for group in groups for s in group)
    assert len(scenarios) == 4 * worlds
    assert all(0 <= s.seed < 2**63 for s in scenarios)
    assert len({s.seed for s in scenarios}) == len(scenarios)
    assert len({s.scenario_commitment for s in scenarios}) == len(scenarios)
    assert [s.scenario_id for s in scenarios] == [
        f"mjwarp_stress_{i:06d}" for i in range(4 * worlds)
    ]


def _scenario() -> ContactPushScenario:
    return ContactPushScenario(
        "s",
        Partition.STRESS,
        42,
        "sha256:" + "a" * 64,
        0.4,
        0.35,
        0.2,
        0.0,
        0.03,
        0.0,
    )


def test_stress_batches_share_only_compatible_geometry() -> None:
    scenarios = tuple(replace(_scenario(), scenario_id=f"s{i}") for i in range(4))
    policies = tuple(
        replace(ContactPushPolicy.baseline(), contact_offset_y_m=offset)
        for offset in [0.0, 0.0, -0.004, 0.0]
    )
    assert worker._pusher_offsets(scenarios, policies) == (0.0, 0.0, -0.004, 0.0)
    with pytest.raises(ValueError, match="geometry"):
        worker._pusher_offsets(
            (*scenarios[:3], replace(scenarios[-1], floor_friction=0.4)), policies
        )


def test_warp_cpu_per_world_geometry_matches_mujoco() -> None:
    wp = pytest.importorskip("warp")
    mjw = pytest.importorskip("mujoco_warp")
    mujoco = pytest.importorskip("mujoco")
    scenarios = (_scenario(),) * 3
    policies = tuple(
        replace(ContactPushPolicy.baseline(), contact_offset_y_m=offset)
        for offset in [-0.02, 0.0, 0.013421]
    )
    expected = []
    for scenario, policy in zip(scenarios, policies, strict=True):
        model = mujoco.MjModel.from_xml_string(build_contact_push_model_xml(scenario, policy))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        expected.append(data.xpos.copy())
    with wp.ScopedDevice("cpu"):
        _, model, data = worker._put_batch(scenarios, policies, mujoco, mjw)
        assert model.opt.solver == mjw.SolverType.CG
        assert model.opt.iterations == 2048
        assert model.opt.ls_iterations == 50
        assert data.overflow.numpy().tolist() == [0, 0, 0]
        mjw.kinematics(model, data)
        np.testing.assert_allclose(data.xpos.numpy(), expected, atol=1e-7)


def test_warp_cpu_micro_push_matches_delayed_reference() -> None:
    wp = pytest.importorskip("warp")
    scenario = _scenario()
    policy = replace(
        ContactPushPolicy.baseline(),
        micro_push=True,
        deceleration_fraction=0.8,
    )
    primary_end = scenario.control_delay_sec + policy.contact_duration_sec
    parameters = worker._device_parameters(
        scenarios=(scenario,),
        policies=(policy,),
        device="cpu",
        wp=wp,
    )
    data = SimpleNamespace(
        ctrl=wp.zeros((1, 1), dtype=wp.float32, device="cpu"),
        qpos=wp.zeros((1, 1), dtype=wp.float32, device="cpu"),
    )
    for step in (0, 14, 16, 560, 630, 900):
        worker._set_controls(
            data=data,
            parameters=parameters,
            step=step,
            timestep=0.002,
            device="cpu",
            wp=wp,
        )
        reference = _command_velocity(
            now=step * 0.002,
            scenario=scenario,
            policy=policy,
            object_x=0.0,
            target_x=scenario.target_distance_m,
            primary_end=primary_end,
            micro_end=min(2.35, primary_end + 0.50),
            tolerance=0.035,
        )
        np.testing.assert_allclose(data.ctrl.numpy()[0, 0], reference, atol=1e-6)


def test_warp_cpu_nonfinite_state_remains_visible_after_recovery() -> None:
    wp = pytest.importorskip("warp")
    with wp.ScopedDevice("cpu"):
        invalid = wp.zeros(2, dtype=wp.int32)
        data = SimpleNamespace(qpos=wp.zeros((2, 8)), qvel=wp.zeros((2, 7)))
        for field, index in (("qpos", 0), ("qvel", 1)):
            array = getattr(data, field)
            raw = array.numpy().copy()
            raw[index, -1] = np.nan
            array.assign(raw)
            worker._check_state(wp, data, invalid, "cpu")
            array.zero_()
        worker._check_state(wp, data, invalid, "cpu")
        assert invalid.numpy().tolist() == [1, 1]


def test_stress_retains_solver_overflow_in_exact_match() -> None:
    from rosclaw.simforge.contact_push_stress import stress_shard_metrics, stress_world

    scenario = _scenario()
    rows = [
        stress_world(
            index=i,
            scenario=scenario,
            policy=ContactPushPolicy.baseline(),
            cpu_x=scenario.target_distance_m,
            warp_x=scenario.target_distance_m,
            peak_n=3.0,
            contact=True,
            cpu_steps=721,
            warp_overflow=mask,
        )
        for i, mask in enumerate([0, 1024, 512 | 16])
    ]
    assert all(row["exact_label_agreement"] for row in rows)
    assert [row["warp_overflow"] for row in rows] == [0, 1024, 528]
    assert stress_shard_metrics(rows)["warp_overflow_worlds"] == 2


def test_stress_rejects_key_entering_checkout_via_parent(tmp_path, monkeypatch, capsys) -> None:
    from scripts.simforge import run_contact_push_four_gpu as launcher

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (tmp_path / "keys").mkdir()
    private = tmp_path / "keys" / ".." / "checkout" / "private"
    private.touch(mode=0o600)
    runner = checkout / "scripts/simforge/run_contact_push_four_gpu.py"
    monkeypatch.setattr(launcher, "__file__", str(runner))
    monkeypatch.setattr(
        "sys.argv",
        [
            str(runner),
            "--candidate",
            str(tmp_path / "unused.json"),
            "--output-dir",
            str(tmp_path / "output"),
            "--signing-key",
            str(private),
        ],
    )
    with pytest.raises(SystemExit):
        launcher.main()
    assert "--signing-key must stay outside" in capsys.readouterr().err
