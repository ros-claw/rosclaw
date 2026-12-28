#!/usr/bin/env python3
"""Run ContactPush stress worlds on one isolated MJWarp GPU shard."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

_MAX_WORLDS = 4096
_MAX_GROUP_SIZE = 256


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=250)
    parser.add_argument("--group-size", type=int, default=10)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--world-offset", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkout = Path(__file__).resolve().parents[2]
    candidate_path = args.candidate.expanduser().absolute()
    output_path = args.output.expanduser().resolve()
    if output_path.is_relative_to(checkout):
        parser.error("--output must stay outside the source checkout")
    if not candidate_path.is_file():
        parser.error("--candidate must identify an existing JSON artifact")
    if not 1 <= args.worlds <= _MAX_WORLDS:
        parser.error(f"--worlds must be in [1, {_MAX_WORLDS}]")
    if not 1 <= args.group_size <= _MAX_GROUP_SIZE:
        parser.error(f"--group-size must be in [1, {_MAX_GROUP_SIZE}]")
    if args.world_offset < 0:
        parser.error("--world-offset must be non-negative")
    physical_gpu = os.environ.get("ROSCLAW_PHYSICAL_GPU", "")
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not physical_gpu.isdigit() or visible_devices != physical_gpu:
        parser.error("worker requires one matching physical and visible GPU")

    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    from rosclaw.simforge.contact_push_stress import (
        SHARD_SCHEMA,
        stress_candidate,
        stress_groups,
        stress_shard_metrics,
        warp_solver_profile,
    )
    from rosclaw.utils.files import read_json_object

    candidate = stress_candidate(read_json_object(candidate_path))
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    device = wp.get_device("cuda:0")
    if not device.is_cuda or wp.get_cuda_device_count() != 1 or not device.uuid:
        raise RuntimeError("expected exactly one identified CUDA device")
    free_before = int(device.free_memory)
    groups = stress_groups(
        total=args.worlds,
        group_size=args.group_size,
        seed=args.seed,
        world_offset=args.world_offset,
    )
    world_records, finite, elapsed, cpu_sec, compilation_sec = _run_worlds(
        candidate, groups, args.world_offset, mujoco, mjw, wp, device
    )
    metrics = stress_shard_metrics(world_records)
    payload = {
        "schema_version": SHARD_SCHEMA,
        "mujoco_version": mujoco.__version__,
        "seed": args.seed,
        **metrics,
        "backend": "mujoco_warp",
        "warp_solver": warp_solver_profile(),
        "backend_version": getattr(mjw, "__version__", "unknown"),
        "warp_version": getattr(wp, "__version__", "unknown"),
        "candidate_hash": candidate.candidate_hash,
        "dataset_snapshot_hash": candidate.dataset_snapshot_hash,
        "physical_gpu": physical_gpu,
        "visible_devices": visible_devices,
        "device": str(device),
        "device_name": device.name,
        "device_uuid": device.uuid,
        "group_size": args.group_size,
        "groups": len(groups),
        "wall_time_sec": elapsed,
        "cpu_reference_time_sec": cpu_sec,
        "compile_time_sec": compilation_sec,
        "world_steps_per_sec": metrics["world_steps"] / max(elapsed, 1e-9),
        "finite_state": finite,
        "world_records": world_records,
        "gpu_memory_used_bytes": max(0, free_before - int(device.free_memory)),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(output_path, payload)
    print(
        json.dumps(
            {key: value for key, value in payload.items() if key != "world_records"},
            sort_keys=True,
        )
    )
    return (
        0
        if finite
        and not metrics["warp_overflow_worlds"]
        and not metrics["critical_backend_disagreements"]
        and not metrics["cpu_force_violations"]
        else 2
    )


def _run_worlds(
    candidate: Any,
    groups: tuple[tuple[Any, ...], ...],
    world_offset: int,
    mujoco: Any,
    mjw: Any,
    wp: Any,
    device: Any,
) -> tuple[list[dict[str, Any]], bool, float, float, float]:
    from rosclaw.simforge.contact_push_stress import STEPS_PER_WORLD, stress_world
    from rosclaw.simforge.tasks.contact_push_v3 import ContactPushPhysics

    physics = ContactPushPhysics(trace_stride=1000)
    started = time.perf_counter()
    compilation_sec = 0.0
    cpu_sec = 0.0
    world_records: list[dict[str, Any]] = []
    finite = True
    for group_index, scenarios in enumerate(groups):
        policies = tuple(candidate.policy_for(scenario) for scenario in scenarios)
        cpu_started = time.perf_counter()
        cpu_results = tuple(
            physics.run(scenario, policy)
            for scenario, policy in zip(scenarios, policies, strict=True)
        )
        cpu_sec += time.perf_counter() - cpu_started
        model_started = time.perf_counter()
        cpu_model, model, data = _put_batch(scenarios, policies, mujoco, mjw)
        if group_index == 0:
            compilation_sec += time.perf_counter() - model_started
        parameters = _device_parameters(
            scenarios=scenarios,
            policies=policies,
            device=device,
            wp=wp,
        )
        timestep = float(cpu_model.opt.timestep)
        steps = math.ceil(physics.deadline_sec / timestep)
        if steps != STEPS_PER_WORLD:
            raise ValueError("unexpected stress model time step")
        invalid = wp.zeros(len(scenarios), dtype=wp.int32, device=device)
        for step in range(steps):
            _set_controls(
                data=data,
                parameters=parameters,
                step=step,
                timestep=timestep,
                device=device,
                wp=wp,
            )
            mjw.step(model, data)
            _check_state(wp, data, invalid, device)
        wp.synchronize()
        qpos = data.qpos.numpy()
        finite = finite and not bool(invalid.numpy().any())
        # MJWarp accumulates collision and solver overflow bits until data reset.
        # This batch owns fresh data and is never reset between steps.
        overflow = data.overflow.numpy()
        for local_index, (scenario, policy, cpu_result) in enumerate(
            zip(scenarios, policies, cpu_results, strict=True)
        ):
            final_x = float(qpos[local_index, 0])
            record = stress_world(
                index=world_offset + len(world_records),
                scenario=scenario,
                policy=policy,
                cpu_x=cpu_result.final_object_x_m,
                warp_x=final_x,
                peak_n=cpu_result.peak_contact_force_n,
                contact=cpu_result.contact_observed,
                cpu_steps=cpu_result.steps,
                warp_overflow=int(overflow[local_index]),
            )
            if cpu_result.status.value != record["cpu_status"]:
                raise ValueError("inconsistent CPU stress reference")
            world_records.append(record)
    elapsed = time.perf_counter() - started
    return world_records, finite, elapsed, cpu_sec, compilation_sec


def _check_state(wp: Any, data: Any, invalid: Any, device: Any) -> None:
    wp.launch(
        kernel=_check_state_kernel,
        dim=int(data.qpos.shape[0]),
        inputs=[data.qpos, data.qvel, invalid],
        device=device,
    )


def _pusher_offsets(
    scenarios: tuple[Any, ...],
    policies: tuple[Any, ...],
) -> tuple[float, ...]:
    """Check everything shared by the batch against the canonical CPU model."""
    from dataclasses import replace

    from rosclaw.simforge.tasks.contact_push_v3 import build_contact_push_model_xml

    shared = build_contact_push_model_xml(scenarios[0], policies[0])
    offsets = []
    for scenario, policy in zip(scenarios, policies, strict=True):
        fixed = replace(policy, contact_offset_y_m=policies[0].contact_offset_y_m)
        if build_contact_push_model_xml(scenario, fixed) != shared:
            raise ValueError("incompatible ContactPush geometry in one stress batch")
        offsets.append(float(f"{policy.contact_offset_y_m:.12g}"))
    return tuple(offsets)


def _put_batch(
    scenarios: tuple[Any, ...],
    policies: tuple[Any, ...],
    mujoco: Any,
    mjw: Any,
) -> tuple[Any, Any, Any]:
    from rosclaw.simforge.contact_push_stress import (
        WARP_CG_ITERATIONS,
        WARP_LINE_SEARCH_ITERATIONS,
    )
    from rosclaw.simforge.tasks.contact_push_v3 import build_contact_push_model_xml

    offsets = _pusher_offsets(scenarios, policies)
    cpu_model = mujoco.MjModel.from_xml_string(
        build_contact_push_model_xml(scenarios[0], policies[0])
    )
    cpu_data = mujoco.MjData(cpu_model)
    mujoco.mj_forward(cpu_model, cpu_data)
    # Only change the cross-check solver. The CPU reference keeps the canonical model.
    # Default float32 Newton can exhaust its line search even on matching labels.
    model = mjw.put_model(cpu_model, batch_sizes={"body_pos": len(scenarios)})
    model.opt.solver = mjw.SolverType.CG
    model.opt.iterations = WARP_CG_ITERATIONS
    model.opt.ls_iterations = WARP_LINE_SEARCH_ITERATIONS
    # The learned policy can choose a different pusher y for every world.
    positions = np.repeat(cpu_model.body_pos[None, ...], len(scenarios), axis=0).astype(np.float32)
    positions[:, cpu_model.body("pusher").id, 1] = offsets
    model.body_pos.assign(positions)
    # MJWarp sizes these buffers per world.
    data = mjw.put_data(cpu_model, cpu_data, nworld=len(scenarios), nconmax=128, njmax=256)
    return cpu_model, model, data


def _device_parameters(
    *,
    scenarios: tuple[Any, ...],
    policies: tuple[Any, ...],
    device: Any,
    wp: Any,
) -> dict[str, Any]:
    return {
        "delay": wp.array(
            [scenario.control_delay_sec for scenario in scenarios],
            dtype=wp.float32,
            device=device,
        ),
        "duration": wp.array(
            [policy.contact_duration_sec for policy in policies],
            dtype=wp.float32,
            device=device,
        ),
        "velocity": wp.array(
            [policy.push_velocity_mps for policy in policies],
            dtype=wp.float32,
            device=device,
        ),
        "deceleration": wp.array(
            [policy.deceleration_fraction for policy in policies],
            dtype=wp.float32,
            device=device,
        ),
        "micro": wp.array(
            [1 if policy.micro_push else 0 for policy in policies],
            dtype=wp.int32,
            device=device,
        ),
        "target": wp.array(
            [scenario.target_distance_m for scenario in scenarios],
            dtype=wp.float32,
            device=device,
        ),
    }


def _set_controls(
    *,
    data: Any,
    parameters: dict[str, Any],
    step: int,
    timestep: float,
    device: Any,
    wp: Any,
) -> None:
    wp.launch(
        kernel=_control_kernel,
        dim=int(data.ctrl.shape[0]),
        inputs=[
            data.ctrl,
            data.qpos,
            parameters["delay"],
            parameters["duration"],
            parameters["velocity"],
            parameters["deceleration"],
            parameters["micro"],
            parameters["target"],
            step,
            timestep,
        ],
        device=device,
    )


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)


try:
    import warp as wp

    @wp.kernel
    def _check_state_kernel(
        qpos: wp.array2d(dtype=wp.float32),
        qvel: wp.array2d(dtype=wp.float32),
        invalid: wp.array(dtype=wp.int32),
    ):
        # Sticky for the whole rollout. A later finite state cannot erase a bad step.
        world = wp.tid()
        for i in range(qpos.shape[1]):
            if not wp.isfinite(qpos[world, i]):
                invalid[world] = 1
        for i in range(qvel.shape[1]):
            if not wp.isfinite(qvel[world, i]):
                invalid[world] = 1

    @wp.kernel
    def _control_kernel(
        ctrl: wp.array2d(dtype=wp.float32),
        qpos: wp.array2d(dtype=wp.float32),
        delay: wp.array(dtype=wp.float32),
        duration: wp.array(dtype=wp.float32),
        velocity: wp.array(dtype=wp.float32),
        deceleration: wp.array(dtype=wp.float32),
        micro: wp.array(dtype=wp.int32),
        target: wp.array(dtype=wp.float32),
        step: int,
        timestep: float,
    ):
        world = wp.tid()
        now = float(step) * timestep
        primary_end = delay[world] + duration[world]
        command = 0.0
        if now >= delay[world] and now < primary_end:
            elapsed = now - delay[world]
            deceleration_start = duration[world] * deceleration[world]
            command = velocity[world]
            if elapsed > deceleration_start and deceleration[world] < 1.0:
                tail = duration[world] - deceleration_start
                progress = (elapsed - deceleration_start) / wp.max(tail, 1.0e-9)
                progress = wp.min(1.0, wp.max(0.0, progress))
                command = velocity[world] * wp.max(0.12, 1.0 - progress)
        elif (
            now >= primary_end
            and micro[world] == 1
            and now < wp.min(2.35, primary_end + 0.50)
            and qpos[world, 0] < target[world] - 0.01575
        ):
            command = wp.min(0.14, velocity[world] * 0.45)
        ctrl[world, 0] = command

except ImportError:
    _control_kernel = None
    _check_state_kernel = None


if __name__ == "__main__":
    raise SystemExit(main())
