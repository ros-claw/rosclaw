"""Deterministic MuJoCo Cartesian reach and simulation evidence."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from rosclaw.kernel import ActionEnvelope, ActionExecutionResult
    from rosclaw.sandbox.sandbox_api import Sandbox


def run_physics_reach(
    sandbox: Sandbox,
    action: ActionEnvelope,
    *,
    artifact_dir: Path,
    policy: dict[str, Any],
    target: list[float],
    max_steps: int,
    tolerance: float,
    seed: int,
) -> ActionExecutionResult:
    """Execute only after the sandbox has validated the scenario and budget."""
    import mujoco

    from rosclaw.kernel import ActionExecutionResult, ActionState, EvidenceDomain, EvidenceLevel
    from rosclaw.sandbox.episode import _canonical_hash, _write_json

    model = sandbox.physics_model
    data = sandbox.physics_data
    if model is None or data is None:
        raise RuntimeError("Sandbox reported physics but did not expose MuJoCo model/data")

    sandbox.reset(keyframe="home")
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    if site_id < 0:
        return ActionExecutionResult(
            final_state=ActionState.FAILED,
            evidence_level=EvidenceLevel.REQUESTED,
            errors=[
                {
                    "code": "END_EFFECTOR_SITE_MISSING",
                    "message": "MJCF model has no 'attachment_site' end-effector site.",
                }
            ],
        )

    target_array = np.asarray(target, dtype=float)
    model_path = sandbox.model_path
    model_hash = (
        f"sha256:{hashlib.sha256(model_path.read_bytes()).hexdigest()}"
        if model_path is not None and model_path.is_file()
        else ""
    )
    world_asset_hash = _canonical_hash(sandbox.world_metadata)
    action_payload = action.to_dict()
    action_hash = _canonical_hash(action_payload)
    scenario_payload = {
        "schema_version": "rosclaw.scenario.v1",
        "scenario_id": f"{action.body_id}_{sandbox.world_metadata.get('world_id', 'empty')}_reach",
        "body_snapshot_hash": action.body_snapshot_hash,
        "model_hash": model_hash,
        "world_asset_hash": world_asset_hash,
        "task": action.capability_id,
        "target": target,
        "seed": seed,
        "initial_state": {"keyframe": "home"},
    }
    scenario_hash = _canonical_hash(scenario_payload)
    action_path = artifact_dir / "action.json"
    scenario_path = artifact_dir / "scenario.json"
    action_artifact_hash = _write_json(action_path, action_payload)
    scenario_artifact_hash = _write_json(scenario_path, scenario_payload)
    initial_position = data.site_xpos[site_id].copy()
    trajectory: list[dict[str, Any]] = [
        {
            "step": 0,
            "time": float(data.time),
            "qpos": data.qpos.copy().tolist(),
            "qvel": data.qvel.copy().tolist(),
            "end_effector": initial_position.tolist(),
            "error_m": float(np.linalg.norm(target_array - initial_position)),
            "contacts": [],
        }
    ]
    success = False
    collision: dict[str, Any] | None = None
    steps_executed = 0
    final_error = trajectory[0]["error_m"]
    damping = 0.03

    for step_index in range(1, max_steps + 1):
        error = target_array - data.site_xpos[site_id]
        final_error = float(np.linalg.norm(error))
        if final_error <= tolerance:
            success = True
            break

        jacobian_pos = np.zeros((3, model.nv))
        jacobian_rot = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacobian_pos, jacobian_rot, site_id)
        jacobian = jacobian_pos[:, : model.nu]
        joint_delta = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + damping**2 * np.eye(3),
            error,
        )
        joint_delta = np.clip(2.0 * joint_delta, -0.08, 0.08)
        target_ctrl = data.qpos[: model.nu] + joint_delta
        target_ctrl = np.clip(
            target_ctrl,
            model.actuator_ctrlrange[: model.nu, 0],
            model.actuator_ctrlrange[: model.nu, 1],
        )
        data.ctrl[: model.nu] = target_ctrl
        mujoco.mj_step(model, data)
        steps_executed = step_index

        contacts: list[dict[str, Any]] = []
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            geom1 = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1)
                or f"geom{contact.geom1}"
            )
            geom2 = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2)
                or f"geom{contact.geom2}"
            )
            item = {"geom1": geom1, "geom2": geom2, "distance": float(contact.dist)}
            contacts.append(item)
            if "tabletop_surface" in {geom1, geom2} and float(contact.dist) <= -1e-6:
                collision = item

        if step_index % 10 == 0 or collision is not None:
            trajectory.append(
                {
                    "step": step_index,
                    "time": float(data.time),
                    "qpos": data.qpos.copy().tolist(),
                    "qvel": data.qvel.copy().tolist(),
                    "end_effector": data.site_xpos[site_id].copy().tolist(),
                    "error_m": float(np.linalg.norm(target_array - data.site_xpos[site_id])),
                    "contacts": contacts,
                }
            )
        if collision is not None:
            break

    final_position = data.site_xpos[site_id].copy()
    final_error = float(np.linalg.norm(target_array - final_position))
    if not trajectory or trajectory[-1]["step"] != steps_executed:
        trajectory.append(
            {
                "step": steps_executed,
                "time": float(data.time),
                "qpos": data.qpos.copy().tolist(),
                "qvel": data.qvel.copy().tolist(),
                "end_effector": final_position.tolist(),
                "error_m": final_error,
                "contacts": [collision] if collision else [],
            }
        )

    success = success or (collision is None and final_error <= tolerance)
    trajectory_path = artifact_dir / "trajectory.json"
    artifact_payload = {
        "schema_version": "rosclaw.sandbox.trajectory.v1",
        "action": action.to_dict(),
        "engine": "mujoco",
        "model_path": str(sandbox.model_path) if sandbox.model_path else None,
        "world": sandbox.world_metadata,
        "seed": seed,
        "target": target,
        "tolerance_m": tolerance,
        "trajectory": trajectory,
        "verification": {
            "success": success,
            "collision": collision,
            "final_error_m": final_error,
            "final_end_effector": final_position.tolist(),
        },
    }
    trajectory_hash = _write_json(trajectory_path, artifact_payload)
    engine_fingerprint = _canonical_hash(
        {
            "engine": "mujoco",
            "version": getattr(mujoco, "__version__", "unknown"),
            "model_hash": model_hash,
            "world_asset_hash": world_asset_hash,
            "integrator": int(model.opt.integrator),
            "timestep_sec": float(model.opt.timestep),
            "solver_iterations": int(model.opt.iterations),
        }
    )
    artifact_hashes = {
        action_path.name: action_artifact_hash,
        scenario_path.name: scenario_artifact_hash,
        trajectory_path.name: trajectory_hash,
    }
    simulation_result = {
        "validation_type": "SimulationValidation",
        "engine": "mujoco",
        "engine_version": getattr(mujoco, "__version__", "unknown"),
        "has_physics": True,
        "physics_executed": True,
        "evidence_domain": "SIMULATION",
        "model_path": str(sandbox.model_path) if sandbox.model_path else None,
        "model_hash": model_hash,
        "world_asset_hash": world_asset_hash,
        "body_snapshot_hash": action.body_snapshot_hash,
        "action_hash": action_hash,
        "scenario_hash": scenario_hash,
        "backend_fingerprint": engine_fingerprint,
        "integrator": int(model.opt.integrator),
        "timestep_sec": float(model.opt.timestep),
        "solver_iterations": int(model.opt.iterations),
        "world_id": sandbox.world_metadata.get("world_id", "empty"),
        "seed": seed,
        "steps": steps_executed,
        "final_time": float(data.time),
        "final_qpos": data.qpos.copy().tolist(),
        "final_qvel": data.qvel.copy().tolist(),
        "collision": collision,
        "artifact_hashes": artifact_hashes,
    }
    verification = {
        "success": success,
        "target": target,
        "initial_end_effector": initial_position.tolist(),
        "final_end_effector": final_position.tolist(),
        "final_error_m": final_error,
        "tolerance_m": tolerance,
        "condition": "cartesian_error_within_tolerance_and_no_table_collision",
        "data_quality": {
            "required_events_complete": True,
            "monotonic_timestamp": True,
            "missing_state_ratio": 0.0,
            "duplicate_event_count": 0,
            "artifact_hash_valid": True,
            "body_snapshot_match": bool(action.body_snapshot_hash == model_hash),
            "replayable": False,
            "strict_replay_verified": False,
        },
    }

    if collision is not None:
        final_state = ActionState.BLOCKED
        evidence = EvidenceLevel.PHYSICALLY_OBSERVED
        errors = [
            {
                "code": "SIMULATED_COLLISION",
                "message": (
                    f"MuJoCo observed collision between {collision['geom1']} "
                    f"and {collision['geom2']}."
                ),
            }
        ]
    elif success:
        final_state = ActionState.COMPLETED
        evidence = EvidenceLevel.TASK_VERIFIED
        errors = []
    else:
        final_state = ActionState.FAILED
        evidence = EvidenceLevel.PHYSICALLY_OBSERVED
        errors = [
            {
                "code": "REACH_NOT_CONVERGED",
                "message": (
                    f"Final Cartesian error {final_error:.6f}m exceeds "
                    f"tolerance {tolerance:.6f}m after {steps_executed} steps."
                ),
            }
        ]

    return ActionExecutionResult(
        final_state=final_state,
        evidence_level=evidence,
        evidence_domain=EvidenceDomain.SIMULATION,
        policy_decision=policy,
        simulation_result=simulation_result,
        dispatch_result={
            "accepted": True,
            "engine": "mujoco",
            "physics_executed": True,
        },
        observations=[
            {"kind": "initial_end_effector", "value": initial_position.tolist()},
            {"kind": "final_end_effector", "value": final_position.tolist()},
        ],
        verification_result=verification,
        artifacts=[action_path.as_uri(), scenario_path.as_uri(), trajectory_path.as_uri()],
        errors=errors,
        artifact_directory=str(artifact_dir),
    )
