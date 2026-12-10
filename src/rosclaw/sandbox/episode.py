"""Truthful sandbox task executors backed by real MuJoCo state."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from rosclaw.kernel import (
    ActionEnvelope,
    ActionExecutionResult,
    ActionState,
    EvidenceDomain,
    EvidenceLevel,
    ExecutionMode,
)
from rosclaw.sandbox.sandbox_api import Sandbox

DEFAULT_REACH_TARGET = [-0.24, 0.51, 0.47]
WORKSPACE_BOUNDS = {
    "x": (-0.9, 0.9),
    "y": (-0.9, 0.9),
    "z": (0.05, 1.2),
}


def _safe_action_directory(root: Path, action_id: str) -> Path:
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", action_id).strip("._")
    if not safe_id:
        safe_id = "action"
    digest = hashlib.sha256(action_id.encode("utf-8")).hexdigest()[:12]
    return (root / f"{safe_id[:80]}-{digest}").resolve()


def _write_json(path: Path, value: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _static_policy(
    target: list[float],
    world_metadata: dict[str, Any],
) -> dict[str, Any]:
    decision: dict[str, Any] = {
        "validation_type": "StaticPolicyValidation",
        "allowed": False,
        "reason": "",
        "violations": [],
        "simulation_executed": False,
    }
    if len(target) != 3 or any(not math.isfinite(value) for value in target):
        decision["reason"] = "invalid_cartesian_target"
        decision["violations"] = ["target_schema"]
        return decision

    axes = ("x", "y", "z")
    if (
        any(
            not WORKSPACE_BOUNDS[axis][0] <= target[index] <= WORKSPACE_BOUNDS[axis][1]
            for index, axis in enumerate(axes)
        )
        or math.hypot(target[0], target[1]) > 0.95
    ):
        decision["reason"] = "target_outside_workspace"
        decision["violations"] = ["workspace_boundary"]
        return decision

    table = world_metadata.get("table", {})
    center = table.get("center")
    half_size = table.get("half_size")
    if (
        isinstance(center, list)
        and isinstance(half_size, list)
        and len(center) == len(half_size) == 3
    ):
        inside_xy = all(
            center[index] - half_size[index] <= target[index] <= center[index] + half_size[index]
            for index in (0, 1)
        )
        table_top = float(table.get("top_z", center[2] + half_size[2]))
        if inside_xy and target[2] <= table_top + 0.025:
            decision["reason"] = "target_intersects_table"
            decision["violations"] = ["collision_target"]
            return decision

    decision["allowed"] = True
    decision["reason"] = "target_within_declared_workspace"
    return decision


def run_reach_action(
    sandbox: Sandbox | None,
    action: ActionEnvelope,
    *,
    artifact_root: Path,
) -> ActionExecutionResult:
    """Execute a deterministic Cartesian UR5e reach and verify final error."""

    artifact_dir = _safe_action_directory(artifact_root, action.action_id)
    if action.execution_mode is ExecutionMode.FIXTURE:
        fixture_path = artifact_dir / "fixture.json"
        fixture_payload = {
            "action": action.to_dict(),
            "execution_mode": "FIXTURE",
            "trust_level": "SYNTHETIC",
            "physics_executed": False,
            "valid_for_acceptance": False,
        }
        fixture_hash = _write_json(fixture_path, fixture_payload)
        return ActionExecutionResult(
            final_state=ActionState.DEGRADED,
            evidence_level=EvidenceLevel.SYNTHETIC,
            evidence_domain=EvidenceDomain.FIXTURE,
            policy_decision={
                "validation_type": "FixtureOnly",
                "allowed": True,
                "reason": "explicit_fixture_mode",
                "simulation_executed": False,
            },
            dispatch_result={
                "accepted": True,
                "synthetic": True,
                "physics_executed": False,
            },
            verification_result={
                "success": False,
                "verified": False,
                "valid_for_acceptance": False,
            },
            artifacts=[fixture_path.as_uri()],
            artifact_directory=str(artifact_dir),
            simulation_result={
                "has_physics": False,
                "steps": 0,
                "artifact_hashes": {fixture_path.name: fixture_hash},
            },
        )

    if action.execution_mode is not ExecutionMode.SIMULATION:
        return ActionExecutionResult(
            final_state=ActionState.BLOCKED,
            evidence_level=EvidenceLevel.REQUESTED,
            policy_decision={
                "validation_type": "ModePolicyValidation",
                "allowed": False,
                "reason": "sandbox_executor_requires_simulation_mode",
                "simulation_executed": False,
            },
            errors=[
                {
                    "code": "INVALID_EXECUTION_MODE",
                    "message": "The sandbox reach executor only accepts SIMULATION or FIXTURE.",
                }
            ],
        )

    task = str(action.arguments.get("task", "reach")).lower()
    if task != "reach":
        return ActionExecutionResult(
            final_state=ActionState.FAILED,
            evidence_level=EvidenceLevel.REQUESTED,
            errors=[
                {
                    "code": "TASK_NOT_IMPLEMENTED",
                    "message": f"Sandbox task '{task}' is not implemented.",
                }
            ],
        )

    if sandbox is None or not sandbox.has_physics:
        reason = sandbox.load_error if sandbox is not None else "Sandbox service is unavailable."
        return ActionExecutionResult(
            final_state=ActionState.FAILED,
            evidence_level=EvidenceLevel.REQUESTED,
            dispatch_result={"accepted": False, "physics_executed": False},
            errors=[
                {
                    "code": sandbox.load_error_code
                    if isinstance(sandbox, Sandbox)
                    else "PHYSICS_UNAVAILABLE",
                    "message": reason or "Unknown error",
                }
            ],
        )

    raw_target = action.arguments.get("target")
    target = (
        list(raw_target)
        if isinstance(raw_target, (list, tuple))
        else list(sandbox.world_metadata.get("default_target", DEFAULT_REACH_TARGET))
    )
    try:
        target = [float(value) for value in target]
    except (TypeError, ValueError):
        target = []
    policy = _static_policy(target, sandbox.world_metadata)
    if not policy["allowed"]:
        return ActionExecutionResult(
            final_state=ActionState.BLOCKED,
            evidence_level=EvidenceLevel.REQUESTED,
            policy_decision=policy,
            dispatch_result={"accepted": False, "physics_executed": False},
        )

    raw_max_steps = action.arguments.get("max_steps", 1200)
    raw_tolerance = action.arguments.get("tolerance_m", 0.008)
    raw_seed = action.arguments.get("seed", 0)
    if (
        isinstance(raw_max_steps, bool)
        or not isinstance(raw_max_steps, int)
        or isinstance(raw_tolerance, bool)
        or not isinstance(raw_tolerance, (int, float))
        or not math.isfinite(float(raw_tolerance))
        or isinstance(raw_seed, bool)
        or not isinstance(raw_seed, int)
        or not 0 <= raw_seed < 2**63
    ):
        return ActionExecutionResult(
            final_state=ActionState.BLOCKED,
            evidence_level=EvidenceLevel.REQUESTED,
            policy_decision={
                "validation_type": "StaticPolicyValidation",
                "allowed": False,
                "reason": "invalid_simulation_parameters",
                "violations": ["simulation_parameters"],
                "simulation_executed": False,
            },
        )
    max_steps = raw_max_steps
    tolerance = float(raw_tolerance)
    seed = raw_seed
    if not 1 <= max_steps <= 100_000:
        return ActionExecutionResult(
            final_state=ActionState.BLOCKED,
            evidence_level=EvidenceLevel.REQUESTED,
            policy_decision={
                "validation_type": "StaticPolicyValidation",
                "allowed": False,
                "reason": "invalid_step_budget",
                "violations": ["step_budget"],
                "simulation_executed": False,
            },
        )
    if not 0.001 <= tolerance <= 0.1:
        return ActionExecutionResult(
            final_state=ActionState.BLOCKED,
            evidence_level=EvidenceLevel.REQUESTED,
            policy_decision={
                "validation_type": "StaticPolicyValidation",
                "allowed": False,
                "reason": "invalid_tolerance",
                "violations": ["verification_tolerance"],
                "simulation_executed": False,
            },
        )

    return sandbox.plugin.run_reach(
        sandbox,
        action,
        artifact_dir=artifact_dir,
        policy=policy,
        target=target,
        max_steps=max_steps,
        tolerance=tolerance,
        seed=seed,
    )


__all__ = ["DEFAULT_REACH_TARGET", "WORKSPACE_BOUNDS", "run_reach_action"]
