"""Simulation-only trajectory preparation and observation for Runtime.execute."""

from __future__ import annotations

import hashlib
import inspect
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

from rosclaw.sandbox.backends.fingerprints import canonical_hash
from rosclaw.utils.files import parse_json_object, read_regular_file


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value: Any, width: int) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != width or not all(map(_finite, value)):
        raise ValueError("INVALID_JOINT_VECTOR")
    return [float(x) for x in value]


def snapshot(trajectory: Any) -> list[list[float]]:
    """Do not share writable command coordinates between the caller, gate and backend."""
    if not isinstance(trajectory, list) or not trajectory or len(trajectory) > 10_000:
        raise ValueError("INVALID_OR_EMPTY_TRAJECTORY")
    first = trajectory[0]
    if not isinstance(first, (list, tuple)) or not first:
        raise ValueError("INVALID_JOINT_VECTOR")
    return [_vector(row, len(first)) for row in trajectory]


def preview_scope(action: dict[str, Any], robot_id: str, domain: str) -> bool:
    """A request to another body or another execution path cannot become a preview."""
    parameters = action.get("parameters")
    for source in (action, parameters if isinstance(parameters, dict) else {}):
        if (
            source.get("robot_id", robot_id) != robot_id
            or source.get("physical_actuation", False) is not False
            or source.get("valid_for_promotion", False) is not False
            or any(
                source.get(key, domain) != domain
                for key in ("execution_mode", "mode", "evidence_domain")
            )
        ):
            return False
    return True


def preview_action(action: dict[str, Any]) -> dict[str, Any]:
    """Detach motion inputs. Large opaque provider inputs need no duplicate here."""

    def copy_fields(value: dict[str, Any]) -> dict[str, Any]:
        result = value.copy()
        for key in ("trajectory", "target", "target_pose", "orientation"):
            if key in value:
                result[key] = deepcopy(value[key])
        return result

    result = copy_fields(action)
    if isinstance(action.get("parameters"), dict):
        result["parameters"] = copy_fields(action["parameters"])
    return result


def prepare_preview(
    action: dict[str, Any],
    sandbox: Any,
) -> tuple[list[list[float]], dict[str, Any] | None]:
    """A Cartesian goal requires its own planner. Never pass metres as joint angles."""
    if "action" in action or not isinstance(action.get("parameters", {}), dict):
        raise ValueError("INVALID_ACTION")
    parameters = action.get("parameters", {})
    if "trajectory" in parameters:
        raise ValueError("USE_TOP_LEVEL_TRAJECTORY")
    capability = action.get("capability")
    kind = action.get("type", action.get("skill_name"))
    if (
        kind == "navigate"
        or action.get("skill_name") == "navigate"
        or capability == "skill.navigate"
    ):
        # The joint-position backend has no mapping from navigation poses.
        raise ValueError("ACTION_DIMENSION_MISMATCH")
    if capability == "skill.reach":
        kind = "reach" if kind is None else kind
        if kind != "reach":
            raise ValueError("AMBIGUOUS_ACTION")
    explicit = "trajectory" in action
    trajectory = snapshot(action["trajectory"]) if explicit else []
    goal = None
    if kind == "reach" or action.get("skill_name") == "reach":
        if kind != "reach" or action.get("skill_name", kind) != kind:
            raise ValueError("AMBIGUOUS_ACTION")
        targets = [
            (name, source[name])
            for source in (action, parameters)
            for name in ("target", "target_pose")
            if name in source
        ]
        if targets:
            if len(targets) != 1 or ("orientation" in parameters and "orientation" in action):
                raise ValueError("AMBIGUOUS_REACH_TARGET")
            if not callable(getattr(sandbox, "plan_reach", None)):
                raise ValueError("CARTESIAN_PLANNER_UNAVAILABLE")
            name, target = targets[0]
            orientation = parameters.get("orientation", action.get("orientation"))
            if orientation is None and ("orientation" in parameters or "orientation" in action):
                raise ValueError("INVALID_ORIENTATION")
            goal, generated = sandbox.plan_reach(name, target, orientation, solve=not explicit)
            if not explicit:
                trajectory = snapshot(generated)
        elif not explicit or "orientation" in parameters or "orientation" in action:
            raise ValueError("MISSING_REACH_TARGET")
    elif not explicit:
        raise ValueError("MISSING_TRAJECTORY")
    elif any(
        key in source
        and not (kind == "pick_and_place" and key == "target" and isinstance(source[key], str))
        for source in (action, parameters)
        for key in ("target", "target_pose", "orientation")
    ):
        raise ValueError("UNVERIFIED_CARTESIAN_TARGET")
    return trajectory, goal


def verified_states(directory: Path, receipt: Any) -> list[dict[str, Any]]:
    """Use the exact rollout artifact checked by replay, without stepping again."""
    path = directory / "trajectory_states.json"
    raw = read_regular_file(path, max_bytes=64 * 1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != receipt.artifact_hashes.get(path.name):
        raise ValueError("ROLLOUT_STATES_CHANGED")
    data = parse_json_object(raw)
    width = len(receipt.final_qpos)
    states = data.get("states")
    if (
        data.get("schema_version") != "rosclaw.trajectory_states.v2"
        or not isinstance(states, list)
        or not states
        or not width
        or data.get("dims", {}).get("nq") != width
        or data.get("model_digest") != receipt.model_hash
    ):
        raise ValueError("INVALID_ROLLOUT_STATES")
    # The full stream remains in the artifact. Bound trace and memory payloads.
    stride = max(1, math.ceil(len(states) / 256))
    result = []
    previous = -1.0
    for index, row in enumerate(states):
        timestamp = row["time"]
        if not _finite(timestamp) or timestamp < 0 or timestamp <= previous:
            raise ValueError("INVALID_SIMULATION_TIME")
        previous = timestamp
        if index % stride == 0 or index == len(states) - 1:
            result.append(
                {
                    "timestamp": timestamp,
                    "joint_positions": _vector(row["qpos"], width),
                    "phase": "rollout",
                }
            )
    if (
        result[-1]["joint_positions"] != receipt.final_qpos
        or previous != receipt.metrics["final_time"]
        or states[-1]["step"] != receipt.metrics["steps"]
    ):
        raise ValueError("ROLLOUT_TERMINAL_STATE_MISMATCH")
    return result


def replay_verified(report: dict[str, Any]) -> bool:
    """All replay checks are required for a completed simulation."""
    return all(
        report.get(key) is True
        for key in (
            "verified",
            "hashes_verified",
            "environment_match",
            "deterministic_label",
        )
    ) and report.get("mismatches") in ([], ())


def validate_preview(
    sandbox: Any,
    commands: list[list[float]],
    context: dict[str, Any],
    goal: dict[str, Any] | None,
) -> dict[str, Any]:
    """Support the old one-argument API without retrying a failed validator."""
    validate = sandbox.validate_trajectory
    kwargs: dict[str, Any] = {}
    try:
        inspect.signature(validate).bind(commands, event_context=context)
    except TypeError:
        if goal is not None:
            raise ValueError("REACH_VERIFICATION_UNAVAILABLE") from None
    else:
        kwargs["event_context"] = {
            **context,
            "recovery_owner": "runtime.closed_loop",
            "preview_hash": canonical_hash({"trajectory": commands, "goal": goal}),
        }
    if goal is not None:
        kwargs["goal"] = deepcopy(goal)
    offered = snapshot(commands)
    validation = validate(offered, **kwargs)
    if snapshot(offered) != commands or kwargs.get("goal") != goal:
        raise ValueError("VALIDATOR_CHANGED_TRAJECTORY")
    if not isinstance(validation, dict) or validation.get("is_safe") is not True:
        if isinstance(validation, dict) and validation.get("is_safe") is False:
            return validation
        raise ValueError("INDETERMINATE_TRAJECTORY_VALIDATION")
    physics = getattr(sandbox, "has_physics", None)
    if physics is not True and physics is not False:
        raise ValueError("MISSING_PREVIEW_DOMAIN")
    domain = "SIMULATION" if physics else "FIXTURE"
    if (
        validation.get("physical_actuation", False) is not False
        or validation.get("valid_for_promotion", False) is not False
        or validation.get("physics_executed", physics) is not physics
        or validation.get("simulation_executed", physics) is not physics
        or validation.get("evidence_domain", domain) != domain
        or context.get("evidence_domain") != domain
    ):
        raise ValueError("INVALID_PREVIEW_DOMAIN")
    if "simulation_receipt" in validation or "replay_report" in validation or goal is not None:
        receipt = validation.get("simulation_receipt") or {}
        recorded = receipt.get("request") or {}
        report = validation.get("replay_report") or {}
        if (
            not replay_verified(report)
            or receipt.get("replay_report") != report
            or not validation.get("observations")
            or validation.get("physics_executed") is not True
            or validation.get("evidence_domain") != "SIMULATION"
            or receipt.get("evidence_domain") != "SIMULATION"
            or receipt.get("physical_actuation", False) is not False
            or receipt.get("valid_for_promotion", False) is not False
            or receipt.get("physics_executed") is not True
            or receipt.get("is_safe") is not True
            or canonical_hash(recorded) != receipt.get("action_hash")
            or snapshot(recorded["trajectory"]) != commands
            or recorded["scenario"]["metadata"].get("goal") != goal
            or recorded["scenario"]["robot_id"] != context["profile_id"]
            or (
                goal is not None
                and (
                    validation["goal"]["requested"] != goal
                    or validation["goal"]["reached"] is not True
                )
            )
        ):
            raise ValueError("UNVERIFIED_ROLLOUT")
    return validation


def preview_observations(
    sandbox: Any,
    commands: list[list[float]],
    validation: dict[str, Any],
) -> list[dict[str, Any]]:
    if "simulation_receipt" in validation:
        observations = validation.pop("observations")
        receipt = validation["simulation_receipt"]
        previous = -1.0
        for row in observations:
            when = row["timestamp"]
            if not _finite(when) or when < 0 or when <= previous:
                raise ValueError("INVALID_SIMULATION_TIME")
            previous = when
            _vector(row["joint_positions"], len(commands[0]))
        if (
            previous != receipt["metrics"]["final_time"]
            or observations[-1]["joint_positions"] != receipt["final_qpos"]
        ):
            raise ValueError("ROLLOUT_TERMINAL_STATE_MISMATCH")
        return observations
    if getattr(sandbox, "has_physics", None) is not True:
        return [
            {"timestamp": i * 0.01, "joint_positions": row, "phase": "fixture"}
            for i, row in enumerate(commands)
        ]
    # Older adapters validate first, then supply each observation through step().
    observations = []
    for row in commands:
        state = sandbox.simulate_step(row.copy())
        if not isinstance(state, dict) or not _finite(state.get("time")) or state["time"] < 0:
            raise ValueError("MISSING_PHYSICS_OBSERVATION")
        if observations and state["time"] <= observations[-1]["timestamp"]:
            raise ValueError("INVALID_SIMULATION_TIME")
        observations.append(
            {
                "timestamp": state["time"],
                "joint_positions": _vector(state.get("qpos"), len(row)),
                "phase": "simulation",
            }
        )
    return observations
