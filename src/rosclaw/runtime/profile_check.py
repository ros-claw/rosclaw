"""Static e-URDF diagnostics. No motion, collision simulation or approval."""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

import yaml

_SENSOR_TYPES = frozenset(
    {
        "capture_rgb",
        "capture_depth",
        "capture_rgbd",
        "capture_pointcloud",
        "capture_aligned_rgbd",
        "rgb_stream",
        "depth_stream",
        "aligned_rgbd",
        "pointcloud",
        "imu_read",
        "query_camera_info",
        "list_devices",
        "provider_reasoning",
    }
)


def _number(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected finite coordinates and limits")
    return float(value)


def _vector(value: Any, size: int = 3) -> list[float]:
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"Expected exactly {size} coordinates")
    return [_number(v) for v in value]


def _check_bounds(point: list[float], shape: dict[str, Any]) -> bool:
    """Return whether the declaration supplied a bounded volume."""
    kind = shape.get("type", "enclosure")
    if kind in ("enclosure", "free"):
        if not any(axis in shape for axis in "xyz"):
            return False
        for axis, value in zip("xyz", point, strict=True):
            low, high = _vector(shape.get(axis), 2)
            if not low <= value <= high:
                raise ValueError(f"workspace_boundary_{axis}")
        return True
    if kind not in ("bounding_box", "sphere", "cylinder"):
        raise ValueError("Unsupported workspace or map required")
    center = _vector(shape.get("center"))
    if kind == "bounding_box":
        dims = _vector(shape.get("dimensions"))
        for axis, value, mid, width in zip("xyz", point, center, dims, strict=True):
            if width < 0 or abs(value - mid) > width / 2:
                raise ValueError(f"workspace_boundary_{axis}")
    else:
        radius = _number(shape.get("radius"))
        n = 2 if kind == "cylinder" else 3
        if radius <= 0 or math.dist(point[:n], center[:n]) > radius:
            raise ValueError("workspace_boundary_radius")
        if (kind == "cylinder" or "height_min" in shape or "height_max" in shape) and not _number(
            shape.get("height_min")
        ) <= point[2] <= _number(shape.get("height_max")):
            raise ValueError("workspace_boundary_z")
    return True


def check_profile(robot: str, action: dict[str, Any]) -> dict[str, Any]:
    from rosclaw.runtime import RobotRegistry

    robot = RobotRegistry.canonical_id(robot)
    evidence: dict[str, Any] = {"scope": "offline_profile"}
    result: dict[str, Any] = {
        "robot": robot,
        "body_id": robot,
        "safety_level": "UNKNOWN",
        "decision": "BLOCK",
        "usable_for_real_execution": False,
        "evidence": evidence,
    }
    try:
        profile = RobotRegistry().get(robot)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError):
        return {**result, "reason": "Invalid robot profile"}
    if profile is None:
        evidence["profile_missing"] = True
        return {**result, "reason": "Robot profile not found"}
    safety = profile.safety
    result["safety_level"] = safety.safety_level
    if not isinstance(action, dict) or not isinstance(safety.environment, dict):
        return {**result, "reason": "Invalid action or environment"}
    flags = [safety.environment.get(k, False) for k in ("perception_only", "no_actuation")]
    if any(type(v) is not bool for v in flags):
        return {**result, "reason": "Invalid perception flags"}
    if any(flags):
        name = action.get("type")
        evidence["perception_only"] = True
        if set(action) != {"type"} or not isinstance(name, str) or name not in _SENSOR_TYPES:
            return {
                **result,
                "reason": "Perception-only profile blocks actuator and unsupported requests",
            }
        evidence["action_type"] = name
        return {
            **result,
            "decision": "ALLOW",
            "reason": "Perception-only profile recognizes this read-only operation",
        }
    if set(action) - {"target", "type"} or action.get("type", "reach") not in ("reach", "move_to"):
        return {**result, "reason": "Unsupported target request"}
    try:
        point = _vector(action.get("target"))
        bounded = False
        if not isinstance(safety.safety_limits, dict):
            raise ValueError("Invalid safety limits")
        shapes = [safety.workspace_boundaries]
        if "workspace" in safety.safety_limits:
            shapes.append(safety.safety_limits["workspace"])
        for shape in shapes:
            if not isinstance(shape, dict):
                raise ValueError("Invalid workspace")
            if _check_bounds(point, shape):
                bounded = True
        if not bounded:
            raise ValueError("No bounded workspace declared")
    except (TypeError, OverflowError, ValueError) as exc:
        return {
            **result,
            "reason": str(exc) if isinstance(exc, ValueError) else "Invalid workspace or target",
        }
    evidence["workspace_checked"] = True
    return {
        **result,
        "decision": "ALLOW",
        "reason": "Target within declared coordinate limits only",
    }


def configure_check(parser: argparse.ArgumentParser, group: str) -> None:
    parser.add_argument("--robot", required=True, help="Robot profile identifier")
    parser.add_argument("--action", required=True, help="Target JSON or read-only sensor operation")
    parser.add_argument("--trace-id", default=None, help="Trace ID")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    if group == "firewall":
        parser.add_argument("--world", default="empty", help="Only empty is supported offline")


def cmd_sandbox_check(args: argparse.Namespace) -> int:
    """Both legacy spellings expose the same offline profile diagnostic."""
    from rosclaw.utils.files import parse_json_object

    raw = args.action.strip()
    try:
        action = {"type": raw} if raw.isidentifier() else parse_json_object(raw)
    except (ValueError, RecursionError):
        result = {
            "decision": "BLOCK",
            "reason": "Invalid action JSON",
            "robot": args.robot,
            "safety_level": "UNKNOWN",
            "evidence": {"parse_error": True, "scope": "offline_profile"},
            "usable_for_real_execution": False,
        }
    else:
        result = check_profile(args.robot, action)
        if getattr(args, "world", "empty") != "empty":
            result.update(decision="BLOCK", reason="Offline profile checks cannot evaluate a world")
    return _print_sandbox_result(args, result)


def _print_sandbox_result(args: argparse.Namespace, result: dict[str, Any]) -> int:
    """Print sandbox check result as JSON or human-readable text."""
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2, default=str, ensure_ascii=False))
    else:
        print("=" * 60)
        print("Offline profile check (no physical authorization)")
        print("=" * 60)
        print(f"Robot:      {result.get('robot')}")
        print(f"Body ID:    {result.get('body_id', 'N/A')}")
        print(f"Decision:   {result['decision']}")
        print("Risk Score: unavailable for a static check")
        print(f"Reason:     {result['reason']}")
        print(f"Safety Level: {result.get('safety_level', 'UNKNOWN')}")
        print(f"Evidence:   {result.get('evidence', {})}")
        print("=" * 60)
    return 1 if result["decision"] == "BLOCK" else 0
