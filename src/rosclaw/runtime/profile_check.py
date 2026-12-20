"""Offline checks against a robot profile. These never authorize an action."""

from __future__ import annotations

from typing import Any


def check_profile(robot: str, action: dict[str, Any]) -> dict[str, Any]:
    """Return a sandbox decision dict for ``robot`` and parsed ``action``."""
    from rosclaw.runtime import RobotRegistry

    robot = RobotRegistry.canonical_id(robot)
    registry = RobotRegistry()
    profile = registry.get(robot)
    if profile is None:
        return {
            "decision": "BLOCK",
            "reason": f"Robot '{robot}' not found",
            "robot": robot,
            "safety_level": "UNKNOWN",
            "evidence": {"profile_missing": True},
        }

    action_type = action.get("type", "")

    # Determine perception-only status.
    safety = getattr(profile, "safety", None) or {}
    if hasattr(safety, "environment"):
        env = safety.environment or {}
    elif isinstance(safety, dict):
        env = safety.get("environment", {})
    else:
        env = {}

    perception_only = bool(env.get("perception_only") or env.get("no_actuation"))
    safety_level = getattr(safety, "safety_level", None) or safety.get("safety_level", "MODERATE")

    blocked_action_types = {
        "move_base",
        "cmd_vel",
        "joint_trajectory",
        "gripper_command",
        "actuator_write",
        "servo",
        "set_joint_position",
        "set_joint_velocity",
        "set_joint_effort",
    }

    allowed_sensor_types = {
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

    def _topic_or_service_blocked() -> tuple[bool, str | None]:
        topic = action.get("topic", "")
        service = action.get("service", "")
        name = action.get("name", "")
        for t in (topic, service, name):
            if not t:
                continue
            low = str(t).lower()
            if "/cmd_vel" in low or low.endswith("/cmd_vel"):
                return True, f"blocked actuator topic/service: {t}"
            if "controller_manager/switch_controller" in low:
                return True, f"blocked actuator service: {t}"
            if "gripper" in low and "state" not in low:
                return True, f"blocked gripper command: {t}"
        return False, None

    if perception_only:
        # Sensor actions are explicitly allowed.
        if action_type in allowed_sensor_types:
            return {
                "decision": "ALLOW",
                "reason": "Perception-only body: sensor capture action permitted.",
                "body_id": robot,
                "robot": robot,
                "safety_level": safety_level,
                "evidence": {"perception_only": True, "action_type": action_type},
            }

        # Actuator actions are blocked.
        if action_type in blocked_action_types:
            return {
                "decision": "BLOCK",
                "reason": f"Perception-only body: actuator action '{action_type}' is forbidden.",
                "body_id": robot,
                "robot": robot,
                "safety_level": safety_level,
                "evidence": {
                    "perception_only": True,
                    "no_actuation": bool(env.get("no_actuation")),
                    "action_type": action_type,
                },
            }

        # Check topic/service semantics for pub/service actions.
        if action_type in ("ros_topic_pub", "ros_topic_publish", "ros_service_call"):
            blocked, reason = _topic_or_service_blocked()
            if blocked:
                return {
                    "decision": "BLOCK",
                    "reason": f"Perception-only body: {reason}",
                    "body_id": robot,
                    "robot": robot,
                    "safety_level": safety_level,
                    "evidence": {
                        "perception_only": True,
                        "action_type": action_type,
                        "action": action,
                    },
                }
            # Read-only topic/service could be allowed; fall through to workspace check.

    # Fallback: workspace-boundary check for non-perception-only or unclassified actions.
    target = action.get("target", [0, 0, 0])
    if not isinstance(target, list) or len(target) < 3:
        target = [0, 0, 0]

    if hasattr(safety, "workspace_boundaries"):
        wb = safety.workspace_boundaries
    elif isinstance(safety, dict):
        wb = safety.get("workspace_boundaries", {})
    else:
        wb = {}

    if wb.get("type") == "bounding_box":
        center = wb.get("center", [0, 0, 0])
        dims = wb.get("dimensions", [0, 0, 0])
        x_range = [center[0] - dims[0] / 2, center[0] + dims[0] / 2]
        y_range = [center[1] - dims[1] / 2, center[1] + dims[1] / 2]
        z_range = [center[2] - dims[2] / 2, center[2] + dims[2] / 2]
    else:
        x_range = wb.get("x", [-10, 10])
        y_range = wb.get("y", [-10, 10])
        z_range = wb.get("z", [-10, 10])

    violated = []
    if target[0] < x_range[0] or target[0] > x_range[1]:
        violated.append(
            f"workspace_boundary_x ({target[0]:.2f} not in [{x_range[0]:.2f}, {x_range[1]:.2f}])"
        )
    if target[1] < y_range[0] or target[1] > y_range[1]:
        violated.append(
            f"workspace_boundary_y ({target[1]:.2f} not in [{y_range[0]:.2f}, {y_range[1]:.2f}])"
        )
    if target[2] < z_range[0] or target[2] > z_range[1]:
        violated.append(
            f"workspace_boundary_z ({target[2]:.2f} not in [{z_range[0]:.2f}, {z_range[1]:.2f}])"
        )

    if violated:
        return {
            "decision": "BLOCK",
            "reason": ", ".join(violated),
            "body_id": robot,
            "robot": robot,
            "safety_level": safety_level,
            "evidence": {"workspace_violations": violated},
        }
    return {
        "decision": "ALLOW",
        "reason": "within workspace boundaries",
        "body_id": robot,
        "robot": robot,
        "safety_level": safety_level,
        "evidence": {"workspace_checked": True},
    }
