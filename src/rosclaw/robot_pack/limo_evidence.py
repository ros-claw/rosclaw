"""Cross-check Limo worker measurements against the authorized map-frame goal."""

from __future__ import annotations

import math
from typing import Any

from rosclaw.kernel.contracts import valid_goal_id

Pose = tuple[float, float, float]


def finite(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Expected a numeric Limo observation field")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("Limo observation field overflowed") from exc
    if not math.isfinite(result):
        raise ValueError("Non-finite Limo observation field")
    return result


def _pose(pose: dict[str, Any]) -> Pose:
    if set(pose) != {"frame_id", "x", "y", "yaw"} or pose["frame_id"] != "map":
        raise ValueError("Expected a map-frame pose")
    yaw = finite(pose["yaw"])
    if abs(yaw) > math.pi:
        raise ValueError("Invalid map-frame yaw")
    return finite(pose["x"]), finite(pose["y"]), yaw


def _transform(tf: dict[str, Any]) -> Pose:
    translation, rotation = tf["translation"], tf["rotation"]
    if not isinstance(translation, list) or not isinstance(rotation, list):
        raise ValueError("Expected a translation and quaternion")
    tx, ty, _ = map(finite, translation)
    x, y, z, w = map(finite, rotation)
    if abs(x * x + y * y + z * z + w * w - 1) > 0.001:
        raise ValueError("Invalid Limo pose quaternion")
    return tx, ty, math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _delta(first: Pose, second: Pose) -> tuple[float, float]:
    dx, dy, yaw = (a - b for a, b in zip(first, second, strict=True))
    return math.hypot(dx, dy), abs(math.atan2(math.sin(yaw), math.cos(yaw)))


def _check_time(result: dict[str, Any]) -> None:
    if not 0 < finite(result["dispatched_wall_time"]) <= finite(result["completed_wall_time"]):
        raise ValueError("Invalid worker timestamps")


def localization_error(target: dict[str, Any], result: dict[str, Any]) -> tuple[float, float]:
    _check_time(result)
    _transform(result["map_to_odom"])
    return _delta(_pose(target), _pose(result["observed_amcl_pose"]))


def valid_ros_observation(
    sample: object, *, after: float = 0.0, by: float = math.inf, max_age: float = 3.0
) -> bool:
    if not isinstance(sample, dict) or sample.get("clock_domain") != "ros":
        return False
    try:
        source, checked, age = (
            finite(sample.get(k)) for k in ("source_time_sec", "checked_time_sec", "age_sec")
        )
    except (TypeError, ValueError):
        return False
    return (
        after < source <= checked <= by
        and 0 <= age <= max_age
        and math.isclose(checked - source, age, abs_tol=1e-6)
    )


def stopped(odom: object, *, after: float | None = None) -> bool:
    if not isinstance(odom, dict):
        return False
    try:
        return (
            0 <= finite(odom.get("linear_speed_mps")) <= 0.03
            and 0 <= finite(odom.get("angular_speed_radps")) <= 0.08
            and (
                after is None
                or (
                    valid_ros_observation(odom, after=after)
                    and after
                    < finite(odom.get("terminal_ros_time_sec"))
                    < finite(odom.get("first_stopped_source_time_sec"))
                    < finite(odom.get("source_time_sec"))
                )
            )
        )
    except (TypeError, ValueError):
        return False


def terminal_goal(stop: dict[str, Any]) -> bool:
    """Only a coherent terminal state permits retiring the goal journal."""
    state = stop.get("ros_goal_terminal_state")
    requested = stop.get("cancel_requested")
    return (
        valid_goal_id(stop.get("ros_goal_id"))
        and type(state) is int
        and state in (2, 3, 4, 5, 8)
        and isinstance(requested, bool)
        and stop.get("ros_goal_cancel_confirmed") is (requested and state in (2, 8))
    )


def stop_evidence(raw: object) -> dict[str, Any]:
    """Do not turn a worker claim into an independent observation of physical stop."""
    stop = dict(raw) if isinstance(raw, dict) else {}
    stop["physical_stop_observed"] = False
    stop["ros_goal_cancel_confirmed"] = terminal_goal(stop) and stop["ros_goal_cancel_confirmed"]
    if "stopped_odometry" in stop and not stopped(stop["stopped_odometry"], after=0.0):
        stop["stopped_odometry"] = None
    return stop


def _matches(metrics: dict[str, Any], key: str, measurement: float) -> bool:
    reported = finite(metrics[key])
    return reported >= 0 and math.isclose(reported, measurement, abs_tol=1e-8)


def navigation_error(
    arguments: dict[str, Any], result: dict[str, Any], *, require_timestamps: bool
) -> str | None:
    """Check numerical evidence before accepting any of the worker's success flags."""
    try:
        _check_time(result)
        goal = _pose(arguments["target_pose"])
        tolerance = arguments["goal_tolerance"]
        observed = _pose(result["observed_final_pose"])
        final = _transform(result["map_to_base_after"])
        if (
            result["observed_final_pose_source"] != "tf_map_to_base"
            or max(_delta(observed, final)) > 1e-8
        ):
            return "Final map pose differs from the map-to-base transform"
        distance, angle = _delta(final, goal)
        if not (
            _matches(result, "position_error_m", distance)
            and _matches(result, "yaw_error_rad", angle)
        ):
            return "Reported errors differ from the measured map pose"
        if distance > tolerance["xy_m"] or angle > tolerance["yaw_rad"]:
            return "Final map pose is outside requested tolerance"

        before = result["preflight"]
        start = _transform(before["map_to_base"])
        _transform(before["map_to_odom"])
        if type(before["chassis_error_code"]) is not int or before["chassis_error_code"] != 0:
            return "Chassis preflight was not successful"
        sent = None
        if require_timestamps:
            sent = finite(result["dispatched_ros_time_sec"])
            frames = before["source_observations"]
            if sent <= 0 or not all(
                valid_ros_observation(frames[name], by=sent, max_age=age)
                for name, age in (("map_transform", 3), ("odometry", 3), ("scan", 4))
            ):
                return "Navigation requires valid preflight source times"
        odom = result["stopped_odometry"]
        if not stopped(odom, after=sent):
            return "Navigation requires fresh stopped odometry measured after goal termination"
        if sent is not None:
            transform = result["final_transform_observation"]
            if (
                not valid_ros_observation(transform, after=sent)
                or transform["source_time_sec"] < odom["source_time_sec"]
                or transform["checked_time_sec"] < odom["checked_time_sec"]
                or transform["checked_time_sec"] - odom["source_time_sec"] > 3.0
            ):
                return "Navigation requires a fresh map transform at or after stopped odometry"

        initial = before["initial_goal_error"]
        distance, angle = _delta(start, goal)
        if not (_matches(initial, "position_m", distance) and _matches(initial, "yaw_rad", angle)):
            return "Initial goal error differs from the preflight transform"
        planner = before["active_goal_tolerance"]
        xy, yaw = finite(planner["xy_m"]), finite(planner["yaw_rad"])
        if not (0 < xy <= tolerance["xy_m"] and 0 < yaw <= tolerance["yaw_rad"]):
            return "Planner tolerance exceeds the approved bounds"
        at_goal = distance <= xy and angle <= yaw
        requested = distance <= tolerance["xy_m"] and angle <= tolerance["yaw_rad"]
        motion = result["motion_evidence"]
        if (
            before["goal_already_satisfied"] is not at_goal
            or before["requested_goal_satisfied"] is not requested
            or motion["movement_expected"] is not (not at_goal)
        ):
            return "Movement classification contradicts the preflight pose"

        distance, angle = _delta(start, final)
        if not (
            _matches(motion, "map_translation_m", distance)
            and _matches(motion, "map_rotation_rad", angle)
        ):
            return "Map displacement differs from the measured transforms"
        travel, turn = finite(motion["odom_translation_m"]), finite(motion["odom_rotation_rad"])
        # The pinned Limo worker measures net rotation on the shortest arc.
        if (
            travel < 0
            or not 0 <= turn <= math.pi
            or finite(motion["translation_threshold_m"]) != 0.02
            or finite(motion["rotation_threshold_rad"]) != 0.03
        ):
            return "Invalid odometry displacement or threshold"
        moved = travel >= 0.02 or turn >= 0.03
        if not at_goal and not moved:
            return "Expected base movement was not observed in odometry"
        if (
            motion["motion_observed"] is not moved
            or motion["physical_motion_independently_observed"] is not False
        ):
            return "Motion classification contradicts odometry or claims independent observation"
        if not isinstance(result["terminal_text"], str):
            return "Invalid navigation terminal description"
        return None
    except (KeyError, TypeError, ValueError, IndexError):
        return "Navigation measurements are missing or malformed"
