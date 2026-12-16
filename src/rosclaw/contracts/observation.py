"""Sensor provenance shared by the daemon and its read-only clients."""

from typing import Any

LIMO_SCAN_MAX_AGE_MS = 2500
LIMO_MAX_SOURCE_SPAN_NS = 500_000_000
OBSERVER_SOURCES = {
    "limo-scan": "ros1:limo_scan",
    "limo-diagnostics": "ros1:limo_diagnostics",
}
DIAGNOSTIC_SOURCES = tuple(OBSERVER_SOURCES.values())


def ros_stamp_ns(value: object) -> int:
    """Preserve a nonzero ROS1 header stamp without inventing a clock domain."""
    if not isinstance(value, dict) or set(value) != {"secs", "nsecs"}:
        raise ValueError("Invalid ROS observation time")
    secs, nsecs = value["secs"], value["nsecs"]
    if type(secs) is not int or not 0 <= secs <= 0xFFFFFFFF:
        raise ValueError("Invalid ROS observation time seconds")
    if type(nsecs) is not int or not 0 <= nsecs < 1_000_000_000:
        raise ValueError("Invalid ROS observation time nanoseconds")
    absolute = secs * 1_000_000_000 + nsecs
    if absolute == 0:
        raise ValueError("ROS observation has no source time")
    return absolute


def diagnostic_provenance(body: dict[str, Any]) -> bool:
    """Validate the stamp selected for cache expiry across the process boundary."""
    raw = body["raw"]
    if body["source"] == "ros1:limo_scan":
        return bool(raw.get("source_clock") == "ros_unspecified")
    try:
        times = [ros_stamp_ns(raw[k]["source_time"]) for k in ("pose", "odometry", "scan")]
        return bool(
            body["source"] == "ros1:limo_diagnostics"
            and raw["source_clock"] == "ros_wall"
            and ros_stamp_ns(raw["source_time"]) == min(times)
            and body["timestamp"] == min(times) / 1_000_000_000
            and max(times) <= ros_stamp_ns(raw["received_ros_time"])
            and raw["source_span_ns"] == max(times) - min(times) <= LIMO_MAX_SOURCE_SPAN_NS
        )
    except (TypeError, KeyError, ValueError):
        return False
