"""Sensor provenance shared by the daemon and its read-only clients."""

import math
from decimal import ROUND_HALF_UP, Decimal, Inexact, localcontext
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

LIMO_SCAN_MAX_AGE_MS = 2500
LIMO_MAX_SOURCE_SPAN_NS = 500_000_000
OBSERVER_SOURCES = {
    "limo-scan": "ros1:limo_scan",
    "limo-diagnostics": "ros1:limo_diagnostics",
}
DIAGNOSTIC_SOURCES = tuple(OBSERVER_SOURCES.values())


def observation_kind(source: str) -> str:
    """Classify the observation label without asserting hardware provenance."""
    if not source.strip() or source != source.strip() or source in {
        "unknown",
        "unconfigured",
        "file_replay:empty",
        "sense:degraded",
        "ros2:unconfigured",
        "ros2:unavailable",
    } or source.endswith((":stub", ":unconfigured", ":unavailable", ":")):
        return "unavailable"
    if source == "mock" or source.startswith("mock:"):
        return "synthetic"
    if source == "file_replay" or source.startswith("file_replay:"):
        return "historical_replay"
    # A source label alone cannot establish current, verified physical input.
    return "unverified"


def replay_provenance(body: dict[str, Any], robot_id: object, *, replay: bool) -> bool:
    """Prevent a recorded frame being relabelled live or attributed to another body."""
    source = body.get("source")
    if not isinstance(source, str) or not source.strip():
        return False
    if not replay:
        return not source.startswith("file_replay:")
    return (
        source.startswith("file_replay:")
        and source.removeprefix("file_replay:").strip() not in {"", "empty"}
        and isinstance(robot_id, str)
        and bool(robot_id.strip())
        and body.get("robot_id") == robot_id
    )


class ReplayOffset(BaseModel):
    """Signed millimetres from the specified reference on a recorded axis."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    field: Literal["x_m", "y_m", "z_m"]
    reference: Literal["origin", "recorded_position"] = Field(
        description="origin = absolute coordinate (相对原点). "
        "recorded_position = displacement from the sample (从回放位置出发)."
    )
    offset_mm: int = Field(ge=-(2**53 - 1), le=2**53 - 1)
    round_reference_mm: bool = False

    def project(self, state: dict[str, Any]) -> dict[str, Any]:
        body = state.get("body_state")
        if (
            state.get("observation_owner") != "rosclawd"
            or state.get("mode") != "replay"
            or state.get("execution_mode") != "REPLAY"
            or state.get("trust_level") != "RECORDED"
            or state.get("usable_for_real_execution") is not False
            or not isinstance(body, dict)
            or not replay_provenance(body, state.get("robot_id"), replay=True)
            or not isinstance(body.get("raw"), dict)
        ):
            raise ValueError("Expected a recorded observation")
        value = body["raw"].get(self.field)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Missing or nonfinite Cartesian coordinate")
        if self.reference == "origin" and self.round_reference_mm:
            raise ValueError("Only a recorded position can be rounded")
        # Work with the decimal values sent over JSON. Do not silently lose a
        # displacement during addition or while converting back to JSON numbers.
        with localcontext() as ctx:
            ctx.prec = 34
            ctx.traps[Inexact] = True
            reference = Decimal(0) if self.reference == "origin" else Decimal(str(value))
            if self.round_reference_mm:
                reference = reference.scaleb(3).to_integral_value(rounding=ROUND_HALF_UP).scaleb(-3)
            target = reference + Decimal(self.offset_mm).scaleb(-3)
            if any(Decimal(str(float(x))) != x for x in (reference, target)):
                raise ValueError("Coordinate cannot be represented exactly")
        return {
            **self.model_dump(),
            "source": body["source"],
            "offset_m": self.offset_mm / 1000,
            "reference_m": float(reference),
            "target_m": float(target),
            "usable_for_real_execution": False,
        }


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
