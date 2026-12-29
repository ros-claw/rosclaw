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
    if not isinstance(source, str) or not source.isprintable():
        return "unavailable"
    parts = source.split(":")
    if any(not part or part != part.strip() for part in parts):
        return "unavailable"
    label = source.casefold()
    if (
        label in {"unknown", "unconfigured", "sense:degraded"}
        or label.endswith((":stub", ":unconfigured", ":unavailable"))
        or (label in DIAGNOSTIC_SOURCES and source != label)
    ):
        return "unavailable"
    namespace = parts[0].casefold()
    if namespace == "mock":
        return "synthetic"
    if namespace == "file_replay":
        # A wrapper cannot turn a missing, empty or nested origin into evidence.
        if parts[0] != "file_replay" or len(parts) < 2:
            return "unavailable"
        if parts[1].casefold() in {"empty", "file_replay"}:
            return "unavailable"
        if observation_kind(source.removeprefix("file_replay:")) == "unavailable":
            return "unavailable"
        return "historical_replay"
    # A source label alone cannot establish current, verified physical input.
    return "unverified"


def observation_provenance(body: dict[str, Any], robot_id: object, *, replay: bool) -> bool:
    """Bind the observed body, clock and origin at both ends of the RPC."""
    source, stamp = body.get("source"), body.get("timestamp")
    if (
        not isinstance(source, str)
        or not isinstance(robot_id, str)
        or not robot_id
        or robot_id != robot_id.strip()
        or not robot_id.isprintable()
        or robot_id.casefold() == "unknown"
        or body.get("robot_id") != robot_id
        or (type(stamp) is not int and type(stamp) is not float)
        or not 0 <= stamp < 2**64
        or (not replay and stamp == 0)
    ):
        return False
    raw = body.get("raw", {})
    if not isinstance(raw, dict):
        return False
    if "replay" in raw:
        record = raw["replay"]
        if (
            not replay
            or not isinstance(record, dict)
            or record.get("original_source") != source.removeprefix("file_replay:")
        ):
            return False
    if not replay:
        return observation_kind(source) == "unverified"
    return valid_replay_source(source)


def valid_replay_source(source: str) -> bool:
    """Require a named recording, excluding the empty replay sentinel."""
    return observation_kind(source) == "historical_replay"


def observation_age_valid(stale: object, age_ms: object) -> bool:
    return type(stale) is bool and type(age_ms) is int and age_ms >= 0


def summary_matches(body: dict[str, Any], summary: dict[str, Any]) -> bool:
    """A concurrent estimator can be behind the cache or belong to a different sample."""
    stamp = body["timestamp"]
    readiness = summary.get("readiness")
    evidence = summary.get("evidence")
    return (
        isinstance(readiness, dict)
        and isinstance(evidence, dict)
        and summary.get("source_state_id") == f"state_{stamp}"
        and summary.get("robot_id") == readiness.get("robot_id") == body["robot_id"]
        and type(summary.get("timestamp")) in (int, float)
        and type(readiness.get("timestamp")) in (int, float)
        and summary.get("timestamp") == readiness.get("timestamp") == stamp
        and readiness.get("source") == evidence.get("collector_source") == body["source"]
    )


class ReplayOffset(BaseModel):
    """Signed millimetres from the specified reference on a recorded axis."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    field: Literal["x_m", "y_m", "z_m"]
    reference: Literal["origin", "recorded_position"] = Field(
        description="Both yield absolute target_m. origin = from zero (相对原点). "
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
            or not observation_provenance(body, state.get("robot_id"), replay=True)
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
    try:
        raw = body["raw"]
        stamp = ros_stamp_ns(raw["source_time"])
        received = raw["received_wall_time"]
        if (
            type(received) not in (int, float)
            or not stamp / 1_000_000_000 == body["timestamp"] <= received < 2**64
        ):
            return False
        scan = raw["scan"]
        low, nearest, high = (scan[k] for k in ("range_min_m", "nearest_return_m", "range_max_m"))
        if (
            not isinstance(scan["frame_id"], str)
            or not scan["frame_id"].strip()
            or type(scan["valid_count"]) is not int
            or type(scan["sample_count"]) is not int
            or not 0 < scan["valid_count"] <= scan["sample_count"] <= 8192
            or not all(type(v) in (int, float) and math.isfinite(v) for v in (low, nearest, high))
            or not (0 <= low <= nearest <= high and low < high and nearest > 0)
        ):
            return False
        if body["source"] == "ros1:limo_scan":
            return bool(raw["source_clock"] == "ros_unspecified")
        times = [ros_stamp_ns(raw[k]["source_time"]) for k in ("pose", "odometry", "scan")]
        ros_received = ros_stamp_ns(raw["received_ros_time"])
        return bool(
            body["source"] == "ros1:limo_diagnostics"
            and raw["source_clock"] == "ros_wall"
            and stamp == min(times)
            and max(times) <= ros_received
            and abs(ros_received / 1_000_000_000 - received) <= 0.05
            and type(raw["source_span_ns"]) is int
            and raw["source_span_ns"] == max(times) - min(times) <= LIMO_MAX_SOURCE_SPAN_NS
        )
    except (TypeError, KeyError, ValueError, OverflowError):
        return False


def valid_observation(result: object, *, now: float) -> bool:
    """Check a daemon projection before displaying or recording a cached observation."""
    if not isinstance(result, dict):
        return False
    mode, body, summary = result.get("mode"), result.get("body_state"), result.get("body_sense")
    if (
        result.get("observation_owner") != "rosclawd"
        or not isinstance(result.get("daemon_instance_id"), str)
        or not result["daemon_instance_id"].strip()
        or result.get("usable_for_real_execution") is not False
        or (mode, result.get("execution_mode"), result.get("trust_level"))
        not in (
            ("live", "UNKNOWN", "OBSERVED"),
            ("diagnostic", "UNKNOWN", "DIAGNOSTIC"),
            ("stale", "UNKNOWN", "STALE"),
            ("replay", "REPLAY", "RECORDED"),
        )
        or not isinstance(body, dict)
        or not isinstance(summary, dict)
        or not observation_age_valid(result.get("is_stale"), result.get("age_ms"))
        or (mode != "replay" and result["is_stale"] != (mode == "stale"))
        or not observation_provenance(body, result.get("robot_id"), replay=mode == "replay")
        or (summary and not summary_matches(body, summary))
        or result.get("readiness") != summary.get("readiness", {})
        or (body["source"] in DIAGNOSTIC_SOURCES) != (mode == "diagnostic")
    ):
        return False
    if mode != "diagnostic":
        return True
    return bool(
        not summary
        and set(body) == {"robot_id", "timestamp", "source", "raw"}
        and diagnostic_provenance(body)
        and result["age_ms"] <= LIMO_SCAN_MAX_AGE_MS
        and body["raw"]["received_wall_time"] <= now
        and (now - body["timestamp"]) * 1000 <= LIMO_SCAN_MAX_AGE_MS
    )
