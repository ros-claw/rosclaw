"""Pure Sense projection for the daemon; no Runtime creation or ROS transport."""

from typing import Any

from rosclaw.sense.collectors.base import ObservationFailure

LIMO_SCAN_MAX_AGE_MS = 2500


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


class SenseObservationError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _safe_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if value is not None and hasattr(value, "to_dict"):
        result = value.to_dict()
        if isinstance(result, dict):
            return result
    return {}


def project_robot_state(sense: Any, robot_id: str) -> dict[str, Any]:
    """Preserve missing, synthetic, stale and historical source semantics.

    Observation readability is not Body binding or action authorization.
    The daemon owns and configures Sense; this function starts no collector.
    """
    if sense is None:
        raise SenseObservationError("SENSE_NOT_CONFIGURED", "Daemon Body Sense is not initialized.")
    try:
        latest = sense.get_latest_state()
        body_state = _safe_dict(latest)
        raw_source = body_state.get("source")
        source = raw_source if isinstance(raw_source, str) else ""
        collector = str(getattr(getattr(sense, "config", None), "collector", ""))
        if latest is None and collector == "ros1:limo_scan":
            raise SenseObservationError(
                "OBSERVATION_STARTING", "Waiting for the first diagnostic laser sample."
            )
        if source.startswith("mock:") or collector == "mock":
            raise SenseObservationError(
                "SYNTHETIC_SOURCE_NOT_ALLOWED",
                "Daemon Sense is synthetic; no live observation is available.",
            )
        if source in {"unconfigured", "file_replay:empty"} or collector == "unconfigured":
            raise SenseObservationError(
                "STATE_PROVENANCE_UNAVAILABLE", f"No configured observation (source={source})."
            )
        if source == "sense:degraded":
            code = _safe_dict(body_state.get("raw")).get("observation_failure")
            if any(code == reason.value for reason in ObservationFailure):
                raise SenseObservationError(code, "Sensor diagnostics unavailable")
        freshness = getattr(sense, "observation_freshness", None)
        if freshness is None:
            stale = getattr(sense, "is_stale", True)
            age_ms = getattr(sense, "state_age_ms", 0)
        else:
            stale, age_ms = freshness(latest)
        if source == "ros1:limo_scan":
            # v1 has a header stamp but no clock attestation. Never expose
            # synthetic BodyState defaults or derive readiness from this scan.
            if stale:
                raise SenseObservationError("STALE_OBSERVATION", "Laser diagnostics expired.")
            return {
                "robot_id": robot_id,
                "mode": "diagnostic",
                "execution_mode": "UNKNOWN",
                "trust_level": "DIAGNOSTIC",
                "usable_for_real_execution": False,
                "body_state": {
                    k: body_state[k] for k in ("robot_id", "source", "timestamp", "raw")
                },
                "body_sense": {},
                "readiness": {},
                "is_stale": False,
                "age_ms": age_ms,
                "note": "Laser returns only. Clock domain unverified. No pose or motion readiness.",
            }
        if source.startswith("file_replay:"):
            mode, execution_mode, trust_level = "replay", "REPLAY", "RECORDED"
        elif (
            not source.strip()
            or source == "unknown"
            or source.endswith(":stub")
            or source == "sense:degraded"
        ):
            raise SenseObservationError(
                "STATE_PROVENANCE_UNAVAILABLE",
                f"No live provenance (source={source or 'missing'}).",
            )
        else:
            mode = "stale" if stale else "live"
            execution_mode = "UNKNOWN"
            trust_level = "STALE" if mode == "stale" else "OBSERVED"
        body_sense = _safe_dict(sense.get_body_sense())
        if body_sense.get("source_state_id") != f"state_{body_state.get('timestamp')}":
            body_sense = {}
        return {
            "robot_id": robot_id,
            "mode": mode,
            "execution_mode": execution_mode,
            "trust_level": trust_level,
            "usable_for_real_execution": False,
            "body_state": body_state,
            "body_sense": body_sense,
            "readiness": _safe_dict(body_sense.get("readiness")),
            "is_stale": stale,
            "age_ms": age_ms,
        }
    except SenseObservationError:
        raise
    except Exception as exc:
        raise SenseObservationError("SENSE_READ_FAILED", str(exc)) from exc
