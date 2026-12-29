"""Shared interpretation of RH56 recording clocks and per-hand temperature."""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from decimal import Decimal
from operator import itemgetter
from typing import Any, TypeGuard

from rosclaw.practice.storage.events import RecordingIdentityError

from .types import recording_time_ns

_BODIES = {"rh56_left_01": "left", "rh56_right_01": "right"}


def payload_of(event: dict[str, Any]) -> dict[str, Any]:
    payload = event.get("payload")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return {}
    return payload if isinstance(payload, dict) else {}


def finite_number(value: Any) -> TypeGuard[float]:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def temperature(payload: dict[str, Any], hand: str) -> float | None:
    side = payload.get(hand)
    if not isinstance(side, dict):
        return None
    declared_hand({"hand": hand}, side)
    summary = side.get("summary")
    if isinstance(summary, dict) and finite_number(summary.get("temperature_max")):
        return float(summary["temperature_max"])
    temps = side.get("temperature_c")
    if not isinstance(temps, dict):
        return None
    return max((float(v) for v in temps.values() if finite_number(v)), default=None)


# Bound an RH56 health sample to at most one nominal round budget. This
# limits historical attribution only. It does not change a device lease.
MAX_HEALTH_AGE_S = 20
_NS = 1_000_000_000
_CONTEXT = (
    "clock_id",
    "clock_epoch",
    "stream_id",
    "frame_id",
    "calibration_revision",
    "tf_revision",
    "map_revision",
)


def seconds_ns(stamp: float) -> int:
    """Convert the JSON seconds value without rounding a 19-digit float product."""
    if not finite_number(stamp) or not 0 <= stamp < 2**64 / _NS:
        raise RecordingIdentityError("invalid RH56 seconds timestamp")
    return round(Decimal(str(stamp)) * _NS)


class CaptureTrack:
    """Check one dedicated per-hand stream in recorder order, before any time lookup."""

    def __init__(self) -> None:
        self.previous: dict[str, Any] | None = None

    def observe(self, event: dict[str, Any]) -> dict[str, Any]:
        from rosclaw.practice.schemas import PracticeCaptureMetadata

        # Only declarative capture fields belong here. The recording sequence
        # and the payload's unique frame identifier have different meanings.
        capture = {
            k: event[k] for k in PracticeCaptureMetadata.model_fields if event.get(k) is not None
        }
        if capture:
            from pydantic import ValidationError

            try:
                PracticeCaptureMetadata.model_validate(capture, strict=True)
            except ValidationError as exc:
                field = exc.errors(include_input=False)[0]["loc"][0]
                raise RecordingIdentityError(f"invalid capture {field}") from None
            if capture.keys() - {"received_timestamp_ns", "persisted_timestamp_ns"}:
                for key in ("clock_id", "clock_epoch", "stream_id", "source_timestamp_ns"):
                    if key not in capture:
                        raise RecordingIdentityError(f"missing capture {key}")
                if capture["clock_id"] not in ("utc", "host_utc"):
                    raise RecordingIdentityError("unsupported capture clock_id")
                for key in _CONTEXT:
                    if key != "clock_epoch" and key in capture and not capture[key].strip():
                        raise RecordingIdentityError(f"invalid capture {key}")
            if capture.get("sync_error_ns", 0) > _frame_budget_ns():
                raise RecordingIdentityError("excessive sync_error_ns")
            available_ns(event)
        previous = self.previous
        if previous is not None:
            for key in _CONTEXT:
                if previous.get(key) != capture.get(key):
                    raise RecordingIdentityError(f"capture {key} changed")
            if "source_timestamp_ns" in capture:
                if capture["source_timestamp_ns"] < previous["source_timestamp_ns"]:
                    raise RecordingIdentityError("source_timestamp_ns regressed")
                before, after = previous.get("source_sequence"), capture.get("source_sequence")
                if (before is None) != (after is None) or (before is not None and after <= before):
                    raise RecordingIdentityError("invalid source_sequence")
                if before is not None and after != before + 1:
                    raise RecordingIdentityError(f"source_sequence_gap: {after - before - 1}")
        self.previous = capture
        return capture


def _frame_budget_ns() -> int:
    from rosclaw.practice.data_quality import DEFAULT_MAX_STALE_FRAME_AGE_S

    return int(DEFAULT_MAX_STALE_FRAME_AGE_S * _NS)


def available_ns(event: dict[str, Any]) -> int:
    """Last explicitly recorded time. Source and receive precede persistence."""
    ns = recording_time_ns(event)
    if ns is None or event.get("timestamp_ns") is None:
        raise RecordingIdentityError("invalid recorder timestamp_ns")
    source = event.get("source_timestamp_ns")
    if source is not None and (type(source) is not int or not 0 <= source <= ns):
        raise RecordingIdentityError("invalid source_timestamp_ns")
    receive = event.get("received_timestamp_ns")
    if receive is not None:
        if (
            type(receive) is not int
            or not 0 <= receive < 2**64
            or (source is not None and receive < source)
        ):
            raise RecordingIdentityError("invalid received_timestamp_ns")
        ns = max(ns, receive)
    persisted = event.get("persisted_timestamp_ns")
    if persisted is None:
        return ns
    if type(persisted) is not int or not ns <= persisted < 2**64:
        raise RecordingIdentityError("invalid persisted_timestamp_ns")
    return persisted


def _check_clock_epochs(events: list[dict[str, Any]], kinds: set[str]) -> None:
    """Numeric instants in different source epochs cannot be joined."""
    clock = None
    for event in events:
        if event.get("event_type") not in kinds or event.get("clock_id") is None:
            continue
        current = event["clock_id"], event.get("clock_epoch")
        if clock is not None and clock != current:
            raise RecordingIdentityError("mixed RH56 clock_id or clock_epoch")
        clock = current


class HandTemperatures:
    """Index observations once, never admitting a later sample as evidence."""

    def __init__(self, events: list[dict[str, Any]]):
        _check_clock_epochs(events, {"health_check", "rps.gesture.executed", "rps.stress.round.resolved"})
        self._series: dict[str, list[tuple[int, float | None, int, int]]] = {
            "left": [],
            "right": [],
        }
        self._order = {id(event): index for index, event in enumerate(events)}
        tracks = {side: CaptureTrack() for side in self._series}
        for index, event in enumerate(events):
            if event.get("event_type") != "health_check":
                continue
            payload = payload_of(event)
            hands = health_hands(event)
            timestamp = recording_time_ns(event)
            if timestamp is None or (timestamp == 0 and payload.get("runtime_s") != 0):
                continue
            for hand in hands:
                capture = tracks[hand].observe(event)
                available = available_ns(event) if event.get("timestamp_ns") is not None else timestamp
                observed = capture.get("source_timestamp_ns", available) - capture.get(
                    "sync_error_ns", 0
                )
                rows = self._series[hand]
                if rows and available < rows[-1][0]:
                    raise RecordingIdentityError("health check recorder clock regressed")
                rows.append((available, temperature(payload, hand), observed, index))

    def at(
        self, hand: str | None, timestamp: float, *, before: dict[str, Any] | None = None
    ) -> float | None:
        if not hand or not finite_number(timestamp) or timestamp <= 0:
            return None
        return self._at_ns(hand, seconds_ns(timestamp), before)

    def at_event(self, hand: str | None, event: dict[str, Any]) -> float | None:
        stamp = recording_time_ns(event)
        if not hand or stamp is None or stamp == 0:
            return None
        return self._at_ns(hand, stamp, event)

    def _at_ns(self, hand: str, at_ns: int, before: dict[str, Any] | None) -> float | None:
        rows = self._series.get(hand, [])
        stop = len(rows)
        if before is not None:
            stop = bisect_right(rows, self._order[id(before)], key=itemgetter(3))
        index = bisect_right(rows, at_ns, hi=stop, key=itemgetter(0))
        if not index:
            return None
        _, temp, observed, _ = rows[index - 1]
        return temp if 0 <= at_ns - observed <= MAX_HEALTH_AGE_S * _NS else None


def round_key(event: dict[str, Any]) -> str | None:
    payload = payload_of(event)
    info = payload.get("round")
    keys = [
        value
        for value in (
            event.get("round_id"),
            payload.get("round_id"),
            info.get("round_id") if isinstance(info, dict) else None,
        )
        if value is not None
    ]
    if not keys:
        return None
    if any(type(k) not in (str, int) or not str(k).strip() or k != keys[0] for k in keys):
        raise RecordingIdentityError("invalid or conflicting round IDs")
    return str(keys[0])


def declared_hand(*sources: dict[str, Any]) -> str | None:
    """Resolve explicit statements only. A joint name or temperature is not a round owner."""
    side = None
    for source in sources:
        body = source.get("body_id")
        if body is not None and (not isinstance(body, str) or not body.strip()):
            raise RecordingIdentityError("invalid telemetry body")
        if (
            isinstance(body, str)
            and body.startswith(("rh56_left_", "rh56_right_"))
            and body not in _BODIES
        ):
            raise RecordingIdentityError("unrecognized RH56 telemetry body")
        for value in (source.get("hand"), source.get("robot_hand"), _BODIES.get(body or "")):
            if value is None:
                continue
            if value not in ("left", "right") or side not in (None, value):
                raise RecordingIdentityError("invalid or inconsistent RH56 hand")
            side = value
    return side


def health_hands(event: dict[str, Any]) -> set[str]:
    payload = payload_of(event)
    owner = event_hand(event)
    sides = set()
    for hand in ("left", "right"):
        if isinstance(payload.get(hand), dict):
            declared_hand({"hand": hand}, {"hand": owner}, payload[hand])
            sides.add(hand)
    return sides


def event_hand(event: dict[str, Any], *, body_id: str | None = None) -> str | None:
    payload = payload_of(event)
    info = payload.get("round")
    return declared_hand(
        {"body_id": body_id}, event, payload, info if isinstance(info, dict) else {}
    )


class RoundLinks:
    """Explicit round IDs take priority. Only a unique time window can fill an absent ID."""

    def __init__(self, events: list[dict[str, Any]], body_id: str | None = None):
        _check_clock_epochs(events, {
            "rps.stress.round.started", "rps.stress.round.resolved", "rps.gesture.executed",
        })
        self.gestures: dict[str | None, list[dict[str, Any]]] = {}
        self._sides: dict[str, set[str]] = {}
        self._body_id = body_id
        starts: dict[str, int] = {}
        ends: dict[str, int] = {}
        gestures = []
        for event in events:
            kind = event.get("event_type")
            if kind == "rps.gesture.executed":
                gestures.append(event)
            if kind not in ("rps.stress.round.started", "rps.stress.round.resolved"):
                continue
            side = event_hand(event, body_id=body_id)
            key = round_key(event)
            if key is None:
                continue
            times = starts if kind == "rps.stress.round.started" else ends
            if key in times:
                raise RecordingIdentityError("duplicate round boundary")
            stamp = recording_time_ns(event)
            times[key] = -1 if stamp is None else stamp
            if side:
                self._sides.setdefault(key, set()).add(side)
        if any(len(sides) > 1 for sides in self._sides.values()):
            raise RecordingIdentityError("conflicting round boundaries")

        declared = {key: next(iter(sides)) for key, sides in self._sides.items()}
        # For each prefix keep the latest two ends. A time belongs to
        # exactly one window iff only the largest end still covers it.
        windows = sorted(
            (start, key) for key, start in starts.items() if key in ends and 0 <= start <= ends[key]
        )
        owners: list[list[tuple[int, str]]] = []
        active: list[tuple[int, str]] = []
        for _, key in windows:
            active = sorted([*active, (ends[key], key)], reverse=True)[:2]
            owners.append(active)
        for gesture in gestures:
            key = round_key(gesture)
            side = event_hand(gesture, body_id=body_id)
            if key is None and windows and (stamp := recording_time_ns(gesture)) is not None:
                idx = bisect_right(windows, stamp, key=itemgetter(0)) - 1
                if idx >= 0:
                    (end, owner), *other = owners[idx]
                    if stamp <= end and (not other or other[0][0] < stamp):
                        key = owner
            if key in declared and side and side != declared[key]:
                raise RecordingIdentityError("gesture does not match round hand")
            self.gestures.setdefault(key, []).append(gesture)
            if key is not None and side:
                self._sides.setdefault(key, set()).add(side)

    def hand(self, event: dict[str, Any]) -> str | None:
        key = round_key(event)
        sides = self._sides.get(key) if key is not None else None
        if sides and len(sides) > 1:
            raise RecordingIdentityError("round has no unique hand")
        return next(iter(sides)) if sides else event_hand(event, body_id=self._body_id)


class VerificationFrames:
    """Index explicit RH56 verification frames. Never guess a round by proximity."""

    def __init__(self, events: list[dict[str, Any]], hand: str):
        self._frames: dict[str, dict[str, Any]] = {}
        frame_ids: set[str] = set()
        event_ids: set[str] = set()
        body = f"rh56_{hand}_01"
        self._capture: dict[str, dict[str, Any]] = {}
        track = CaptureTrack()
        resolved: set[str | None] = set()
        for event in events:
            if event.get("event_type") == "rps.stress.round.resolved":
                resolved.add(round_key(event))
            if (
                event.get("event_type") != "physical_feedback_event"
                or event.get("source") != "runtime"
            ):
                continue
            payload = payload_of(event)
            meta = payload.get("metadata")
            if not isinstance(meta, dict) or meta.get("phase") != "verification":
                continue
            if event_hand(event) != hand or payload.get("body_id") != body:
                continue
            if event.get("body_id") not in (None, body):
                raise RecordingIdentityError("conflicting verification body")
            key = round_key(meta)
            if key is None:
                continue
            if round_key(event) not in (None, key) or declared_hand(meta, payload) != hand:
                raise RecordingIdentityError("conflicting verification round IDs")
            event_id, frame_id = event.get("event_id"), payload.get("frame_id")
            if not (
                isinstance(event_id, str) and event_id.strip()
                and isinstance(frame_id, str) and frame_id.strip()
            ):
                continue
            if key in self._frames or event_id in event_ids or frame_id in frame_ids:
                raise RecordingIdentityError("ambiguous RH56 verification frame")
            if key in resolved:
                raise RecordingIdentityError("verification appended after resolved round")
            self._capture[key] = track.observe(event)
            frame_ids.add(frame_id)
            event_ids.add(event_id)
            self._frames[key] = event

    def measure(
        self, event: dict[str, Any], row: dict[str, Any], joint: str | None
    ) -> tuple[float | None, dict[str, Any]]:
        """One signed target-minus-actual check per recorded joint, in RS485 counts."""
        if not self._frames:
            return None, {"status": "missing"}
        from rosclaw.body.rh56.constants import RS485_ACTUATOR_ORDER, RS485_POSITION_RANGE
        from rosclaw.practice.storage.events import RECORDING_FIELDS

        key = round_key(event)
        if not key or key not in self._frames:
            return None, {"status": "missing"}
        frame = self._frames[key]
        capture = self._capture[key]
        report = {
            **capture,
            "event_id": frame["event_id"],
            "timestamp_ns": frame.get("timestamp_ns"),
            "status": "invalid",
        }
        if any(
            event.get(k) is not None and event[k] != frame.get(k)
            for k in (*RECORDING_FIELDS, "action_id")
        ):
            return None, {"status": "unbound"}
        if event.get("event_id") == frame["event_id"]:
            raise RecordingIdentityError("verification event ID aliases its round")
        data = payload_of(frame)
        if data["metadata"].get("position_unit") != "rh56_rs485_raw":
            return None, report
        if data.get("serial_timeout") is not False:
            return None, {**report, "status": "serial_timeout"}
        stamp, ns = data.get("timestamp"), frame.get("timestamp_ns")
        end, resolved_ns = row.get("ended_at"), event.get("timestamp_ns")
        if not (
            finite_number(stamp)
            and finite_number(end)
            and type(ns) is int
            and type(resolved_ns) is int
            and 0 < ns <= resolved_ns < 2**64
            and row["started_at"] <= stamp <= ns / _NS <= end
        ):
            return None, report
        source = capture.get("source_timestamp_ns", seconds_ns(stamp))
        if source > ns or ("source_timestamp_ns" in capture and source / _NS != stamp):
            raise RecordingIdentityError("source_timestamp_ns conflicts with payload")
        available = available_ns(frame)
        end_ns = seconds_ns(end)
        if available > resolved_ns or available > end_ns:
            raise RecordingIdentityError("received or persisted_timestamp_ns after round")
        uncertainty = capture.get("sync_error_ns", 0)
        if source - uncertainty < seconds_ns(row["started_at"]) or source + uncertainty > end_ns:
            return None, {**report, "status": "clock_uncertain"}
        report["available_ns"] = available
        # Do not imply a known synchronization error for legacy captures.
        report["age_ns"] = available - source
        if "sync_error_ns" in capture:
            report["age_upper_bound_ns"] = available - source + uncertainty
        if available - source + uncertainty > _frame_budget_ns():
            return None, {**report, "status": "stale"}
        errors, targets, actuals = (
            data.get("position_error"),
            data.get("target"),
            data.get("actual"),
        )
        if (
            not isinstance(errors, dict)
            or not isinstance(targets, dict)
            or not isinstance(actuals, dict)
        ):
            return None, report
        low, high = RS485_POSITION_RANGE
        magnitudes = []
        for name, error in errors.items():
            if error is None:
                continue
            target, actual = targets.get(name), actuals.get(name)
            if (
                name not in RS485_ACTUATOR_ORDER
                or not finite_number(error)
                or not finite_number(target) or not low <= target <= high
                or not finite_number(actual) or not low <= actual <= high
                or target - actual != error
            ):
                return None, report
            if joint is None or name == joint:
                magnitudes.append(abs(float(error)))
        if not magnitudes:
            return None, {**report, "status": "missing_joint"}
        return max(magnitudes), {**report, "status": "observed"}
