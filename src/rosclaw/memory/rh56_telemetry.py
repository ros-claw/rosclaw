"""Shared interpretation of RH56 recording clocks and per-hand temperature."""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from operator import itemgetter
from typing import Any

from rosclaw.practice.storage.events import RecordingIdentityError

from .types import recording_time

_BODIES = {"rh56_left_01": "left", "rh56_right_01": "right"}


def payload_of(event: dict[str, Any]) -> dict[str, Any]:
    payload = event.get("payload")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return {}
    return payload if isinstance(payload, dict) else {}


def finite_number(value: Any) -> bool:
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


class HandTemperatures:
    """Index observations once, never admitting a later sample as evidence."""

    def __init__(self, events: list[dict[str, Any]]):
        self._series: dict[str, list[tuple[float, float]]] = {"left": [], "right": []}
        for event in events:
            if event.get("event_type") != "health_check":
                continue
            payload = payload_of(event)
            health_hands(event)
            ns = event.get("timestamp_ns")
            if ns is not None and (not finite_number(ns) or ns < 0):
                continue
            timestamp = recording_time(event)
            # Some relative-clock logs explicitly start at zero. Missing
            # timestamps also decode as zero and must stay unobserved.
            if timestamp <= 0 and not (ns == 0 and payload.get("runtime_s") == 0):
                continue
            for hand, rows in self._series.items():
                temp = temperature(payload, hand)
                if temp is not None:
                    rows.append((timestamp, temp))
        for rows in self._series.values():
            rows.sort(key=itemgetter(0))

    def at(self, hand: str | None, timestamp: float) -> float | None:
        if not hand or not finite_number(timestamp) or timestamp <= 0:
            return None
        rows = self._series.get(hand, [])
        index = bisect_right(rows, timestamp, key=itemgetter(0))
        return rows[index - 1][1] if index else None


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
        for value in (source.get("hand"), source.get("robot_hand"), _BODIES.get(body)):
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
        self.gestures: dict[str | None, list[dict[str, Any]]] = {}
        self._sides: dict[str, set[str]] = {}
        self._body_id = body_id
        starts: dict[str, float] = {}
        ends: dict[str, float] = {}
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
            times[key] = recording_time(event)
            if side:
                self._sides.setdefault(key, set()).add(side)
        if any(len(sides) > 1 for sides in self._sides.values()):
            raise RecordingIdentityError("conflicting round boundaries")

        declared = {key: next(iter(sides)) for key, sides in self._sides.items()}
        # For each prefix keep the latest two ends. A time belongs to
        # exactly one window iff only the largest end still covers it.
        windows = sorted(
            (start, key) for key, start in starts.items() if key in ends and 0 < start <= ends[key]
        )
        owners: list[list[tuple[float, str]]] = []
        active: list[tuple[float, str]] = []
        for _, key in windows:
            active = sorted([*active, (ends[key], key)], reverse=True)[:2]
            owners.append(active)
        for gesture in gestures:
            key = round_key(gesture)
            side = event_hand(gesture, body_id=body_id)
            if key is None and windows:
                stamp = recording_time(gesture)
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
        for event in events:
            if event.get("event_type") != "physical_feedback_event" or event.get("source") != "runtime":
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
            if not all(isinstance(value, str) and value.strip() for value in (event_id, frame_id)):
                continue
            if key in self._frames or event_id in event_ids or frame_id in frame_ids:
                raise RecordingIdentityError("ambiguous RH56 verification frame")
            frame_ids.add(frame_id)
            event_ids.add(event_id)
            self._frames[key] = event

    def error(
        self, event: dict[str, Any], row: dict[str, Any], joint: str | None
    ) -> tuple[float, str, float] | None:
        """One signed target-minus-actual check per recorded joint, in RS485 counts."""
        if not self._frames:
            return None
        from rosclaw.body.rh56.constants import RS485_ACTUATOR_ORDER, RS485_POSITION_RANGE
        from rosclaw.practice.storage.events import RECORDING_FIELDS

        key = round_key(event)
        frame = self._frames.get(key) if key else None
        if frame is None or any(
            event.get(k) is not None and event[k] != frame.get(k)
            for k in (*RECORDING_FIELDS, "action_id")
        ):
            return None
        if event.get("event_id") == frame["event_id"]:
            raise RecordingIdentityError("verification event ID aliases its round")
        data = payload_of(frame)
        if data["metadata"].get("position_unit") != "rh56_rs485_raw" or data.get("serial_timeout") is not False:
            return None
        # Require source and recorder clocks to agree on the same bounded
        # interval. The observation becomes available only when recorded.
        stamp, ns = data.get("timestamp"), frame.get("timestamp_ns")
        end, resolved_ns = row.get("ended_at"), event.get("timestamp_ns")
        if not (
            finite_number(stamp) and finite_number(end)
            and type(ns) is int and type(resolved_ns) is int
            and 0 < ns <= resolved_ns < 2**64
            and row["started_at"] <= stamp <= ns / 1e9 <= end
        ):
            return None
        errors, targets, actuals = data.get("position_error"), data.get("target"), data.get("actual")
        if not isinstance(errors, dict) or not isinstance(targets, dict) or not isinstance(actuals, dict):
            return None
        low, high = RS485_POSITION_RANGE
        magnitudes = []
        for name, error in errors.items():
            if error is None:
                continue
            target, actual = targets.get(name), actuals.get(name)
            if (
                name not in RS485_ACTUATOR_ORDER or not finite_number(error)
                or not all(finite_number(v) and low <= v <= high for v in (target, actual))
                or target - actual != error
            ):
                return None
            if joint is None or name == joint:
                magnitudes.append(abs(float(error)))
        return (max(magnitudes), frame["event_id"], ns / 1e9) if magnitudes else None
