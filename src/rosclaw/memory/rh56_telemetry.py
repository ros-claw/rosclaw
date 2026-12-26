"""Shared interpretation of RH56 recording clocks and per-hand temperature."""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from operator import itemgetter
from typing import Any

from .types import recording_time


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
