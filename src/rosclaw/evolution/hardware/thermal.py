"""Compare both hand readings without opening a serial or invoking a task environment."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .contracts import finite_number

TempProbe = Callable[[], dict[str, Any]]


def default_temp_probe() -> dict[str, Any]:
    return {"right": None, "left": None, "error": "No verified daemon temperature source"}


@dataclass
class ThermalWindowResult:
    ok: bool
    waited_s: float = 0.0
    temps: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


def wait_for_thermal_window(
    *,
    probe: TempProbe = default_temp_probe,
    start_max_temp_c: float = 46.0,
    max_wait_s: float = 900.0,
    poll_s: float = 60.0,
) -> ThermalWindowResult:
    """Compare both temperatures. Results cannot authorize physical execution."""
    if (
        not all(map(finite_number, (start_max_temp_c, max_wait_s, poll_s)))
        or max_wait_s < 0
        or poll_s <= 0
    ):
        raise ValueError("Invalid thermal gate timing or limit")
    started = time.monotonic()
    while True:
        try:
            temps = probe()
        except Exception:
            return ThermalWindowResult(
                False, time.monotonic() - started, reason="Probe unavailable"
            )
        waited = time.monotonic() - started
        if max_wait_s and waited > max_wait_s:
            return ThermalWindowResult(
                False,
                waited,
                temps if isinstance(temps, dict) else {},
                "Thermal window not reached",
            )
        if not isinstance(temps, dict) or temps.get("error"):
            reason = temps.get("error") if isinstance(temps, dict) else None
            return ThermalWindowResult(False, waited, reason=str(reason or "Invalid probe"))
        values = [temps.get(side) for side in ("right", "left")]
        if all(finite_number(v) for v in values) and max(values) <= start_max_temp_c:
            return ThermalWindowResult(True, waited, temps, "Both hands in window")
        if waited >= max_wait_s:
            return ThermalWindowResult(False, waited, temps, "Thermal window not reached")
        time.sleep(min(poll_s, max_wait_s - waited))
