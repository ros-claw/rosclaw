"""Evaluate supplied observations without contacting any device or database."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .contracts import BLOCKED_PHYSICAL_PERCEPTION_UNAVAILABLE, EvoRpsConfig

CameraProbe = Callable[[], dict[str, Any]]
SerialProbe = Callable[[], dict[str, Any]]
StoreProbe = Callable[[], dict[str, Any]]


@dataclass
class PreflightReport:
    ok: bool
    blocked: list[str] = field(default_factory=list)
    probes: dict[str, Any] = field(default_factory=dict)
    dev_mode: bool = False
    checked_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "blocked": self.blocked,
            "probes": self.probes,
            "dev_mode": self.dev_mode,
            "checked_at": self.checked_at,
        }


def run_preflight(
    config: EvoRpsConfig,
    *,
    camera_probe: CameraProbe | None = None,
    serial_probe: SerialProbe | None = None,
    store_probe: StoreProbe | None = None,
    dev_allow_mock: bool = False,
) -> PreflightReport:
    """Classify explicit inputs. Only a caller's literal True requests a dev report."""
    blocked = config.validate()
    probes: dict[str, Any] = {}
    dev_mode = dev_allow_mock is True
    for name, probe, reason in (
        ("camera", camera_probe, BLOCKED_PHYSICAL_PERCEPTION_UNAVAILABLE),
        ("serial", serial_probe, "BLOCKED: RH56_SERIAL_UNAVAILABLE"),
        ("seekdb", store_probe, "BLOCKED: SEEKDB_UNAVAILABLE"),
    ):
        try:
            result = probe() if probe else None
        except Exception:
            result = None
        data = dict(result) if isinstance(result, dict) else {"available": False}
        probes[name] = data
        available = data.get("available") is True and all(
            data.get(key, False) is False for key in ("mock_used", "fixture", "dev_mode")
        )
        if name == "camera":
            devices = data.get("devices")
            available = (
                available
                and isinstance(devices, list)
                and any(
                    isinstance(item, dict)
                    and isinstance(item.get("serial"), str)
                    and item["serial"].strip()
                    for item in devices
                )
            )
        elif name == "serial":
            ports = data.get("ports")
            available = (
                available
                and isinstance(ports, list)
                and all(isinstance(p, str) and p.strip() for p in ports)
                and len(set(ports)) >= 2
            )
        if not available:
            if name == "camera" and dev_mode:
                data["mock_used"] = True
            else:
                blocked.append(reason)
    if config.allow_mock_camera:
        blocked.append("contract violation: allow_mock_camera=true is forbidden")
    if config.allow_fixture_execution:
        blocked.append("contract violation: allow_fixture_execution=true is forbidden")
    return PreflightReport(ok=not blocked, blocked=blocked, probes=probes, dev_mode=dev_mode)
