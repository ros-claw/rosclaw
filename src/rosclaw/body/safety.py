"""Safety invariant engine — derive capability modifications from safety rules."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable
from typing import Any, TypeGuard

from rosclaw.body.registry import BodyRegistryError
from rosclaw.body.schema import BodyYaml, CalibrationYaml, MaintenanceEvent

_FAULT_LEVELS = ("low", "medium", "warning", "high", "critical")
FAULT_EVENTS = ("incident", "safety", "fault", "repair", "resolution")


def _identity(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise BodyRegistryError("Expected a non-empty Body fault or component ID")
    return value


def project_faults(body: BodyYaml, events: Iterable[MaintenanceEvent]) -> list[dict[str, Any]]:
    """Apply the journal in append order. Policy faults belong to the Body definition."""
    faults: dict[str, dict[str, Any]] = {}
    if not isinstance(body.known_faults, dict):
        raise BodyRegistryError("Invalid Body fault declarations")
    policy = body.known_faults.get("faults", [])
    if not isinstance(policy, list) or (body.known_faults and "faults" not in body.known_faults):
        raise BodyRegistryError("Expected known_faults.faults in body.yaml")
    for item in policy:
        if not isinstance(item, dict):
            raise BodyRegistryError("Invalid Body fault")
        key = _identity(item.get("id"))
        if "component" in item:
            _identity(item["component"])
        for field in ("affects", "disables", "degrades"):
            if not isinstance(item.get(field, []), list):
                raise BodyRegistryError(f"Invalid {field} for Body fault")
            for name in item.get(field, []):
                _identity(name)
        if (
            key in faults
            or item.get("severity") not in _FAULT_LEVELS
            or item.get("status", "open") not in ("open", "resolved")
        ):
            raise BodyRegistryError("Invalid or duplicate fault declaration in body.yaml")
        faults[key] = {"status": "open", **item}
    fixed = set(faults)
    seen: set[str] = set()
    for event in events:
        if event.type not in FAULT_EVENTS:
            continue
        if not all(isinstance(v, dict) for v in (event.before, event.after, event.result)):
            raise BodyRegistryError("Invalid maintenance result")
        if _identity(event.event_id) in seen:
            raise BodyRegistryError("Duplicate fault event ID")
        seen.add(event.event_id)
        if event.type == "repair" and "fault_id" not in event.result:
            if "fault_id" in event.before:
                raise BodyRegistryError("Missing fault resolution result")
            continue
        if event.type in ("incident", "safety") and event.severity == "info":
            if "fault_id" in event.result:
                raise BodyRegistryError("Fault requires severity")
            continue
        if event.body_instance_id != body.body_instance.get("id"):
            raise BodyRegistryError("Fault or resolution belongs to another Body")
        if event.type in ("repair", "resolution"):
            key = _identity(event.result.get("fault_id"))
            fault = faults.get(key)
            if (
                key in fixed
                or fault is None
                or fault["status"] != "open"
                or event.result.get("status") != "resolved"
                or event.before.get("fault_id", key) != key
                or event.before.get("status", "fault") not in ("fault", "open")
                or event.after.get("status", "ok") not in ("ok", "resolved")
                or event.after.get("fault_id", key) != key
                or event.component != fault["component"]
            ):
                raise BodyRegistryError(
                    "Resolution must match one open maintenance fault and its component"
                )
            fault["status"] = "resolved"
            fault["resolved_by"] = event.event_id
            if event.summary:
                fault["summary"] += f" → resolved: {event.summary}"
            continue
        key = _identity(event.result.get("fault_id", event.event_id))
        if (
            key in faults
            or event.severity not in _FAULT_LEVELS
            or event.result.get("status", "open") != "open"
            or event.after.get("fault_id", key) != key
            or event.after.get("severity", event.severity) != event.severity
            or event.after.get("status", "fault") not in ("fault", "open")
        ):
            raise BodyRegistryError("Invalid or duplicate maintenance fault")
        if not isinstance(event.affects, list):
            raise BodyRegistryError("Invalid affected component list")
        for name in event.affects:
            _identity(name)
        component = _identity(event.component or (event.affects[0] if event.affects else "unknown"))
        faults[key] = {
            "id": key,
            "component": component,
            "severity": event.severity,
            "affects": list(dict.fromkeys([component, *event.affects])),
            "status": "open",
            "summary": event.summary or event.message,
            "time": event.time or event.ts,
            "event_id": event.event_id,
        }
    return list(faults.values())


class SafetyInvariantEngine:
    """Apply mandatory safety invariants to capability derivation.

    These invariants are *additional* safety gates on top of explicit
    user configuration. They only restrict capabilities, never expand them.
    """

    def apply(
        self,
        body: BodyYaml,
        maintenance_events: list[MaintenanceEvent] | None,
        calibration: CalibrationYaml | None,
        base_capabilities: dict[str, list[str]] | None = None,
    ) -> dict[str, Any]:
        """Return capability modifications derived from safety invariants.

        Returns a dict with keys:
          - disabled: set[str]  capabilities that must be blocked
          - degraded: set[str]  capabilities that must be degraded
          - warnings: list[str] human-readable invariant messages
        """
        return self._apply(
            body, project_faults(body, maintenance_events or []), calibration, base_capabilities
        )

    def _apply(
        self,
        body: BodyYaml,
        faults: list[dict[str, Any]],
        calibration: CalibrationYaml | None,
        base_capabilities: dict[str, list[str]] | None,
    ) -> dict[str, Any]:
        calibration = calibration or CalibrationYaml()
        caps = base_capabilities or {"enabled": [], "degraded": [], "disabled": []}
        degraded = set(caps.get("degraded", []))
        enabled = set(caps.get("enabled", [])) | degraded
        disabled = set(caps.get("disabled", []))
        warnings: list[str] = []

        # Invariant 1: high/critical risk capabilities must require sandbox validation.
        high_critical_capabilities = self._high_critical_capabilities(body)
        for cap in high_critical_capabilities:
            if cap in enabled and not self._has_sandbox_requirement(body, cap):
                degraded.add(cap)
                warnings.append(
                    f"Invariant: capability '{cap}' is high/critical risk but lacks "
                    "sandbox_required; degraded until validation policy is added."
                )

        # Invariant 2: critical forbidden capabilities must block real-robot execution
        # and be removed from the enabled set.
        for forbidden in body.forbidden_capabilities or []:
            sev = forbidden.get("severity", "critical")
            cap_id = forbidden.get("id") or forbidden.get("capability")
            if not cap_id:
                continue
            enforcement = forbidden.get("enforcement", {})
            if sev == "critical":
                if not enforcement.get("real_robot_block", False):
                    warnings.append(
                        f"Invariant: forbidden capability '{cap_id}' is critical but "
                        "real_robot_block is not enforced; this is a configuration error."
                    )
                # Always enforce blocking for critical forbidden capabilities.
                disabled.add(cap_id)
                enabled.discard(cap_id)
                degraded.discard(cap_id)
                warnings.append(f"Invariant: critical forbidden capability '{cap_id}' is disabled.")

        # Invariant 3: open critical fault degrades/blocks safety-sensitive capabilities.
        open_critical_faults = [
            f
            for f in faults
            if f.get("status") == "open" and f.get("severity") in ("high", "critical")
        ]
        if open_critical_faults:
            safety_caps = self._safety_sensitive_capabilities(body) | high_critical_capabilities
            for cap in safety_caps:
                if cap in enabled:
                    disabled.add(cap)
                    enabled.discard(cap)
            for fault in open_critical_faults:
                for cap in fault.get("disables", []) or []:
                    disabled.add(cap)
                    enabled.discard(cap)
                for cap in fault.get("degrades", []) or []:
                    degraded.add(cap)
            warnings.append(
                f"Invariant: {len(open_critical_faults)} open critical fault(s) detected; "
                "safety-sensitive capabilities disabled until resolved."
            )

        # Invariant 4: missing/invalid calibration degrades dependent precision capabilities.
        cal_status = calibration.overall_status()
        if cal_status not in ("valid", "validated"):
            for cap in self._calibration_dependent_capabilities():
                if cap in enabled:
                    degraded.add(cap)
            warnings.append(
                f"Invariant: calibration status is '{cal_status}'; precision capabilities degraded."
            )

        return {
            "disabled": sorted(disabled),
            "degraded": sorted(degraded - disabled),
            "warnings": warnings,
        }

    def _high_critical_capabilities(self, body: BodyYaml) -> set[str]:
        """Collect capabilities marked high/critical risk in body or forbidden list."""
        high_critical: set[str] = set()
        for cap in body.capabilities.get("enabled", []):
            if isinstance(cap, dict) and cap.get("risk_level") in ("high", "critical"):
                high_critical.add(str(cap.get("id") or cap.get("name") or ""))
            elif isinstance(cap, str) and any(
                kw in cap.lower()
                for kw in ("run", "jump", "climb", "throw", "lift", "force", "fast")
            ):
                # Heuristic: certain capability names imply high risk
                high_critical.add(cap)
        for item in body.forbidden_capabilities or []:
            cap = item.get("id") or item.get("capability")
            if cap and item.get("severity") == "critical":
                high_critical.add(cap)
        return high_critical

    def _has_sandbox_requirement(self, body: BodyYaml, cap_id: str) -> bool:
        """Check whether capability explicitly requires sandbox validation."""
        for cap in body.capabilities.get("enabled", []):
            cid = (cap.get("id") or cap.get("name")) if isinstance(cap, dict) else cap
            if cid == cap_id and isinstance(cap, dict):
                validation = cap.get("validation", {})
                if validation.get("sandbox_required", False):
                    return True
        # Default: assume sandbox is required if agent_policy enforces it globally.
        return bool(body.agent_policy.get("physical_execution_requires_sandbox", True))

    def _safety_sensitive_capabilities(self, body: BodyYaml) -> set[str]:
        """Return capabilities that are safety-sensitive when critical faults are open."""
        # Explicit list from body policy
        explicit = set(body.agent_policy.get("safety_sensitive_capabilities", []))
        # Heuristic fallback
        heuristic = {
            "walk",
            "run",
            "jump",
            "climb_stairs",
            "balance",
            "locomotion",
            "navigate_to",
            "navigate_to_pose",
            "limo.navigate_to_pose",
            "limo.set_initial_pose",
            "limo_navigate_to_pose",
            "limo_set_initial_pose",
            "dual_arm_coordination",
            "reach",
            "manipulate",
            "grasp",
            "precision_grasp",
        }
        return explicit | heuristic

    def _calibration_dependent_capabilities(self) -> set[str]:
        """Capabilities that should be degraded when calibration is not valid."""
        return {
            "precision_grasp",
            "visual_navigation",
            "scan_workspace",
            "force_guided_manipulation",
            "hand_eye_coordination",
            "ok_gesture",
            "countdown_gesture",
        }


def finite_number(value: Any) -> TypeGuard[float | int]:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _tighten(target: dict[str, Any], patch: dict[str, Any], path: str) -> None:
    """Only named bounds have a defined ordering. Other policy fields are immutable."""
    if not isinstance(patch, dict):
        raise ValueError(f"{path} must be a mapping")
    for key, value in patch.items():
        label = f"{path}.{key}"
        if path == "safety" and key == "source":
            continue
        if not isinstance(key, str) or not key or "." in key:
            raise ValueError(f"Invalid safety key: {label}")
        current = target.get(key)
        if isinstance(current, dict):
            _tighten(current, value, label)
            continue
        if not finite_number(value):
            raise ValueError(f"{label} requires a finite numeric bound")
        if label == "safety.max_base_speed_mps" and key not in target:
            if value < 0:
                raise ValueError(f"{label} cannot be negative")
            target[key] = value
            continue
        if not finite_number(current):
            raise ValueError(f"Unknown or protected safety field: {label}")

        if key in ("lower", "upper") and (
            path.startswith("safety.joint_soft_limits.")
            or path.startswith("safety.safety_limits.position_limits.")
        ):
            valid = value >= current if key == "lower" else value <= current
        elif label == "safety.environment.ambient_temp_min":
            valid = value >= current
        elif label == "safety.environment.ambient_temp_max":
            valid = value <= current
        elif label == "safety.collision_detection.threshold_distance":
            valid = value >= current
        elif (
            path == "safety.safety_limits.velocity_limits"
            or label in ("safety.max_base_speed_mps", "safety.interaction.speed_slider_max")
            or (
                key.startswith("max_")
                and path
                in (
                    "safety.safety_limits.power_limits",
                    "safety.safety_limits.force_limits",
                    "safety.safety_limits.motion",
                    "safety.flight_envelope",
                    "safety.pfl",
                )
            )
        ):
            valid = 0 <= value <= current
        else:
            raise ValueError(f"No defined tightening rule for {label}")
        if not valid:
            raise ValueError(f"{label} would relax or invalidate the current bound")
        target[key] = value

    for low, high in (("lower", "upper"), ("ambient_temp_min", "ambient_temp_max")):
        if low in target and high in target and target[low] > target[high]:
            raise ValueError(f"Inverted safety interval at {path}.{low}/{high}")


def apply_safety_overrides(model: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Compile the effective bounds, including the legacy scalar base speed field."""
    result = copy.deepcopy(model)
    limits = result.get("safety_limits", {}).get("velocity_limits", {})
    if "linear_x" in limits:
        speed = limits["linear_x"]
        base = result.get("max_base_speed_mps", speed)
        if not finite_number(speed) or not finite_number(base) or min(speed, base) < 0:
            raise ValueError("Invalid safety velocity limit linear_x")
        limits["linear_x"] = result["max_base_speed_mps"] = min(speed, base)
    _tighten(result, overrides, "safety")
    if "linear_x" in limits:
        limits["linear_x"] = result["max_base_speed_mps"] = min(
            limits["linear_x"], result["max_base_speed_mps"]
        )
    return result
