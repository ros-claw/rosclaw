"""Validators for body update-state and schema."""

from __future__ import annotations

from typing import Any

from rosclaw.body.safety import finite_number
from rosclaw.body.schema import EffectiveBody


def component_path(body: EffectiveBody, name: str, group: str | None = None) -> str:
    matches = [
        f"installed_components.{category}.{component}"
        for category, records in (("sensors", body.sensors), ("actuators", body.actuators))
        if group in (None, category)
        for component, spec in records.items()
        if name == component or name in spec.get("status_aliases", [])
    ]
    if not name or "." in name or len(matches) != 1:
        raise ValueError(f"Unknown or ambiguous component: {name}")
    return matches[0]


def edit_path(body: EffectiveBody, key: str, value: Any) -> str:
    """Validate mutable CLI leaves. Identity, approval and calibration have separate owners."""
    parts = key.split(".")
    if len(parts) < 2 or not all(p and p == p.strip() for p in parts):
        raise ValueError(f"Invalid update path: {key}")
    if parts[0] == "runtime_state":
        if type(value) is float and not finite_number(value):
            raise ValueError(f"Invalid runtime value: {key}")
        if parts[1] == "online" and (len(parts) != 2 or not isinstance(value, bool)):
            raise ValueError("runtime_state.online requires a boolean")
        if parts[1] == "battery_percent" and (
            len(parts) != 2 or not finite_number(value) or not 0 <= value <= 100
        ):
            raise ValueError("runtime_state.battery_percent requires a percentage")
        return key
    if parts[0] == "safety_overrides":
        return key
    if parts[0] == "installed_components" and len(parts) == 4:
        path = component_path(body, parts[2], parts[1])
        if parts[3] == "installed" and type(value) is bool:
            return f"{path}.installed"
        if parts[3] == "status" and value in ("available", "unavailable", "unknown", "degraded"):
            return f"{path}.status"
        raise ValueError(f"Invalid component field or value: {key}")
    raise ValueError(f"Protected or unknown body field: {key}")


def capability_patch(
    current: dict[str, Any], changes: dict[str, str], declared: set[str]
) -> dict[str, Any]:
    """Move each capability to exactly one state and preserve unrelated restrictions."""
    groups = ("enabled", "disabled", "degraded")
    for name, state in changes.items():
        if not name or state not in groups or name not in declared:
            raise ValueError(f"Unknown capability or state: {name}")
    result = current.copy()
    for group in groups:
        ids = set(current.get(group, []))
        result[group] = sorted(
            (ids - changes.keys()) | {k for k, v in changes.items() if v == group}
        )
    return result


def parse_set_expression(expr: str) -> tuple[str, Any]:
    """Parse --set key=value into (key, value)."""
    if "=" not in expr:
        raise ValueError(f"Invalid --set expression (expected key=value): {expr}")
    key, value = expr.split("=", 1)
    key = key.strip()
    value = _coerce_value(value.strip())
    return key, value


def _coerce_value(value: str) -> Any:
    """Best-effort type coercion for CLI strings."""
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered == "null" or lowered == "none":
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def apply_nested_update(data: dict[str, Any], path: str, value: Any) -> None:
    """Set data[path] = value, creating intermediate dicts."""
    parts = path.split(".")
    current = data
    for part in parts[:-1]:
        if part in current and not isinstance(current[part], dict):
            raise ValueError(f"Cannot replace scalar in {path}")
        if part not in current:
            current[part] = {}
        current = current[part]
    current[parts[-1]] = value
