"""Validate a body action mapping against safety and compatibility rules."""

from __future__ import annotations

import math
from typing import Any

from rosclaw.body.action_mapping.schema import ActionMapping, MappedAction, MappingCompatibility


def validate_action_mapping(mapping: ActionMapping) -> dict[str, Any]:
    """Return a validation report for an action mapping.

    The report is meant for preflight checks: it is conservative and blocks
    anything that is not ``exact`` or ``convertible`` unless ``allow_partial``
    is enabled.
    """
    blocked = mapping.is_blocked()
    status = "blocked" if blocked else "ok"
    if mapping.compatibility == MappingCompatibility.EXACT:
        status = "ok"
    elif mapping.compatibility == MappingCompatibility.CONVERTIBLE:
        status = "ok_with_conversion"
    elif mapping.compatibility == MappingCompatibility.PARTIAL:
        status = "blocked" if not mapping.allow_partial else "partial"
    elif (
        mapping.compatibility == MappingCompatibility.INCOMPATIBLE
        or mapping.compatibility == MappingCompatibility.UNKNOWN
    ):
        status = "blocked"

    joint_issues = [
        {
            "policy_name": j.policy_name,
            "body_name": j.body_name,
            "compatible": j.compatible,
            "reason": j.reason,
        }
        for j in mapping.joints
        if not j.compatible or j.policy_index < 0
    ]

    return {
        "status": status,
        "blocked": blocked,
        "compatibility": mapping.compatibility.value,
        "allow_partial": mapping.allow_partial,
        "joint_count": len(mapping.joints),
        "matched_joints": sum(1 for j in mapping.joints if j.policy_index >= 0),
        "block_reasons": list(mapping.block_reasons),
        "warnings": list(mapping.warnings),
        "joint_issues": joint_issues,
    }


def validate_mapped_action(
    mapped: MappedAction,
    *,
    joint_limits: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Check mapped dimensions, finite joint values, and optional limits."""
    issues: list[str] = []
    if mapped.blocked:
        if isinstance(mapped.block_reasons, (list, tuple)):
            issues.extend(str(reason) for reason in mapped.block_reasons)
        else:
            issues.append("Malformed block reasons")

    values = mapped.body_action_values
    names = mapped.body_joint_names
    if not isinstance(values, (list, tuple)):
        issues.append("Invalid layout at $.body_action_values: expected a flat sequence")
        values = []
    if not isinstance(names, (list, tuple)):
        issues.append("Invalid layout at $.body_joint_names: expected a sequence")
        names = []
    dim = len(names)
    chunks = 1 if mapped.chunk_size is None else mapped.chunk_size
    valid_chunks = type(chunks) is int and chunks > 0
    if not valid_chunks:
        issues.append("Invalid layout at $.chunk_size: expected a positive integer or null")
    empty_blocked = mapped.blocked and not values and not names
    valid_names = (
        bool(names)
        and all(isinstance(name, str) and name.strip() for name in names)
        and len(set(names)) == dim
    )
    if not valid_names and not empty_blocked:
        issues.append("Invalid layout at $.body_joint_names: expected nonempty unique joint names")
    valid_size = valid_chunks and len(values) == dim * chunks
    if not valid_size:
        issues.append(
            f"Invalid layout at $.body_action_values: {len(values)} values for "
            f"{dim} joints and chunk_size={mapped.chunk_size}"
        )

    limits_by_joint: dict[str, dict[str, float]] = {}
    if joint_limits is not None and not isinstance(joint_limits, dict):
        issues.append("Invalid layout at $.joint_limits: expected an object")
    elif joint_limits and valid_names and valid_size:
        for name in names:
            limits = joint_limits.get(name, {})
            path = f"$.joint_limits.{name}"
            if not isinstance(limits, dict):
                issues.append(f"Invalid limits at {path}: expected an object")
                continue
            valid_bounds = {}
            for key in ("lower", "upper"):
                bound = limits.get(key)
                if bound is None:
                    continue
                if not _finite_scalar(bound):
                    issues.append(f"Invalid limit at {path}.{key}: expected a finite number")
                else:
                    valid_bounds[key] = bound
            if valid_bounds.get("lower", -math.inf) > valid_bounds.get("upper", math.inf):
                issues.append(f"Invalid limits at {path}: lower exceeds upper")
                continue
            limits_by_joint[name] = valid_bounds

    for index, value in enumerate(values):
        if not _finite_scalar(value):
            location = f", joint {names[index % dim]}, chunk {index // dim}" if dim else ""
            issues.append(
                f"Invalid value at index {index} ($.body_action_values[{index}]{location}): {value}"
            )
            continue
        if not limits_by_joint:
            continue
        name = names[index % dim]
        limits = limits_by_joint.get(name, {})
        lower = limits.get("lower")
        upper = limits.get("upper")
        if lower is not None and value < lower:
            issues.append(f"Joint {name} chunk {index // dim} below lower limit: {value} < {lower}")
        if upper is not None and value > upper:
            issues.append(f"Joint {name} chunk {index // dim} above upper limit: {value} > {upper}")

    return {
        "blocked": mapped.blocked or bool(issues),
        "compatibility": mapped.compatibility.value,
        "issues": issues,
        "warnings": mapped.warnings,
    }


def _finite_scalar(value: Any) -> bool:
    try:
        return not isinstance(value, bool) and math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False
