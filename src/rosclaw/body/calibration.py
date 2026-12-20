"""Validate Body calibration against a specific model before it can be used."""

from __future__ import annotations

import json

import yaml

from rosclaw.body.registry import BodyRegistryError
from rosclaw.body.schema import BodyYaml, CalibrationYaml, EurdfProfile
from rosclaw.utils.yaml import load_unique_yaml


def decode_calibration(
    raw: bytes, body: BodyYaml, model: EurdfProfile, *, importing: bool = False
) -> tuple[CalibrationYaml, bytes]:
    """Bind a new import to the selected model. Never rebind an existing calibration."""
    try:
        data = load_unique_yaml(raw)
    except (ValueError, yaml.YAMLError) as exc:
        raise BodyRegistryError("Invalid calibration YAML") from exc
    if not isinstance(data, dict):
        raise BodyRegistryError("Expected a calibration mapping")
    if importing:
        data.setdefault("model_ref", body.model_ref["eurdf_uri"])
        raw = yaml.safe_dump(data, sort_keys=False, allow_unicode=True).encode()
    cal = CalibrationYaml.from_dict(data)
    if cal.schema != "rosclaw.calibration.v1" or cal.schema_version != cal.schema:
        raise BodyRegistryError("Unsupported calibration schema")
    if cal.body_instance_id != body.body_instance.get("id") or cal.model_ref != body.model_ref.get(
        "eurdf_uri"
    ):
        raise BodyRegistryError("Calibration belongs to another body or e-URDF version")
    if not isinstance(cal.validation, dict) or not isinstance(cal.validity, dict):
        raise BodyRegistryError("Malformed calibration validation")
    old, new = cal.validation.get("status"), cal.validity.get("overall_status")
    if old is not None and new is not None and old != new:
        raise BodyRegistryError("Conflicting calibration status")
    for key, entries, components in (
        ("joint_offsets", cal.joint_offsets, model.joints),
        ("sensor_extrinsics", cal.sensor_extrinsics, model.sensors),
        ("sensor_intrinsics", cal.sensor_intrinsics, model.sensors),
    ):
        if not isinstance(entries, dict) or set(entries) - {c["name"] for c in components}:
            raise BodyRegistryError(f"Invalid calibration or unknown component in {key}")
        try:
            json.dumps(entries, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise BodyRegistryError(f"Invalid calibration values in {key}") from exc
    return cal, raw
