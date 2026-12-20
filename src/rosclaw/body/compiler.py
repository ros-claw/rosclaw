"""Effective Body Compiler — merges Physical DNA + instance state + calibration + maintenance."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rosclaw.body.safety import SafetyInvariantEngine, apply_safety_overrides
from rosclaw.body.schema import (
    BodyYaml,
    CalibrationYaml,
    EffectiveBody,
    EurdfProfile,
    MaintenanceEvent,
    merge_prohibitions,
)


class EffectiveBodyCompiler:
    """Compile an Effective Body Model from all body-definition sources."""

    def compile(
        self,
        eurdf: EurdfProfile,
        body: BodyYaml,
        calibration: CalibrationYaml | None = None,
        maintenance_events: list[MaintenanceEvent] | None = None,
        runtime: dict[str, Any] | None = None,
        previous: EffectiveBody | None = None,
        calibration_checksum: str | None = None,
    ) -> EffectiveBody:
        """Compile effective body according to dependency priority."""
        calibration = calibration or CalibrationYaml()
        maintenance_events = maintenance_events or []
        runtime = runtime or {}
        body = replace(
            body,
            forbidden_capabilities=merge_prohibitions(
                eurdf.forbidden_capabilities, body.forbidden_capabilities
            ),
        )

        body_id = body.body_instance.get("id") or f"body-{eurdf.profile_id}-default"
        eurdf_uri = (
            body.model_ref.get("eurdf_uri")
            or f"rosclaw://eurdf/{eurdf.profile_id}@{eurdf.profile_version}"
        )

        # 1. Start with e-URDF structural model
        joints = _index_by_name(eurdf.joints, "name")
        sensors = _index_by_name(eurdf.sensors, "name")
        actuators = _index_by_name(eurdf.actuators, "name")

        # 2. Merge instance component state
        installed = body.installed_components
        sensors = _merge_component_status(sensors, installed.get("sensors", {}))
        actuators = _merge_component_status(actuators, installed.get("actuators", {}))

        # 3. Merge calibration (numerical offsets only — no topology changes)
        if calibration.joint_offsets:
            for j_name, offset_data in calibration.joint_offsets.items():
                if j_name in joints:
                    joints[j_name]["calibration"] = offset_data
        for key, entries in (
            ("extrinsics", calibration.sensor_extrinsics),
            ("intrinsics", calibration.sensor_intrinsics),
        ):
            for s_name, values in entries.items():
                if s_name in sensors:
                    sensors[s_name][key] = copy.deepcopy(values)

        # 4. Apply safety overrides (only tighten)
        safety = apply_safety_overrides(eurdf.safety, body.safety_overrides)

        # 5. Derive capabilities from e-URDF hints + instance state + prohibitions + safety invariants
        capabilities = self._derive_capabilities(
            eurdf, body, maintenance_events, calibration, sensors, actuators
        )

        # 6. Apply maintenance-derived constraints
        for event in maintenance_events:
            if event.type in ("incident", "safety") and event.severity in ("warning", "critical"):
                for affect in event.affects:
                    if affect in actuators:
                        actuators[affect]["status"] = "unavailable"
                    if affect in sensors:
                        sensors[affect]["status"] = "unavailable"

        # 7. Runtime availability overlay
        for s_name, sensor in sensors.items():
            if s_name in runtime:
                sensor["runtime"] = runtime[s_name]

        # Build source trace
        source_trace = {
            "eurdf": "refs/eurdf.profile.yaml",
            "body": "body.yaml",
            "calibration": "calibration.yaml",
            "calibration_status": calibration.overall_status(),
            "maintenance": "maintenance.log",
        }
        if digest := eurdf.metadata.get("bundle_sha256"):
            source_trace["bundle_sha256"] = digest
        if checksum := body.model_ref.get("profile_checksum"):
            source_trace["profile_checksum"] = checksum
        if calibration_checksum:
            source_trace["calibration_checksum"] = calibration_checksum

        # Generation: increment from previous effective body if present.
        generation = self._next_generation(body, source_trace, previous)

        effective = EffectiveBody(
            body_instance_id=body_id,
            eurdf_uri=eurdf_uri,
            effective_body_hash="",  # computed below
            compiled_at=_utc_now(),
            schema_version="rosclaw.effective_body.v1",
            generation=generation,
            frames=copy.deepcopy(eurdf.frames),
            identity=copy.deepcopy(eurdf.identity),
            joints=joints,
            sensors=sensors,
            actuators=actuators,
            capabilities=capabilities,
            forbidden_capabilities=body.forbidden_capabilities or [],
            safety=safety,
            provider_interfaces=copy.deepcopy(eurdf.provider_interfaces),
            sandbox=copy.deepcopy(eurdf.sandbox),
            source_trace=source_trace,
            known_faults=self._derive_known_faults(body, maintenance_events),
            known_successes=body.known_successes or [],
            known_failures=body.known_failures or [],
        )
        effective.runtime_state = (
            copy.deepcopy(runtime) if runtime else copy.deepcopy(body.runtime_state)
        )
        effective.effective_body_hash = effective.compute_hash()
        return effective

    def _derive_capabilities(
        self,
        eurdf: EurdfProfile,
        body: BodyYaml,
        maintenance_events: list[MaintenanceEvent] | None,
        calibration: CalibrationYaml,
        sensors: dict[str, dict[str, Any]],
        actuators: dict[str, dict[str, Any]],
    ) -> dict[str, list[str]]:
        """Derive enabled/degraded/blocked capabilities."""
        enabled: set[str] = set()
        degraded: set[str] = set()
        blocked: set[str] = set()

        # Start from e-URDF capability hints
        for cap_list in eurdf.capability_hints.values():
            enabled.update(cap_list)

        # Instance-level explicit capability state
        body_caps = body.capabilities
        enabled.update(body_caps.get("enabled", []))
        degraded.update(body_caps.get("degraded", []))
        blocked.update(body_caps.get("disabled", []))

        # Prohibited capabilities become blocked
        for prohibited in body.prohibited_capabilities:
            cap = prohibited.get("capability")
            if cap:
                blocked.add(cap)
                enabled.discard(cap)
                degraded.discard(cap)

        # Read resolved inventory, including explicit removals.
        sensor_status = {name: data["status"] for name, data in sensors.items()}
        if (
            sensor_status.get("head_rgb_camera") == "unavailable"
            or sensor_status.get("head_camera") == "unavailable"
        ):
            blocked.add("visual_navigation")
            blocked.add("scan_workspace")
            enabled.discard("visual_navigation")
            enabled.discard("scan_workspace")

        # Actuator availability can block capabilities
        actuator_status = {name: data["status"] for name, data in actuators.items()}
        if (
            actuator_status.get("right_arm_actuator_group") == "unavailable"
            or actuator_status.get("right_arm") == "unavailable"
        ):
            blocked.add("dual_arm_coordination")
            enabled.discard("dual_arm_coordination")

        # Maintenance events may degrade/block
        for event in maintenance_events or []:
            if event.type == "incident" and event.severity in ("warning", "critical"):
                for affect in event.affects:
                    if "arm" in affect:
                        degraded.add("reach")
                    if "camera" in affect or "vision" in affect:
                        blocked.add("visual_navigation")
                        enabled.discard("visual_navigation")

        # Calibration status can degrade precision skills and dexterous gestures
        if calibration.overall_status() not in ("valid", "validated"):
            if "precision_grasp" in enabled:
                degraded.add("precision_grasp")
            for cap in list(enabled):
                if "gesture" in cap.lower():
                    degraded.add(cap)
                    enabled.discard(cap)

        # Experimental / real-robot-blocked assets keep read-only / perception
        # capabilities enabled; only motion/actuation capabilities are degraded
        # to simulation-only.
        real_allowed = eurdf.safety.get("environment", {}).get("real_robot_execution_allowed", True)
        policies = eurdf.safety.get("capability_policies")
        if not real_allowed or policies is not None:
            read_only_caps = {
                "get_state",
                "read_state",
                "list_joints",
                "report_faults",
                # Generic sensor/perception capabilities remain enabled for
                # perception-only bodies (e.g. RealSense cameras).
                "rgb_camera",
                "depth_camera",
                "stereo_infrared",
                "imu",
                "lidar",
                "microphone",
            }
            for cap in list(enabled):
                if cap.lower() in read_only_caps:
                    continue
                if (
                    real_allowed
                    and policies.get(cap, {}).get("real_robot_execution_allowed") is True
                ):
                    continue
                degraded.add(cap)
                enabled.discard(cap)

        # Mandatory invariants must also cover capabilities previously downgraded.
        base = {
            "enabled": sorted((enabled | degraded) - blocked),
            "degraded": sorted(degraded - blocked),
            "disabled": sorted(blocked),
        }
        mods = SafetyInvariantEngine().apply(body, maintenance_events, calibration, base)
        blocked.update(mods["disabled"])
        degraded.update(mods["degraded"])
        return {
            "enabled": sorted(enabled - blocked - degraded),
            "degraded": sorted(degraded - blocked),
            "blocked": sorted(blocked),
        }

    def _next_generation(
        self,
        body: BodyYaml,
        source_trace: dict[str, Any],
        previous: EffectiveBody | None,
    ) -> int:
        """Increment generation whenever source inputs change."""
        prior = previous.generation if previous else 0
        return prior + 1

    def _derive_known_faults(
        self,
        body: BodyYaml,
        maintenance_events: list[MaintenanceEvent] | None,
    ) -> list[dict[str, Any]]:
        """Derive known faults from body state plus maintenance incidents.

        Later resolution/repair events close matching fault IDs.
        """
        faults: dict[str, dict[str, Any]] = {}
        if body.known_faults:
            raw = body.known_faults.get("faults", body.known_faults)
            if isinstance(raw, list):
                for fault in raw:
                    fid = fault.get("id") or f"fault-{_utc_now()}"
                    faults[fid] = dict(fault, id=fid)

        for event in maintenance_events or []:
            if event.type in ("incident", "fault", "safety") and event.severity in (
                "warning",
                "critical",
                "high",
            ):
                fault_id = event.result.get("fault_id") or event.event_id or f"fault-{_utc_now()}"
                faults[fault_id] = {
                    "id": fault_id,
                    "component": event.component
                    or (event.affects[0] if event.affects else "unknown"),
                    "severity": event.severity,
                    "status": "open" if event.type in ("incident", "fault") else "resolved",
                    "summary": event.summary or event.message,
                    "time": event.time or event.ts,
                }
            if event.type in ("repair", "resolution") and event.result.get("fault_id"):
                fault_id = event.result["fault_id"]
                if fault_id in faults:
                    faults[fault_id]["status"] = "resolved"
                    if event.summary:
                        faults[fault_id]["summary"] = (
                            f"{faults[fault_id].get('summary', '')} → resolved: {event.summary}"
                        )

        return list(faults.values())


def _index_by_name(items: list[dict[str, Any]], key: str = "name") -> dict[str, dict[str, Any]]:
    """Convert a list of dicts into a name-indexed dict, preserving mutable copies."""
    result: dict[str, dict[str, Any]] = {}
    for item in items:
        name = item.get(key)
        if name:
            result[name] = copy.deepcopy(item)
    return result


def component_defaults(component: dict[str, Any]) -> dict[str, Any]:
    """Inventory reflects model defaults. Optional hardware needs an installation record."""
    optional = component.get("optional") or (component.get("parameters") or {}).get("optional")
    installed = component.get("installed", not optional) is True
    return {
        "installed": installed,
        "status": component.get("status", "available") if installed else "unavailable",
    }


def _merge_component_status(
    eurdf_components: dict[str, dict[str, Any]],
    instance_components: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Overlay instance installation/availability status onto e-URDF components."""
    # _index_by_name already isolated these records from the model.
    for name, component in eurdf_components.items():
        data = instance_components.get(name, {})
        if not isinstance(data, dict):
            data = {"status": str(data)}
        component.update(component_defaults(component))
        component["installed"] = data.get("installed", component["installed"]) is True
        component["status"] = (
            data.get("status", component["status"]) if component["installed"] else "unavailable"
        )
        if "provider_ref" in data:
            component["provider_ref"] = data["provider_ref"]
        # Older workspaces can contain both names. Retain faults until explicitly resolved.
        for alias in component.get("status_aliases", []):
            if alias in eurdf_components or alias not in instance_components:
                continue
            record = instance_components[alias]
            if not isinstance(record, dict):
                record = {"status": str(record)}
            if record.get("installed", True) is not True:
                component["installed"] = False
                component["status"] = "unavailable"
            elif record.get("status", "available") != "available":
                component["status"] = "unavailable"
    return eurdf_components


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def compute_checksum(path: Path | bytes) -> str:
    """Allow readers to hash and decode the same snapshot."""
    if isinstance(path, bytes):
        return f"sha256:{hashlib.sha256(path).hexdigest()}"
    with path.open("rb") as stream:
        return f"sha256:{hashlib.file_digest(stream, 'sha256').hexdigest()}"


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
