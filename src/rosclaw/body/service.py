"""Body instance lifecycle service.

Unifies `rosclaw body init`, `rosclaw body create`, and `rosclaw body link-eurdf`
so they all go through a single internal API.

The service is responsible for:
- resolving the target body directory (single-body legacy or multi-body registry)
- loading the e-URDF profile
- generating body.yaml, calibration.yaml, maintenance.log
- writing the e-URDF lock and normalized profile
- compiling the Effective Body and rendering EMBODIMENT.md / BODY.md / summaries
- updating the body registry when in registry mode

All CLI commands should delegate file generation here instead of reimplementing it.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import yaml

from rosclaw.body.compiler import component_defaults, compute_checksum
from rosclaw.body.notes import MaintenanceLog
from rosclaw.body.registry import BodyRegistryError, BodyRegistryManager
from rosclaw.body.resolver import BodyResolver
from rosclaw.body.schema import (
    BodyRegistryEntry,
    BodyYaml,
    CalibrationYaml,
    EurdfProfile,
    _utc_now,
)
from rosclaw.eurdf.registry import RobotRegistry
from rosclaw.eurdf.zoo_client import EurdfZooClient, EurdfZooClientError
from rosclaw.firstboot.workspace import get_rosclaw_home


@dataclass
class BodyCreateResult:
    """Result of a successful create_or_init call."""

    body_id: str
    profile_id: str
    profile_version: str
    workspace: Path
    body_dir: Path
    eurdf_uri: str
    checksum: str
    effective_body_hash: str | None
    created_files: list[Path]
    registry_entry: BodyRegistryEntry | None = None


def _default_installed_components(eurdf: EurdfProfile) -> dict[str, Any]:
    """Build default installed_components from e-URDF sensors/actuators."""
    sensors: dict[str, dict[str, Any]] = {}
    for sensor in eurdf.sensors:
        name = sensor.get("name")
        if name:
            sensors[name] = {
                **component_defaults(sensor),
                "provider_ref": None,
                "notes": [],
            }
    actuators: dict[str, dict[str, Any]] = {}
    for actuator in eurdf.actuators:
        name = actuator.get("name")
        if name:
            actuators[name] = {**component_defaults(actuator), "notes": []}
    return {"sensors": sensors, "actuators": actuators}


class BodyInstanceService:
    """Unified service for creating or re-initializing a body instance."""

    def __init__(
        self, workspace: Path | None = None, *, registry_manager: BodyRegistryManager | None = None
    ):
        if registry_manager and workspace and registry_manager.workspace != workspace:
            raise BodyRegistryError("Registry belongs to another workspace")
        self.registry_manager = registry_manager or BodyRegistryManager(
            workspace or get_rosclaw_home()
        )
        self.workspace = self.registry_manager.workspace

    def create_or_init(
        self,
        robot: str,
        profile: str | None = None,
        name: str | None = None,
        nickname: str | None = None,
        mode: Literal["single", "registry"] = "single",
        version: str = "latest",
        from_eurdf: Path | None = None,
        from_zoo: bool = False,
        zoo_path: Path | None = None,
        force: bool = False,
        update_registry: bool = False,
        switch_active: bool = False,
        render_agent_view: bool = True,
        tags: list[str] | None = None,
        source: str = "builtin",
        initialize: Callable[[BodyYaml], None] | None = None,
        publish_binding: Callable[[BodyCreateResult], AbstractContextManager[None]] | None = None,
    ) -> BodyCreateResult:
        """Create or re-initialize a body instance from an e-URDF profile.

        Args:
            robot: User-facing robot profile ID (e.g. ``unitree-g1`` or
                ``dexhands/inspire_hand/right``).
            profile: Optional alias override; ignored if ``robot`` is given.
            name: Body instance ID. Auto-generated if omitted.
            nickname: Human-readable nickname. Defaults to ``name``.
            mode: ``single`` for legacy/active body layout, ``registry`` for
                multi-body registry layout under ``bodies/<id>/``.
            version: Requested profile version. ``latest`` uses the resolved asset version.
            from_eurdf: Optional path to an external e-URDF file.
            from_zoo: If True, resolve ``robot`` as a manifest-driven zoo asset
                ID (e.g. ``dexhands/inspire_hand/right``).
            zoo_path: Optional explicit e-URDF-Zoo robots directory.
            force: Allow overwriting an existing body link.
            update_registry: Write the body into ``body_registry.yaml``.
            switch_active: Set the new body as the active body pointer.
            render_agent_view: Render EMBODIMENT.md and generated summaries.
            tags: Labels recorded on the registry entry.
            source: Provenance of the built-in profile. Zoo profiles record their origin.
            initialize: Fill device identity before compiling the staged Body.
            publish_binding: Publish a companion record under the same registry lock.

        Returns:
            ``BodyCreateResult`` with paths and hashes.

        Raises:
            BodyRegistryError: If the body already exists and ``force`` is False,
                or if the profile cannot be found.
        """
        robot = (robot or profile or "unknown").strip()
        use_zoo = from_zoo or "/" in robot
        profile_id = robot if use_zoo else RobotRegistry.canonical_id(robot)

        manager = self.registry_manager
        prefix = "" if mode == "registry" else "body-"
        body_id = manager._normalize_id(
            name if name is not None else f"{prefix}{profile_id.replace('/', '-')}-001"
        )
        manager._validate_id(body_id)
        if mode not in ("registry", "single"):
            raise BodyRegistryError(f"Invalid body mode: {mode}")

        # Load e-URDF profile.
        if from_eurdf is not None:
            raise NotImplementedError("External e-URDF file loading is not yet supported.")

        if use_zoo:
            try:
                normalized = EurdfZooClient(zoo_path=zoo_path).get_eurdf_profile(
                    profile_id, version=version
                )
            except EurdfZooClientError as exc:
                raise BodyRegistryError(str(exc)) from exc
            profile_source = "zoo"
        else:
            profile_obj = RobotRegistry().get(profile_id)
            if profile_obj is None:
                raise BodyRegistryError(f"e-URDF profile not found: {robot}")
            normalized = EurdfProfile.from_robot_complete_profile(profile_obj)
            if version not in ("latest", profile_obj.version, normalized.profile_version):
                raise BodyRegistryError(
                    f"Profile {profile_id} has version {profile_obj.version}, requested {version!r}"
                )
            profile_source = source

        profile_version = normalized.profile_version
        now = _utc_now()
        self.workspace.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.workspace, prefix=".init-") as temp:
            stage = Path(temp) / "body"
            resolver = BodyResolver(self.workspace, body_id, _staging_dir=stage)
            resolver.ensure_body_dir()
            result = self._write_instance(
                resolver,
                normalized,
                robot,
                profile_id,
                profile_version,
                profile_source,
                nickname or body_id,
                now,
                zoo_path,
                render_agent_view,
                initialize,
            )
            entry = BodyRegistryEntry(
                body_id=body_id,
                nickname=nickname or body_id,
                profile_id=robot,
                profile_version=profile_version,
                created_at=now,
                updated_at=now,
                path=f"bodies/{body_id}",
                source=profile_source,
                tags=list(tags or []),
            )
            body_dir = manager.publish_instance(
                stage,
                entry,
                multi=mode == "registry",
                update_registry=update_registry,
                switch_active=switch_active,
                force=force,
                binding=publish_binding(result) if publish_binding is not None else None,
            )
            return replace(
                result,
                body_dir=body_dir,
                registry_entry=entry
                if update_registry and body_dir == self.workspace / entry.path
                else None,
                created_files=[body_dir / path.relative_to(stage) for path in result.created_files],
            )

    def _write_instance(
        self,
        resolver: BodyResolver,
        normalized: EurdfProfile,
        robot: str,
        profile_id: str,
        profile_version: str,
        profile_source: str,
        nickname: str,
        now: str,
        zoo_path: Path | None,
        render_agent_view: bool,
        initialize: Callable[[BodyYaml], None] | None,
    ) -> BodyCreateResult:
        body_id = resolver.body_id
        # Write normalized profile reference.
        with open(resolver.eurdf_profile_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(normalized.to_dict(), f, sort_keys=False, allow_unicode=True)

        checksum = compute_checksum(resolver.eurdf_profile_path)
        eurdf_uri = f"rosclaw://eurdf/{robot or profile_id}@{profile_version}"

        # Write lock file.
        lock = {
            "schema_version": "rosclaw.eurdf_lock.v1",
            "profile_id": profile_id,
            "profile_version": profile_version,
            "uri": eurdf_uri,
            "source": profile_source,
            "zoo_source": profile_source == "zoo",
            "checksum": checksum,
            "locked_at": now,
        }
        if zoo_path is not None and profile_source == "zoo":
            lock["zoo_path"] = str(zoo_path)
        if profile_source == "zoo" and "bundle_sha256" in normalized.metadata:
            lock["bundle_sha256"] = normalized.metadata["bundle_sha256"]
        with open(resolver.eurdf_lock_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(lock, f, sort_keys=False, allow_unicode=True)

        # Write body.yaml.
        body_yaml = BodyYaml(
            body_instance={
                "id": body_id,
                "nickname": nickname or body_id,
                "robot_model": robot or profile_id,
                "serial_number": "UNKNOWN",
                "owner": "local",
                "deployment_site": "lab",
                "created_at": now,
                "updated_at": now,
            },
            model_ref={
                "eurdf_uri": eurdf_uri,
                "profile_id": robot or profile_id,
                "profile_version": profile_version,
                "profile_checksum": checksum,
                "lock_file": "refs/eurdf.lock",
            },
            calibration={
                "file": "calibration.yaml",
                "checksum": "sha256:uninitialized",
                "last_calibrated_at": None,
                "status": "factory_default",
            },
            maintenance={
                "log_file": "maintenance.log",
                "last_event_at": None,
                "safety_relevant_open_items": [],
            },
            installed_components=_default_installed_components(normalized),
            capabilities={"enabled": [], "disabled": [], "degraded": []},
            prohibited_capabilities=[],
            forbidden_capabilities=normalized.forbidden_capabilities or [],
            safety_overrides={},
            agent_policy={
                "physical_execution_requires_sandbox": True,
                "direct_real_robot_execution_allowed": False,
                "human_approval_required_for_high_risk": True,
            },
            metadata=normalized.metadata or {},
            runtime_state={
                "battery_percent": None,
                "last_seen_at": None,
                "health": "unknown",
                "online": False,
            },
            fingerprint={
                "effective_body_hash": None,
                "last_compiled_at": None,
                "last_skill_check_at": None,
            },
            compatibility_summary={
                "compatible_skills": 0,
                "degraded_skills": 0,
                "blocked_skills": 0,
                "unknown_skills": 0,
            },
        )
        if initialize is not None:
            initialize(body_yaml)
        with open(resolver.body_yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(body_yaml.to_dict(), f, sort_keys=False, allow_unicode=True)

        # Write calibration.yaml.
        calibration = CalibrationYaml(
            body_instance_id=body_id,
            model_ref=eurdf_uri,
            validation={
                "status": "factory_default",
                "last_validated_at": None,
                "errors": [],
                "warnings": [],
            },
        )
        with open(resolver.calibration_yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(calibration.to_dict(), f, sort_keys=False, allow_unicode=True)

        # Write initial maintenance log.
        MaintenanceLog(resolver.maintenance_log_path).write_init_event(body_id, eurdf_uri)

        # Compile effective body and render agent view.
        effective_body_hash: str | None = None
        created_files = [
            resolver.eurdf_profile_path,
            resolver.eurdf_lock_path,
            resolver.body_yaml_path,
            resolver.calibration_yaml_path,
            resolver.maintenance_log_path,
        ]

        if render_agent_view:
            try:
                effective, report = resolver.refresh_all_artifacts(reason="create_or_init")
                effective_body_hash = effective.effective_body_hash
            except Exception as exc:
                from rosclaw.body.agent_view import BodyAgentViewRenderer

                effective = resolver.recompile_effective_body()
                effective_body_hash = effective.effective_body_hash
                agent_renderer = BodyAgentViewRenderer(resolver=resolver)
                agent_renderer.render_all(
                    effective=effective,
                    reason=f"create_or_init fallback after {exc}",
                )

            resolver.create_snapshot(effective)

            created_files.extend(
                [
                    resolver.effective_body_path,
                    resolver.embodiment_md_path,
                    resolver.body_md_path,
                ]
            )
            if resolver.generated_dir.exists():
                created_files.extend(resolver.generated_dir.glob("*.json"))

        return BodyCreateResult(
            body_id=body_id,
            profile_id=profile_id,
            profile_version=profile_version,
            workspace=self.workspace,
            body_dir=resolver.body_dir,
            eurdf_uri=eurdf_uri,
            checksum=checksum,
            effective_body_hash=effective_body_hash,
            created_files=[Path(p) for p in created_files],
        )
