"""BodyResolver — unified API for reading body state."""

from __future__ import annotations

import contextlib
import json
from datetime import UTC
from pathlib import Path
from typing import Any

import yaml

from rosclaw.body.calibration import decode_calibration
from rosclaw.body.compatibility import SkillCompatibilityChecker, SkillCompatibilityStore
from rosclaw.body.compiler import EffectiveBodyCompiler, compute_checksum
from rosclaw.body.diff import BodyDiffer
from rosclaw.body.notes import MaintenanceLog
from rosclaw.body.patch_validator import apply_nested_update, capability_patch
from rosclaw.body.references import RosclawURI, eurdf_uri, matches_profile, profile_key
from rosclaw.body.registry import BodyRegistryError, BodyRegistryManager
from rosclaw.body.renderer import EmbodimentRenderer
from rosclaw.body.safety import apply_safety_overrides
from rosclaw.body.schema import (
    BodyYaml,
    CalibrationYaml,
    EffectiveBody,
    EurdfProfile,
    MaintenanceEvent,
    SkillCompatibilityReport,
    SkillManifest,
    _utc_now,
)
from rosclaw.firstboot.workspace import get_rosclaw_home
from rosclaw.utils.files import atomic_write_bytes
from rosclaw.utils.yaml import load_unique_yaml


class BodyResolver:
    """Resolve rosclaw://body/... URIs and load effective body state."""

    def __init__(
        self,
        workspace: Path | None = None,
        body_id: str | None = None,
        *,
        _staging_dir: Path | None = None,
    ):
        self.workspace = workspace or get_rosclaw_home()
        self.registry_manager = BodyRegistryManager(self.workspace)
        self._staging = _staging_dir is not None
        if _staging_dir is None:
            self.body_id, self.body_dir, self.is_legacy_single_body = self._resolve_body(body_id)
        else:
            self.body_id, self.body_dir, self.is_legacy_single_body = (
                body_id or "default",
                _staging_dir,
                False,
            )
        self.compiler = EffectiveBodyCompiler()
        self.differ = BodyDiffer()
        self.renderer = EmbodimentRenderer()

    def _resolve_body(self, body_id: str | None) -> tuple[str, Path, bool]:
        """Resolve body_id and body_dir from registry, legacy layout, or defaults."""
        registry = self.registry_manager.load()
        has_registry = self.registry_manager.registry_path.exists()
        has_legacy = (self.workspace / "body").exists() and (
            self.workspace / "body" / "body.yaml"
        ).exists()

        if body_id:
            normalized = body_id.strip().lower()
            entry = registry.bodies.get(normalized)
            if entry is None:
                # Fallback: legacy single-body workspace whose body.yaml id matches.
                if has_legacy and not has_registry:
                    body_yaml_path = self.workspace / "body" / "body.yaml"
                    try:
                        body_data = load_unique_yaml(body_yaml_path.read_text(encoding="utf-8"))
                        legacy_id = (
                            (body_data.get("body_instance", {}).get("id") or "").strip().lower()
                        )
                        if legacy_id == normalized:
                            return body_id, self.workspace / "body", True
                    except Exception:
                        pass
                raise BodyRegistryError(f"Body not found: {body_id}")
            if entry.path == "body":
                return entry.body_id, self.workspace / "body", not has_registry
            return entry.body_id, self.workspace / entry.path, False

        if has_registry and registry.bodies:
            current_id = self.registry_manager.get_current_body_id()
            entry = registry.bodies[current_id]
            if entry.path == "body":
                return entry.body_id, self.workspace / "body", False
            return entry.body_id, self.workspace / entry.path, False

        # Legacy single-body workspace or empty default.
        return "default", self.workspace / "body", has_legacy or not has_registry

    @classmethod
    def list_workspace_bodies(cls, workspace: Path) -> list[Any]:
        """Return registry entries for bodies in the workspace."""
        manager = BodyRegistryManager(workspace)
        return manager.list_bodies()

    @property
    def body_yaml_path(self) -> Path:
        return self.body_dir / "body.yaml"

    @property
    def calibration_yaml_path(self) -> Path:
        return self.body_dir / "calibration.yaml"

    @property
    def maintenance_log_path(self) -> Path:
        return self.body_dir / "maintenance.log"

    @property
    def effective_body_path(self) -> Path:
        return self.body_dir / "refs" / "effective_body.json"

    @property
    def eurdf_profile_path(self) -> Path:
        return self.body_dir / "refs" / "eurdf.profile.yaml"

    @property
    def eurdf_lock_path(self) -> Path:
        return self.body_dir / "refs" / "eurdf.lock"

    @property
    def skill_compatibility_path(self) -> Path:
        return self.body_dir / "skill_compatibility.yaml"

    @property
    def embodiment_md_path(self) -> Path:
        return self.body_dir / "EMBODIMENT.md"

    @property
    def body_md_path(self) -> Path:
        return self.body_dir / "BODY.md"

    @property
    def snapshots_dir(self) -> Path:
        return self.body_dir / "snapshots"

    @property
    def generated_dir(self) -> Path:
        return self.body_dir / "refs" / "generated"

    def ensure_body_dir(self) -> None:
        self.body_dir.mkdir(parents=True, exist_ok=True)
        (self.body_dir / "refs").mkdir(exist_ok=True)
        self.snapshots_dir.mkdir(exist_ok=True)
        self.generated_dir.mkdir(exist_ok=True)

    def is_linked(self) -> bool:
        return self.body_yaml_path.exists()

    def resolve(self, uri: str) -> Any:
        """Resolve a rosclaw:// URI to a loaded object."""
        parsed = RosclawURI(uri)
        if parsed.resource_type == "body":
            if parsed.version is not None:
                raise ValueError("Body instance URIs are unversioned")
            target = self
            if parsed.path not in ("current", self.body_id):
                try:
                    target = BodyResolver(self.workspace, parsed.path)
                except BodyRegistryError as exc:
                    raise ValueError(str(exc)) from exc
            if parsed.qualifier == "effective":
                return target.get_effective_body()
            if parsed.qualifier == "calibration":
                return target.get_calibration()
            if parsed.qualifier == "maintenance":
                return target.get_maintenance_events()
            if parsed.qualifier == "capabilities":
                return target.get_effective_body().capabilities
            if parsed.qualifier:
                raise ValueError(f"Unsupported body URI qualifier: {parsed.qualifier}")
            return target.get_current_body_yaml()
        if parsed.resource_type == "eurdf":
            model = self.get_current_eurdf_profile()
            if not matches_profile(parsed, model.profile_id, model.profile_version):
                raise ValueError("Requested e-URDF does not match the bound model")
            return model
        raise ValueError(f"Unsupported rosclaw URI resource type: {parsed.resource_type}")

    def get_current_body_yaml(self) -> BodyYaml:
        if (
            self.body_yaml_path.is_symlink()
            or self.body_dir.is_symlink()
            or self.body_dir.parent.is_symlink()
        ):
            raise BodyRegistryError("Linked Body paths are not supported")
        if not self.body_yaml_path.exists():
            raise BodyNotLinkedError("No body linked. Run: rosclaw body link-eurdf <profile_id>")
        try:
            data = load_unique_yaml(self.body_yaml_path.read_bytes())
            if not isinstance(data, dict) or not isinstance(data.get("body_instance"), dict):
                raise BodyRegistryError("Missing Body identity in body.yaml")
            return BodyYaml.from_dict(data)
        except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
            raise BodyRegistryError("Cannot read body.yaml") from exc

    def get_current_eurdf_profile(self) -> EurdfProfile:
        return self._bound_profile(self.get_current_body_yaml())

    def _bound_profile(self, body: BodyYaml) -> EurdfProfile:
        """Match the local snapshot to both pins. Never replace it from a live catalog."""
        model, lock_path = self.eurdf_profile_path, self.eurdf_lock_path
        if model.parent.is_symlink() or any(
            p.is_symlink() or not p.is_file() for p in (model, lock_path)
        ):
            raise BodyRegistryError("Missing or linked e-URDF snapshot or lock in refs/")
        try:
            ref = body.model_ref
            lock = load_unique_yaml(lock_path.read_bytes())
            raw = model.read_bytes()
            checksum = compute_checksum(raw)
            if (
                lock["checksum"] != checksum
                or ref.get("profile_checksum", ref.get("checksum")) != checksum
            ):
                raise BodyRegistryError("e-URDF checksum mismatch between snapshot, lock and Body")
            profile = EurdfProfile.from_dict(load_unique_yaml(raw))
            profile_id = ref.get("profile_id", body.body_instance["robot_model"])
            version = profile.profile_version
            uri = eurdf_uri(profile_id, version)
            if (
                lock["schema_version"] != "rosclaw.eurdf_lock.v1"
                or profile.schema_version != "eurdf.profile.v1"
                or not version
                or not profile_id
                or profile_key(profile.profile_id) != profile_key(profile_id)
                or lock["profile_id"] != profile_key(profile_id)
                or lock["profile_version"] != version
                or lock["uri"] != uri
                or ref["eurdf_uri"] != uri
                or body.body_instance["robot_model"] != profile_id
                or lock.get("bundle_sha256") != profile.metadata.get("bundle_sha256")
            ):
                raise BodyRegistryError("e-URDF model, bundle or version mismatch")
            if lock.get("source") in (
                "observed_navigation_SIM_fixture",
                "pinned_vendor_simulation",
            ):
                if (
                    ref != {"checksum": checksum, "eurdf_uri": uri}
                    or body.metadata.get("evidence_domain") != "SIMULATION"
                    or profile.safety.get("environment", {}).get("real_robot_execution_allowed")
                    is not False
                    or body.agent_policy.get("direct_real_robot_execution_allowed") is not False
                ):
                    raise BodyRegistryError("Invalid simulation model reference")
            elif (
                ref["profile_id"] != profile_id
                or ref["profile_version"] != version
                or ref["lock_file"] != "refs/eurdf.lock"
                or ref["profile_checksum"] != checksum
                or (lock.get("source") == "zoo") != bool(profile.metadata.get("bundle_sha256"))
            ):
                raise BodyRegistryError("Invalid pinned e-URDF reference")
            if not self._staging and self.registry_manager.registry_path.exists():
                entry = self.registry_manager.get_body(self.body_id)
                if (
                    entry is None
                    or entry.profile_id != profile_id
                    or (
                        entry.path != "body"
                        and (
                            entry.body_id != body.body_instance["id"]
                            or entry.profile_version != version
                            or entry.path != f"bodies/{self.body_id}"
                        )
                    )
                ):
                    raise BodyRegistryError("Body registry disagrees with pinned instance")
            return profile
        except (AttributeError, KeyError, TypeError, ValueError, OSError, yaml.YAMLError) as exc:
            raise BodyRegistryError("Cannot read pinned e-URDF reference") from exc

    def get_calibration(self) -> CalibrationYaml:
        body = self.get_current_body_yaml()
        return self._read_calibration(body, self._bound_profile(body))[0]

    def _read_calibration(
        self, body: BodyYaml, profile: EurdfProfile
    ) -> tuple[CalibrationYaml, str | None]:
        path = self.calibration_yaml_path
        if path.is_symlink() or not path.is_file():
            raise BodyRegistryError("Missing or linked calibration file")
        raw = path.read_bytes()
        if "profile_checksum" not in body.model_ref:
            # The closed simulation fixture has an empty calibration contract.
            empty = CalibrationYaml()
            if load_unique_yaml(raw) != empty.to_dict():
                raise BodyRegistryError("Unexpected simulation calibration")
            return empty, None
        calibration, _ = decode_calibration(raw, body, profile)
        return calibration, compute_checksum(raw)

    def update_calibration(self, source: Path) -> MaintenanceEvent:
        """Validate and compile the candidate before publishing the file and its journal entry."""
        with self.registry_manager.publication():
            body = self.get_current_body_yaml()
            model = self._bound_profile(body)
            if not body.model_ref.get("profile_checksum"):
                raise BodyRegistryError("Cannot edit the calibration of a simulation fixture")
            target, snapshot = self.calibration_yaml_path, self.effective_body_path
            if any(p.is_symlink() for p in (target, snapshot, self.maintenance_log_path)):
                raise BodyRegistryError("Linked calibration, snapshot or maintenance log")
            candidate, raw = decode_calibration(source.read_bytes(), body, model, importing=True)
            digest = compute_checksum(raw)
            effective = self._compile_effective_body(body, calibration=(candidate, digest))
            before = target.read_bytes() if target.is_file() else None
            cached = snapshot.read_bytes() if snapshot.is_file() else None
            atomic_write_bytes(target, raw)
            try:
                self._save_effective_body(effective)
                return MaintenanceLog(self.maintenance_log_path).write_calibration_event(
                    body_instance_id=effective.body_instance_id,
                    summary=f"Calibration updated from {source.name}",
                    before={"checksum": compute_checksum(before) if before is not None else None},
                    after={
                        "checksum": digest,
                        "source": str(source),
                        "body_hash": effective.effective_body_hash,
                    },
                )
            except BaseException:
                for path, old in ((target, before), (snapshot, cached)):
                    if old is not None:
                        atomic_write_bytes(path, old)
                    else:
                        path.unlink(missing_ok=True)
                raise

    def get_maintenance_events(self, *, body: BodyYaml | None = None) -> list[MaintenanceEvent]:
        events = MaintenanceLog(self.maintenance_log_path).read_events(limit=0, strict=True)
        if body is None and self.is_linked():
            body = self.get_current_body_yaml()
        if body is not None:
            if body.maintenance.get("log_file") and not events:
                raise BodyRegistryError("Missing or empty Body maintenance.log")
            if any(e.body_instance_id != body.body_instance.get("id") for e in events):
                raise BodyRegistryError("Maintenance log belongs to another Body")
        return events

    def get_effective_body(self, recompile_if_stale: bool = True) -> EffectiveBody:
        if not recompile_if_stale and self.effective_body_path.exists():
            if (
                self.effective_body_path.is_symlink()
                or self.effective_body_path.parent.is_symlink()
            ):
                raise BodyRegistryError("Linked compiled Body snapshot")
            body = self.get_current_body_yaml()
            try:
                cached = EffectiveBody.from_dict(json.loads(self.effective_body_path.read_bytes()))
            except (OSError, AttributeError, TypeError, ValueError) as exc:
                raise BodyRegistryError("Unreadable compiled Body snapshot") from exc
            if (
                cached.body_instance_id != body.body_instance.get("id")
                or cached.compute_hash() != cached.effective_body_hash
            ):
                if not body.model_ref:
                    raise ValueError("compiled Body hash mismatch")
                raise BodyRegistryError("compiled Body hash mismatch")
            # Standalone compiled fixtures carry no model reference. Pinned
            # workspaces must also match the currently installed inputs.
            pinned = (
                body.model_ref
                or "profile_checksum" in cached.source_trace
                or self.eurdf_lock_path.exists()
                or self.eurdf_profile_path.exists()
            )
            if (
                pinned
                and self._compile_effective_body(body).effective_body_hash
                != cached.effective_body_hash
            ):
                raise BodyRegistryError("Stale compiled Body snapshot. Run rosclaw body render.")
            return cached
        return self._compile_effective_body()

    def resolve_definition(self) -> tuple[BodyYaml, EffectiveBody]:
        """Bind metadata and compiled state to one read of the instance definition."""
        body = self.get_current_body_yaml()
        return body, self._compile_effective_body(body)

    def _compile_effective_body(
        self,
        body: BodyYaml | None = None,
        *,
        calibration: tuple[CalibrationYaml, str | None] | None = None,
    ) -> EffectiveBody:
        """Evaluate the current inputs without modifying the installed body."""
        body = body or self.get_current_body_yaml()
        eurdf = self._bound_profile(body)
        cal, checksum = calibration or self._read_calibration(body, eurdf)
        maintenance = self.get_maintenance_events(body=body)
        previous = None
        if self.effective_body_path.is_symlink():
            raise BodyRegistryError("Linked compiled Body snapshot")
        if self.effective_body_path.is_file():
            try:
                with open(self.effective_body_path, encoding="utf-8") as f:
                    previous = EffectiveBody.from_dict(json.load(f))
            except (OSError, AttributeError, TypeError, ValueError):
                previous = None
        return self.compiler.compile(
            eurdf, body, cal, maintenance, previous=previous, calibration_checksum=checksum
        )

    def recompile_effective_body(self) -> EffectiveBody:
        """Explicit refresh persists the derived model for later offline reads."""
        effective = self._compile_effective_body()
        self._save_effective_body(effective)
        return effective

    def _save_effective_body(self, effective: EffectiveBody) -> None:
        atomic_write_bytes(
            self.effective_body_path,
            json.dumps(effective.to_dict(), indent=2, default=str).encode(),
        )

    def get_effective_body_hash(self) -> str:
        return self.get_effective_body().effective_body_hash

    def get_skill_compatibility(
        self, effective: EffectiveBody | None = None
    ) -> SkillCompatibilityReport:
        effective = effective or self.get_effective_body()
        report = SkillCompatibilityStore(self.skill_compatibility_path).load()
        if (
            report.body_instance_id != effective.body_instance_id
            or report.effective_body_hash != effective.effective_body_hash
        ):
            return SkillCompatibilityReport(
                body_instance_id=effective.body_instance_id,
                effective_body_hash=effective.effective_body_hash,
            )
        return report

    def has_sensor(self, sensor_id: str) -> bool:
        sensor = self.get_sensor(sensor_id)
        return bool(sensor and sensor.get("installed", True) is True)

    def get_sensor(self, sensor_id: str) -> dict[str, Any] | None:
        return self.get_effective_body().sensors.get(sensor_id)

    def get_provider_ref(self, component_id: str) -> str | None:
        components = self.get_current_body_yaml().installed_components
        for category in ("sensors", "actuators"):
            data = components.get(category, {}).get(component_id)
            if isinstance(data, dict):
                return data.get("provider_ref")
        return None

    def check_skill_compatibility(
        self,
        skill_id: str,
        skill_version: str | None = None,
        skill_manifest_path: Path | None = None,
    ) -> Any:
        """Check a single skill against the current effective body."""
        from rosclaw.body.compatibility import SkillCompatibilityChecker

        body = self.get_effective_body()
        manifest: SkillManifest | None
        if skill_manifest_path:
            manifest = SkillManifest.from_yaml(skill_manifest_path)
        else:
            manifest = self.load_skill_manifest(skill_id, skill_version)
        if (
            manifest is None
            or manifest.skill_id != skill_id
            or (skill_version is not None and manifest.skill_version != skill_version)
        ):
            from rosclaw.body.schema import SkillCompatibilityResult

            return SkillCompatibilityResult(
                skill_id=skill_id,
                skill_version=skill_version or "1.0.0",
                status="unknown",
                reason="Skill manifest not found or mismatched identity",
            )
        return SkillCompatibilityChecker().check_one(manifest, body)

    def load_skill_manifest(
        self, skill_id: str, skill_version: str | None = None
    ) -> SkillManifest | None:
        """Locate skill manifest in workspace skills/ or builtin paths."""
        if not all(part not in ("", ".", "..") for part in skill_id.split("/")) or "\\" in skill_id:
            return None
        candidates = [
            self.workspace / "skills" / f"{skill_id}.skill.yaml",
            self.workspace / "skills" / skill_id / "skill.yaml",
            self.workspace / "skills" / f"{skill_id}.yaml",
        ]
        for path in candidates:
            if path.exists() or path.is_symlink():
                return SkillManifest.from_yaml(path)
        # Builtin skill manifests shipped with rosclaw.
        builtin_dir = Path(__file__).parent.parent / "skill" / "builtins" / skill_id
        builtin_manifest = builtin_dir / "skill.yaml"
        if builtin_manifest.exists():
            return SkillManifest.from_yaml(builtin_manifest)
        return None

    def check_artifact_paths(self) -> None:
        """Check every derived output before the first write or human notes read."""
        for path in (self.body_dir, self.generated_dir.parent, self.generated_dir):
            if path.is_symlink() or (path.exists() and not path.is_dir()):
                raise BodyRegistryError("Invalid Body artifact directory")
        for path in (
            self.effective_body_path,
            self.skill_compatibility_path,
            self.embodiment_md_path,
            self.body_md_path,
            self.generated_dir / "body.summary.json",
            self.generated_dir / "embodiment.agent.json",
            self.generated_dir / "safety.summary.json",
        ):
            if path.is_symlink() or (
                path.exists() and (not path.is_file() or path.stat().st_nlink != 1)
            ):
                raise BodyRegistryError(f"Review linked or invalid Body artifact {path.name}")

    def refresh_all_artifacts(
        self,
        skill_manifests: list[Path] | None = None,
        reason: str = "",
        no_body_alias: bool = False,
        affected_only: set[str] | None = None,
        skip_skill_check: bool = False,
    ) -> tuple[EffectiveBody, SkillCompatibilityReport]:
        """Recompile effective body, run skill checks, render EMBODIMENT.md."""
        self.check_artifact_paths()
        effective = self.recompile_effective_body()
        body = self.get_current_body_yaml()
        calibration = self.get_calibration()
        maintenance = self.get_maintenance_events(body=body)

        # Skill compatibility check
        checker = SkillCompatibilityChecker()
        if skip_skill_check:
            manifests = []
        elif skill_manifests:
            manifests = [SkillManifest.from_yaml(p) for p in skill_manifests]
        else:
            manifests = self._discover_skill_manifests()
        if affected_only:
            existing = SkillCompatibilityStore(self.skill_compatibility_path).load()
            report = checker.check_incremental(existing, manifests, effective, affected_only)
        else:
            report = checker.check_all(manifests, effective)
        store = SkillCompatibilityStore(self.skill_compatibility_path)
        store.save(report)

        # Render agent view artifacts through the dedicated Agent View layer.
        from rosclaw.body.agent_view import BodyAgentViewRenderer

        agent_renderer = BodyAgentViewRenderer(resolver=self)
        agent_renderer.render_all(
            effective=effective,
            body=body,
            calibration=calibration,
            maintenance=maintenance,
            report=report,
            reason=reason,
        )

        return effective, report

    def write_generated_summaries(
        self,
        effective: EffectiveBody,
        body: BodyYaml,
        calibration: CalibrationYaml,
        report: SkillCompatibilityReport,
        maintenance: list[MaintenanceEvent],
    ) -> None:
        """Write machine-readable summary files to generated/."""
        from rosclaw.body.summaries import BodySummaryGenerator

        BodySummaryGenerator(resolver=self).generate_all(
            effective, body, calibration, report, maintenance
        )

    def check_all_skills(self) -> SkillCompatibilityReport:
        """Inspect the current body without overwriting any generated artifacts."""
        return SkillCompatibilityChecker().check_all(
            self._discover_skill_manifests(), self.get_effective_body()
        )

    def _discover_skill_manifests(self) -> list[SkillManifest]:
        skills_dir = self.workspace / "skills"
        manifests: list[SkillManifest] = []
        if skills_dir.exists():
            for path in skills_dir.rglob("*.skill.yaml"):
                with contextlib.suppress(Exception):
                    manifests.append(SkillManifest.from_yaml(path))
        # Always include builtin skill manifests shipped with rosclaw.
        builtin_dir = Path(__file__).parent.parent / "skill" / "builtins"
        if builtin_dir.exists():
            for path in builtin_dir.rglob("*/skill.yaml"):
                with contextlib.suppress(Exception):
                    manifests.append(SkillManifest.from_yaml(path))
        return manifests

    def update_body_yaml(
        self,
        patch: dict[str, Any],
        *,
        dry_run: bool = False,
        capability_changes: dict[str, str] | None = None,
        unset: tuple[str, ...] = (),
    ) -> BodyYaml:
        """Compile proposed state before atomically replacing the instance record."""
        if dry_run:
            return self._prepare_update(patch, capability_changes or {}, unset)
        with self.registry_manager.publication():
            new_body = self._prepare_update(patch, capability_changes or {}, unset)
            payload = yaml.safe_dump(new_body.to_dict(), sort_keys=False, allow_unicode=True)
            atomic_write_bytes(self.body_yaml_path, payload.encode())
            return new_body

    def _prepare_update(
        self,
        patch: dict[str, Any],
        capability_changes: dict[str, str],
        unset: tuple[str, ...],
    ) -> BodyYaml:
        body = self.get_current_body_yaml()
        data = body.to_dict()
        if len(set(unset)) != len(unset):
            raise ValueError("Duplicate unset field")
        for key in unset:
            section, _, field = key.partition(".")
            if (
                section != "runtime_state"
                or field not in body.runtime_state
                or any(k == key or k.startswith(key + ".") for k in patch)
            ):
                raise ValueError(f"Cannot unset {key}")
            data["runtime_state"].pop(field)
        if capability_changes:
            model = self.get_current_eurdf_profile()
            declared = {name for names in model.capability_hints.values() for name in names}
            declared.update(body.capabilities.get("enabled", []))
            data["capabilities"] = capability_patch(body.capabilities, capability_changes, declared)
        changes: dict[str, Any] = {}
        for key, value in patch.items():
            if key == "safety_overrides":
                raise ValueError("Update individual safety_overrides bounds")
            if key.startswith("safety_overrides."):
                if isinstance(value, dict):
                    raise ValueError("Update individual safety_overrides bounds")
                apply_nested_update(changes, key.partition(".")[2], value)
            apply_nested_update(data, key, value)
        if changes:
            apply_safety_overrides(self._compile_effective_body(body).safety, changes)
        # Update timestamps
        data.setdefault("body_instance", {})["updated_at"] = _utc_now()
        new_body = BodyYaml.from_dict(data)
        proposed = self._compile_effective_body(new_body)
        for name, state in capability_changes.items():
            if state != "disabled" and name not in proposed.capabilities[state]:
                raise ValueError(f"Effective restrictions prevent {state} for {name}")
        return new_body

    def create_snapshot(self, effective: EffectiveBody) -> Path:
        from datetime import datetime

        ts = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%S.%f")
        snap_path = self.snapshots_dir / f"body-{ts}.yaml"
        fingerprint_path = self.snapshots_dir / f"body-{ts}.fingerprint"
        with open(snap_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(effective.to_dict(), f, sort_keys=False, allow_unicode=True)
        fingerprint_path.write_text(effective.effective_body_hash, encoding="utf-8")
        return snap_path


class BodyNotLinkedError(RuntimeError):
    """Raised when body operations are requested before link-eurdf."""
