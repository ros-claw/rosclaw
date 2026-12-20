"""ROSClaw client for the new manifest-driven e-URDF-Zoo.

This client bridges the new ``e_urdf_zoo`` asset library (manifest-driven
bundles under ``robots/<category>/...``) with the existing ROSClaw runtime
that expects ``RobotCompleteProfile`` / ``EurdfProfile`` objects.

Resolution order:
1. Explicit local path passed by the caller.
2. ``~/.rosclaw/cache/e-urdf-zoo/<asset_id>/``
3. Project-root ``e-urdf-zoo`` checkout (or pip-installed package data).
"""

from __future__ import annotations

import hashlib
import re
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml
from filelock import FileLock

from rosclaw.body.schema import EurdfProfile
from rosclaw.firstboot.workspace import get_rosclaw_home
from rosclaw.runtime.eurdf_loader import (
    RobotBenchmarkProfile,
    RobotCapabilityProfile,
    RobotCompleteProfile,
    RobotEmbodimentProfile,
    RobotSafetyProfile,
    RobotSemanticProfile,
    RobotSimulationProfile,
)
from rosclaw.utils.files import atomic_write_bytes

try:
    from e_urdf_zoo import AssetLoader, AssetSummary, EmbodimentAsset
    from e_urdf_zoo.schemas import (
        CapabilitiesSchema,
        ChecksumsSchema,
        ManifestSchema,
        SafetySchema,
        SandboxSchema,
        SemanticSchema,
    )

    E_URDF_ZOO_AVAILABLE = True
except Exception:  # pragma: no cover - degraded gracefully
    E_URDF_ZOO_AVAILABLE = False
    AssetLoader = None  # type: ignore[misc,assignment]
    EmbodimentAsset = None  # type: ignore[misc,assignment]
    ManifestSchema = None  # type: ignore[misc,assignment]


@dataclass
class ResolvedAssetSource:
    """Where an asset was resolved from."""

    asset_id: str
    version: str
    path: Path
    source: str  # explicit, cache, project_root, package
    sha256: str
    files: dict[str, str] = field(default_factory=dict, repr=False)


class EurdfZooClientError(Exception):
    """Raised when a zoo client operation fails."""


_PROVENANCE = ".rosclaw_source.yaml"


def _asset_path(root: Path, asset_id: str) -> Path:
    if not isinstance(asset_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)*", asset_id
    ):
        raise EurdfZooClientError(f"Invalid asset ID {asset_id!r}")
    path = root
    for part in asset_id.split("/"):
        if (path / "manifest.yaml").exists() or (path / _PROVENANCE).exists():
            raise EurdfZooClientError("Asset directories cannot contain another bundle")
        path /= part
        if path.is_symlink():
            raise EurdfZooClientError(f"Linked Zoo path: {path}")
    return path


def _bundle_digest(root: Path) -> tuple[str, dict[str, str]]:
    """Hash regular files by relative name and content, excluding local provenance."""
    digest = hashlib.sha256()
    files = {}
    if root.is_symlink() or not root.is_dir():
        raise EurdfZooClientError(f"Expected a local asset directory at {root}")
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise EurdfZooClientError(f"Non-regular Zoo entry: {path}")
        if path.is_dir() or path == root / _PROVENANCE:
            continue
        if path.parent != root and path.name in ("manifest.yaml", _PROVENANCE):
            raise EurdfZooClientError(f"Nested asset: {path}")
        name = path.relative_to(root).as_posix()
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256")
        digest.update(name.encode() + b"\0" + sha.digest())
        files[name] = sha.hexdigest()
    return digest.hexdigest(), files


def _bundle(asset_id: str, path: Path, version: str, source: str) -> ResolvedAssetSource:
    digest, files = _bundle_digest(path)
    try:
        asset = EmbodimentAsset(asset_id, path)
        manifest = asset.manifest
        if manifest is None or manifest.asset.id != asset_id:
            raise EurdfZooClientError(f"Manifest identity does not match {asset_id}")
        if (
            manifest.schema_version != "e_urdf.asset.v1"
            or "schema_version" not in manifest.model_fields_set
            or "version" not in manifest.asset.model_fields_set
        ):
            raise EurdfZooClientError("Expected an explicitly versioned v1 asset")
        actual = manifest.asset.version
        if (
            not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._+-]*", actual)
            or actual == "latest"
            or version not in ("latest", actual)
        ):
            raise EurdfZooClientError(f"Asset {asset_id} is {actual!r}, requested {version!r}")
        for block in (manifest.model, manifest.semantics, manifest.license, manifest.checksums):
            for name, value in block.model_dump().items():
                if not value or not (
                    name.endswith(("_dir", "_file", "_urdf", "_mjcf", "_xml", "_path"))
                    or name in {"urdf", "mjcf", "xml", "file"}
                ):
                    continue
                if (
                    not isinstance(value, str)
                    or "\\" in value
                    or Path(value).is_absolute()
                    or ".." in Path(value).parts
                ):
                    raise EurdfZooClientError(f"Invalid bundle reference {name}")
        if manifest.license.import_blocking:
            raise EurdfZooClientError(f"License blocks import for {asset_id}")
        primary = manifest.model.primary_format
        if primary not in ("urdf", "xml", "mjcf") or not getattr(manifest.model, primary):
            raise EurdfZooClientError(f"Missing primary model for {asset_id}")
        if asset.sandbox is not None:
            for engine in asset.sandbox.engines.values():
                name = engine.model_path
                if name and (
                    Path(name).is_absolute()
                    or ".." in Path(name).parts
                    or "\\" in name
                    or (engine.supported and not (path / name).is_file())
                ):
                    raise EurdfZooClientError("Invalid sandbox model reference")
        if source == "cache":
            info = yaml.safe_load((path / _PROVENANCE).read_text(encoding="utf-8"))
            if not isinstance(info, dict) or (
                info.get("asset_id"),
                info.get("version"),
                info.get("sha256"),
            ) != (asset_id, actual, digest):
                raise EurdfZooClientError(f"Cache provenance mismatch for {asset_id}")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise EurdfZooClientError(f"Malformed asset or missing provenance at {path}") from exc
    return ResolvedAssetSource(asset_id, actual, path, source, digest, files)


def _check_inventory(resolved: ResolvedAssetSource, name: str) -> str:
    """Match inventory keys against the enumerated tree without opening arbitrary paths."""
    path = resolved.path / name
    if not path.exists():
        return "No publisher checksums. Only the local bundle digest is available."
    index = ChecksumsSchema.model_validate_json(path.read_bytes())
    if index.algorithm != "sha256" or index.schema_version != "e_urdf.checksums.v1":
        raise ValueError("Unsupported checksum format")
    expected = dict(index.files)
    actual = dict(resolved.files)
    del actual[name]
    # Some Zoo exporters hash a previous copy of the inventory. The outer
    # bundle digest still pins these bytes, including the self-reference.
    self_reference = expected.pop(name, None)
    if expected != actual:
        changed = sorted(k for k in expected.keys() | actual if expected.get(k) != actual.get(k))
        raise ValueError("Publisher checksum mismatch: " + ", ".join(changed[:12]))
    return "Excluded checksum self-reference" if self_reference is not None else ""


def _validate(resolved: ResolvedAssetSource) -> dict[str, Any]:
    # Use the Zoo validator unchanged, pinned to this directory even if
    # --source is an exported bundle with no category parents.
    class ResolvedLoader(AssetLoader):
        def load_asset(self, asset_id: str) -> EmbodimentAsset:
            return EmbodimentAsset(asset_id, resolved.path)

    loader = ResolvedLoader(zoo_path=resolved.path)
    report = loader.validate_asset(resolved.asset_id).to_dict()
    report["bundle_sha256"] = resolved.sha256
    asset = loader.load_asset(resolved.asset_id)
    manifest = asset.manifest

    def record(name: str, status: str, message: str = "") -> None:
        messages = []
        if message:
            level = "error" if status == "FAIL" else "warning"
            messages.append({"file": name, "level": level, "message": message, "path": name})
            report["messages"].extend(messages)
        report["results"][name] = {"status": status, "messages": messages}
        if status == "FAIL" or report["overall"] == "PASS":
            report["overall"] = status

    inventory = manifest.checksums.file
    try:
        if not inventory or inventory != Path(inventory).as_posix():
            raise ValueError("Invalid inventory name")
        if "checksums" in manifest.model_fields_set and inventory not in resolved.files:
            raise ValueError("Missing declared checksum inventory")
        warning = _check_inventory(resolved, inventory)
        record(inventory, "PASS_WITH_WARNINGS" if warning else "PASS", warning)
    except (ValueError, OSError, KeyError) as exc:
        record(inventory, "FAIL", str(exc))
    for section in ("safety", "capabilities"):
        name = getattr(manifest.semantics, section + "_file")
        if report["results"][section + ".yaml"]["status"] == "FAIL":
            continue
        try:
            policy = getattr(asset, section)
            if (
                policy.schema_version != f"e_urdf.{section}.v1"
                or "schema_version" not in policy.model_fields_set
            ):
                raise ValueError(f"Unsupported {section} schema")
            if section == "capabilities":
                ids = [c.id for c in policy.capabilities]
                if any(not key.strip() for key in ids) or len(set(ids)) != len(ids):
                    raise ValueError("Missing or duplicated capability ID")
        except (OSError, ValueError, yaml.YAMLError) as exc:
            record(name, "FAIL", str(exc))
    for fmt in ("urdf", "xml", "mjcf"):
        if not (name := getattr(manifest.model, fmt)):
            continue
        try:
            model = ET.parse(resolved.path / name).getroot()
            if fmt == "urdf" and (model.tag != "robot" or model.find("link") is None):
                raise ValueError("Expected a URDF robot with at least one link")
        except (OSError, ValueError, ET.ParseError) as exc:
            record(name, "FAIL", str(exc))
    return report


def _validated(resolved: ResolvedAssetSource) -> EmbodimentAsset:
    report = _validate(resolved)
    if report["overall"] not in ("PASS", "PASS_WITH_WARNINGS"):
        reason = next((m["message"] for m in report["messages"] if m["level"] == "error"), "")
        raise EurdfZooClientError(f"Invalid bundle {resolved.asset_id}: {reason}")
    return EmbodimentAsset(resolved.asset_id, resolved.path)


class EurdfZooClient:
    """Discover, resolve, pull, and convert manifest-driven e-URDF assets."""

    def __init__(
        self,
        zoo_path: Path | str | None = None,
        cache_dir: Path | str | None = None,
    ):
        if not E_URDF_ZOO_AVAILABLE:
            raise EurdfZooClientError(
                "e_urdf_zoo package is not available. Install e-urdf-zoo first."
            )

        self.zoo_path = Path(zoo_path) if zoo_path else None
        if cache_dir is None:
            cache_dir = get_rosclaw_home() / "cache" / "e-urdf-zoo"
        self.cache_dir = Path(cache_dir)
        self._loader: AssetLoader | None = None

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------
    def _get_loader(self, source_path: Path | None = None) -> AssetLoader:
        """Return an AssetLoader rooted at the requested or default path."""
        if source_path is not None:
            return AssetLoader(zoo_path=source_path)
        if self._loader is None:
            self._loader = AssetLoader(zoo_path=self.zoo_path if self.zoo_path else None)
        return self._loader

    def resolve(
        self,
        asset_id: str,
        version: str = "latest",
        source_path: Path | str | None = None,
    ) -> ResolvedAssetSource:
        """Resolve an asset ID to an existing directory.

        Resolution order:
        1. ``source_path`` if provided.
        2. ``~/.rosclaw/cache/e-urdf-zoo/<asset_id>/``
        3. Default zoo path (project-root or pip package).
        """
        cache_path = _asset_path(self.cache_dir, asset_id)
        if source_path is not None:
            return _bundle(asset_id, Path(source_path), version, "explicit")
        if self.cache_dir.is_symlink():
            raise EurdfZooClientError(f"Linked cache root: {self.cache_dir}")
        if cache_path.exists():
            return _bundle(asset_id, cache_path, version, "cache")
        source = "project_root" if self.zoo_path else "package"
        return _bundle(
            asset_id, _asset_path(self._get_loader().zoo_path, asset_id), version, source
        )

    def load(
        self,
        asset_id: str,
        version: str = "latest",
        source_path: Path | str | None = None,
    ) -> EmbodimentAsset:
        """Load a manifest asset bundle."""
        resolved = self.resolve(asset_id, version=version, source_path=source_path)
        return _validated(resolved)

    def list_assets(
        self,
        category: str | None = None,
        source_path: Path | str | None = None,
    ) -> list[AssetSummary]:
        """List available assets, optionally filtered by category."""
        loader = self._get_loader(source_path if source_path else self.zoo_path)
        return loader.list_assets(category=category)

    def search_assets(
        self,
        query: str,
        source_path: Path | str | None = None,
    ) -> list[AssetSummary]:
        """Search asset IDs, names, and categories."""
        loader = self._get_loader(source_path if source_path else self.zoo_path)
        return loader.search_assets(query)

    def validate(
        self,
        asset_id: str,
        version: str = "latest",
        source_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Validate a manifest asset bundle and return a serializable report."""
        resolved = self.resolve(asset_id, version=version, source_path=source_path)
        return _validate(resolved)

    def pull(
        self,
        asset_id: str,
        version: str = "latest",
        source_path: Path | str | None = None,
    ) -> Path:
        """Copy an asset bundle into the local cache.

        Returns the cached directory path.
        """
        resolved = self.resolve(asset_id, version=version, source_path=source_path)
        if resolved.source == "cache":
            _validated(resolved)
            return resolved.path
        root = self.cache_dir
        if root.is_symlink() or root.absolute().resolve().is_relative_to(resolved.path.resolve()):
            raise EurdfZooClientError(f"Invalid cache root: {root}")
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root, prefix=".pull-") as temp:
            staged = Path(temp) / "bundle"
            shutil.copytree(resolved.path, staged, symlinks=True)
            checked = _bundle(asset_id, staged, resolved.version, "staging")
            if checked.sha256 != resolved.sha256:
                raise EurdfZooClientError(f"Asset {asset_id} changed during copy")
            _validated(checked)
            info = {
                "asset_id": asset_id,
                "version": checked.version,
                "source": resolved.source,
                "source_path": str(resolved.path),
                "sha256": checked.sha256,
            }
            atomic_write_bytes(staged / _PROVENANCE, yaml.safe_dump(info, sort_keys=False).encode())
            with FileLock(str(root / ".publish.lock"), timeout=10):
                dest = _asset_path(root, asset_id)
                if dest.exists():
                    previous = _bundle(asset_id, dest, checked.version, "cache")
                    if previous.sha256 != checked.sha256:
                        raise EurdfZooClientError(f"Cached asset conflict: {asset_id}")
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    staged.rename(dest)
        return dest

    def cache_list(self) -> list[dict[str, Any]]:
        """Suppress staging, unverified copies and invalid entries."""
        if self.cache_dir.is_symlink():
            return []
        results: list[dict[str, Any]] = []
        for path in sorted(self.cache_dir.rglob(_PROVENANCE)):
            asset_id = path.parent.relative_to(self.cache_dir).as_posix()
            try:
                resolved = self.resolve(asset_id)
                asset = _validated(resolved)
                results.append(
                    {
                        "asset_id": asset_id,
                        "version": resolved.version,
                        "path": str(resolved.path),
                        "name": asset.name,
                    }
                )
            except (EurdfZooClientError, OSError):
                continue
        return results

    def get_profile(
        self,
        asset_id: str,
        version: str = "latest",
        source_path: Path | str | None = None,
    ) -> RobotCompleteProfile:
        """Convert a manifest asset to a ``RobotCompleteProfile``."""
        resolved = self.resolve(asset_id, version=version, source_path=source_path)
        asset = _validated(resolved)
        manifest = asset.manifest
        semantic = asset.semantic
        sandbox = asset.sandbox

        embodiment = self._build_embodiment(asset, manifest)
        embodiment.metadata["bundle_sha256"] = resolved.sha256
        embodiment.metadata["assets"] = {
            fmt: path for fmt in ("urdf", "xml", "mjcf") if (path := getattr(manifest.model, fmt))
        }
        embodiment.metadata["frames"] = {
            key: frame
            for key in ("root", "mounting", "tcp")
            if (frame := getattr(manifest.robot, f"{key}_frame"))
        }
        safety_profile, capability_profile = self.policies(asset)
        simulation_profile = self._build_simulation(asset_id, sandbox)
        semantic_profile = self._build_semantic(asset_id, semantic)
        benchmark_profile = RobotBenchmarkProfile(robot_id=asset_id)

        return RobotCompleteProfile(
            robot_id=asset_id,
            name=manifest.asset.name,
            vendor=manifest.asset.vendor,
            version=manifest.asset.version,
            description=manifest.asset.description,
            identity={
                "robot_class": manifest.robot.robot_class,
                "morphology": manifest.robot.morphology,
                "side": manifest.robot.side,
            },
            embodiment=embodiment,
            safety=safety_profile,
            capability=capability_profile,
            simulation=simulation_profile,
            semantic=semantic_profile,
            benchmark=benchmark_profile,
        )

    def policies(self, asset: EmbodimentAsset) -> tuple[RobotSafetyProfile, RobotCapabilityProfile]:
        """Use the intersection of model, safety and per-capability policies for every caller."""
        asset_id = asset.asset_id
        manifest = asset.manifest
        safety = asset.safety
        capabilities = asset.capabilities
        if safety is None or capabilities is None:
            raise EurdfZooClientError(f"Missing policy for {asset_id}")
        safety_profile = self._build_safety(asset_id, safety)
        env = safety_profile.environment
        env["real_robot_execution_allowed"] &= manifest.runtime_policy.real_robot_execution_allowed
        env["sandbox_required"] |= manifest.runtime_policy.sandbox_required
        safety_profile.domain_rules = {
            "runtime_policy": manifest.runtime_policy.model_dump(),
            "runtime_monitors": safety.runtime_monitors.model_dump(),
            "trajectory_policy": safety.trajectory_policy.model_dump(),
        }
        blocked = {a.id for a in safety.blocked_actions} | {
            c.id for c in capabilities.forbidden_capabilities
        }
        capability_profile = self._build_capability(asset_id, capabilities, env, blocked)
        safety_profile.domain_rules["capability_policies"] = {
            c["id"]: c for c in capability_profile.capabilities
        }
        capability_profile.forbidden_capabilities = [
            {
                "id": action.id,
                "reason": action.reason,
                "severity": "critical",
                "enforcement": {"real_robot_block": True},
            }
            for action in safety.blocked_actions
        ]
        return safety_profile, capability_profile

    def get_eurdf_profile(
        self,
        asset_id: str,
        version: str = "latest",
        source_path: Path | str | None = None,
    ) -> EurdfProfile:
        """Convert a manifest asset directly to a normalized ``EurdfProfile``."""
        complete = self.get_profile(asset_id, version=version, source_path=source_path)
        normalized = EurdfProfile.from_robot_complete_profile(complete)
        normalized.assets = normalized.metadata["assets"]
        normalized.frames = normalized.metadata["frames"]
        return normalized

    # ------------------------------------------------------------------
    # Builders
    # ------------------------------------------------------------------
    def _build_embodiment(
        self, asset: EmbodimentAsset, manifest: ManifestSchema
    ) -> RobotEmbodimentProfile:
        """Build embodiment profile from URDF and manifest metadata."""
        urdf_path = asset.model_urdf
        links: list[dict[str, Any]] = []
        joints: list[dict[str, Any]] = []

        if manifest.model.urdf and (not urdf_path or not urdf_path.is_file()):
            raise EurdfZooClientError(f"Missing declared URDF for {asset.asset_id}")
        if urdf_path and urdf_path.exists():
            try:
                tree = ET.parse(urdf_path)
                root = tree.getroot()
                links = [_parse_urdf_link(el) for el in root.findall("link")]
                joints = [_parse_urdf_joint(el) for el in root.findall("joint")]
            except (OSError, ET.ParseError) as exc:
                raise EurdfZooClientError(f"Invalid URDF for {asset.asset_id}") from exc

        dof = manifest.robot.dof
        if dof is None:
            dof = sum(1 for j in joints if j.get("type") not in {"fixed", "floating"})

        return RobotEmbodimentProfile(
            robot_id=asset.asset_id,
            name=manifest.asset.name,
            vendor=manifest.asset.vendor,
            version=manifest.asset.version,
            description=manifest.asset.description,
            dof=dof,
            links=links,
            joints=joints,
            sensors=[],
            actuators=[
                {"name": j["name"], "type": j.get("type", "revolute")}
                for j in joints
                if j.get("type") not in {"fixed", "floating"}
            ],
            metadata={
                "category": manifest.asset.category,
                "variant": manifest.asset.variant,
                "model": manifest.asset.model,
                "urdf_path": str(urdf_path) if urdf_path else None,
            },
        )

    def _build_safety(self, asset_id: str, safety: SafetySchema) -> RobotSafetyProfile:
        """Build safety profile from manifest safety.yaml."""
        policy = safety.global_policy
        limits = safety.limits
        trajectory = safety.trajectory_policy

        safety_level = safety.safety_status.upper()
        if safety_level not in {"STRICT", "MODERATE", "RELAXED"}:
            safety_level = "STRICT" if not policy.real_robot_execution_allowed else "MODERATE"

        return RobotSafetyProfile(
            robot_id=asset_id,
            safety_level=safety_level,
            safety_limits={
                "max_joint_speed_scale": limits.max_joint_speed_scale,
                "max_joint_torque_scale": limits.max_joint_torque_scale,
                "max_position_step_scale": limits.max_position_step_scale,
                "joint_limit_margin_ratio": limits.joint_limit_margin_ratio,
                "require_joint_limit_margin": limits.require_joint_limit_margin,
            },
            joint_soft_limits={
                "margin_ratio": limits.joint_limit_margin_ratio,
            },
            pfl={
                "current_limit_required": policy.current_limit_required,
                "fault_monitor_required": policy.fault_monitor_required,
            },
            collision_detection={
                "require_self_collision_check": trajectory.require_self_collision_check,
            },
            workspace_boundaries={},
            interaction={
                "manual_enable_required_after_validation": policy.manual_enable_required_after_validation,
            },
            environment={
                "sandbox_required": policy.sandbox_required,
                "real_robot_execution_allowed": policy.real_robot_execution_allowed,
            },
        )

    def _build_capability(
        self,
        asset_id: str,
        capabilities: CapabilitiesSchema,
        environment: dict[str, Any],
        blocked: set[str],
    ) -> RobotCapabilityProfile:
        """Build capability profile from manifest capabilities.yaml."""
        caps = [
            {
                **cap.model_dump(),
                "sandbox_required": environment["sandbox_required"] or cap.sandbox_required,
                "real_robot_execution_allowed": environment["real_robot_execution_allowed"]
                and cap.id not in blocked
                and cap.real_robot_execution_allowed,
            }
            for cap in capabilities.capabilities
        ]
        return RobotCapabilityProfile(
            robot_id=asset_id,
            capabilities=caps,
            skill_registry={
                "forbidden_capabilities": [
                    fc.model_dump() for fc in capabilities.forbidden_capabilities
                ]
            },
            precondition_checks={
                "real_robot_execution_allowed": any(
                    c["real_robot_execution_allowed"] for c in caps
                ),
            },
        )

    def _build_simulation(
        self, asset_id: str, sandbox: SandboxSchema | None
    ) -> RobotSimulationProfile:
        """Build simulation profile from manifest sandbox.yaml."""
        backends: dict[str, Any] = {}
        if sandbox is not None and sandbox.engines:
            for engine, config in sandbox.engines.items():
                if not config.supported:
                    continue
                backends[engine] = {
                    "supported": config.supported,
                    "model_path": config.model_path,
                    "status": config.status,
                }
        return RobotSimulationProfile(robot_id=asset_id, backends=backends)

    def _build_semantic(
        self, asset_id: str, semantic: SemanticSchema | None
    ) -> RobotSemanticProfile:
        """Build semantic profile from manifest semantic.yaml."""
        functional_regions: list[dict[str, Any]] = []
        semantic_tags: list[str] = []
        if semantic is not None:
            if semantic.frames:
                if semantic.frames.root:
                    functional_regions.append({"name": "root", "frame": semantic.frames.root})
                if semantic.frames.tcp:
                    functional_regions.append({"name": "tcp", "frame": semantic.frames.tcp})
                if semantic.frames.mounting:
                    functional_regions.append(
                        {"name": "mounting", "frame": semantic.frames.mounting}
                    )
            for name, group in semantic.groups.items():
                functional_regions.append(
                    {
                        "name": name,
                        "type": group.type,
                        "links": group.links,
                        "joints": group.joints,
                        "side": group.side,
                        "roles": group.roles,
                        "source": group.source,
                        "confidence": group.confidence,
                    }
                )
            semantic_tags = [f"category:{group.type}" for group in semantic.groups.values()]

        return RobotSemanticProfile(
            robot_id=asset_id,
            functional_regions=functional_regions,
            semantic_tags=sorted(set(semantic_tags)),
        )


# ------------------------------------------------------------------
# URDF helpers
# ------------------------------------------------------------------
def _parse_floats(text: str | None) -> list[float]:
    if not text:
        return []
    try:
        return [float(x) for x in text.strip().split()]
    except ValueError:
        return []


def _parse_urdf_link(element: ET.Element) -> dict[str, Any]:
    name = element.get("name", "unknown")
    mass = 0.0
    inertial = element.find("inertial")
    if inertial is not None:
        mass_el = inertial.find("mass")
        if mass_el is not None:
            try:
                mass = float(mass_el.get("value", "0"))
            except ValueError:
                mass = 0.0
    return {"name": name, "type": "link", "mass": mass}


def _parse_urdf_joint(element: ET.Element) -> dict[str, Any]:
    name = element.get("name", "unknown")
    jtype = element.get("type", "fixed")
    parent = child = None
    parent_el = element.find("parent")
    if parent_el is not None:
        parent = parent_el.get("link")
    child_el = element.find("child")
    if child_el is not None:
        child = child_el.get("link")

    axis = [1.0, 0.0, 0.0]
    axis_el = element.find("axis")
    if axis_el is not None:
        axis = _parse_floats(axis_el.get("xyz")) or axis

    limits: dict[str, Any] = {}
    limit_el = element.find("limit")
    if limit_el is not None:
        for key in ("lower", "upper", "effort", "velocity"):
            val = limit_el.get(key)
            if val is not None:
                try:
                    limits[key] = float(val)
                except ValueError:
                    limits[key] = val

    origin: dict[str, Any] = {}
    origin_el = element.find("origin")
    if origin_el is not None:
        xyz = _parse_floats(origin_el.get("xyz"))
        rpy = _parse_floats(origin_el.get("rpy"))
        if xyz:
            origin["xyz"] = xyz
        if rpy:
            origin["rpy"] = rpy

    return {
        "name": name,
        "type": jtype,
        "parent": parent,
        "child": child,
        "axis": axis,
        "limits": limits,
        "origin": origin,
    }
