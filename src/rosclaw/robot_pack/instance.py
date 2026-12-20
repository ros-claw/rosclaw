"""Bind an installed Robot Pack to one immutable device and Body identity."""

from __future__ import annotations

import os
import re
import stat
import subprocess
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field

from rosclaw.adapter_registry import InstalledRegistry
from rosclaw.body.registry import BodyRegistryError, BodyRegistryManager
from rosclaw.body.resolver import BodyResolver
from rosclaw.body.schema import BodyYaml, EffectiveBody
from rosclaw.body.service import BodyCreateResult, BodyInstanceService
from rosclaw.robot_pack.discovery import (
    DiscoveredDevice,
    DiscoveryReport,
    discover_realsense_devices,
    match_device_variant,
)
from rosclaw.robot_pack.schema import RobotPackManifest
from rosclaw.robot_pack.store import RobotPackStore, RobotPackStoreError
from rosclaw.utils.files import atomic_write_bytes, open_directory
from rosclaw.utils.yaml import load_unique_yaml

_INSTANCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")


class RobotInstanceError(RuntimeError):
    """Raised when a Pack cannot be bound without ambiguity or unsafe assumptions."""


class RobotInstanceNotFoundError(RobotInstanceError):
    """The Pack may be installed without any configured device."""


class _InstanceModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PackBinding(_InstanceModel):
    ref: str = Field(pattern=r"^rosclaw://robot_pack/[a-z0-9_-]+/[a-z0-9_.-]+@[^/]+$")
    manifest_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    signature_status: Literal["valid"]


class DeviceBinding(_InstanceModel):
    type: str = Field(min_length=1)
    vendor_id: str = Field(pattern=r"^[0-9a-f]{4}$")
    product_id: str = Field(pattern=r"^[0-9a-f]{4}$")
    model: str = Field(min_length=1)
    serial: str = Field(min_length=1, max_length=128)
    firmware_at_configure: str = Field(min_length=1)
    usb_speed_at_configure: str = Field(min_length=1)
    stable_uri: str = Field(min_length=1)
    stable_path: str | None = None
    discovery_backend: str
    offline_configured: bool = False


class AdapterBinding(_InstanceModel):
    component_id: str
    server_name: str | None = None
    status: Literal["installed", "not_installed", "version_mismatch", "unknown"]


class RobotInstanceConfig(_InstanceModel):
    schema_version: Literal["rosclaw.robot_instance.v1"]
    instance_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    configured_at: str
    pack: PackBinding
    device: DeviceBinding
    body_profile: str
    body_snapshot_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    capabilities: list[str]
    adapter: AdapterBinding
    safety: dict[str, Any]

    @classmethod
    def from_path(cls, path: str | Path) -> RobotInstanceConfig:
        path = Path(path).absolute()
        try:
            with open_directory(path.parent) as directory:
                fd = os.open(
                    path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory
                )
                with os.fdopen(fd, "rb") as stream:
                    meta = os.fstat(fd)
                    if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
                        raise RobotInstanceError(
                            "Robot instance config must be a regular unlinked file"
                        )
                    config = cls.model_validate(load_unique_yaml(stream.read()), strict=True)
        except (OSError, ValueError, TypeError, RecursionError, yaml.YAMLError) as exc:
            raise RobotInstanceError(f"Cannot read Robot instance config: {path}") from exc
        if config.instance_id != path.stem:
            raise RobotInstanceError("Robot instance id does not match its configured file name")
        return config


def configure_robot_instance(
    pack_identifier: str,
    *,
    home: str | Path | None = None,
    instance_id: str | None = None,
    serial: str | None = None,
    model: str | None = None,
    stable_uri: str | None = None,
    allow_offline: bool = False,
    force: bool = False,
    switch_active: bool = False,
    discovery_report: DiscoveryReport | None = None,
) -> tuple[RobotInstanceConfig, Path]:
    """Configure one Pack instance and materialize its canonical Body workspace."""

    store = RobotPackStore(home)
    record, manifest = store.resolve_installed(pack_identifier)
    selected, offline = _select_device(
        manifest,
        serial=serial,
        model=model,
        stable_uri=stable_uri,
        allow_offline=allow_offline,
        report=discovery_report,
    )
    variant = match_device_variant(
        manifest,
        product_id=selected.product_id,
        model=selected.model,
    )
    if variant is None:
        raise RobotInstanceError(
            f"Device {selected.model!r} ({selected.product_id}) is not supported by {record.ref}"
        )
    if (
        selected.vendor_id not in manifest.device.vendor_ids
        or selected.product_id not in variant.product_ids
        or selected.device_type != manifest.device.type
        or not selected.model.strip()
        or selected.body_profile not in (None, variant.body_profile)
        or selected.pack_ref not in (None, manifest.canonical_ref)
        or not _valid_device_uri(manifest, selected.serial, selected.stable_uri)
        or (stable_uri is not None and stable_uri != selected.stable_uri)
        or (manifest.discovery.backend == "manual" and not offline)
    ):
        raise RobotInstanceError(
            "Device binding requires exact vendor, product, model, serial, and stable URI identity"
        )

    resolved_id = instance_id or _default_instance_id(variant.body_profile, selected.serial)
    if _INSTANCE_ID_RE.fullmatch(resolved_id) is None:
        raise RobotInstanceError(
            "instance id must use 2-64 lowercase letters, digits, underscores, or dashes"
        )
    instance_path = store.home / "robots" / "instances" / f"{resolved_id}.yaml"
    if (
        instance_path.is_symlink()
        or instance_path.parent.is_symlink()
        or instance_path.parent.parent.is_symlink()
    ):
        raise RobotInstanceError("Robot instance config cannot be a symbolic link")
    # The old --force flag is accepted for callers that rerun setup. It
    # must never detach a device from its existing calibration or faults.
    manager = BodyRegistryManager(store.home)
    if instance_path.exists():
        with manager.publication():
            existing = RobotInstanceConfig.from_path(instance_path)
            if not _existing_instance_matches(
                existing,
                record_ref=record.ref,
                manifest_digest=record.manifest_digest,
                selected=selected,
                manifest=manifest,
                home=store.home,
            ):
                raise RobotInstanceError(
                    f"Robot instance {resolved_id} no longer matches its signed binding. "
                    "Review the device and use robot rebind for a reviewed Body change."
                )
            current_adapter = resolve_adapter_binding(manifest, store.home)
            if current_adapter != existing.adapter:
                store.check_pinned(record)
                existing = _refresh_instance(instance_path, existing, adapter=current_adapter)
            return existing, instance_path

    enabled_capabilities = sorted(capability.id for capability in manifest.capabilities)
    device = DeviceBinding(
        type=selected.device_type,
        vendor_id=selected.vendor_id,
        product_id=selected.product_id,
        model=selected.model,
        serial=selected.serial,
        firmware_at_configure=selected.firmware,
        usb_speed_at_configure=selected.usb_speed,
        stable_uri=selected.stable_uri,
        stable_path=selected.stable_path,
        discovery_backend=selected.backend,
        offline_configured=offline,
    )
    adapter = resolve_adapter_binding(manifest, store.home)

    def initialize(body: BodyYaml) -> None:
        body.body_instance["serial_number"] = device.serial
        body.capabilities["enabled"] = enabled_capabilities
        body.metadata.update(
            robot_pack_ref=record.ref,
            robot_pack_manifest_digest=record.manifest_digest,
            device_stable_uri=device.stable_uri,
            perception_only=manifest.safety.perception_only,
            no_actuation=manifest.safety.actuation == "forbidden",
        )
        body.agent_policy.update(
            direct_real_robot_execution_allowed=False, robot_pack_gateway="rosclawd"
        )

    @contextmanager
    def publish(result: BodyCreateResult) -> Iterator[None]:
        if not result.effective_body_hash:
            raise RobotInstanceError("Missing compiled Body snapshot")
        store.check_pinned(record)
        config = RobotInstanceConfig(
            schema_version="rosclaw.robot_instance.v1",
            instance_id=resolved_id,
            configured_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            pack=PackBinding(
                ref=record.ref, manifest_digest=record.manifest_digest, signature_status="valid"
            ),
            device=device,
            body_profile=variant.body_profile,
            body_snapshot_hash=result.effective_body_hash,
            capabilities=enabled_capabilities,
            adapter=adapter,
            safety=_safety_binding(manifest),
        )
        _write_instance_atomic(instance_path, config)
        try:
            yield
        except BaseException:
            instance_path.unlink(missing_ok=True)
            raise

    try:
        BodyInstanceService(registry_manager=manager).create_or_init(
            robot=variant.body_profile,
            name=resolved_id,
            nickname=f"{selected.model} {selected.serial}",
            mode="registry",
            version="1.0.0",
            update_registry=True,
            switch_active=switch_active,
            initialize=initialize,
            publish_binding=publish,
        )
    except (BodyRegistryError, OSError) as exc:
        raise RobotInstanceError(str(exc)) from exc
    return RobotInstanceConfig.from_path(instance_path), instance_path


def _refresh_instance(
    path: Path, original: RobotInstanceConfig, **changes: Any
) -> RobotInstanceConfig:
    refreshed = original.model_copy(
        update={**changes, "configured_at": datetime.now(UTC).isoformat().replace("+00:00", "Z")}
    )
    _write_instance_atomic(path, refreshed)
    return refreshed


def rebind_robot_instance(
    instance_id: str,
    snapshot: str,
    *,
    home: str | Path | None = None,
) -> tuple[RobotInstanceConfig, str]:
    """Publish only the reviewed snapshot, leaving the exact installed device intact."""
    if not _INSTANCE_ID_RE.fullmatch(instance_id) or not re.fullmatch(r"[0-9a-f]{64}", snapshot):
        raise RobotInstanceError("Specify an exact instance id and reviewed Body snapshot hash")
    store = RobotPackStore(home)
    path = store.home / "robots" / "instances" / f"{instance_id}.yaml"
    original = RobotInstanceConfig.from_path(path)
    record, manifest = store.resolve_installed(original.pack.ref)
    if (
        original.adapter.status != "installed"
        or resolve_adapter_binding(manifest, store.home) != original.adapter
    ):
        raise RobotInstanceError("The registered adapter must match the installed revision")
    try:
        with BodyRegistryManager(store.home).publication():
            latest = RobotInstanceConfig.from_path(path)
            # A concurrent reviewer may have published this exact snapshot.
            if latest != original and latest != original.model_copy(
                update={"body_snapshot_hash": snapshot, "configured_at": latest.configured_at}
            ):
                raise RobotInstanceError("The configured instance changed during review")
            candidate = latest.model_copy(update={"body_snapshot_hash": snapshot})
            _, effective = require_bound_body(
                store.home, candidate, manifest, record.manifest_digest
            )
            if any(fault["status"] == "open" for fault in effective.known_faults):
                raise RobotInstanceError("Resolve open faults before rebinding the device")
            store.check_pinned(record)
            previous = latest.body_snapshot_hash
            if snapshot == previous:
                return latest, previous
            return _refresh_instance(path, latest, body_snapshot_hash=snapshot), previous
    except (BodyRegistryError, OSError) as exc:
        raise RobotInstanceError("Cannot publish the reviewed Body binding") from exc


def load_robot_instance(
    identifier: str,
    *,
    home: str | Path | None = None,
) -> tuple[RobotInstanceConfig, Path]:
    store = RobotPackStore(home)
    direct = store.home / "robots" / "instances" / f"{identifier}.yaml"
    if _INSTANCE_ID_RE.fullmatch(identifier) and (direct.exists() or direct.is_symlink()):
        return RobotInstanceConfig.from_path(direct), direct

    matches: list[tuple[RobotInstanceConfig, Path]] = []
    instances_root = store.home / "robots" / "instances"
    if instances_root.is_symlink() or instances_root.parent.is_symlink():
        raise RobotInstanceError("Linked Robot instance directory")
    if instances_root.is_dir():
        try:
            ref = store.resolve_installed(identifier)[0].ref
        except RobotPackStoreError as exc:
            raise RobotInstanceNotFoundError(
                f"Robot instance is not configured: {identifier}"
            ) from exc
        for path in sorted(instances_root.glob("*.yaml")):
            config = RobotInstanceConfig.from_path(path)
            if config.pack.ref == ref:
                matches.append((config, path))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise RobotInstanceError(
            f"Multiple configured instances match {identifier!r}; specify an instance id"
        )
    raise RobotInstanceNotFoundError(f"Robot instance is not configured: {identifier}")


def _select_device(
    manifest: RobotPackManifest,
    *,
    serial: str | None,
    model: str | None,
    stable_uri: str | None,
    allow_offline: bool,
    report: DiscoveryReport | None,
) -> tuple[DiscoveredDevice, bool]:
    discovery = report or discover_realsense_devices(manifest)
    candidates = list(discovery.devices)
    if serial:
        candidates = [device for device in candidates if device.serial == serial]
    if model:
        requested = match_device_variant(manifest, model=model)
        candidates = [
            device
            for device in candidates
            if requested is not None
            and match_device_variant(manifest, product_id=device.product_id, model=device.model)
            == requested
        ]
    if len(candidates) == 1:
        return candidates[0], False
    if len(candidates) > 1:
        identities = ", ".join(f"{device.model} sn={device.serial}" for device in candidates)
        raise RobotInstanceError(
            f"Multiple devices match; pass --serial to choose one: {identities}"
        )
    if not allow_offline:
        detail = "; ".join((*discovery.errors, *discovery.warnings))
        raise RobotInstanceError(
            "No matching live device was discovered. Attach it or use --allow-offline with "
            f"both --model and --serial. {detail}".strip()
        )
    if not serial or not model:
        raise RobotInstanceError("Offline configuration requires both --model and --serial")
    variant = match_device_variant(manifest, model=model)
    if variant is None:
        raise RobotInstanceError(f"Unsupported offline model: {model}")
    product_id = variant.product_ids[0]
    return (
        DiscoveredDevice(
            device_type=manifest.device.type,
            vendor_id=manifest.device.vendor_ids[0],
            product_id=product_id,
            model=variant.model,
            serial=serial,
            firmware="unknown",
            usb_speed="unknown",
            stable_uri=stable_uri or f"realsense://{serial}",
            stable_path=None,
            backend="offline_operator_input",
            body_profile=variant.body_profile,
            pack_ref=manifest.canonical_ref,
            identity_complete=False,
        ),
        True,
    )


def resolve_adapter_binding(manifest: RobotPackManifest, home: Path) -> AdapterBinding:
    return resolve_adapter_source(manifest, home)[0]


def resolve_adapter_source(
    manifest: RobotPackManifest, home: Path
) -> tuple[AdapterBinding, Path | None]:
    """Return the binding and the worker root from the same checked record."""
    component_id = manifest.adapter.component_id
    unknown = AdapterBinding(component_id=component_id, status="unknown")
    try:
        records = InstalledRegistry(home=home).list()
    except Exception:
        return unknown, None
    candidates = [r for r in records if r.server_name == component_id]
    if not candidates:
        aliases = {pattern.casefold() for pattern in manifest.adapter.server_name_patterns}
        candidates = [r for r in records if r.server_name.casefold() in aliases]
    if not candidates:
        return AdapterBinding(component_id=component_id, status="not_installed"), None
    if len(candidates) != 1:
        return unknown, None
    record = candidates[0]
    component = manifest.component(component_id)
    if not _adapter_source_matches_lock(record, component.ref, component.version, home):
        return AdapterBinding(
            component_id=component_id, server_name=record.server_name, status="version_mismatch"
        ), None
    installed = record.status == "installed"
    binding = AdapterBinding(
        component_id=component_id,
        server_name=record.server_name,
        status="installed" if installed else "unknown",
    )
    return binding, Path(record.server_dir).expanduser() if installed else None


def _adapter_source_matches_lock(
    record: Any,
    expected_source: str,
    expected_revision: str | None,
    home: Path,
) -> bool:
    if not expected_revision or record.extra.get("repo_commit") != expected_revision:
        return False
    if record.artifact_type != "git":
        return False
    if _normalize_git_url(str(record.extra.get("source_url") or "")) != _normalize_git_url(
        expected_source
    ):
        return False
    if record.extra.get("requested_revision") != expected_revision:
        return False

    source = Path(record.server_dir).expanduser()
    expected_path = home / "mcp" / "installed" / record.server_name / "source"
    if source.is_symlink() or source.absolute() != expected_path.absolute() or not source.is_dir():
        return False
    try:
        head = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if head.returncode != 0 or head.stdout.strip() != expected_revision:
        return False
    try:
        tracked_diff = subprocess.run(
            ["git", "-C", str(source), "diff", "--quiet", "--no-ext-diff", "HEAD", "--"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if tracked_diff.returncode != 0:
        return False
    try:
        worktree_status = subprocess.run(
            [
                "git",
                "-C",
                str(source),
                "status",
                "--porcelain=v1",
                "-z",
                "--untracked-files=all",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if worktree_status.returncode != 0:
        return False
    for entry in worktree_status.stdout.split("\0"):
        if not entry:
            continue
        if not entry.startswith("?? "):
            return False
        if not _allowed_generated_adapter_path(entry[3:]):
            return False
    try:
        ignored_files = subprocess.run(
            [
                "git",
                "-C",
                str(source),
                "ls-files",
                "--others",
                "--ignored",
                "--exclude-standard",
                "-z",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return ignored_files.returncode == 0 and not any(
        path and not _allowed_generated_adapter_path(path)
        for path in ignored_files.stdout.split("\0")
    )


def _normalize_git_url(value: str) -> str:
    return value.strip().rstrip("/").removesuffix(".git")


def _allowed_generated_adapter_path(value: str) -> bool:
    path = PurePosixPath(value)
    return bool(
        ("__pycache__" in path.parts and path.suffix == ".pyc")
        or ".pytest_cache" in path.parts
        or any(part.endswith(".egg-info") for part in path.parts)
    )


def _valid_device_uri(manifest: RobotPackManifest, serial: str, uri: str) -> bool:
    if (
        not serial
        or serial.strip() != serial
        or any(c.isspace() or not c.isprintable() for c in uri)
    ):
        return False
    if manifest.discovery.backend == "realsense":
        return (
            uri == f"realsense://{serial}" and re.fullmatch(r"[A-Za-z0-9._-]+", serial) is not None
        )
    try:
        parsed = urlparse(uri)
        return bool(
            manifest.discovery.backend == "manual"
            and parsed.scheme == "ros1"
            and parsed.hostname
            and parsed.username is None
            and parsed.port != 0
            and not parsed.query
            and not parsed.fragment
            and not parsed.params
        )
    except ValueError:
        return False


def _safety_binding(manifest: RobotPackManifest) -> dict[str, Any]:
    return {
        "perception_only": manifest.safety.perception_only,
        "actuation": manifest.safety.actuation,
        "direct_driver_access": manifest.safety.direct_driver_access,
        "agent_southbound_access": manifest.safety.agent_southbound_access,
    }


def require_bound_body(
    home: Path,
    instance: RobotInstanceConfig,
    manifest: RobotPackManifest,
    manifest_digest: str,
) -> tuple[BodyResolver, EffectiveBody]:
    """Use one device and Body contract for configure, verification and execution."""
    if (
        instance.pack.ref != manifest.canonical_ref
        or instance.pack.manifest_digest != manifest_digest
    ):
        raise RobotInstanceError(
            "Robot instance Pack digest or reference does not match installed content"
        )
    device = instance.device
    variant = match_device_variant(manifest, product_id=device.product_id, model=device.model)
    if (
        variant is None
        or variant.body_profile != instance.body_profile
        or device.type != manifest.device.type
        or device.vendor_id not in manifest.device.vendor_ids
        or not device.model.strip()
        or not _valid_device_uri(manifest, device.serial, device.stable_uri)
        or (
            manifest.discovery.backend == "manual"
            and (
                not device.offline_configured
                or device.discovery_backend != "offline_operator_input"
            )
        )
    ):
        raise RobotInstanceError(
            "Robot instance device contract does not match the signed Robot Pack"
        )
    capabilities = sorted(cap.id for cap in manifest.capabilities)
    if sorted(instance.capabilities) != capabilities:
        raise RobotInstanceError(
            "Robot instance capability contract does not match the signed Robot Pack"
        )
    if (
        instance.safety != _safety_binding(manifest)
        or instance.safety["perception_only"] is not manifest.safety.perception_only
    ):
        raise RobotInstanceError(
            "Robot instance safety contract does not match the signed Robot Pack"
        )
    if instance.adapter.component_id != manifest.adapter.component_id:
        raise RobotInstanceError(
            "Robot instance adapter contract does not match the signed Robot Pack"
        )
    try:
        resolver = BodyResolver(workspace=home, body_id=instance.instance_id)
        body, effective = resolver.resolve_definition()
        matches = (
            effective.effective_body_hash == instance.body_snapshot_hash
            and effective.body_instance_id == instance.instance_id
            and body.model_ref.get("profile_id") == instance.body_profile
            and body.body_instance.get("serial_number") == device.serial
            and body.metadata.get("robot_pack_ref") == instance.pack.ref
            and body.metadata.get("robot_pack_manifest_digest") == manifest_digest
            and body.metadata.get("device_stable_uri") == device.stable_uri
            and body.metadata.get("perception_only") is manifest.safety.perception_only
            and body.metadata.get("no_actuation") is (manifest.safety.actuation == "forbidden")
            and sorted(body.capabilities.get("enabled", [])) == capabilities
            and set(capabilities) <= set(effective.capabilities["enabled"])
            and body.agent_policy.get("direct_real_robot_execution_allowed") is False
            and body.agent_policy.get("robot_pack_gateway") == "rosclawd"
        )
    except Exception as exc:
        raise RobotInstanceError("Configured Robot Pack Body cannot be loaded") from exc
    if not matches:
        raise RobotInstanceError(
            "Configured Robot Pack Body snapshot or device binding no longer matches the instance"
        )
    return resolver, effective


def _existing_instance_matches(
    existing: RobotInstanceConfig,
    *,
    record_ref: str,
    manifest_digest: str,
    selected: DiscoveredDevice,
    manifest: RobotPackManifest,
    home: Path,
) -> bool:
    try:
        require_bound_body(home, existing, manifest, manifest_digest)
    except RobotInstanceError:
        return False
    return bool(
        existing.pack.ref == record_ref
        and existing.device.type == selected.device_type
        and existing.device.vendor_id == selected.vendor_id
        and existing.device.product_id == selected.product_id
        and existing.device.serial == selected.serial
        and existing.device.stable_uri == selected.stable_uri
    )


def _default_instance_id(profile: str, serial: str) -> str:
    suffix = re.sub(r"[^a-z0-9]", "", serial.casefold())[-8:] or uuid.uuid4().hex[:8]
    base = profile.replace("_", "-")
    return f"{base}-{suffix}"[:64]


def _write_instance_atomic(path: Path, config: RobotInstanceConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise RobotInstanceError(f"Robot instance config cannot be a symbolic link: {path}")
    payload = yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    atomic_write_bytes(path, payload.encode())


__all__ = [
    "RobotInstanceConfig",
    "RobotInstanceError",
    "RobotInstanceNotFoundError",
    "configure_robot_instance",
    "load_robot_instance",
    "rebind_robot_instance",
    "require_bound_body",
    "resolve_adapter_binding",
    "resolve_adapter_source",
]
