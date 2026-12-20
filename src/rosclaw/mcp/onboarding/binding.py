"""Hardware MCP body/e-URDF binding.

Ensures the required e-URDF profile is registered and writes the binding
fragment into ``body.yaml`` using only the paths declared in the manifest.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from rosclaw.body.resolver import BodyResolver
from rosclaw.mcp.onboarding.errors import (
    BindingError,
    EurdfProfileMissingError,
)
from rosclaw.mcp.onboarding.errors import (
    BodyNotLinkedError as OnboardingBodyNotLinkedError,
)
from rosclaw.mcp.onboarding.schema import BodyBindingTemplate, EurdfBinding, McpManifest
from rosclaw.runtime.eurdf_loader import RobotRegistry
from rosclaw.utils.files import atomic_write_bytes


@dataclass
class BindingResult:
    """Result of applying a body binding."""

    binding_key: str
    body_yaml_path: Path
    eurdf_profile: str | None = None
    eurdf_hash: str | None = None
    patched_paths: list[str] = field(default_factory=list)
    missing_required_fields: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "binding_key": self.binding_key,
            "body_yaml_path": str(self.body_yaml_path),
            "eurdf_profile": self.eurdf_profile,
            "eurdf_hash": self.eurdf_hash,
            "patched_paths": list(self.patched_paths),
            "missing_required_fields": list(self.missing_required_fields),
        }


def _get_nested(data: dict[str, Any], path: str) -> Any:
    """Return a nested value or None if the path does not exist."""
    current: Any = data
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _build_body_patch(binding: BodyBindingTemplate) -> dict[str, Any]:
    """Translate a binding template into body.yaml patch entries.

    ``write_paths`` maps a logical alias to a dotted target path. The value
    is taken from the template by following the target path first, then the
    alias, so simple manifests do not need to duplicate keys.
    """
    patch: dict[str, Any] = {}
    for alias, target_path in (binding.write_paths or {}).items():
        value = _get_nested(binding.template or {}, target_path)
        if value is None:
            value = _get_nested(binding.template or {}, alias)
        if value is None and binding.template:
            value = binding.template.get(alias)
        if value is not None:
            patch[target_path] = value
    # If the template has top-level keys not covered by write_paths, merge them
    # directly so long as they are not already a prefix of a targeted dotted path.
    targeted = set((binding.write_paths or {}).values())
    targeted_prefixes = {t.split(".", 1)[0] for t in targeted}
    for key, value in (binding.template or {}).items():
        if key in targeted or key in (binding.write_paths or {}):
            continue
        if key in targeted_prefixes:
            continue
        patch[key] = value
    return patch


def binding_patch(manifest: McpManifest) -> dict[str, Any]:
    """One installer owns exactly its named MCP connection."""
    binding = manifest.body_binding
    if binding is None:
        return {}
    key = binding.binding_key
    target = f"mcp_bindings.{key}"
    if (
        not isinstance(key, str)
        or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", key)
        or list(binding.write_paths.values()) != [target]
    ):
        raise BindingError("Expected one declared MCP binding path")
    patch = _build_body_patch(binding)
    entry = patch.get(target)
    if (
        set(patch) != {target}
        or not isinstance(entry, dict)
        or entry.get("manifest_id") != manifest.id
        or entry.get("server") not in (manifest.server_name, f"rosclaw-{manifest.server_name}")
    ):
        raise BindingError("MCP binding must match this server and manifest")
    return patch


def _compute_profile_hash(profile: Any) -> str:
    """Compute a stable SHA-256 hash for an e-URDF profile."""
    data = profile.to_dict() if hasattr(profile, "to_dict") else dict(profile)
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class BodyBindingManager:
    """Bind a Hardware MCP manifest to the current body instance."""

    def __init__(self, workspace: Path | None = None) -> None:
        self.resolver = BodyResolver(workspace=workspace)
        self.registry = RobotRegistry()

    def ensure_eurdf(
        self, eurdf: EurdfBinding | None, dry_run: bool = False
    ) -> tuple[str | None, str | None]:
        """Ensure the required e-URDF profile is installed.

        Returns:
            (profile_id, profile_hash) or (None, None) if no profile is required.

        Raises:
            EurdfProfileMissingError: if a required profile cannot be installed.
        """
        if not eurdf or not eurdf.profiles:
            return None, None

        default_profile = eurdf.default_profile
        for profile_ref in eurdf.profiles:
            profile_id = profile_ref.id
            required = profile_ref.required
            profile = self.registry.get(profile_id)
            if profile is None:
                if dry_run:
                    # In dry-run we cannot install, but we can report it.
                    if required:
                        raise EurdfProfileMissingError(
                            f"e-URDF profile '{profile_id}' is required but not installed "
                            "(dry-run cannot install new profiles)"
                        )
                    continue
                if not required:
                    # Optional profiles are not auto-installed.
                    continue
                try:
                    self.registry.install(profile_id)
                    profile = self.registry.get(profile_id)
                except FileNotFoundError as exc:
                    raise EurdfProfileMissingError(
                        f"Required e-URDF profile '{profile_id}' not found: {exc}"
                    ) from exc

            if profile_id == default_profile and profile is not None:
                return profile_id, _compute_profile_hash(profile)

        # If we reach here, no default profile was matched; use the first available.
        for profile_ref in eurdf.profiles:
            profile = self.registry.get(profile_ref.id)
            if profile is not None:
                return profile_ref.id, _compute_profile_hash(profile)

        return None, None

    def prepare_binding(self, manifest: McpManifest, *, dry_run: bool) -> BindingResult:
        binding = manifest.body_binding
        result = BindingResult(
            binding_key=binding.binding_key if binding else manifest.server_name,
            body_yaml_path=self.resolver.body_yaml_path,
        )
        if binding:
            result.patched_paths = sorted(binding_patch(manifest))
            if not dry_run and not self.resolver.is_linked():
                raise OnboardingBodyNotLinkedError(f"No body linked at {result.body_yaml_path}")
            result.eurdf_profile, result.eurdf_hash = self.ensure_eurdf(
                manifest.eurdf, dry_run=dry_run
            )
        return result

    def _read_body(self, path: Path) -> dict[str, Any]:
        if path != self.resolver.body_yaml_path or path.is_symlink() or not path.is_file():
            raise OnboardingBodyNotLinkedError(f"Body not linked at {path}")
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise BindingError(f"Cannot read body.yaml at {path}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("mcp_bindings", {}), dict):
            raise BindingError("Invalid body.yaml or mcp_bindings")
        return data

    @staticmethod
    def _missing(data: dict[str, Any], fields: list[str]) -> list[str]:
        return [name for name in fields if _get_nested(data, name) in (None, "")]

    def check_required_fields(self, required_fields: list[str]) -> list[str]:
        return self._missing(self._read_body(self.resolver.body_yaml_path), required_fields)

    def check_binding(self, manifest: McpManifest) -> tuple[bool, str]:
        binding = manifest.body_binding
        if not binding:
            return True, "no body binding declared"
        try:
            result = self.prepare_binding(manifest, dry_run=True)
            profiles = manifest.eurdf.profiles if manifest.eurdf else []
            optional_missing = bool(
                profiles and not result.eurdf_profile and not any(p.required for p in profiles)
            )
            if optional_missing and not self.resolver.is_linked():
                return True, "optional e-URDF profile not installed"
            data = self._read_body(result.body_yaml_path)
            target, entry = next(iter(binding_patch(manifest).items()))
            if binding.binding_key not in data.get("mcp_bindings", {}):
                if optional_missing:
                    return True, "optional e-URDF profile not installed"
                return False, f"binding key '{target}' not present"
            if _get_nested(data, target) != entry:
                return False, f"binding key '{target}' differs from the manifest"
            missing = self._missing(data, binding.required_fields)
            if missing:
                return False, f"missing required fields: {', '.join(missing)}"
            return True, "binding OK"
        except EurdfProfileMissingError:
            return False, "required e-URDF profile not installed"
        except BindingError as exc:
            return False, str(exc)

    def publish_binding(self, manifest: McpManifest, result: BindingResult) -> None:
        """Preserve every other field, including extensions unknown to BodyYaml."""
        binding = manifest.body_binding
        if not binding:
            return
        patch = binding_patch(manifest)
        path = result.body_yaml_path
        with self.resolver.registry_manager.publication():
            data = self._read_body(path)
            result.missing_required_fields = self._missing(data, binding.required_fields)
            key = binding.binding_key
            entry = patch[f"mcp_bindings.{key}"]
            bindings = data.get("mcp_bindings", {})
            if key in bindings:
                if bindings[key] != entry:
                    raise BindingError(f"MCP binding {key!r} already exists with different values")
                return
            data["mcp_bindings"] = {**bindings, key: entry}
            encoded = yaml.safe_dump(data, sort_keys=False, allow_unicode=True).encode()
            atomic_write_bytes(path, encoded)

    def apply_binding(self, manifest: McpManifest, dry_run: bool = False) -> BindingResult:
        result = self.prepare_binding(manifest, dry_run=dry_run)
        if not dry_run:
            self.publish_binding(manifest, result)
        return result
