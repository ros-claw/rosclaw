"""The shipped manifests describe compatibility. Only packaged readers can run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rosclaw.body.schema import SkillManifest
from rosclaw.skill_manager.registry import SkillEntry, SkillRegistry
from rosclaw.utils.yaml import load_unique_yaml

from .realsense_capture_rgbd.runner import run as verify_capture

_BUILTIN_DIR = Path(__file__).parent
_HANDLERS = {"realsense_capture_rgbd": verify_capture}


def _manifests() -> dict[str, tuple[Path, SkillManifest]]:
    index = load_unique_yaml((_BUILTIN_DIR / "registry.yaml").read_bytes())
    result = {}
    for name, meta in index["skills"].items():
        if not name.isidentifier() or meta.get("builtin") is not True or meta.get("path") != name:
            raise ValueError("Invalid builtin registry entry")
        path = _BUILTIN_DIR / name / "skill.yaml"
        manifest = SkillManifest.from_yaml(path)
        if manifest.skill_id != name or not manifest.skill_version:
            raise ValueError("Inconsistent builtin identity")
        result[name] = (path, manifest)
    return result


def load_builtins(registry: SkillRegistry | None = None) -> tuple[SkillRegistry, list[SkillEntry]]:
    """Resolve handlers from this package, never by importing a manifest path."""
    if registry is None:
        registry = SkillRegistry()
    loaded = []
    for name, (path, manifest) in _manifests().items():
        requires = manifest.requires or {}
        entry = SkillEntry(
            name=name,
            description=manifest.display_name or name,
            skill_type="programmed",
            version=manifest.skill_version,
            handler=_HANDLERS.get(name),
            requirements=requires,
            metadata={
                "manifest_path": str(path),
                "manifest": manifest.to_dict(),
                "builtin": True,
                "requires": requires,
            },
        )
        registry.register(entry)
        loaded.append(entry)
    return registry, loaded


def list_builtin_skills() -> list[dict[str, Any]]:
    """Return metadata for each builtin skill without registering handlers."""
    return [
        {
            "name": name,
            "path": str(path),
            "builtin": True,
            "version": manifest.skill_version,
            "display_name": manifest.display_name,
            "description": manifest.display_name,
            "handler_available": name in _HANDLERS,
        }
        for name, (path, manifest) in _manifests().items()
    ]


def get_builtin_skill(name: str) -> SkillEntry | None:
    return load_builtins()[0].get(name)
