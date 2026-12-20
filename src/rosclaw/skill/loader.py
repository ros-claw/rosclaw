"""Register verified local skill metadata without loading package code."""

from __future__ import annotations

import logging
from pathlib import Path

from rosclaw.firstboot.workspace import get_rosclaw_home
from rosclaw.skill.installed import installed_skills
from rosclaw.skill_manager.registry import SkillEntry, SkillRegistry

logger = logging.getLogger("rosclaw.skill.loader")


class SkillLoader:
    """Loads installed skills from ``$ROSCLAW_HOME/skills`` into a runtime registry."""

    def __init__(self, home: Path | None, runtime_registry: SkillRegistry) -> None:
        self._home = Path(home) if home is not None else get_rosclaw_home()
        self._registry = runtime_registry

    def load_installed(self) -> int:
        """Reconcile installed metadata, leaving other runtime registrations alone."""
        current = {
            name: (entry, manifest) for name, entry, manifest in installed_skills(self._home)
        }
        for active in self._registry.list_skills(return_entries=True):
            if not isinstance(active, SkillEntry) or active.metadata.get("source") != "installed":
                continue
            record = current.get(active.name)
            if (
                record is None
                or active.version != record[0]["version"]
                or active.metadata.get("tree_sha256") != record[0].get("tree_sha256")
                or active.metadata.get("trust") != record[0].get("trust")
            ):
                self._registry.unregister(f"{active.name}@{active.version}")
        loaded = 0
        for name, (lock_entry, manifest) in current.items():
            if self._registry.get_by_name(name) is not None:
                continue  # idempotent: already active in this runtime
            version = str(lock_entry.get("version", ""))
            metadata = manifest.get("metadata", {}) or {}
            execution = manifest.get("execution", {}) or {}
            capability = manifest.get("capability", {}) or {}
            entry = SkillEntry(
                name=name,
                description=str(metadata.get("description", "")),
                skill_type="programmed",
                version=version or "1.0.0",
                metadata={
                    "source": "installed",
                    "tree_sha256": lock_entry.get("tree_sha256"),
                    "trust": lock_entry.get("trust", ""),
                    "package_digest": lock_entry.get("package_digest", ""),
                    "install_dir": str(self._home / "skills" / name / version),
                    "domain": execution.get("domain", ""),
                    "capability_id": capability.get("id"),
                    "permissions": manifest.get("permissions", []) or [],
                },
            )
            self._registry.register(entry)
            loaded += 1
            logger.info("activated installed skill %s@%s", name, version)
        return loaded
