"""Local persistent skill registry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from filelock import FileLock

from rosclaw.firstboot.workspace import resolve_home
from rosclaw.skill.models import SkillPackage, SkillRef
from rosclaw.utils.files import atomic_write_bytes

_SCHEMA = "rosclaw.skill_registry.v1"


class SkillLocalRegistry:
    """Persistent registry at ``~/.rosclaw/registry/skills.yaml``."""

    def __init__(self, home: str | Path | None = None) -> None:
        self.home = Path(resolve_home(str(home) if home else None))
        self.path = self.home / "registry" / "skills.yaml"
        self._lock = FileLock(str(self.path) + ".lock", timeout=10)

    @property
    def lock(self) -> FileLock:
        if self.path.parent.is_symlink():
            raise ValueError("Refusing linked skill registry")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return self._lock

    def _entries(self) -> dict[str, Any]:
        if self.path.parent.is_symlink() or self.path.is_symlink():
            raise ValueError("Refusing linked skill registry")
        if not self.path.exists():
            return {}
        try:
            data = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError("Unreadable skill registry") from exc
        if (
            not isinstance(data, dict)
            or data.get("schema_version") != _SCHEMA
            or not isinstance(data.get("skills"), dict)
            or not all(isinstance(entry, dict) for entry in data["skills"].values())
        ):
            raise ValueError("Invalid skill registry")
        return data["skills"]

    def update(self, key: str, fields: dict[str, Any], *, replace: bool = False) -> None:
        with self.lock:
            entries = self._entries()
            if replace:
                entries[key] = fields
            else:
                entries.setdefault(key, {}).update(fields)
            data = {"schema_version": _SCHEMA, "skills": entries}
            atomic_write_bytes(
                self.path, yaml.safe_dump(data, sort_keys=False, allow_unicode=True).encode()
            )

    def add(self, pkg: SkillPackage) -> None:
        self.update(
            pkg.skill_id,
            {
                "local_path": str(pkg.root),
                "current_version": pkg.version,
                "current_stage": pkg.skill.metadata.stage if pkg.skill else "draft",
                "last_eval_report": pkg.skill.evidence.latest_eval_report if pkg.skill else None,
            },
            replace=True,
        )

    def get(self, ref: SkillRef) -> dict[str, Any] | None:
        key = f"{ref.namespace}/{ref.name}" if ref.namespace else ref.name
        return self._entries().get(key)

    def list_skills(self) -> list[dict[str, Any]]:
        return [{"name": k, **v} for k, v in self._entries().items()]

    def mark_uploaded(self, ref: SkillRef, receipt: dict[str, Any]) -> None:
        key = f"{ref.namespace}/{ref.name}" if ref.namespace else ref.name
        self.update(
            key,
            {
                "hub": {
                    "uploaded": True,
                    "visibility": receipt.get("visibility"),
                    "last_upload_at": receipt.get("uploaded_at"),
                }
            },
        )

    def mark_rollback(self, ref: SkillRef, from_version: str, to_version: str) -> None:
        key = f"{ref.namespace}/{ref.name}" if ref.namespace else ref.name
        self.update(key, {"last_rollback": {"from": from_version, "to": to_version}})
