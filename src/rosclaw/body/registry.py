"""Multi-body registry persistence and management.

A single ROSClaw workspace may host multiple physical or simulated bodies. This
module persists a lightweight registry mapping body IDs to their storage
 directories, and tracks which body is currently "active".
"""

from __future__ import annotations

import fcntl
import re
import shutil
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml

from rosclaw.body.schema import BodyRegistry as BodyRegistrySchema
from rosclaw.body.schema import BodyRegistryEntry, EffectiveBody, _utc_now
from rosclaw.utils.files import read_regular_file
from rosclaw.utils.yaml import load_unique_yaml


class BodyRegistryError(RuntimeError):
    """Raised for registry-level mistakes (duplicate ID, invalid ID, etc.)."""


@dataclass
class BodyRemoval:
    """Result of a body removal operation."""

    body_id: str
    archived: bool
    archive_path: Path | None = None


class BodyRegistryManager:
    """Manage the workspace-level body registry.

    Backward compatibility:
      - If ``workspace/body_registry.yaml`` exists, it is the source of truth.
      - If it does not exist but ``workspace/body/`` does, the workspace is
        treated as a legacy single-body workspace. The legacy body is imported
        as body ID ``default`` the first time a mutating operation runs.
    """

    _ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")

    def __init__(self, workspace: Path) -> None:
        self.workspace = Path(workspace)
        self.registry_path = self.workspace / "body_registry.yaml"
        self.bodies_root = self.workspace / "bodies"
        self.archive_root = self.bodies_root / "_archive"
        self._legacy_body_dir = self.workspace / "body"

    # ------------------------------------------------------------------
    # Load / save
    # ------------------------------------------------------------------
    def revision(self) -> tuple[int, int, int, int] | None:
        """Identify the registry file around a read that also opens instance files."""
        try:
            info = self.registry_path.lstat()
        except FileNotFoundError:
            return None
        return info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns

    def load(self) -> BodyRegistrySchema:
        """Read one registry snapshot. Atomic replacements can share an mtime."""
        if any(
            p.is_symlink() for p in (self.registry_path, self.bodies_root, self._legacy_body_dir)
        ):
            raise BodyRegistryError("Linked Body registry or body directory")
        if self.registry_path.exists():
            try:
                registry = BodyRegistrySchema.from_dict(
                    load_unique_yaml(
                        read_regular_file(self.registry_path.absolute(), max_bytes=8 * 1024 * 1024)
                    )
                )
                for key, entry in registry.bodies.items():
                    self._validate_id(key)
                    if (
                        entry.body_id != key
                        or key != self._normalize_id(key)
                        or (
                            entry.path != f"bodies/{key}"
                            and not (entry.path == "body" and key == "default")
                        )
                    ):
                        raise BodyRegistryError(f"Invalid registry binding for {key}")
                    if (self.workspace / entry.path).is_symlink():
                        raise BodyRegistryError(f"Linked Body directory for {key}")
            except (AttributeError, TypeError, ValueError, OSError, yaml.YAMLError) as exc:
                raise BodyRegistryError("Cannot read body_registry.yaml") from exc
            return registry

        registry = BodyRegistrySchema()
        if self._legacy_body_dir.exists():
            entry = self._legacy_entry()
            registry.bodies[entry.body_id] = entry
            registry.current_body_id = entry.body_id
        return registry

    def save(self, registry: BodyRegistrySchema) -> None:
        """Atomically replace the registry on disk."""
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.workspace, prefix=".registry-") as temp:
            tmp = Path(temp) / self.registry_path.name
            with tmp.open("w", encoding="utf-8") as f:
                yaml.safe_dump(registry.to_dict(), f, sort_keys=False, allow_unicode=True)
            tmp.replace(self.registry_path)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def list_bodies(self) -> list[BodyRegistryEntry]:
        """Return all registered bodies, current body first."""
        return self._ordered(self.load())

    @staticmethod
    def _ordered(registry: BodyRegistrySchema) -> list[BodyRegistryEntry]:
        current_id = registry.current_body_id
        bodies = list(registry.bodies.values())
        bodies.sort(key=lambda e: (0 if e.body_id == current_id else 1, e.body_id.lower()))
        return bodies

    def get_current_body_id(self) -> str:
        """Read the active ID without rewriting concurrent registry changes."""
        return self.active_id(self.load())

    @staticmethod
    def active_id(registry: BodyRegistrySchema) -> str:
        """Check the selection against the same snapshot as its entries."""
        if registry.current_body_id in registry.bodies:
            return registry.current_body_id
        if registry.bodies:
            raise BodyRegistryError(
                "Active Body is missing from registry. Select a registered body."
            )
        return "default"

    def set_current_body_id(self, body_id: str) -> tuple[str, EffectiveBody]:
        """Return the selection and validated target committed by this switch."""
        body_id = self._normalize_id(body_id)
        with self.publication() as registry:
            if body_id not in registry.bodies:
                raise BodyRegistryError(f"Body not found: {body_id}")
            target = self._validate_target(body_id)
            self.save(replace(registry, current_body_id=body_id))
            return body_id, target

    def _validate_target(self, body_id: str) -> EffectiveBody:
        from rosclaw.body.resolver import BodyResolver

        resolver = BodyResolver(self.workspace, body_id)
        if not resolver.is_linked():
            raise BodyRegistryError(f"Missing instance record for {body_id}")
        return resolver.get_effective_body()

    def get_body(self, body_id: str) -> BodyRegistryEntry | None:
        """Look up a single body entry by ID."""
        body_id = self._normalize_id(body_id)
        return self.load().bodies.get(body_id)

    def has_body(self, body_id: str) -> bool:
        """Return True if the given body ID is registered."""
        return self.get_body(body_id) is not None

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------
    def create_body(
        self,
        body_id: str,
        profile_id: str,
        nickname: str = "",
        profile_version: str = "",
        tags: list[str] | None = None,
        force: bool = False,
        source: str = "builtin",
    ) -> BodyRegistryEntry:
        """Register a new body and create its directory scaffold.

        The newly created body becomes the current body so that subsequent
        commands operate on it without an explicit ``switch``.

        If a legacy ``body/`` directory exists but no registry file exists yet,
        the legacy body is imported first so the new registry has a ``default``
        entry before the new body is added.
        """
        from rosclaw.body.service import BodyInstanceService

        service = BodyInstanceService(registry_manager=self)
        result = service.create_or_init(
            robot=profile_id,
            name=body_id,
            nickname=nickname,
            mode="registry",
            version=profile_version or "latest",
            force=force,
            update_registry=True,
            switch_active=True,
            render_agent_view=False,
            tags=tags,
            source=source,
        )
        if result.registry_entry is None:
            raise BodyRegistryError("Body was not registered")
        return result.registry_entry

    def _require_unbound(self, body_id: str) -> None:
        instance = self.workspace / "robots" / "instances" / f"{body_id}.yaml"
        if instance.exists() or instance.is_symlink():
            raise BodyRegistryError(f"Cannot replace or remove a Robot Pack bound Body: {body_id}")

    def remove_body(self, body_id: str, archive: bool = True) -> BodyRemoval:
        """Remove a body from the registry and optionally archive its data."""
        body_id = self._normalize_id(body_id)
        with self.publication() as registry:
            if body_id not in registry.bodies:
                raise BodyRegistryError(f"Body not found: {body_id}")
            self._require_unbound(body_id)
            remaining = dict(registry.bodies)
            entry = remaining.pop(body_id)
            self._validate_id(body_id)
            if entry.path not in ("body", "", f"bodies/{body_id}"):
                raise BodyRegistryError("Unexpected body storage layout")
            directory = self.workspace / (entry.path or f"bodies/{body_id}")
            active = registry.current_body_id
            if active == body_id:
                active = next(iter(remaining), "default")
                if remaining:
                    self._validate_target(active)
            archived = self._archive(directory, body_id) if archive and directory.exists() else None
            try:
                self.save(replace(registry, bodies=remaining, current_body_id=active))
            except BaseException:
                if archived:
                    archived.rename(directory)
                raise
            if not archive and directory.exists():
                shutil.rmtree(directory)
            return BodyRemoval(body_id, archived is not None, archived)

    def publish_instance(
        self,
        stage: Path,
        entry: BodyRegistryEntry,
        *,
        multi: bool,
        update_registry: bool,
        switch_active: bool,
        force: bool,
        binding: AbstractContextManager[None] | None = None,
    ) -> Path:
        """Publish a prepared instance, preserving prior data on a failed registry write."""
        body_id = entry.body_id
        self._validate_id(body_id)
        if entry.path != f"bodies/{body_id}":
            raise BodyRegistryError("Unexpected body storage layout")
        with self.publication() as registry:
            registered = multi or (update_registry and self.registry_path.exists())
            if registered:
                self._require_unbound(body_id)
                existing = registry.bodies.get(body_id)
                if existing and (not update_registry or existing.path != entry.path):
                    raise BodyRegistryError(f"Cannot replace registered body: {body_id}")
                if existing and not force:
                    raise BodyRegistryError(f"Body already exists: {body_id}")
                directory = self.bodies_root / body_id
            else:
                if self.registry_path.exists() and registry.bodies:
                    raise BodyRegistryError("Use body create for a registered workspace")
                directory = self._legacy_body_dir
            if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
                raise BodyRegistryError(f"Invalid body directory: {directory}")
            if directory.exists() and any(directory.iterdir()) and not force:
                raise BodyRegistryError(
                    f"Body already linked at {directory}. Use force=True to overwrite."
                )
            directory.parent.mkdir(parents=True, exist_ok=True)
            previous = self._archive(directory, body_id) if directory.exists() else None
            try:
                with binding if binding is not None else nullcontext():
                    stage.rename(directory)
                    if registered and update_registry:
                        active = registry.current_body_id
                        if switch_active or active not in registry.bodies:
                            active = body_id
                        self.save(
                            replace(
                                registry,
                                bodies={**registry.bodies, body_id: entry},
                                current_body_id=active,
                            )
                        )
            except BaseException:
                if not stage.exists():
                    directory.rename(stage)
                if previous is not None:
                    previous.rename(directory)
                raise
            return directory

    def _archive(self, directory: Path, body_id: str) -> Path:
        if self.archive_root.is_symlink():
            raise BodyRegistryError("Linked Body archive directory")
        self.archive_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        target = self.archive_root / f"{body_id}-{stamp}"
        index = 0
        while target.exists():
            index += 1
            target = self.archive_root / f"{body_id}-{stamp}_{index}"
        return directory.rename(target)

    @contextmanager
    def publication(self) -> Iterator[BodyRegistrySchema]:
        """Refresh the registry under a short, cross-process publication lock."""
        self.workspace.mkdir(parents=True, exist_ok=True)
        with (self.workspace / ".body-registry.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield self.load()

    def migrate_legacy_body(self) -> BodyRegistryEntry | None:
        """Explicitly import a legacy ``workspace/body/`` directory.

        Returns the migrated entry, or None if there is nothing to migrate.
        """
        if not self._legacy_body_dir.exists():
            return None
        with self.publication() as registry:
            if not self.registry_path.exists():
                self.save(registry)
            return next((e for e in registry.bodies.values() if e.path in ("body", "")), None)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        """Return a concise statistics dict for CLI display."""
        return self._stats(self.load())

    def inventory(self) -> tuple[list[BodyRegistryEntry], dict[str, Any]]:
        """Keep selection, counts and entries on the same registry revision."""
        registry = self.load()
        return self._ordered(registry), self._stats(registry)

    def _stats(self, registry: BodyRegistrySchema) -> dict[str, Any]:
        by_profile: dict[str, int] = {}
        for entry in registry.bodies.values():
            by_profile[entry.profile_id] = by_profile.get(entry.profile_id, 0) + 1
        archived_count = 0
        if self.archive_root.exists():
            archived_count = sum(1 for p in self.archive_root.iterdir() if p.is_dir())
        return {
            "total": len(registry.bodies),
            "current": registry.current_body_id,
            "by_profile": by_profile,
            "archived": archived_count,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _legacy_entry(self) -> BodyRegistryEntry:
        """Build a registry entry for a legacy single-body workspace."""
        now = _utc_now()
        profile_id = ""
        # Try to infer profile_id from body.yaml if available.
        body_yaml_path = self._legacy_body_dir / "body.yaml"
        if body_yaml_path.exists():
            data = (
                load_unique_yaml(
                    read_regular_file(body_yaml_path.absolute(), max_bytes=8 * 1024 * 1024)
                )
                or {}
            )
            profile_id = data.get("model_ref", {}).get("profile_id", "")
        return BodyRegistryEntry(
            body_id="default",
            nickname="legacy-default",
            profile_id=profile_id,
            created_at=now,
            updated_at=now,
            path="body",
        )

    def _normalize_id(self, body_id: str) -> str:
        return body_id.strip().lower()

    def _validate_id(self, body_id: str) -> None:
        """Validate a body ID for format and emptiness only.

        Duplicate detection is the responsibility of the caller (e.g.
        ``create_body``) so it can be bypassed via ``force=True``.
        """
        if not body_id:
            raise BodyRegistryError("Body ID cannot be empty")
        if not self._ID_PATTERN.match(body_id):
            raise BodyRegistryError(
                f"Invalid body ID: {body_id}. Use only letters, numbers, hyphens, and underscores."
            )
