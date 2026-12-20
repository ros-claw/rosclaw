"""Publish a digest-addressed App by atomically switching its manifest lock."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rosclaw.app.schema import MAX_APP_BYTES, AppManifest, AppMetadata, read_manifest
from rosclaw.firstboot.workspace import setup_home
from rosclaw.utils.files import (
    open_directory,
    publish_bytes,
    publish_private,
    read_json_object,
    read_regular_file,
)

APP_STORE_SCHEMA_VERSION = "rosclaw.app.store.v1"


class AppStoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class InstalledApp:
    name: str
    version: str
    path: str
    manifest_digest: str
    installed_at: str
    source: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> InstalledApp:
        if not isinstance(value, dict) or not all(isinstance(v, str) and v for v in value.values()):
            raise ValueError("Malformed installed App")
        record = cls(**value)
        AppMetadata(name=record.name, version=record.version)
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", record.manifest_digest):
            raise ValueError("Invalid App digest")
        if datetime.fromisoformat(record.installed_at).tzinfo is None:
            raise ValueError("Invalid installation time")
        return record


class AppStore:
    def __init__(self, home: str | Path | None = None) -> None:
        self.home = setup_home(str(home) if home is not None else None)
        self.root = self.home / "apps" / "installed"
        self.index_path = self.home / "apps" / "apps.lock.json"

    @contextmanager
    def _locked(self, *, write: bool = False) -> Iterator[dict[str, InstalledApp]]:
        with open_directory(self.index_path.parent, create=True) as fd:
            fcntl.flock(fd, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            yield self._load_unlocked()

    def install(self, source: str | Path, *, force: bool = False) -> InstalledApp:
        data = read_manifest(self._resolve_source(source))
        metadata = AppManifest.from_bytes(data).metadata
        digest = manifest_digest(data)
        destination = self.root / metadata.name / metadata.version / digest[7:]
        with self._locked(write=True) as records:
            existing = records.get(metadata.name)
            if existing is not None and not force:
                if existing.version == metadata.version and existing.manifest_digest == digest:
                    self._verified(existing)
                    return existing
                raise AppStoreError(
                    f"App {metadata.name!r} is installed. Use --force to replace it"
                )
            record = InstalledApp(
                name=metadata.name,
                version=metadata.version,
                path=str(destination),
                manifest_digest=digest,
                installed_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                source=str(source),
            )
            # The old index remains usable if publication is interrupted. Never
            # remove version directories or copy files beyond the reviewed bytes.
            with open_directory(destination, create=True) as folder:
                publish_bytes(folder, "app.yaml", data)
            for parent in (destination.parent, destination.parent.parent, self.root):
                with open_directory(parent) as folder:
                    os.fsync(folder)
            self._verified(record)
            records[record.name] = record
            self._save_unlocked(records)
            return record

    @staticmethod
    def _verified(record: InstalledApp) -> AppManifest:
        try:
            content = read_regular_file(Path(record.path) / "app.yaml", max_bytes=MAX_APP_BYTES)
            if manifest_digest(content) != record.manifest_digest:
                raise ValueError("Digest mismatch")
            manifest = AppManifest.from_bytes(content)
            if manifest.metadata.name != record.name or manifest.metadata.version != record.version:
                raise ValueError("Identity mismatch")
        except (ValueError, OSError) as exc:
            raise AppStoreError("Installed App manifest failed integrity verification") from exc
        return manifest

    def resolve(self, identifier: str) -> tuple[InstalledApp, AppManifest]:
        name, separator, version = identifier.partition("@")
        with self._locked() as records:
            record = records.get(name)
            if record is None or (separator and record.version != version):
                raise AppStoreError(f"App is not installed: {identifier}")
            return record, self._verified(record)

    def list_installed(self) -> list[InstalledApp]:
        with self._locked() as records:
            return sorted(records.values(), key=lambda item: item.name)

    @staticmethod
    def builtin_root() -> Path:
        return Path(__file__).with_name("builtins")

    def _resolve_source(self, source: str | Path) -> Path:
        name = str(source).removeprefix("ros-claw/")
        if re.fullmatch(r"[a-z][a-z0-9-]{1,63}", name):
            builtin = self.builtin_root() / name
            if builtin.is_dir():
                return builtin
        if str(source).startswith("ros-claw/"):
            raise AppStoreError("Unknown bundled App")
        candidate = Path(source).expanduser()
        if candidate.exists():
            return candidate
        raise AppStoreError("Expected a local manifest or bundled App name")

    def _load_unlocked(self) -> dict[str, InstalledApp]:
        try:
            raw = read_json_object(self.index_path)
            if (
                set(raw) != {"schema_version", "apps"}
                or raw["schema_version"] != APP_STORE_SCHEMA_VERSION
            ):
                raise ValueError("Unsupported App lock schema")
            apps = raw["apps"]
            if not isinstance(apps, dict):
                raise ValueError("Missing App records")
            records = {}
            for name, value in apps.items():
                item = InstalledApp.from_dict(value)
                version_root = self.root / item.name / item.version
                # A v1 installation may still have a single app.yaml per version.
                if name != item.name or item.path not in {
                    str(version_root),
                    str(version_root / item.manifest_digest[7:]),
                }:
                    raise ValueError("App path or identity mismatch")
                records[name] = item
            return records
        except FileNotFoundError:
            return {}
        except (OSError, TypeError, ValueError, RecursionError, OverflowError) as exc:
            raise AppStoreError("App lock is unreadable or inconsistent") from exc

    def _save_unlocked(self, records: dict[str, InstalledApp]) -> None:
        payload = {
            "schema_version": APP_STORE_SCHEMA_VERSION,
            "apps": {name: asdict(record) for name, record in sorted(records.items())},
        }
        body = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
        if len(body) > 8 * 1024 * 1024:
            raise AppStoreError("App lock exceeds 8 MiB")
        publish_private(self.index_path, body)


def manifest_digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


__all__ = [
    "APP_STORE_SCHEMA_VERSION",
    "AppStore",
    "AppStoreError",
    "InstalledApp",
    "manifest_digest",
]
