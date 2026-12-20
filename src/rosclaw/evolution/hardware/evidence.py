"""Versioned local evidence logs for offline diagnostics."""

from __future__ import annotations

import fcntl
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rosclaw.utils.files import (
    open_directory,
    publish_bytes,
    read_json_object,
    regular_file,
)

MAX_MANIFEST = 32 * 1024 * 1024
SCHEMA = "rosclaw.acceptance.evidence.v1"


def file_sha256(path: Path) -> str:
    with regular_file(path.absolute(), None) as (handle, _):
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass
class EvidenceManifest:
    root: Path
    experiment_id: str
    config_hash: str
    entries: list[dict[str, Any]] = field(default_factory=list)

    @property
    def path(self) -> Path:
        return self.root / "evidence_manifest.json"

    @classmethod
    def read(cls, root: Path, experiment_id: str, config_hash: str) -> EvidenceManifest:
        """Require an existing manifest for this exact experiment and config."""
        manifest = cls.read_archive(root, experiment_id)
        if manifest.config_hash != config_hash:
            raise ValueError("Evidence config hash changed")
        return manifest

    @classmethod
    def read_archive(cls, root: Path, experiment_id: str) -> EvidenceManifest:
        """Display recorded values without attesting to the original config."""
        blob = read_json_object(root / "evidence_manifest.json", max_bytes=MAX_MANIFEST)
        if blob.get("schema") != SCHEMA:
            raise ValueError("Unknown evidence schema")
        if blob.get("experiment_id") != experiment_id:
            raise ValueError("Evidence belongs to another experiment")
        config_hash = blob.get("config_hash")
        if not isinstance(config_hash, str) or not config_hash.strip():
            raise ValueError("Missing evidence config hash")
        entries = blob.get("entries")
        if not isinstance(entries, list) or not all(
            isinstance(e, dict) and isinstance(e.get("kind"), str) and e["kind"].strip()
            for e in entries
        ):
            raise ValueError("Invalid evidence entries")
        return cls(root, experiment_id, config_hash, entries)

    @classmethod
    def open(cls, root: Path, experiment_id: str, config_hash: str) -> EvidenceManifest:
        with open_directory(root.absolute(), create=True) as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                return cls.read(root, experiment_id, config_hash)
            except FileNotFoundError:
                manifest = cls(root, experiment_id, config_hash)
                manifest._write(fd, replace=False)
                return manifest

    def record(self, kind: str, **fields: Any) -> dict[str, Any]:
        if not isinstance(kind, str) or not kind.strip() or "recorded_at" in fields:
            raise ValueError("Invalid evidence entry")
        entry = {"kind": kind, "recorded_at": time.time(), **fields}
        with open_directory(self.root.absolute()) as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            latest = self.read(self.root, self.experiment_id, self.config_hash)
            latest.entries.append(entry)
            latest._write(fd)
            self.entries = latest.entries
        return entry

    def by_kind(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.entries if e.get("kind") == kind]

    def summary(self) -> dict[str, Any]:
        kinds: dict[str, int] = {}
        for entry in self.entries:
            kinds[entry["kind"]] = kinds.get(entry["kind"], 0) + 1
        return {
            "schema": SCHEMA,
            "experiment_id": self.experiment_id,
            "config_hash": self.config_hash,
            "entries": len(self.entries),
            "by_kind": kinds,
            "path": str(self.path),
        }

    def _write(self, fd: int, *, replace: bool = True) -> None:
        payload = {
            "schema": SCHEMA,
            "experiment_id": self.experiment_id,
            "config_hash": self.config_hash,
            "entries": self.entries,
        }
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        if len(data) > MAX_MANIFEST:
            raise ValueError("Oversized evidence manifest")
        publish_bytes(fd, self.path.name, data, replace=replace)
