"""Centralized artifact storage for ROSClaw Practice sessions.

The ``ArtifactStore`` is responsible for persisting raw and derived practice
artifacts (JSONL events, Parquet summaries, YAML snapshots) in a consistent
directory layout, computing SHA-256 checksums, and maintaining an
``artifact_manifest.yaml`` per episode. Writes are idempotent: if an artifact
with the same id and checksum already exists, the store returns the existing
record without touching disk.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.storage.snapshot_files import _file_fingerprint, _token
from rosclaw.utils.files import open_directory, publish_private, read_regular_file
from rosclaw.utils.yaml import load_unique_yaml


def _utc_now_iso() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


@dataclass
class ArtifactRecord:
    """Metadata record for one stored artifact."""

    artifact_id: str
    artifact_type: str
    path: str
    sha256: str
    size_bytes: int
    schema_name: str
    created_at: str
    session_id: str
    episode_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ArtifactStore:
    """Write and index practice artifacts under a data root."""

    SCHEMA_VERSION = "artifact_manifest.v1"

    def __init__(self, base_dir: Path | str, layout: PracticeLayout | None = None):
        self._base_dir = Path(base_dir)
        self._layout = layout or PracticeLayout(self._base_dir)

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    # ------------------------------------------------------------------
    # Path helpers
    # ------------------------------------------------------------------

    def _directory(self, session_id: str, episode_id: str | None) -> Path:
        base = self._layout.sessions_dir / _token(session_id, "session ID")
        if episode_id is not None:
            base = base / "episodes" / _token(episode_id, "episode ID")
        return base

    def artifact_dir(
        self,
        session_id: str,
        episode_id: str | None,
        artifact_type: str,
    ) -> Path:
        base = (
            self._directory(session_id, episode_id)
            / "artifacts"
            / _token(artifact_type, "artifact type")
        )
        with open_directory(base.absolute(), create=True):
            return base

    def manifest_path(self, session_id: str, episode_id: str | None = None) -> Path:
        return self._directory(session_id, episode_id) / "artifact_manifest.yaml"

    def _artifact_path(
        self,
        artifact_id: str,
        artifact_type: str,
        ext: str,
        session_id: str,
        episode_id: str | None,
    ) -> Path:
        directory = self.artifact_dir(session_id, episode_id, artifact_type)
        return directory / (_token(artifact_id, "artifact ID") + ext)

    def local_path(
        self,
        entry: dict[str, Any],
        *,
        session_id: str,
        episode_id: str | None,
    ) -> Path:
        """Reconstruct a derived artifact's path from its owning episode and type."""
        if entry.get("session_id") != session_id or entry.get("episode_id") != episode_id:
            raise ValueError("artifact belongs to a different recording")
        directory = self._directory(session_id, episode_id) / "artifacts"
        artifact_type = entry.get("artifact_type")
        artifact_id = entry.get("artifact_id")
        if not isinstance(artifact_type, str):
            raise ValueError("a bounded artifact type is required")
        if not isinstance(artifact_id, str):
            raise ValueError("a bounded artifact ID is required")
        kind = _token(artifact_type, "artifact type")
        key = _token(artifact_id, "artifact ID")
        reference = entry.get("path")
        if not isinstance(reference, str) or Path(reference).suffix not in {
            ".jsonl",
            ".parquet",
            ".yaml",
        }:
            raise ValueError("invalid artifact file reference")
        path = directory / kind / (key + Path(reference).suffix)
        return self._layout.local_reference(path, reference)

    # ------------------------------------------------------------------
    # Core write methods
    # ------------------------------------------------------------------

    def write_jsonl(
        self,
        artifact_id: str,
        records: list[dict[str, Any]],
        *,
        session_id: str,
        episode_id: str | None = None,
        artifact_type: str = "events",
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactRecord:
        """Write a list of records as JSONL and register the artifact."""
        path = self._artifact_path(artifact_id, artifact_type, ".jsonl", session_id, episode_id)
        data = "".join(
            json.dumps(record, ensure_ascii=False, default=str) + "\n" for record in records
        ).encode("utf-8")
        return self._write_and_register(
            path, artifact_id, artifact_type, data, session_id, episode_id, metadata
        )

    def write_yaml(
        self,
        artifact_id: str,
        data: dict[str, Any],
        *,
        session_id: str,
        episode_id: str | None = None,
        artifact_type: str = "snapshot",
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactRecord:
        """Write a YAML snapshot and register the artifact."""
        path = self._artifact_path(artifact_id, artifact_type, ".yaml", session_id, episode_id)
        payload = yaml.safe_dump(data, sort_keys=False, allow_unicode=True).encode("utf-8")
        return self._write_and_register(
            path, artifact_id, artifact_type, payload, session_id, episode_id, metadata
        )

    def write_parquet(
        self,
        artifact_id: str,
        table_or_records: Any,
        *,
        session_id: str,
        episode_id: str | None = None,
        artifact_type: str = "summary",
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactRecord:
        """Write a PyArrow Table or list of dicts as Parquet.

        If ``pyarrow`` is not installed, this method raises ``RuntimeError``.
        """
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as e:
            raise RuntimeError(
                "Parquet support requires pyarrow. Install with: pip install pyarrow"
            ) from e

        path = self._artifact_path(artifact_id, artifact_type, ".parquet", session_id, episode_id)

        if isinstance(table_or_records, pa.Table):
            table = table_or_records
        elif isinstance(table_or_records, list):
            table = self._records_to_table(table_or_records)
        else:
            raise TypeError(f"Expected pyarrow.Table or list[dict], got {type(table_or_records)}")

        buf = io.BytesIO()
        pq.write_table(table, buf)
        data = buf.getvalue()
        return self._write_and_register(
            path, artifact_id, artifact_type, data, session_id, episode_id, metadata
        )

    # ------------------------------------------------------------------
    # Registration / manifest
    # ------------------------------------------------------------------

    def _write_and_register(
        self,
        path: Path,
        artifact_id: str,
        artifact_type: str,
        data: bytes,
        session_id: str,
        episode_id: str | None,
        metadata: dict[str, Any] | None,
    ) -> ArtifactRecord:
        """Atomically write *data* to *path* if its checksum is new, then register."""
        sha256 = hashlib.sha256(data).hexdigest()
        # Validate the whole manifest before replacing either file. Same content in
        # the old root does not prove that the local copy exists or is intact.
        manifest = self._load_manifest(session_id, episode_id)
        existing = self._find_in_manifest(manifest, artifact_id)
        if existing:
            if Path(existing["path"]) != path:
                raise ValueError("artifact ID already bound to a different file")
            if existing["sha256"] == sha256 and existing["size_bytes"] == len(data):
                try:
                    if self._fingerprint(path) == (sha256, len(data)):
                        return ArtifactRecord(**existing)
                except FileNotFoundError:
                    pass
        publish_private(path, data)
        return self._register(
            path,
            artifact_id,
            artifact_type,
            session_id,
            episode_id,
            metadata,
            sha256=sha256,
            size_bytes=len(data),
            manifest=manifest,
        )

    def _fingerprint(self, path: Path) -> tuple[str, int]:
        return _file_fingerprint(self._layout.data_root.absolute(), path.absolute())

    def _register(
        self,
        path: Path,
        artifact_id: str,
        artifact_type: str,
        session_id: str,
        episode_id: str | None,
        metadata: dict[str, Any] | None,
        *,
        sha256: str,
        size_bytes: int,
        manifest: dict[str, Any],
    ) -> ArtifactRecord:
        record = ArtifactRecord(
            artifact_id=artifact_id,
            artifact_type=artifact_type,
            path=str(path),
            sha256=sha256,
            size_bytes=size_bytes,
            schema_name=self._guess_schema_name(path),
            created_at=_utc_now_iso(),
            session_id=session_id,
            episode_id=episode_id,
            metadata=metadata or {},
        )

        manifest["artifacts"][artifact_id] = record.to_dict()
        self._save_manifest(session_id, episode_id, manifest)
        return record

    def _load_manifest(self, session_id: str, episode_id: str | None) -> dict[str, Any]:
        path = self.manifest_path(session_id, episode_id)
        if path.exists() or path.is_symlink():
            raw = read_regular_file(path.absolute(), max_bytes=8 * 1024 * 1024)
            try:
                manifest = load_unique_yaml(raw, plain=True)
            except (yaml.YAMLError, TypeError, RecursionError) as exc:
                raise ValueError("invalid artifact manifest") from exc
            if (
                not isinstance(manifest, dict)
                or manifest.get("schema_version") != self.SCHEMA_VERSION
                or manifest.get("session_id") != session_id
                or manifest.get("episode_id") != episode_id
                or not isinstance(manifest.get("artifacts"), dict)
            ):
                raise ValueError("invalid artifact manifest")
            for key, entry in manifest["artifacts"].items():
                if not isinstance(entry, dict) or entry.get("artifact_id") != key:
                    raise ValueError("invalid manifest artifact ID")
                entry["path"] = str(
                    self.local_path(entry, session_id=session_id, episode_id=episode_id)
                )
                try:
                    record = ArtifactRecord(**entry)
                except TypeError as exc:
                    raise ValueError("invalid manifest artifact") from exc
                if (
                    not isinstance(record.sha256, str)
                    or len(record.sha256) != 64
                    or type(record.size_bytes) is not int
                    or record.size_bytes < 0
                ):
                    raise ValueError("invalid artifact digest or size")
            return manifest
        return {
            "schema_version": self.SCHEMA_VERSION,
            "session_id": session_id,
            "episode_id": episode_id,
            "artifacts": {},
        }

    def _save_manifest(
        self, session_id: str, episode_id: str | None, manifest: dict[str, Any]
    ) -> None:
        path = self.manifest_path(session_id, episode_id)
        manifest["session_id"] = session_id
        manifest["episode_id"] = episode_id
        publish_private(
            path, yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True).encode()
        )

    def _find_in_manifest(
        self, manifest: dict[str, Any], artifact_id: str
    ) -> dict[str, Any] | None:
        return manifest.get("artifacts", {}).get(artifact_id)

    def list_artifacts(
        self, session_id: str, episode_id: str | None = None
    ) -> list[ArtifactRecord]:
        """Return all registered artifacts for a session/episode."""
        manifest = self._load_manifest(session_id, episode_id)
        return [ArtifactRecord(**data) for data in manifest.get("artifacts", {}).values()]

    def get_artifact(
        self,
        artifact_id: str,
        session_id: str,
        episode_id: str | None = None,
    ) -> ArtifactRecord | None:
        """Return a single artifact record if it exists in the manifest."""
        manifest = self._load_manifest(session_id, episode_id)
        data = self._find_in_manifest(manifest, artifact_id)
        return ArtifactRecord(**data) if data else None

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _guess_schema_name(path: Path) -> str:
        mapping = {
            ".jsonl": "jsonl.event.stream",
            ".yaml": "yaml.snapshot",
            ".parquet": "parquet.table",
        }
        return mapping.get(path.suffix, "unknown")

    @staticmethod
    def _records_to_table(records: list[dict[str, Any]]) -> Any:
        import pyarrow as pa

        if not records:
            return pa.Table.from_pydict({})

        # Normalize each record to strings/JSON-serializable values for columns
        # that contain nested dicts/lists, so pyarrow can infer a string column.
        normalized: list[dict[str, Any]] = []
        keys: set[str] = set()
        for record in records:
            row: dict[str, Any] = {}
            for k, v in record.items():
                keys.add(k)
                if isinstance(v, (dict, list)):
                    row[k] = json.dumps(v, ensure_ascii=False, default=str)
                else:
                    row[k] = v
            normalized.append(row)

        # Ensure every row has the same keys.
        for row in normalized:
            for k in keys:
                row.setdefault(k, None)

        return pa.Table.from_pylist(normalized)

    def verify_artifact(
        self,
        artifact_id: str,
        session_id: str,
        episode_id: str | None = None,
    ) -> tuple[bool, str]:
        """Check whether the artifact on disk matches its registered checksum."""
        try:
            record = self.get_artifact(artifact_id, session_id, episode_id)
            if record is None:
                return False, f"artifact {artifact_id} not found in manifest"
            actual, size = self._fingerprint(Path(record.path))
        except FileNotFoundError:
            return False, f"artifact file missing: {artifact_id}"
        except (ValueError, OSError, RecursionError) as exc:
            return False, str(exc)
        if actual != record.sha256:
            return False, f"sha256 mismatch: expected {record.sha256[:16]}..., got {actual[:16]}..."
        if size != record.size_bytes:
            return False, "artifact size mismatch"
        return True, "ok"
