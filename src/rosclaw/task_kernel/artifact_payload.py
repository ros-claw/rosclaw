"""Private artifact snapshots and integrity-checked local copies."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from rosclaw.utils.files import open_directory, regular_file
from rosclaw.utils.files import read_regular_file as read_regular_file

OWNED_SNAPSHOT = "owned_snapshot_v1"


def artifact_metadata(artifact: dict) -> dict:
    try:
        metadata = json.loads(artifact.get("metadata_json") or "{}")
    except (TypeError, ValueError):
        return {}
    return metadata if isinstance(metadata, dict) else {}


def artifact_provenance(artifact: dict) -> dict:
    metadata = artifact_metadata(artifact)
    role = metadata.get("role")
    return {
        "revision": artifact["revision"],
        "producer": artifact["producer"],
        "role": role if isinstance(role, str) else None,
        "payload_storage": OWNED_SNAPSHOT if metadata.get("payload_storage") == OWNED_SNAPSHOT else None,
    }


def artifact_source_path(artifact: dict) -> str:
    metadata = artifact_metadata(artifact)
    if metadata.get("payload_storage") == OWNED_SNAPSHOT:
        source = metadata.get("source_path")
        if isinstance(source, str) and source:
            return source
    return str(artifact.get("path", ""))


def read_artifact_payload(path: Path, sha256: str, size_bytes: int | None) -> bytes:
    try:
        content = read_regular_file(path, size_bytes=size_bytes)
    except OSError as exc:
        raise ValueError("ARTIFACT_PAYLOAD_UNAVAILABLE") from exc
    if hashlib.sha256(content).hexdigest() != sha256.removeprefix("sha256:"):
        raise ValueError("ARTIFACT_PAYLOAD_CHANGED")
    return content


def verify_artifact_payload(path: Path, sha256: str, size_bytes: int) -> None:
    """Check a stored path without retaining the payload in memory."""
    digest = hashlib.sha256()
    try:
        with regular_file(path, size_bytes) as (handle, remaining):
            while remaining:
                chunk = handle.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError("ARTIFACT_PAYLOAD_CHANGED")
                digest.update(chunk)
                remaining -= len(chunk)
            if handle.read(1):
                raise ValueError("ARTIFACT_PAYLOAD_CHANGED")
    except OSError as exc:
        raise ValueError("ARTIFACT_PAYLOAD_UNAVAILABLE") from exc
    if digest.hexdigest() != sha256.removeprefix("sha256:"):
        raise ValueError("ARTIFACT_PAYLOAD_CHANGED")


def sync_directory(path: Path) -> None:
    with open_directory(path) as descriptor:
        os.fsync(descriptor)


def publish_copy(path: Path, content: bytes, *, create_parents: bool = False) -> None:
    """Publish an independent complete file into an unoccupied name."""
    from secrets import token_hex

    with open_directory(path.parent, create=create_parents) as directory:
        name = ".artifact-copy-" + token_hex(16)
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.link(name, path.name, src_dir_fd=directory, dst_dir_fd=directory)
        finally:
            os.unlink(name, dir_fd=directory)
