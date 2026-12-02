"""Private artifact snapshots and integrity-checked local copies."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from contextlib import contextmanager, suppress
from pathlib import Path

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


@contextmanager
def _directory(path: Path, *, create: bool = False):
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("ARTIFACT_PATH_UNSAFE")
    descriptor = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parts[1:]:
            if create:
                with suppress(FileExistsError):
                    os.mkdir(part, dir_fd=descriptor)
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        yield descriptor
    finally:
        os.close(descriptor)


@contextmanager
def _regular_file(path: Path, size_bytes: int | None):
    with _directory(path.parent) as directory:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("ARTIFACT_PAYLOAD_UNSAFE")
            expected = before.st_size if size_bytes is None else size_bytes
            if expected != before.st_size:
                raise ValueError("ARTIFACT_PAYLOAD_CHANGED")
            yield handle, expected
            after = os.fstat(handle.fileno())
            if (before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_mtime_ns,
                after.st_ctime_ns,
            ):
                raise ValueError("ARTIFACT_PAYLOAD_CHANGED")


def read_regular_file(
    path: Path, *, size_bytes: int | None = None, max_bytes: int | None = None
) -> bytes:
    """Read a stable regular file with optional exact and maximum sizes."""
    with _regular_file(path, size_bytes) as (handle, expected):
        if max_bytes is not None and expected > max_bytes:
            raise ValueError("ARTIFACT_PAYLOAD_TOO_LARGE")
        content = handle.read(expected + 1)
        if len(content) != expected:
            raise ValueError("ARTIFACT_PAYLOAD_CHANGED")
        return content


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
        with _regular_file(path, size_bytes) as (handle, remaining):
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
    with _directory(path) as descriptor:
        os.fsync(descriptor)


def write_snapshot(home: Path, name: str, content: bytes) -> Path:
    directory = Path(tempfile.mkdtemp(prefix="artifact-", dir=home.resolve()))
    snapshot = directory / name
    try:
        with snapshot.open("xb") as handle:
            handle.write(content)
            handle.flush()
            os.fchmod(handle.fileno(), 0o400)
            os.fsync(handle.fileno())
        sync_directory(directory)
        sync_directory(directory.parent)
    except OSError:
        snapshot.unlink(missing_ok=True)
        directory.rmdir()
        raise
    return snapshot


def publish_copy(path: Path, content: bytes, *, create_parents: bool = False) -> None:
    """Publish an independent complete file into an unoccupied name."""
    from secrets import token_hex

    with _directory(path.parent, create=create_parents) as directory:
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
