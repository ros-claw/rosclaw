"""File integrity and private publication for offline recording and fact snapshots."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from io import BufferedReader
from pathlib import Path
from typing import Any, BinaryIO

from rosclaw.utils.files import open_directory

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,127}")


class OfflineSnapshotError(ValueError):
    """The supplied recovery copy is not stable or requires journal recovery."""


def _offline_sqlite_stamp(path: Path) -> tuple[int, ...]:
    """Check a trusted, closed recovery copy before using SQLite immutable mode.

    SQLite ignores pending transactions with immutable=1. A WAL, rollback
    journal or shared memory file therefore invalidates this snapshot, even
    if empty. Do not open a writer to recover it in place.
    """
    path = path.absolute()
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or path.resolve(strict=True) != path:
        raise OfflineSnapshotError("expected a regular SQLite recovery copy without aliases")
    for suffix in ("-wal", "-journal", "-shm"):
        try:
            path.with_name(path.name + suffix).lstat()
        except FileNotFoundError:
            continue
        raise OfflineSnapshotError(
            "expected an offline, checkpointed SQLite copy with no journal files"
        )
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _token(value: str, name: str) -> str:
    if not isinstance(value, str) or not _TOKEN.fullmatch(value):
        raise ValueError(f"a bounded {name} is required")
    return value


def _check_reference(root: Path, path: Path, reference: str) -> None:
    """Allow a relocated snapshot without following an old absolute path."""
    relative = path.relative_to(root)
    if not reference or Path(reference).parts[-len(relative.parts) :] != relative.parts:
        raise ValueError("catalog file reference does not match the sealed episode")


def _file_at(root: Path, path: Path) -> BufferedReader:
    if not path.is_relative_to(root) or path.resolve(strict=True) != path:
        raise ValueError("recording evidence must be an unlinked file under the data root")
    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
    with open_directory(path.parent) as parent:
        source = os.fdopen(os.open(path.name, flags, dir_fd=parent), "rb")
    info = os.fstat(source.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        source.close()
        raise ValueError("recording evidence must be a regular file with a single link")
    return source


@contextmanager
def _stable_file(root: Path, path: Path) -> Iterator[tuple[BufferedReader, int]]:
    with _file_at(root, path) as handle:
        before = os.fstat(handle.fileno())
        yield handle, before.st_size
        after = os.fstat(handle.fileno())
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError("recording evidence changed during verification")


def _file_fingerprint(root: Path, path: Path) -> tuple[str, int]:
    with _stable_file(root, path) as (handle, size):
        return hashlib.file_digest(handle, "sha256").hexdigest(), size


def _private_file(path: Path) -> BinaryIO:
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")


def _write(path: Path, data: bytes) -> None:
    with _private_file(path) as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _publish_file(path: Path, data: bytes) -> None:
    """Publish a complete file without replacing a concurrent writer's receipt."""
    with _private_stage(path) as stage:
        temp = stage / "receipt"
        _write(temp, data)
        os.link(temp, path)
    _sync_directory(path.parent)


def _copy_asset(root: Path, name: str, digest: str, size: int | None, target: Path) -> int:
    # Path.mkdir(parents=True) applies mode only to the final component.
    # Each new directory is private even when the caller has a permissive umask.
    missing = []
    for parent in target.parents:
        if parent.exists():
            break
        missing.append(parent)
    for parent in reversed(missing):
        parent.mkdir(mode=0o700)
    checksum = hashlib.sha256()
    total = 0
    with _file_at(root, root / name) as source, _private_file(target) as output:
        while block := source.read(1024 * 1024):
            total += len(block)
            if size is not None and total > size:
                raise ValueError(f"asset digest or size mismatch: {name}")
            checksum.update(block)
            output.write(block)
        if checksum.hexdigest() != digest or (size is not None and total != size):
            raise ValueError(f"asset digest or size mismatch: {name}")
        output.flush()
        os.fsync(output.fileno())
    return total


def _new_root(path: Path) -> Path:
    path = path.expanduser().absolute()
    parent = path.parent.resolve(strict=True)
    if parent != path.parent or path.is_symlink():
        raise ValueError("snapshot destination paths must be unlinked")
    mode = parent.stat()
    if mode.st_uid != os.geteuid() or mode.st_mode & 0o022:
        raise ValueError("snapshot destination parent must be owned and protected from writes")
    return path


@contextmanager
def _private_stage(target: Path) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=f".{target.name}-") as staging:
        yield Path(staging)


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(stage: Path, target: Path) -> None:
    for directory, _, _ in os.walk(stage, topdown=False):
        _sync_directory(Path(directory))
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"snapshot destination exists: {target}")
    os.rename(stage, target)
    _sync_directory(target.parent)


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


def _read(root: Path, name: str, *, limit: int) -> bytes:
    with _stable_file(root, root / name) as (handle, _):
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"snapshot metadata exceeds budget: {name}")
    return data
