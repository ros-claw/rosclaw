"""File replacement and directory traversal helpers."""

from __future__ import annotations

import json
import math
import os
import shutil
import stat
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4


@contextmanager
def open_directory(path: Path, *, create: bool = False) -> Iterator[int]:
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


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Keep temporary files private and unique even for simultaneous installs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            if path.exists():
                shutil.copymode(path, tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def publish_bytes(
    directory: int, name: str, body: bytes, *, mode: int = 0o600, replace: bool = True
) -> None:
    if not name or name in (".", "..") or name != Path(name).name:
        raise ValueError("ARTIFACT_PATH_UNSAFE")
    temporary = f".{name}.{uuid4().hex}"
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=directory)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(body)
            stream.flush()
            os.fchmod(fd, mode)
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
        else:
            os.link(
                temporary, name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False
            )
            os.unlink(temporary, dir_fd=directory)
        os.fsync(directory)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory)


def publish_private(path: Path, body: bytes, *, mode: int = 0o600) -> None:
    """Replace a private file below an unlinked directory tree."""
    with open_directory(path.absolute().parent, create=True) as directory:
        publish_bytes(directory, path.name, body, mode=mode)


@contextmanager
def regular_file(path: Path, size_bytes: int | None):
    with open_directory(path.parent) as directory:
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
    with regular_file(path, size_bytes) as (handle, expected):
        if max_bytes is not None and expected > max_bytes:
            raise ValueError("ARTIFACT_PAYLOAD_TOO_LARGE")
        content = handle.read(expected + 1)
        if len(content) != expected:
            raise ValueError("ARTIFACT_PAYLOAD_CHANGED")
        return content


def read_json_object(path: Path, *, max_bytes: int = 8 * 1024 * 1024) -> dict[str, Any]:
    """Read a bounded local record with unique keys, without following links."""
    return parse_json_object(read_regular_file(path.absolute(), max_bytes=max_bytes))


def parse_json_object(raw: bytes | str) -> dict[str, Any]:
    result = parse_json_value(raw)
    if not isinstance(result, dict):
        raise ValueError("Expected JSON object")
    return result


def unique_json_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate field in JSON record")
    return fields


def parse_json_value(raw: bytes | str) -> Any:
    """Reject duplicate fields and nonstandard JSON numbers at ingestion."""

    def invalid(value: str) -> None:
        raise ValueError(f"Invalid JSON number: {value}")

    def finite(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            invalid(value)
        return number

    result = json.loads(
        raw,
        parse_float=finite,
        object_pairs_hook=unique_json_fields,
        parse_constant=invalid,
    )
    # json.loads has already enforced key types, uniqueness and finite numbers.
    # Plain ASCII without escapes cannot contain a surrogate. Every level of
    # nesting consumes an opening delimiter, including in UTF-16/32 input.
    # Counting delimiters inside strings only sends more inputs to the full walk.
    if isinstance(raw, str):
        bounded = raw.isascii() and "\\" not in raw and raw.count("{") + raw.count("[") <= 128
    else:
        bounded = raw.isascii() and b"\\" not in raw and raw.count(b"{") + raw.count(b"[") <= 128
    if not bounded:
        check_json_fields(result)
    return result


def check_json_fields(value: Any, depth: int = 0) -> None:
    """Enforce a portable record depth and lossless keys and Unicode on every platform."""
    if depth > 128:
        raise ValueError("Exceeded maximum JSON nesting depth")
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON keys must be strings")
            key.encode("utf-8")
            check_json_fields(child, depth + 1)
    elif isinstance(value, (tuple, list)):
        for child in value:
            check_json_fields(child, depth + 1)
    elif isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite JSON number")
    elif value is not None and not isinstance(value, (int, float)):
        raise ValueError("Non-JSON value")


@contextmanager
def private_directory(path: Path, *, create: bool = False) -> Iterator[int]:
    """Open a process-owned 0700 leaf. Never change an existing directory's mode."""
    path = path.absolute()
    if create:
        with open_directory(path.parent, create=True) as parent, suppress(FileExistsError):
            os.mkdir(path.name, mode=0o700, dir_fd=parent)
            os.fsync(parent)
    with open_directory(path) as directory:
        meta = os.fstat(directory)
        if meta.st_uid != os.geteuid() or stat.S_IMODE(meta.st_mode) != 0o700:
            raise ValueError("Private directory must be owned by this UID and mode 0700")
        yield directory


def private_json(directory: int, name: str, *, max_bytes: int = 16384) -> dict[str, Any]:
    """Read a bounded, single-link document from an already verified directory."""
    if not name or name in (".", "..") or name != Path(name).name:
        raise ValueError("Invalid private file name")
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as handle:
        meta = os.fstat(fd)
        if (
            not stat.S_ISREG(meta.st_mode)
            or meta.st_nlink != 1
            or meta.st_uid != os.geteuid()
            or stat.S_IMODE(meta.st_mode) != 0o600
            or meta.st_size > max_bytes
        ):
            raise ValueError("Unsafe private file")
        data = handle.read(meta.st_size + 1)
        after = os.fstat(fd)
        if len(data) != meta.st_size or meta.st_ctime_ns != after.st_ctime_ns:
            raise ValueError("Private file changed during read")
        return parse_json_object(data)
