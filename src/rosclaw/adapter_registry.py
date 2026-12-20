"""Local hardware MCP inventory and its shared install metadata format."""

from __future__ import annotations

import fcntl
import os
import re
import stat
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar

import yaml

from rosclaw.firstboot.workspace import resolve_home
from rosclaw.utils.files import open_directory, publish_bytes
from rosclaw.utils.yaml import load_unique_yaml


class MetadataError(ValueError):
    """Damaged or ambiguous install records must be repaired before updating."""


class _Record(Protocol):
    def to_dict(self) -> dict[str, Any]: ...


T = TypeVar("T", bound=_Record)


def check_server_name(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
        raise MetadataError("MCP_METADATA_INVALID invalid server name")
    return value


def check_text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise MetadataError("MCP_METADATA_INVALID expected nonempty text")
    return value


_install = threading.local()


@contextmanager
def install_lock(home: Path, *, read: bool = False) -> Iterator[int]:
    """Serialize publication and rollback across the workspace's metadata files.

    Store methods called inside one install reuse its directory lock. Readers
    never wait for pip or see a half-activated source tree.
    """
    key = (os.getpid(), home)
    if getattr(_install, "key", None) == key:
        yield _install.fd
        return
    with open_directory(home / "mcp", create=not read) as fd:
        if read:
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                raise MetadataError("MCP_INSTALL_BUSY retry after the current install") from None
        else:
            fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            os.stat(".installing", dir_fd=fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise MetadataError("MCP_INSTALL_INCOMPLETE restore the last reviewed workspace backup")
        if read:
            yield fd
        else:
            previous = vars(_install).copy()
            try:
                _install.key, _install.fd = key, fd
                yield fd
            finally:
                vars(_install).clear()
                vars(_install).update(previous)


class AdapterMetadata(Generic[T]):
    """Update one versioned mapping under an exclusive workspace MCP directory lock."""

    FILENAME: str
    section = "servers"

    def __init__(self, home: Path | str | None = None) -> None:
        self.home = resolve_home(str(home) if home else None)
        self.path = self.home / "mcp" / self.FILENAME

    def decode(self, key: str, entry: dict[str, Any]) -> T:
        raise NotImplementedError

    def _parse(self, body: bytes) -> dict[str, T]:
        try:
            data = load_unique_yaml(body, plain=True)
            if (
                not isinstance(data, dict)
                or data.get("schema_version") != "1.0"
                or set(data) - {"schema_version", "updated_at", self.section}
                or not isinstance(data.get(self.section), dict)
            ):
                raise ValueError
            result = {}
            for key, entry in data[self.section].items():
                if not isinstance(entry, dict) or not all(isinstance(k, str) for k in entry):
                    raise ValueError
                result[key] = self.decode(check_text(key), entry)
            return result
        except (KeyError, TypeError, ValueError, RecursionError, yaml.YAMLError):
            raise MetadataError(f"MCP_METADATA_INVALID check {self.path}") from None

    def _read(self, directory: int) -> dict[str, T]:
        try:
            fd = os.open(
                self.FILENAME, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
            )
        except FileNotFoundError:
            return {}
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
                raise MetadataError(f"MCP_METADATA_INVALID expected a regular file at {self.path}")
            return self._parse(stream.read())

    def load(self) -> dict[str, T]:
        try:
            with install_lock(self.home, read=True) as directory:
                return self._read(directory)
        except FileNotFoundError:
            return {}
        except OSError:
            raise MetadataError(f"MCP_METADATA_INVALID cannot read {self.path}") from None

    @contextmanager
    def edit(self) -> Iterator[dict[str, T]]:
        try:
            with install_lock(self.home) as directory:
                records = self._read(directory)
                yield records
                payload = {
                    "schema_version": "1.0",
                    "updated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    self.section: {k: v.to_dict() for k, v in records.items()},
                }
                body = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True).encode()
                self._parse(body)
                publish_bytes(directory, self.FILENAME, body)
        except (OSError, yaml.YAMLError):
            raise MetadataError(f"MCP_METADATA_INVALID cannot update {self.path}") from None

    def save(self, records: dict[str, T]) -> None:
        with self.edit() as current:
            current.clear()
            current.update(records)

    def remove(self, key: str) -> T | None:
        with self.edit() as records:
            return records.pop(key, None)


@dataclass
class InstalledRecord:
    """One installed Hardware MCP server record."""

    server_name: str
    manifest_id: str
    name: str
    version: str
    installed_at: str
    artifact_type: str
    server_dir: str
    runtime_config_path: str | None = None
    body_binding_key: str | None = None
    eurdf_profile: str | None = None
    status: str = "installed"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        if self.extra.keys() & vars(self).keys():
            raise MetadataError("MCP_METADATA_INVALID reserved installation field")
        return {k: v for k, v in vars(self).items() if k != "extra" and v is not None} | self.extra

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InstalledRecord:
        check_server_name(data["server_name"])
        for key in ("manifest_id", "name", "version", "installed_at", "artifact_type", "status"):
            check_text(data[key])
        if not isinstance(data["server_dir"], str) or "extra" in data:
            raise ValueError
        if (
            data["artifact_type"] in ("git", "local_path")
            and not Path(data["server_dir"]).is_absolute()
        ):
            raise ValueError
        for key in ("runtime_config_path", "body_binding_key", "eurdf_profile"):
            if data.get(key) is not None and not isinstance(data[key], str):
                raise ValueError
        names = {item.name for item in fields(cls)}
        return cls(
            **{k: v for k, v in data.items() if k in names},
            extra={k: v for k, v in data.items() if k not in names},
        )


class InstalledRegistry(AdapterMetadata[InstalledRecord]):
    """Read/write the installed MCP registry."""

    FILENAME = "installed.yaml"

    def decode(self, key: str, entry: dict[str, Any]) -> InstalledRecord:
        if key != entry["server_name"]:
            raise ValueError
        return InstalledRecord.from_dict(entry)

    def get(self, server_name: str) -> InstalledRecord | None:
        return self.load().get(server_name)

    def list(self) -> list[InstalledRecord]:
        return list(self.load().values())

    def add(self, record: InstalledRecord) -> None:
        with self.edit() as records:
            records[record.server_name] = record

    def update_status(self, server_name: str, status: str) -> InstalledRecord | None:
        with self.edit() as records:
            record = records.get(server_name)
            if record is not None:
                record.status = status
            return record
