"""MCP lockfile for reproducible resolutions.

Stores resolved manifest IDs with exact versions in
``~/.rosclaw/mcp/lock.yaml``. The lockfile is updated after every successful
install so that subsequent operations (list, health) do not accidentally
upgrade a server.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rosclaw.adapter_registry import AdapterMetadata, MetadataError, check_server_name, check_text


@dataclass
class LockedPackage:
    """One locked manifest resolution."""

    manifest_id: str
    version: str
    name: str
    server_name: str
    locked_at: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        if self.extra.keys() & vars(self).keys():
            raise MetadataError("MCP_METADATA_INVALID reserved lock field")
        return {k: v for k, v in vars(self).items() if k != "extra"} | self.extra

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LockedPackage:
        names = ("manifest_id", "version", "name", "server_name", "locked_at")
        check_server_name(data["server_name"])
        return cls(
            **{key: check_text(data[key]) for key in names},
            extra={key: v for key, v in data.items() if key not in names},
        )


class Lockfile(AdapterMetadata[LockedPackage]):
    """Read/write the MCP resolution lockfile."""

    FILENAME = "lock.yaml"
    section = "packages"

    def decode(self, key: str, entry: dict[str, Any]) -> LockedPackage:
        if key != entry["manifest_id"] or "extra" in entry:
            raise ValueError
        return LockedPackage.from_dict(entry)

    def get(self, manifest_id: str) -> LockedPackage | None:
        """Return the lock entry for a manifest ID."""
        return self.load().get(manifest_id)

    def get_locked_version(self, manifest_id: str) -> str | None:
        """Return the locked version, if any."""
        lock = self.get(manifest_id)
        return lock.version if lock else None

    def set(self, package: LockedPackage) -> None:
        """Add or update a lock entry keyed by manifest_id."""
        with self.edit() as packages:
            packages[package.manifest_id] = package
