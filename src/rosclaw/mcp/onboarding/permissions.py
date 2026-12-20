"""Hardware MCP permission store.

Persists granted/denied permission IDs per server in
``~/.rosclaw/mcp/permissions.yaml``. The store follows the manifest permission
levels: safe, guarded, sensitive, dangerous, forbidden_by_default.

* ``safe`` permissions are auto-granted.
* ``guarded`` / ``sensitive`` permissions require confirmation.
* ``dangerous`` permissions require explicit ``--allow-dangerous``.
* ``forbidden_by_default`` permissions are never auto-granted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rosclaw.adapter_registry import AdapterMetadata, check_server_name, check_text
from rosclaw.mcp.onboarding.schema import PermissionDecl, Permissions

AUTO_GRANT_LEVELS = {"safe"}
REQUIRES_CONFIRMATION_LEVELS = {"guarded", "sensitive"}
REQUIRES_EXPLICIT_FLAG_LEVELS = {"dangerous"}
FORBIDDEN_LEVELS = {"forbidden_by_default"}


@dataclass
class PermissionState:
    """Effective permission state for one MCP server."""

    granted: list[str] = field(default_factory=list)
    denied: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "granted": list(self.granted),
            "denied": list(self.denied),
            "pending": list(self.pending),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PermissionState:
        data = data or {}
        return cls(
            granted=list(data.get("granted", [])),
            denied=list(data.get("denied", [])),
            pending=list(data.get("pending", [])),
        )


class PermissionStore(AdapterMetadata[PermissionState]):
    """Read/write the MCP permission store."""

    FILENAME = "permissions.yaml"

    def decode(self, key: str, entry: dict[str, Any]) -> PermissionState:
        check_server_name(key)
        if entry.keys() != {"granted", "denied", "pending"}:
            raise ValueError
        seen: set[str] = set()
        for decisions in entry.values():
            if not isinstance(decisions, list):
                raise ValueError
            for value in decisions:
                if check_text(value) in seen:
                    raise ValueError
                seen.add(value)
        return PermissionState.from_dict(entry)

    def get(self, server_name: str) -> PermissionState:
        """Return the permission state for a server (creating if absent)."""
        return self.load().get(server_name, PermissionState())

    def _decide(self, server_name: str, permission_id: str, *, grant: bool) -> None:
        with self.edit() as servers:
            state = servers.setdefault(server_name, PermissionState())
            for decisions in (state.granted, state.denied, state.pending):
                if permission_id in decisions:
                    decisions.remove(permission_id)
            (state.granted if grant else state.denied).append(permission_id)

    def grant(self, server_name: str, permission_id: str) -> None:
        self._decide(server_name, permission_id, grant=True)

    def deny(self, server_name: str, permission_id: str) -> None:
        self._decide(server_name, permission_id, grant=False)

    def is_granted(self, server_name: str, permission_id: str) -> bool:
        """Check whether a permission is currently granted."""
        return permission_id in self.get(server_name).granted

    def is_denied(self, server_name: str, permission_id: str) -> bool:
        """Check whether a permission is currently denied."""
        return permission_id in self.get(server_name).denied

    def compute_effective(
        self,
        server_name: str,
        permissions: Permissions,
        allow_dangerous: bool = False,
    ) -> PermissionState:
        """Compute the effective permission state from the manifest model.

        Args:
            server_name: Server to compute permissions for.
            permissions: Manifest permission declaration.
            allow_dangerous: Whether dangerous permissions may be auto-granted.

        Returns:
            PermissionState with granted, denied, and pending lists.
        """
        stored = self.get(server_name)
        granted: list[str] = list(stored.granted)
        denied: list[str] = list(stored.denied)
        pending: list[str] = []

        def classify(decl: PermissionDecl) -> None:
            if decl.level in FORBIDDEN_LEVELS:
                if decl.id in granted:
                    granted.remove(decl.id)
                if decl.id in pending:
                    pending.remove(decl.id)
                if decl.id not in denied:
                    denied.append(decl.id)
            elif decl.id in granted or decl.id in denied or decl.id in pending:
                return
            elif decl.level in AUTO_GRANT_LEVELS:
                granted.append(decl.id)
            elif decl.level in REQUIRES_EXPLICIT_FLAG_LEVELS:
                if allow_dangerous:
                    granted.append(decl.id)
                else:
                    pending.append(decl.id)
            else:
                pending.append(decl.id)

        for decl in permissions.required:
            classify(decl)
        for decl in permissions.optional:
            classify(decl)

        return PermissionState(granted=granted, denied=denied, pending=pending)

    def apply_effective(
        self,
        server_name: str,
        permissions: Permissions,
        allow_dangerous: bool = False,
    ) -> PermissionState:
        """Compute and persist the effective permission state."""
        with self.edit() as servers:
            state = self.compute_effective(server_name, permissions, allow_dangerous)
            servers[server_name] = state
            return state

    def list_required_ungranted(
        self,
        server_name: str,
        permissions: Permissions,
    ) -> list[str]:
        """Return required permission IDs that are not effectively granted.

        Safe auto-grants are taken into account, so safe permissions do not
        appear in the result unless they were explicitly denied.
        """
        state = self.compute_effective(server_name, permissions)
        return [decl.id for decl in permissions.required if decl.id not in state.granted]
