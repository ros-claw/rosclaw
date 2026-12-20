"""Installation identity: UUID, anonymous ID derivation, consent persistence."""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rosclaw.utils.files import atomic_write_bytes

from .store import append_event


@dataclass
class Installation:
    """In-memory representation of installation.json."""

    installation_id: str
    created_at: str
    install_channel: str
    telemetry_enabled: bool
    diagnostics_enabled: bool
    rich_feedback_enabled: bool
    schema_version: str = "rosclaw.installation.v1"
    is_new: bool = False


class InstallationManager:
    """Manage the local installation identity and consent flags."""

    def __init__(self, home: Path) -> None:
        self.home = Path(home)
        self.path = self.home / "config" / "installation.json"
        self.salt_path = self.home / "telemetry" / "local_salt"
        self.audit_path = self.home / "feedback" / "consent" / "audit.jsonl"

    def ensure_installation(
        self,
        install_channel: str = "stable",
        telemetry_enabled: bool = False,
        diagnostics_enabled: bool = False,
        rich_feedback_enabled: bool = False,
    ) -> Installation:
        """Create or update installation.json and salt."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.salt_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)

        data = self._load_raw()
        is_new = not data.get("installation_id")
        if is_new:
            data["installation_id"] = str(uuid.uuid4())
            data["created_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        if is_new or not self._read_salt():
            self._new_salt()

        data["schema_version"] = "rosclaw.installation.v1"
        data["install_channel"] = install_channel
        data["telemetry_enabled"] = telemetry_enabled
        data["diagnostics_enabled"] = diagnostics_enabled
        data["rich_feedback_enabled"] = rich_feedback_enabled
        data["updated_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")

        self._save(data)
        self._audit(
            "ensure_installation",
            {
                "telemetry_enabled": telemetry_enabled,
                "diagnostics_enabled": diagnostics_enabled,
                "rich_feedback_enabled": rich_feedback_enabled,
            },
        )
        installation = self._to_installation(data)
        installation.is_new = is_new
        return installation

    def get_installation(self) -> Installation | None:
        data = self._load_raw()
        if not data.get("installation_id"):
            return None
        return self._to_installation(data)

    def _read_salt(self) -> str | None:
        try:
            salt = self.salt_path.read_text(encoding="utf-8").strip()
            if len(salt) == 64 and len(bytes.fromhex(salt)) == 32:
                return salt
        except (ValueError, OSError):
            pass
        return None

    def _new_salt(self) -> None:
        atomic_write_bytes(self.salt_path, (uuid.uuid4().hex + uuid.uuid4().hex).encode())

    def get_anonymous_installation_id(self, *, require_consent: bool = False) -> str | None:
        """Return a stable anonymous ID: rci_ + HMAC_SHA256(installation_id, salt)[0:32]."""
        data = self._load_raw()
        install_id = data.get("installation_id")
        if not install_id or (require_consent and data.get("telemetry_enabled") is not True):
            return None
        salt = self._read_salt()
        if not salt:
            return None
        digest = hmac.new(
            salt.encode("utf-8"),
            install_id.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return f"rci_{digest[:32]}"

    def set_telemetry_enabled(self, enabled: bool) -> None:
        data = self._load_raw()
        if not data.get("installation_id"):
            self.ensure_installation(telemetry_enabled=enabled)
            return
        if enabled and not self._read_salt():
            self._new_salt()
        data["telemetry_enabled"] = enabled
        data["updated_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        self._save(data)
        self._audit("set_telemetry_enabled", {"enabled": enabled})

    def set_diagnostics_enabled(self, enabled: bool) -> None:
        data = self._load_raw()
        if not data.get("installation_id"):
            self.ensure_installation(diagnostics_enabled=enabled)
            return
        data["diagnostics_enabled"] = enabled
        data["updated_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        self._save(data)
        self._audit("set_diagnostics_enabled", {"enabled": enabled})

    def set_rich_feedback_enabled(self, enabled: bool) -> None:
        data = self._load_raw()
        if not data.get("installation_id"):
            self.ensure_installation(rich_feedback_enabled=enabled)
            return
        data["rich_feedback_enabled"] = enabled
        data["updated_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        self._save(data)
        self._audit("set_rich_feedback_enabled", {"enabled": enabled})

    def reset_installation_id(self) -> Installation:
        """Rotate installation ID and salt; old telemetry is no longer associable."""
        new_id = str(uuid.uuid4())
        previous = self._load_raw()
        self._new_salt()
        data = {
            "schema_version": "rosclaw.installation.v1",
            "installation_id": new_id,
            "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "updated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "install_channel": previous.get("install_channel", "stable"),
            "telemetry_enabled": previous.get("telemetry_enabled") is True,
            "diagnostics_enabled": previous.get("diagnostics_enabled") is True,
            "rich_feedback_enabled": previous.get("rich_feedback_enabled") is True,
        }
        self._save(data)
        self._audit("reset_installation_id", {"new_installation_id_prefix": new_id[:8]})
        return self._to_installation(data)

    def _save(self, data: dict[str, Any]) -> None:
        atomic_write_bytes(self.path, json.dumps(data, indent=2, ensure_ascii=False).encode())

    def _load_raw(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if (
                not isinstance(data, dict)
                or data.get("schema_version") != "rosclaw.installation.v1"
            ):
                return {}
            identity = data.get("installation_id")
            if not isinstance(identity, str) or str(uuid.UUID(identity)) != identity:
                return {}
            return data
        except (ValueError, OSError, RecursionError):
            return {}

    def _to_installation(self, data: dict[str, Any]) -> Installation:
        return Installation(
            installation_id=data["installation_id"],
            created_at=data.get("created_at", ""),
            install_channel=data.get("install_channel", "stable"),
            telemetry_enabled=data.get("telemetry_enabled") is True,
            diagnostics_enabled=data.get("diagnostics_enabled") is True,
            rich_feedback_enabled=data.get("rich_feedback_enabled") is True,
            schema_version=data.get("schema_version", "rosclaw.installation.v1"),
        )

    def _audit(self, action: str, details: dict[str, Any]) -> None:
        append_event(
            self.audit_path,
            {
                "action": action,
                "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                "details": details,
            },
        )
