"""User consent management for diagnostics and rich feedback."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import TelemetryConfig, is_product_telemetry_enabled
from .installation import InstallationManager
from .store import append_event


@dataclass
class ConsentState:
    """Aggregated consent state."""

    product_telemetry: bool
    diagnostics: bool
    rich_feedback: bool
    updated_at: str


class ConsentManager:
    """Read and write user consent for diagnostic/rich feedback upload."""

    def __init__(self, home: Path) -> None:
        self.home = Path(home)
        self.path = self.home / "feedback" / "consent" / "consent.json"
        self.audit_path = self.home / "feedback" / "consent" / "audit.jsonl"
        self.installation = InstallationManager(home)

    def ensure(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def show(self) -> ConsentState:
        install = self.installation.get_installation()
        consent = self._load_consent()
        return ConsentState(
            product_telemetry=is_product_telemetry_enabled(self.home),
            diagnostics=bool(
                install and install.diagnostics_enabled and consent.get("diagnostics", True) is True
            ),
            rich_feedback=bool(
                install
                and install.rich_feedback_enabled
                and consent.get("rich_feedback", True) is True
            ),
            updated_at=consent.get("updated_at", install.created_at if install else ""),
        )

    def set_product_telemetry(self, enabled: bool) -> None:
        config = TelemetryConfig.load(self.home)
        config.set_product_consent(enabled)
        if not enabled:
            self.installation.set_telemetry_enabled(False)
        config.save(self.home)
        if enabled:
            self.installation.set_telemetry_enabled(True)

    def set_diagnostics(self, enabled: bool) -> ConsentState:
        self.ensure()
        consent = self._load_consent()
        consent["diagnostics"] = enabled
        consent["updated_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        self.path.write_text(json.dumps(consent, indent=2, ensure_ascii=False), encoding="utf-8")
        self.installation.set_diagnostics_enabled(enabled)
        self._audit("set_diagnostics", {"enabled": enabled})
        return self.show()

    def set_rich_feedback(self, enabled: bool) -> ConsentState:
        self.ensure()
        consent = self._load_consent()
        consent["rich_feedback"] = enabled
        consent["updated_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        self.path.write_text(json.dumps(consent, indent=2, ensure_ascii=False), encoding="utf-8")
        self.installation.set_rich_feedback_enabled(enabled)
        self._audit("set_rich_feedback", {"enabled": enabled})
        return self.show()

    def revoke_all(self) -> ConsentState:
        self.set_product_telemetry(False)
        self.ensure()
        consent = {
            "diagnostics": False,
            "rich_feedback": False,
            "updated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        }
        self.path.write_text(json.dumps(consent, indent=2, ensure_ascii=False), encoding="utf-8")
        self.installation.set_diagnostics_enabled(False)
        self.installation.set_rich_feedback_enabled(False)
        self._audit("revoke_all", {})
        return self.show()

    def _load_consent(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (ValueError, OSError, RecursionError):
            pass
        return {"diagnostics": False, "rich_feedback": False}

    def _audit(self, action: str, details: dict[str, Any]) -> None:
        append_event(
            self.audit_path,
            {
                "action": action,
                "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                "details": details,
            },
        )
