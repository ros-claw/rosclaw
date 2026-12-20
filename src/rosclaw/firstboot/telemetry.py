"""Telemetry and feedback configuration generation for ROSClaw First Boot."""

from __future__ import annotations

from pathlib import Path

import yaml

from rosclaw.feedback.config import FeedbackConfig, TelemetryConfig
from rosclaw.feedback.config import is_product_telemetry_enabled as is_product_telemetry_enabled
from rosclaw.feedback.installation import InstallationManager
from rosclaw.utils.files import atomic_write_bytes

from .config import read_yaml_mapping
from .workspace import SetupError, read_json_mapping


def check_feedback_settings(home: Path) -> dict:
    """Preflight before setup writes any identity, config or consent records."""
    manager = InstallationManager(home)
    if manager.path.exists():
        read_json_mapping(home, "config/installation.json")
        if manager.get_installation() is None:
            raise SetupError("config/installation.json", "Review the installation ID and schema.")
    read_yaml_mapping(
        home, "config/feedback.yaml", ("mode", "retention", "collect", "redaction", "upload")
    )
    return read_yaml_mapping(
        home,
        "config/telemetry.yaml",
        ("mode", "identity", "product_telemetry", "diagnostics", "rich_feedback", "upload"),
    )


def generate_telemetry_yaml(
    home: Path, enabled: bool = False, *, existing: dict | None = None
) -> Path:
    """Generate telemetry.yaml with the full v1 product telemetry spec."""
    if existing is None:
        existing = check_feedback_settings(home)
    config = TelemetryConfig(
        **{key: existing[key] for key in TelemetryConfig.__dataclass_fields__ if key in existing}
    )
    config.set_product_consent(enabled)
    path = home / "config/telemetry.yaml"
    atomic_write_bytes(
        path,
        yaml.safe_dump(existing | config.to_dict(), sort_keys=False, allow_unicode=True).encode(),
    )
    return path


def generate_feedback_yaml(home: Path) -> Path:
    """Create defaults only on first use. Retain local sharing and recipient choices."""
    path = home / "config" / "feedback.yaml"
    return path if path.exists() or path.is_symlink() else FeedbackConfig().save(home)


def load_telemetry_yaml(home: Path) -> dict:
    """Load telemetry.yaml if present, returning an empty dict on error."""
    path = home / "config" / "telemetry.yaml"
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (yaml.YAMLError, OSError, UnicodeError, RecursionError):
        return {}
