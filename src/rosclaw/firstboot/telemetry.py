"""Telemetry and feedback configuration generation for ROSClaw First Boot."""

from __future__ import annotations

from pathlib import Path

import yaml

from rosclaw.feedback.config import FeedbackConfig, TelemetryConfig
from rosclaw.feedback.config import is_product_telemetry_enabled as is_product_telemetry_enabled


def generate_telemetry_yaml(home: Path, enabled: bool = False) -> Path:
    """Generate telemetry.yaml with the full v1 product telemetry spec."""
    config = TelemetryConfig.load(home)
    config.set_product_consent(enabled)
    return config.save(home)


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
