"""Feedback and telemetry directory layout helpers."""

from __future__ import annotations

from pathlib import Path

from rosclaw.firstboot.workspace import FEEDBACK_PATHS

TELEMETRY_DIRS = [p.removeprefix("telemetry/") for p in FEEDBACK_PATHS if p.startswith("telemetry/")]
FEEDBACK_DIRS = [p.removeprefix("feedback/") for p in FEEDBACK_PATHS if p.startswith("feedback/")]


def ensure_feedback_dirs(home: Path) -> None:
    """Create the telemetry and feedback directory trees under ``home``."""
    for rel in FEEDBACK_PATHS:
        (home / rel).mkdir(parents=True, exist_ok=True)
