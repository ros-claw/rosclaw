"""Camera skills can verify an existing capture without opening the camera."""

from __future__ import annotations

from typing import Any

from rosclaw.runtime.plugin import runtime_handler
from rosclaw.skill.builtins.realsense_capture_rgbd.runner import run

runtime_handler("realsense_capture_rgbd")(run)


@runtime_handler("scene_risk_scan")
def _handle_scene_risk_scan(params: dict[str, Any]) -> dict[str, Any]:
    """An unavailable perception backend provides no risk estimate."""
    return {
        "status": "blocked",
        "skill": "scene_risk_scan",
        "reason": "RISK_ASSESSMENT_UNAVAILABLE",
        "requires_guard": True,
    }
