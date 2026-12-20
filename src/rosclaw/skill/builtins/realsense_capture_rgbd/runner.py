"""Verify a completed RGB-D action. Only rosclawd can start a camera pipeline."""

from __future__ import annotations

from typing import Any


def run(params: dict[str, Any]) -> dict[str, Any]:
    from rosclaw.daemon.client import DaemonClient, DaemonClientError
    from rosclaw.firstboot.workspace import resolve_home

    action_id = params.get("action_id")
    body_id = params.get("body_id")
    base = {"skill": "realsense_capture_rgbd", "capability_id": "camera.capture_rgbd"}
    if not all(isinstance(x, str) and x.strip() for x in (action_id, body_id)):
        return {
            **base,
            "status": "blocked",
            "reason": "GUARDED_CAPTURE_REQUIRED",
            "message": (
                "Use request_guarded_action for camera.capture_rgbd with "
                "required_evidence=PHYSICALLY_OBSERVED. Supply the original action_id "
                "and exact body_id here to recheck both images."
            ),
        }
    if params.keys() - {"body_id", "action_id", "workspace"}:
        return {**base, "status": "blocked", "reason": "UNSUPPORTED_CAPTURE_OVERRIDE"}
    workspace = params.get("workspace")
    if workspace is not None and (not isinstance(workspace, str) or not workspace.strip()):
        return {**base, "status": "error", "reason": "INVALID_WORKSPACE"}
    try:
        socket = resolve_home(workspace) / "run/rosclawd.sock" if workspace else None
        report = DaemonClient(socket_path=socket).verify_rgbd(action_id, body_id)
    except DaemonClientError as exc:
        return {**base, "status": "error", "reason": exc.code, "message": exc.message}
    except (ValueError, RuntimeError, OSError):
        return {**base, "status": "error", "reason": "INVALID_DAEMON_CONFIGURATION"}
    report.pop("daemon_peer", None)
    return {**base, **report, "status": "success", "frames": report["artifacts"]}
