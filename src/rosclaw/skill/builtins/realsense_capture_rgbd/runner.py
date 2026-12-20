"""Verify a completed RGB-D action. Only rosclawd can start a camera pipeline."""

from __future__ import annotations

from typing import Any


def run(params: dict[str, Any]) -> dict[str, Any]:
    from rosclaw.contracts.common import fact_digest
    from rosclaw.daemon.client import DaemonClient, DaemonClientError, recheck_rgbd
    from rosclaw.firstboot.workspace import resolve_home

    action_id = params.get("action_id")
    body_id = params.get("body_id")
    base = {"skill": "realsense_capture_rgbd", "capability_id": "camera.capture_rgbd"}
    if body_id == "current" or not all(
        isinstance(x, str) and x.strip() and x == x.strip() for x in (action_id, body_id)
    ):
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
        client = DaemonClient(socket_path=socket)
        receipt = client.get_execution_receipt(action_id)["receipt"]
        if receipt.get("body_id") != body_id:
            return {**base, "status": "error", "reason": "RGBD_NOT_BOUND"}
        report = recheck_rgbd(client, action_id, receipt)
        report["receipt_sha256"] = fact_digest(receipt)
    except DaemonClientError as exc:
        return {
            **base,
            "status": "error",
            "reason": exc.code,
            "message": "Check the action receipt and original RGB-D files.",
        }
    except (ValueError, RuntimeError, OSError, TypeError, KeyError):
        return {**base, "status": "error", "reason": "INVALID_DAEMON_CONFIGURATION"}
    return {**base, **report, "status": "success", "frames": report["artifacts"]}
