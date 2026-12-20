"""Import an existing RGB-D action. The daemon owns all file and device access."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rosclaw.runtime.event import RuntimeEvent


CAMERA_SKILL = "realsense_capture_rgbd"
# The archive reader accepts 16 MiB decoded chunks. Leave room for MCAP and JSON.
_MAX_INLINE_PIXELS = 2_400_000


def configure_run_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--robot", required=True, help="Exact body ID on the original action")
    parser.add_argument("--skill", required=True, help=CAMERA_SKILL)
    parser.add_argument("--action-id", help="Original completed camera.capture_rgbd action")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output-root", help="New private recording directory")
    output.add_argument("--data-root", help="Alias for --output-root")
    connection = parser.add_mutually_exclusive_group()
    connection.add_argument("--workspace", help="ROSClaw workspace with the original daemon socket")
    connection.add_argument("--socket", help="Path to the original daemon socket")
    parser.add_argument("--json", action="store_true", help="Print a summary without image data")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Generate a fixture with a local linked camera profile. Omit --action-id",
    )
    parser.add_argument("--provider", help="Only mock_vlm with --mock")
    for retired in ("--robot-type", "--task", "--capability"):
        parser.add_argument(retired, help=argparse.SUPPRESS)


def _frame(
    action_id: str, body_id: str, report: dict[str, Any], pair: dict[str, bytes]
) -> RuntimeEvent:
    from rosclaw.evidence.rgbd import capture_timestamp, decode_png, rgbd_dimensions
    from rosclaw.practice.schemas import RGBDFramePayload, datetime_to_ns
    from rosclaw.runtime.event import RuntimeEvent

    received = datetime.now(UTC)
    metrics = report["metrics"]
    captured = capture_timestamp(report["captured_at"])
    size = rgbd_dimensions(metrics)
    if (
        report.get("verified") is not True
        or report["action_id"] != action_id
        or report["body_id"] != body_id
        or report["capability_id"] != "camera.capture_rgbd"
        or not re.fullmatch("[0-9a-f]{64}", report["body_snapshot_hash"])
        or not re.fullmatch("[0-9a-f]{64}", report["receipt_sha256"])
        or captured is None
        or size is None
        or metrics.get("timestamp_source") != "host_capture_completed"
    ):
        raise ValueError("Invalid or mismatched camera observation")
    if size[0] * size[1] > _MAX_INLINE_PIXELS:
        raise ValueError("Single-frame recordings support at most 2,400,000 pixels")
    hashes = {key: "sha256:" + hashlib.sha256(pair[key]).hexdigest() for key in ("color", "depth")}
    if hashes != report["artifact_hashes"]:
        raise ValueError("PNG digests differ from the verified receipt")

    def plane(name: str) -> str:
        raw = decode_png(pair[name], name, size, pixels=True)
        return base64.b64encode(raw).decode("ascii")

    frame = RGBDFramePayload(
        camera_id=body_id,
        width=size[0],
        height=size[1],
        rgb8=plane("color"),
        depth_16uc1_le=plane("depth"),
        rgb_encoding="rgb8",
        depth_encoding="16UC1",
        depth_unit_m=metrics.get("depth_scale"),
        body_revision=report["body_snapshot_hash"],
    )
    return RuntimeEvent(
        type="camera.rgbd_frame",
        source="camera",
        timestamp=received,
        body_id=body_id,
        robot=body_id,
        metadata={
            "skill_id": CAMERA_SKILL,
            "action_id": action_id,
            "stream_id": report["capability_id"],
            "clock_id": "host_utc",
            "source_timestamp_ns": datetime_to_ns(captured),
            "received_timestamp_ns": datetime_to_ns(received),
            "quality": {
                "receipt_sha256": report["receipt_sha256"],
                "artifact_hashes": hashes,
                "timestamp_source": metrics["timestamp_source"],
                "usable_for_real_execution": False,
            },
        },
        payload=frame.model_dump(exclude_none=True),
    )


def _read(args: argparse.Namespace) -> dict[str, Any]:
    from rosclaw.daemon.client import DaemonClient
    from rosclaw.firstboot.workspace import resolve_home
    from rosclaw.practice.diagnostics import check_destination, seal_observations

    action_id = getattr(args, "action_id", None)
    if (
        args.skill != CAMERA_SKILL
        or args.robot == "current"
        or not all(
            isinstance(v, str) and v.strip() and v == v.strip() and len(v) <= 160
            for v in (args.robot, action_id)
        )
    ):
        raise ValueError(
            f"Use --skill {CAMERA_SKILL}, --robot with the exact body ID and --action-id "
            "from a completed camera.capture_rgbd action"
        )
    if any(
        getattr(args, key, None) is not None
        for key in ("provider", "capability", "task", "robot_type")
    ):
        raise ValueError(
            "Import records only the original camera observation. Omit provider and task options"
        )
    output = args.output_root or args.data_root
    if not output:
        raise ValueError("Specify --output-root for the private recording")
    root = check_destination(Path(output))
    if any(v is not None and not v.strip() for v in (args.workspace, args.socket)):
        raise ValueError("Provide a non-empty workspace or socket")
    path = resolve_home(args.workspace) / "run/rosclawd.sock" if args.workspace else args.socket
    report, pair = DaemonClient(socket_path=path).read_rgbd(args.action_id, args.robot)
    sample = _frame(args.action_id, args.robot, report, pair)
    summary = seal_observations(root, [sample])
    return {
        **summary,
        "action_id": args.action_id,
        "event_id": summary["event_ids"][0],
        "timestamp_ns": str(sample.metadata["received_timestamp_ns"]),
        "recording_search": {
            "modality": "visual",
            "event_id": summary["event_ids"][0],
            "log_time_ns": str(sample.metadata["received_timestamp_ns"]),
            "pixels_uv": [[0, 0]],
        },
        "receipt_sha256": report["receipt_sha256"],
    }


def run_capture(args: argparse.Namespace) -> int:
    from rosclaw.daemon.client import DaemonClientError

    try:
        if getattr(args, "mock", False):
            from rosclaw.practice.camera_fixture import run

            result = run(args)
        else:
            result = _read(args)
    except DaemonClientError as exc:
        message = (
            "Image export is disabled for this account. Check the daemon --rgbd-export-uid setting"
            if exc.code == "RGBD_EXPORT_DENIED"
            else "Check the original daemon, action, body and image files"
        )
        result = {
            "ok": False,
            "code": exc.code,
            "error": message,
            "usable_for_real_execution": False,
        }
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, OverflowError) as exc:
        result = {"ok": False, "error": str(exc), "usable_for_real_execution": False}
    print(
        json.dumps(result)
        if args.json
        else result.get("error") or result.get("mcap_path") or result["artifact_dir"]
    )
    return 0 if result["ok"] else 1
