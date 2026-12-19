"""Bounded capture of an existing observer's scan summaries. No southbound access."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rosclaw.daemon.client import DaemonClient


def configure_scan_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--socket", required=True, help="Dedicated limo-scan observer socket")
    parser.add_argument("--samples", type=int, default=5, help="Distinct source stamps (1–300)")
    parser.add_argument("--out", type=Path, required=True, help="New practice data directory")
    parser.add_argument("--json", action="store_true", help="Print a JSON summary")


def _binding(client: DaemonClient) -> tuple[str, str, dict[str, Any]]:
    from rosclaw.daemon.client import project_daemon_status

    status = project_daemon_status(client.get_runtime_status())
    robot, daemon = status["robot_id"], status["daemon_instance_id"]
    if not (
        robot
        and daemon
        and status.get("observe_only") == "limo-scan"
        and status["running"] is True
        and status["supervision_state"] == "DISARMED"
        and status["hardware_actions_executed"] == 0
    ):
        raise ValueError("Expected a running, disarmed limo-scan observer")
    inventory = client.get_capability_inventory()
    body = inventory["body"]
    if not (
        inventory["inventory_owner"] == "rosclawd"
        and inventory["robot_id"] == robot
        and inventory["daemon_instance_id"] == daemon
        and inventory["usable_for_real_execution"] is False
        and body["configured"] is True
        and body["actuation"] == "forbidden"
        and body["adapter_status"] == "installed"
        and all(
            isinstance(body[k], str) and body[k].strip()
            for k in (
                "instance_id",
                "pack_ref",
                "manifest_digest",
                "body_snapshot_hash",
                "adapter_revision",
            )
        )
    ):
        raise ValueError("Missing diagnostic Body binding")
    return robot, daemon, body


def _collect(
    client: DaemonClient, robot: str, daemon: str, count: int
) -> list[tuple[int, dict[str, Any]]]:
    from rosclaw.contracts.observation import LIMO_SCAN_MAX_AGE_MS, ros_stamp_ns

    samples: list[tuple[int, dict[str, Any]]] = []
    deadline = 0.0
    while len(samples) < count:
        if samples:
            time.sleep(0.2)
            if time.monotonic() >= deadline:
                raise TimeoutError("No distinct laser sample within 3 seconds")
            state = client.get_robot_state(wait_for_first_sec=0)
            if time.monotonic() >= deadline:
                raise TimeoutError("Late laser sample after 3 seconds")
        else:
            state = client.get_robot_state()
        body = state["body_state"]
        raw = body["raw"]
        stamp = ros_stamp_ns(raw["source_time"])
        now = time.time()
        scan = raw["scan"]
        if not (
            state["observation_owner"] == "rosclawd"
            and state["daemon_instance_id"] == daemon
            and state["robot_id"] == body["robot_id"] == robot
            and state["trust_level"] == "DIAGNOSTIC"
            and state["mode"] == "diagnostic"
            and state["is_stale"] is False
            and state["usable_for_real_execution"] is False
            and state["readiness"] == state["body_sense"] == {}
            and body["source"] == "ros1:limo_scan"
            and raw["source_clock"] == "ros_unspecified"
            and stamp / 1_000_000_000 == body["timestamp"] <= raw["received_wall_time"] <= now
            and 0 <= state["age_ms"] <= LIMO_SCAN_MAX_AGE_MS
            and (now - body["timestamp"]) * 1000 <= LIMO_SCAN_MAX_AGE_MS
            and isinstance(scan["frame_id"], str)
            and scan["frame_id"].strip()
            and 0 < scan["valid_count"] <= scan["sample_count"] <= 8192
            and 0 <= scan["range_min_m"] <= scan["nearest_return_m"] <= scan["range_max_m"]
        ):
            raise ValueError("Invalid diagnostic laser sample or observer changed")
        if samples:
            previous, last = samples[-1]
            if stamp == previous and body == last:
                continue
            if (
                stamp <= previous
                or raw["received_wall_time"] <= last["raw"]["received_wall_time"]
                or raw["scan"]["frame_id"] != last["raw"]["scan"]["frame_id"]
            ):
                raise ValueError("Inconsistent laser sequence or frame")
        samples.append((stamp, body))
        deadline = time.monotonic() + 3
    return samples


def _seal(
    root: Path,
    robot: str,
    daemon: str,
    binding: dict[str, Any],
    samples: list[tuple[int, dict[str, Any]]],
) -> dict[str, Any]:
    from rosclaw.practice.config import RecorderConfig
    from rosclaw.practice.recorder import PracticeRecorder
    from rosclaw.practice.storage.layout import generate_practice_id
    from rosclaw.practice.verifier import PracticeVerifier
    from rosclaw.runtime.bus import RuntimeBus
    from rosclaw.runtime.event import RuntimeEvent

    root.mkdir(mode=0o700)
    pid = generate_practice_id()
    recorder = PracticeRecorder(
        RuntimeBus(),
        data_root=root,
        config=RecorderConfig(mcap_enabled=True),
        publish_to_event_bus=False,
    )

    def emit(kind: str, body: dict[str, Any], payload: dict[str, Any], **metadata: Any) -> None:
        received = body["raw"]["received_wall_time"]
        recorder.on_event(
            RuntimeEvent(
                type=kind,
                source="runtime",
                robot=robot,
                body_id=binding["instance_id"],
                timestamp=datetime.fromtimestamp(received, UTC),
                metadata=metadata,
                payload=payload,
            )
        )

    recorder.initialize()
    recorder.start()
    try:
        emit("practice.start", samples[0][1], {"practice_id": pid})
        for stamp, body in samples:
            emit(
                "observation",
                body,
                {
                    "observation": body,
                    "mode": "diagnostic",
                    "binding": binding,
                    "daemon_instance_id": daemon,
                    "usable_for_real_execution": False,
                },
                source_timestamp_ns=stamp,
                received_timestamp_ns=int(body["raw"]["received_wall_time"] * 1e9),
                frame_id=body["raw"]["scan"]["frame_id"],
                stream_id=body["source"],
            )
        emit("practice.stop", samples[-1][1], {"outcome": "UNKNOWN"})
    finally:
        recorder.stop()
    summary = recorder.summary
    barrier = recorder.last_flush_barrier or {}
    if (
        not barrier.get("ok")
        or barrier.get("mcap_recording", {}).get("status") != "sealed"
        or summary is None
        or not summary.recovery_sha256
        or summary.mcap_path is None
        or summary.event_count != len(samples)
    ):
        raise RuntimeError("Recording failed verification. Do not ingest this directory")
    report = PracticeVerifier(root).verify(pid, strict=True, required_event_types=["observation"])
    if not report.passed:
        raise RuntimeError("Practice artifacts failed strict verification")
    with summary.mcap_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "ok": True,
        "practice_id": pid,
        "robot_id": robot,
        "samples": len(samples),
        "duration_ms": summary.duration_ms,
        "mcap_path": str(summary.mcap_path),
        "sha256": digest,
        "recovery_sha256": summary.recovery_sha256,
        "usable_for_real_execution": False,
    }


def run_scan(args: argparse.Namespace) -> int:
    from rosclaw.daemon.client import DaemonClient
    from rosclaw.practice.writers.mcap_writer import McapWriter

    try:
        if not args.socket.strip():
            raise ValueError("--socket requires the observer path")
        if not 1 <= args.samples <= 300:
            raise ValueError("--samples must be in [1, 300]")
        if not McapWriter.is_available():
            raise RuntimeError("Install rosclaw[recording] for MCAP capture")
        root = args.out.expanduser().absolute()
        if root.exists() or root.is_symlink() or not root.parent.is_dir():
            raise ValueError("--out must be a new directory under an existing parent")
        client = DaemonClient(socket_path=args.socket)
        robot, daemon, binding = _binding(client)
        samples = _collect(client, robot, daemon, args.samples)
        if _binding(client) != (robot, daemon, binding):
            raise ValueError("Observer or Body binding changed during capture")
        result = _seal(root, robot, daemon, binding, samples)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, OverflowError) as exc:
        result = {"ok": False, "error": str(exc), "usable_for_real_execution": False}
    print(json.dumps(result) if args.json else result.get("error") or result["mcap_path"])
    return 0 if result["ok"] else 1
