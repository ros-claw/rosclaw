"""Seal read-only daemon observations as local, unprivileged Practice recordings."""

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
    from rosclaw.runtime.event import RuntimeEvent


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
    from rosclaw.contracts.observation import ros_stamp_ns, valid_observation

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
        if (
            not valid_observation(state, now=time.time())
            or state["daemon_instance_id"] != daemon
            or state["robot_id"] != robot
            or state["body_state"]["source"] != "ros1:limo_scan"
        ):
            raise ValueError("Invalid diagnostic laser sample or observer changed")
        body = state["body_state"]
        raw = body["raw"]
        stamp = ros_stamp_ns(raw["source_time"])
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


def _scan_events(
    robot: str,
    daemon: str,
    binding: dict[str, Any],
    samples: list[tuple[int, dict[str, Any]]],
) -> list[RuntimeEvent]:
    from rosclaw.runtime.event import RuntimeEvent

    return [
        RuntimeEvent(
            type="observation",
            source="runtime",
            robot=robot,
            body_id=binding["instance_id"],
            timestamp=datetime.fromtimestamp(body["raw"]["received_wall_time"], UTC),
            metadata={
                "source_timestamp_ns": stamp,
                "received_timestamp_ns": int(body["raw"]["received_wall_time"] * 1e9),
                "frame_id": body["raw"]["scan"]["frame_id"],
                "stream_id": body["source"],
            },
            payload={
                "observation": body,
                "mode": "diagnostic",
                "binding": binding,
                "daemon_instance_id": daemon,
                "usable_for_real_execution": False,
            },
        )
        for stamp, body in samples
    ]


def check_destination(path: Path) -> Path:
    from rosclaw.practice.writers.mcap_writer import McapWriter

    if not McapWriter.is_available():
        raise RuntimeError("Install rosclaw[recording] for MCAP capture")
    root = path.expanduser().absolute()
    if root.exists() or root.is_symlink() or not root.parent.is_dir():
        raise ValueError("Choose a new directory under an existing parent")
    return root


def seal_observations(root: Path, samples: list[RuntimeEvent]) -> dict[str, Any]:
    """Write one homogeneous stream, then verify the completed recording and catalog."""
    from rosclaw.practice.config import RecorderConfig
    from rosclaw.practice.recorder import PracticeRecorder
    from rosclaw.practice.storage.layout import generate_practice_id
    from rosclaw.practice.verifier import PracticeVerifier
    from rosclaw.runtime.bus import RuntimeBus
    from rosclaw.runtime.event import RuntimeEvent

    first = samples[0]
    root.mkdir(mode=0o700)
    pid = generate_practice_id()
    recorder = PracticeRecorder(
        RuntimeBus(),
        data_root=root,
        config=RecorderConfig(mcap_enabled=True, telemetry_enabled=False),
        publish_to_event_bus=False,
    )

    def boundary(kind: str, sample: RuntimeEvent, **payload: Any) -> None:
        recorder.on_event(
            RuntimeEvent(
                type=kind,
                source="runtime",
                robot=sample.robot,
                body_id=sample.body_id,
                timestamp=sample.timestamp,
                payload=payload,
            )
        )

    recorder.initialize()
    recorder.start()
    try:
        boundary("practice.start", first, practice_id=pid, skill_id=first.metadata.get("skill_id"))
        event_ids = [recorder.record_sample(sample) for sample in samples]
        boundary("practice.stop", samples[-1], outcome="UNKNOWN")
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
    report = PracticeVerifier(root).verify(pid, strict=True, required_event_types=[first.type])
    if not report.passed:
        raise RuntimeError("Practice artifacts failed strict verification")
    with summary.mcap_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "ok": True,
        "practice_id": pid,
        "event_ids": event_ids,
        "robot_id": first.robot,
        "evidence_domain": "UNKNOWN",
        "samples": len(samples),
        "duration_ms": summary.duration_ms,
        "mcap_path": str(summary.mcap_path),
        "sha256": digest,
        "recovery_sha256": summary.recovery_sha256,
        "usable_for_real_execution": False,
    }


def run_scan(args: argparse.Namespace) -> int:
    from rosclaw.daemon.client import DaemonClient

    try:
        if not args.socket.strip():
            raise ValueError("--socket requires the observer path")
        if not 1 <= args.samples <= 300:
            raise ValueError("--samples must be in [1, 300]")
        root = check_destination(args.out)
        client = DaemonClient(socket_path=args.socket)
        robot, daemon, binding = _binding(client)
        samples = _collect(client, robot, daemon, args.samples)
        if _binding(client) != (robot, daemon, binding):
            raise ValueError("Observer or Body binding changed during capture")
        result = seal_observations(root, _scan_events(robot, daemon, binding, samples))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, OverflowError) as exc:
        result = {"ok": False, "error": str(exc), "usable_for_real_execution": False}
    print(json.dumps(result) if args.json else result.get("error") or result["mcap_path"])
    return 0 if result["ok"] else 1
