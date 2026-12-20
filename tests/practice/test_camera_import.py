"""A camera import can only read an existing action and seal an unprivileged copy."""

import hashlib
import io
import json
import struct
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from rosclaw.daemon.client import DaemonClient, DaemonRequestError
from rosclaw.entrypoint import _dispatch
from rosclaw.practice.schemas import datetime_to_ns, decode_rgbd_planes
from rosclaw.practice.writers.mcap_writer import McapWriter

mcap = pytest.mark.skipif(not McapWriter.is_available(), reason="MCAP is optional")


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "unused"))
    root = tmp_path / "archive"
    args = [
        "practice",
        "run",
        "--skill",
        "realsense_capture_rgbd",
        "--robot",
        "cam1",
        "--action-id",
        "snap-a",
        "--output-root",
        str(root),
        "--json",
    ]
    pair = {}
    for k, mode, values in [
        ("color", "RGB", [(12, 34, 56), (231, 7, 1)]),
        ("depth", "I", [0, 53521]),
    ]:
        im = Image.new(mode, (2, 1))
        for idx, val in enumerate(values):
            im.putpixel((idx, 0), val)
        out = io.BytesIO()
        im.convert("I;16" if k == "depth" else mode).save(out, format="PNG")
        pair[k] = out.getvalue()
    report = {
        "action_id": "snap-a",
        "body_id": "cam1",
        "verified": True,
        "capability_id": "camera.capture_rgbd",
        "body_snapshot_hash": "a" * 64,
        "receipt_sha256": "b" * 64,
        "captured_at": "2026-11-20T16:01:02.432109Z",
        "metrics": {
            "width": 2,
            "height": 1,
            "aligned": True,
            "depth_scale": 0.00025,
            "timestamp_source": "host_capture_completed",
        },
        "artifact_hashes": {k: "sha256:" + hashlib.sha256(v).hexdigest() for k, v in pair.items()},
        "artifacts": {"color": "file:///original/private", "depth": "file:///original/other"},
    }
    worker = Mock(return_value=(report, pair))
    monkeypatch.setattr(DaemonClient, "read_rgbd", worker)
    monkeypatch.setattr(DaemonClient, "call", lambda *a: pytest.fail("unexpected daemon operation"))
    return args, root, worker, report, pair


@mcap
def test_verified_capture_to_sealed_mcap(sample, capsys):
    from mcap.reader import make_reader

    from rosclaw.storage.outbox import OutboxStore
    from rosclaw.storage.practice_recording_facts import stage_practice_recording

    args, root, read, report, pair = sample
    assert _dispatch(args) == 0
    read.assert_called_once_with("snap-a", "cam1")
    stdout = capsys.readouterr().out
    assert "/original/" not in stdout and "rgb8" not in stdout
    summary = json.loads(stdout)
    assert summary["samples"] == 1 and summary["duration_ms"] == 0
    assert summary["action_id"] == "snap-a" and summary["robot_id"] == "cam1"
    assert summary["receipt_sha256"] == report["receipt_sha256"]
    assert summary["usable_for_real_execution"] is False
    assert summary["evidence_domain"] == "UNKNOWN"
    assert root.stat().st_mode & 0o777 == 0o700
    path = Path(summary["mcap_path"])
    assert path.is_relative_to(root)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == summary["sha256"]
    with path.open("rb") as stream:
        (event,) = [json.loads(m.data) for _, _, m in make_reader(stream).iter_messages()]
    assert (path.parent.parent / "recovery.json").is_file()
    assert (
        hashlib.sha256((path.parent.parent / "recovery.json").read_bytes()).hexdigest()
        == summary["recovery_sha256"]
    )
    assert summary["event_id"] == event["event_id"]
    assert summary["recording_search"] == {
        "modality": "visual",
        "event_id": event["event_id"],
        "log_time_ns": str(event["timestamp_ns"]),
        "pixels_uv": [[0, 0]],
    }
    assert "/original/" not in json.dumps(event)
    assert event["event_type"] == "camera.rgbd_frame" and event["source"] == "camera"
    assert event["body_id"] == event["robot_id"] == "cam1"
    assert event["skill_id"] == "realsense_capture_rgbd" and event["action_id"] == "snap-a"
    assert event["source_timestamp_ns"] == datetime_to_ns(
        datetime.fromisoformat(report["captured_at"])
    )
    assert event["received_timestamp_ns"] == event["timestamp_ns"]
    assert event["clock_id"] == "host_utc"
    for key in ("clock_epoch", "frame_id", "calibration_revision", "tf_revision", "map_revision"):
        assert event.get(key) is None
    assert event["quality"]["evidence_domain"] == "UNKNOWN"
    assert event["quality"]["receipt_sha256"] == report["receipt_sha256"]
    assert event["quality"]["artifact_hashes"] == report["artifact_hashes"]
    assert event["quality"]["timestamp_source"] == "host_capture_completed"
    payload = event["payload"]
    assert payload["depth_unit_m"] == 0.00025 and payload["body_revision"] == "a" * 64
    assert not payload.get("rectified") and not payload.get("intrinsics")
    assert decode_rgbd_planes(payload) == (
        bytes([12, 34, 56, 231, 7, 1]),
        struct.pack("<2H", 0, 53521),
    )
    spool = OutboxStore(str(root.parent / "queue"))
    try:
        fact = stage_practice_recording(
            root,
            summary["practice_id"],
            scope_id="team",
            outbox=spool,
            index_chunks=True,
        )
        assert fact["asset"]["sha256"] == summary["sha256"]
        assert fact["body_id"] == "cam1" and fact["evidence_domain"] == "UNKNOWN"
        from rosclaw.contracts.physical_memory import PhysicalMemoryQuery
        from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade

        store = Mock()
        store.find_practice_recordings.return_value = [fact]
        query = PhysicalMemoryQuery.model_validate(
            {
                "body_id": "cam1",
                "allowed_domains": ["UNKNOWN"],
                "practice_id": summary["practice_id"],
                "recording_search": {
                    "modality": "visual",
                    "event_id": summary["event_id"],
                    "log_time_ns": summary["timestamp_ns"],
                    "pixels_uv": [[1, 0]],
                },
            }
        )
        result = build_retrieval_facade().retrieve_physical(
            query, store=store, trusted_scope_id="team", recordings_root=root
        )
        (hit,) = result["hits"]
        assert hit["value"]["window"]["matches"][0]["pixels"] == [
            {"uv": [1, 0], "rgb8": [231, 7, 1], "depth_raw": 53521, "camera_xyz_m": None}
        ]
        assert hit["usable_for_real_execution"] is False
    finally:
        spool.close()


@mcap
@pytest.mark.parametrize(
    "fault",
    [
        "existing",
        "link",
        "missing",
        "identity",
        "body",
        "scale",
        "color",
        "depth",
        "timestamp",
        "clock",
        "size",
        "limit",
        "binding",
        "unaligned",
        "denied",
        "provider",
        "bad_action",
        "alias",
        "blank_socket",
        "wrong_skill",
        "hash",
        "verified",
    ],
)
def test_stop_before_writing_on_ambiguous_or_invalid_input(sample, fault, capsys):
    args, root, read, report, pair = sample
    if fault == "existing":
        root.mkdir()
    if fault == "link":
        root.symlink_to(root.parent / "missing")
    if fault == "missing":
        args[args.index(str(root))] = str(root / "other")
    if fault == "alias":
        args[args.index("cam1")] = "current"
    if fault == "bad_action":
        args[args.index("snap-a")] = " "
    if fault == "provider":
        args += ["--provider", "cloud"]
    if fault == "blank_socket":
        args += ["--socket", ""]
    if fault == "wrong_skill":
        args[args.index("realsense_capture_rgbd")] = "other"
    if fault == "denied":
        read.side_effect = DaemonRequestError("RGBD_EXPORT_DENIED", "/original/private")
    if fault == "identity":
        report["action_id"] = "different"
    if fault == "body":
        report["body_id"] = "different"
    if fault == "verified":
        report["verified"] = False
    if fault == "scale":
        report["metrics"]["depth_scale"] = True
    if fault == "size":
        report["metrics"]["width"] = 1
    if fault == "limit":
        report["metrics"].update(width=3840, height=2160)
    if fault == "timestamp":
        report["captured_at"] = "2009-01-01"
    if fault == "clock":
        report["metrics"]["timestamp_source"] = "invented"
    if fault == "unaligned":
        report["metrics"]["aligned"] = False
    if fault == "binding":
        report["body_snapshot_hash"] = ""
    if fault == "hash":
        report["artifact_hashes"]["depth"] = "sha256:" + "f" * 64
    if fault in ("color", "depth"):
        pair[fault] = b"PNG"
        report["artifact_hashes"][fault] = "sha256:" + hashlib.sha256(b"PNG").hexdigest()
    assert _dispatch(args) == 1
    stdout = capsys.readouterr().out
    assert "/original/" not in stdout
    result = json.loads(stdout)
    assert result["ok"] is False and not result["usable_for_real_execution"]
    if fault in {
        "existing",
        "link",
        "missing",
        "alias",
        "wrong_skill",
        "provider",
        "blank_socket",
        "bad_action",
    }:
        read.assert_not_called()
    else:
        read.assert_called_once()
    if fault == "denied":
        assert result["code"] == "RGBD_EXPORT_DENIED" and "--rgbd-export-uid" in result["error"]
    if fault == "limit":
        assert "pixels" in result["error"]
    assert not root.exists() or not list(root.iterdir())


def test_missing_mcap_is_actionable_before_connecting(sample, monkeypatch, capsys):
    args, root, read, *_ = sample
    monkeypatch.setattr(McapWriter, "is_available", staticmethod(lambda: False))
    assert _dispatch(args) == 1
    assert "rosclaw[recording]" in json.loads(capsys.readouterr().out)["error"]
    read.assert_not_called()
    assert not root.exists()


def test_cli_is_a_thin_client(tmp_path):
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from rosclaw.entrypoint import _dispatch
assert _dispatch(sys.argv[1:]) == 1
assert not set(sys.modules).intersection(["rosclaw.cli","rosclaw.daemon.service",
    "rosclaw.core.runtime","rosclaw.skill_manager.executor","mujoco","torch","pyseekdb"])
""",
            "practice",
            "run",
            "--skill",
            "realsense_capture_rgbd",
            "--robot",
            "cam1",
            "--action-id",
            "snap",
            "--output-root",
            str(tmp_path / "out"),
            "--socket",
            str(tmp_path / "absent.sock"),
            "--json",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["ok"] is False


@pytest.mark.parametrize(
    "case", ["missing", "automatic", "mock_plus_live", "mock_plus_provider", "mixed"]
)
def test_cli_camera_has_no_implicit_recording_and_no_plugin_invocation(
    tmp_path, linked_realsense_workspace, monkeypatch, capsys, case
):
    from rosclaw.cli import main
    from rosclaw.runtime.plugin import get_runtime_plugin

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected camera or provider call")

    monkeypatch.setenv("ROSCLAW_HOME", str(linked_realsense_workspace))
    monkeypatch.setattr("rosclaw.cli.cmd_provider_invoke", unexpected)
    monkeypatch.setattr(DaemonClient, "call", unexpected)
    monkeypatch.setattr(DaemonClient, "read_rgbd", unexpected)
    get_runtime_plugin().register("realsense_capture_rgbd", unexpected)
    out = tmp_path / "data"
    args = ["--robot", "d405_lab_01", "--data-root", str(out)]
    if case == "automatic":
        args = ["start", *args, "--duration", "100ms", "--sources", "camera"]
    else:
        args = ["run", *args, "--skill", "realsense_capture_rgbd", "--json"]
        if case == "mock_plus_live":
            args += ["--mock", "--action-id", "one"]
        if case == "mock_plus_provider":
            args += ["--mock", "--provider", "external"]
        if case == "mixed":
            args += ["--mock", "--socket", str(tmp_path / "socket")]
    monkeypatch.setattr(sys, "argv", ["rosclaw", "practice", *args])
    assert main() == 1
    io_result = capsys.readouterr()
    if case == "automatic":
        assert "--action-id" in io_result.err
    else:
        assert not json.loads(io_result.out)["ok"]
    assert not out.exists()


def test_deliberate_mock_run_uses_offline_camera_and_provider_only(
    tmp_path, linked_realsense_workspace, monkeypatch, capsys
):
    from rosclaw.runtime.plugin import get_runtime_plugin

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected external call")

    monkeypatch.setattr(DaemonClient, "call", unexpected)
    monkeypatch.setattr("rosclaw.cli.cmd_provider_invoke", unexpected)
    get_runtime_plugin().register("realsense_capture_rgbd", unexpected)
    out = tmp_path / "data"
    assert (
        _dispatch(
            [
                "practice",
                "run",
                "--workspace",
                str(linked_realsense_workspace),
                "--robot",
                "d405_lab_01",
                "--skill",
                "realsense_capture_rgbd",
                "--mock",
                "--provider",
                "mock_vlm",
                "--data-root",
                str(out),
                "--json",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and result["evidence_domain"] == "FIXTURE"
    assert result["usable_for_real_execution"] is False
    directory = out / "sessions" / result["practice_id"]
    events = [
        json.loads(line) for line in (directory / "raw/events.jsonl").read_text().splitlines()
    ]
    assert events and all(x["quality"]["evidence_domain"] == "FIXTURE" for x in events)
    (response,) = [x for x in events if x["event_type"] == "provider.result"]
    assert (
        response["payload"]["status"] == "success"
        and "scene" in response["payload"]["output_summary"]
    )
    with Image.open(directory / "artifacts/frames/depth_000001.png") as image:
        assert image.getpixel((0, 0)) > 255
