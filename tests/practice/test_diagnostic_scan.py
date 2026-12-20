"""A read-only daemon observation can become historical evidence only."""

from __future__ import annotations

import hashlib
import json
import time
from copy import deepcopy
from unittest.mock import Mock

import pytest

from rosclaw.daemon.client import DaemonClient
from rosclaw.entrypoint import _dispatch
from rosclaw.practice.recorder import PracticeRecorder
from rosclaw.practice.writers.mcap_writer import McapWriter
from rosclaw.runtime.bus import RuntimeBus
from rosclaw.runtime.event import RuntimeEvent


@pytest.mark.parametrize("explicit", [True, False])
def test_recorder_stop_retains_failure_context_and_elapsed_time(tmp_path, explicit):
    recorder = PracticeRecorder(RuntimeBus(), data_root=tmp_path, publish_to_event_bus=False)
    recorder.initialize()
    recorder.start()
    recorder.on_event(RuntimeEvent(type="practice.start", source="runtime", robot="limo"))
    if explicit:
        recorder.on_event(
            RuntimeEvent(
                type="practice.stop",
                source="runtime",
                robot="limo",
                payload={"failure_labels": ["sensor"], "duration_ms": 42, "outcome": "FAILURE"},
            )
        )
    recorder.stop()
    assert recorder.summary is not None
    if explicit:
        assert recorder.summary.failure_labels == ["sensor"]
        assert recorder.summary.duration_ms == 42
    else:
        assert 0 <= recorder.summary.duration_ms < 10000


@pytest.fixture
def capture(tmp_path, monkeypatch):
    if not McapWriter.is_available():
        pytest.skip("requires recording extra")
    client = Mock(spec=DaemonClient)
    monkeypatch.setattr("rosclaw.daemon.client.DaemonClient", lambda **kw: client)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    identity = {"robot_id": "limo", "daemon_instance_id": "daemon_a"}
    client.get_runtime_status.return_value = dict(
        **identity,
        southbound_owner="rosclawd",
        observe_only="limo-scan",
        running=True,
        supervision_state="DISARMED",
        hardware_actions_executed=0,
    )
    client.get_capability_inventory.return_value = dict(
        **identity,
        inventory_owner="rosclawd",
        usable_for_real_execution=False,
        body={
            "configured": True,
            "instance_id": "limo",
            "actuation": "forbidden",
            "adapter_status": "installed",
            "pack_ref": "limo",
            "adapter_revision": "a" * 40,
            "manifest_digest": "sha256:" + "a" * 64,
            "body_snapshot_hash": "c" * 64,
        },
    )
    now = 1700000000
    monkeypatch.setattr(time, "time", lambda: now + 1)
    first = dict(
        **identity,
        observation_owner="rosclawd",
        trust_level="DIAGNOSTIC",
        mode="diagnostic",
        execution_mode="UNKNOWN",
        is_stale=False,
        usable_for_real_execution=False,
        readiness={},
        body_sense={},
        age_ms=1200,
        body_state={
            "source": "ros1:limo_scan",
            "robot_id": "limo",
            "timestamp": now,
            "raw": {
                "source_clock": "ros_unspecified",
                "source_time": {"secs": now, "nsecs": 1},
                "received_wall_time": now + 0.1,
                "scan": {
                    "frame_id": "laser",
                    "nearest_return_m": 1.5,
                    "range_min_m": 0.1,
                    "range_max_m": 12,
                    "valid_count": 100,
                    "sample_count": 450,
                },
            },
        },
    )
    second = deepcopy(first)
    second["body_state"]["raw"]["source_time"]["nsecs"] = 2
    second["body_state"]["raw"]["received_wall_time"] = now + 0.6
    client.get_robot_state.side_effect = [first, first, second]
    args = [
        "practice",
        "record-scan",
        "--out",
        str(tmp_path / "capture"),
        "--samples",
        "2",
        "--socket",
        "observe.sock",
        "--json",
    ]
    return args, client, first, second


def test_cli_seals_distinct_nanosecond_samples(capture, capsys):
    from pathlib import Path

    from mcap.reader import make_reader

    args, client, first, second = capture
    assert _dispatch(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["usable_for_real_execution"] is False
    assert result["duration_ms"] == pytest.approx(500, abs=0.001)
    from datetime import UTC, datetime

    import yaml

    directory = Path(result["mcap_path"]).parent.parent
    assert (
        result["recovery_sha256"]
        == hashlib.sha256((directory / "recovery.json").read_bytes()).hexdigest()
    )
    end = (
        datetime.fromtimestamp(second["body_state"]["raw"]["received_wall_time"], UTC)
        .isoformat()
        .replace("+00:00", "Z")
    )
    assert json.loads((directory / "episode.json").read_text())["end_time"] == end
    assert yaml.safe_load((directory / "manifest.yaml").read_text())["end_time"] == end
    with Path(result["mcap_path"]).open("rb") as stream:
        events = [json.loads(m.data) for _, _, m in make_reader(stream).iter_messages()]
    assert [e["payload"]["observation"] for e in events] == [
        first["body_state"],
        second["body_state"],
    ]
    assert events[1]["source_timestamp_ns"] - events[0]["source_timestamp_ns"] == 1
    for event in events:
        assert not event.get("clock_id")
        assert event["payload"]["binding"] == client.get_capability_inventory.return_value["body"]
        assert event["payload"]["usable_for_real_execution"] is False
    assert client.get_robot_state.call_count == 3
    assert _dispatch(args) != 0
    assert client.get_robot_state.call_count == 3


@pytest.mark.parametrize(
    "problem",
    [
        "restart",
        "binding",
        "stale",
        "old",
        "bad_count",
        "clock",
        "frame",
        "rewind",
        "changed",
        "owner",
        "replay",
        "armed",
        "timeout",
        "receipt",
    ],
)
def test_capture_never_publishes_partial_samples(capture, problem, tmp_path, monkeypatch):
    args, client, first, second = capture
    raw = second["body_state"]["raw"]
    if problem == "restart":
        second["daemon_instance_id"] = "daemon_b"
    elif problem == "binding":
        original = client.get_capability_inventory.return_value
        changed = deepcopy(original)
        changed["body"]["manifest_digest"] = "sha256:" + "b" * 64
        client.get_capability_inventory.side_effect = [original, changed]
    elif problem == "stale":
        second["is_stale"] = True
    elif problem == "old":
        second["age_ms"] = 2501
    elif problem == "bad_count":
        raw["scan"]["valid_count"] = 0
    elif problem == "clock":
        raw["source_clock"] = "ros_wall"
    elif problem == "frame":
        raw["scan"]["frame_id"] = "other"
    elif problem == "rewind":
        raw["source_time"]["nsecs"] = 0
    elif problem == "changed":
        raw["source_time"]["nsecs"] = 1
        raw["scan"]["nearest_return_m"] = 0.33
    elif problem == "owner":
        second["observation_owner"] = "proxy"
    elif problem == "replay":
        second["mode"] = "replay"
    elif problem == "armed":
        client.get_runtime_status.return_value["supervision_state"] = "ARMED"
    elif problem == "timeout":
        monkeypatch.setattr(time, "monotonic", iter(range(0, 1000, 10)).__next__)
    elif problem == "receipt":
        raw["received_wall_time"] -= 0.55
    assert _dispatch(args) != 0
    assert not (tmp_path / "capture").exists()


def test_single_sample_has_zero_duration(capture, capsys):
    args, client, _, _ = capture
    args[args.index("--samples") + 1] = "1"
    assert _dispatch(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["duration_ms"] == 0 and result["samples"] == 1
    assert client.get_robot_state.call_count == 1


def test_unsealed_capture_never_reports_success(capture, monkeypatch, capsys):
    args, _, _, _ = capture
    monkeypatch.setattr(PracticeRecorder, "_seal_mcap", lambda *args: {"status": "index_failed"})
    assert _dispatch(args) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False and "sha256" not in result


def test_missing_recording_extra_before_daemon_access(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(McapWriter, "is_available", staticmethod(lambda: False))
    assert (
        _dispatch(
            [
                "practice",
                "record-scan",
                "--out",
                str(tmp_path / "new"),
                "--socket",
                "missing.sock",
                "--json",
            ]
        )
        == 1
    )
    assert "rosclaw[recording]" in json.loads(capsys.readouterr().out)["error"]
    assert not (tmp_path / "new").exists()
