import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest

from rosclaw.practice.writers.mcap_writer import McapWriter
from rosclaw.sandbox.replay_analysis import check_recording

pytest.importorskip("mcap")


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("bwrap", path=os.defpath) is None,
    reason="Linux Bubblewrap is required for the replay isolation integration",
)
def test_mcap_validation_preserves_history_and_rejects_mismatches(tmp_path):
    recording = tmp_path / "events.mcap"
    with McapWriter(recording) as writer:
        for timestamp_ns in (10, 20, 30):
            writer.write(
                {
                    "event_id": f"event-{timestamp_ns}",
                    "practice_id": "episode-a",
                    "event_type": "dds.joint_state",
                    "robot_id": "body-a",
                    "timestamp_ns": timestamp_ns,
                }
            )
    request = {
        "schema_version": "rosclaw.validation-request.v1",
        "request_id": "request-a",
        "scope_id": "site-a",
        "backend_id": "mcap",
        "backend_version": "1.0",
        "evidence_kind": "REPLAY_ANALYSIS",
        "subject_digest": hashlib.sha256(recording.read_bytes()).hexdigest(),
        "assumption_digest": "a" * 64,
        "property_ids": ["practice.observations.present"],
        "details": {"robot_id": "body-a", "practice_id": "episode-a", "start_ns": 15, "end_ns": 25},
    }

    def run(payload):
        source = tmp_path / "request.json"
        source.write_text(json.dumps(payload))
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "rosclaw.entrypoint",
                "sandbox",
                "validate-evidence",
                str(source),
                str(recording),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result.returncode, json.loads(result.stdout)

    status, result = run(request)
    assert status == 0, result
    assert result["evidence_kind"] == "REPLAY_ANALYSIS" and result["verdict"] == "PASS"
    assert result["details"]["event_count"] == 1
    assert result["details"]["first_timestamp_ns"] == result["details"]["last_timestamp_ns"] == 20
    alignment = result["details"]["alignment"]
    assert alignment["status"] == "UNKNOWN"
    assert alignment["unknown_capture_time_count"] == alignment["unknown_frame_count"] == 1
    assert alignment["max_recorded_sync_error_ns"] is None
    assert alignment["diagnostics"] == []
    assert result["usable_for_real_execution"] is False
    assert result["evidence"][0]["digest_sha256"] == request["subject_digest"]

    for change, code in (
        ({"subject_digest": "0" * 64}, "SUBJECT_DIGEST_MISMATCH"),
        ({"evidence_kind": "PHYSICS_ROLLOUT"}, "VALIDATION_KIND_UNSUPPORTED"),
        ({"backend_version": "0.9"}, "VALIDATION_BACKEND_UNSUPPORTED"),
        ({"details": {**request["details"], "robot_id": "another"}}, "RECORDED_IDENTITY_MISMATCH"),
        (
            {"details": {**request["details"], "start_ns": 11, "end_ns": 13}},
            "RECORDED_OBSERVATIONS_MISSING",
        ),
    ):
        status, result = run(request | change)
        assert status == 1 and result["verdict"] != "PASS"
        assert result["properties"][0]["reason"] == code


@pytest.mark.parametrize(
    ("events", "compression", "truncate", "reason"),
    [
        ([(20, "first"), (10, "second")], "zstd", False, "RECORDED_CLOCK_REGRESSION"),
        ([(10, "repeat"), (20, "repeat")], "zstd", False, "RECORDED_EVENT_ID_INVALID"),
        ([(10, "first")], "zstd", True, "RECORDING_INVALID"),
        ([(10, "first")], "lz4", False, "RECORDING_CHUNK_UNSUPPORTED"),
    ],
)
def test_replay_rejects_invalid_recording(tmp_path, events, compression, truncate, reason):
    path = tmp_path / "events.mcap"
    with McapWriter(path, compression=compression) as writer:
        for timestamp, event_id in events:
            writer.write(
                {
                    "event_id": event_id,
                    "practice_id": "episode-a",
                    "event_type": "dds.joint_state",
                    "robot_id": "body-a",
                    "timestamp_ns": timestamp,
                }
            )
    content = path.read_bytes()
    result = check_recording(
        content[:-20] if truncate else content,
        {"robot_id": "body-a", "practice_id": "episode-a", "start_ns": 0, "end_ns": 100},
        "0" * 64,
    )
    assert result.verdict != "PASS"
    assert result.reason == reason


def _capture_recording(tmp_path, samples):
    path = tmp_path / "capture.mcap"
    capture = {
        "source": "camera",
        "body_id": "body-instance-a",
        "stream_id": "camera-a",
        "clock_id": "camera-clock",
        "clock_epoch": 0,
        "frame_id": "camera_optical",
        "tf_revision": "tf-v3",
        "calibration_revision": "calibration-v2",
    }
    with McapWriter(path) as writer:
        for i, sample in enumerate(samples, start=1):
            writer.write(
                {
                    "event_id": f"event-{i}",
                    "practice_id": "episode-a",
                    "event_type": "camera.rgbd_frame",
                    "robot_id": "body-a",
                    "timestamp_ns": 1000 + i,
                    "sequence_id": i,
                    **capture,
                    **sample,
                }
            )
    return path.read_bytes()


def _window(**details):
    return {
        "robot_id": "body-a",
        "practice_id": "episode-a",
        "start_ns": 1000,
        "end_ns": 1100,
        **details,
    }


def test_replay_reports_capture_gaps_and_reset_inside_log_time_window(tmp_path):
    content = _capture_recording(
        tmp_path,
        [
            {"source_timestamp_ns": 10, "source_sequence": 4, "sync_error_ns": 3},
            {"source_timestamp_ns": 60, "source_sequence": 7, "sync_error_ns": 8},
            {"source_timestamp_ns": 0, "source_sequence": 0, "clock_epoch": 1},
            {"source_timestamp_ns": 5, "source_sequence": 1, "clock_epoch": 1},
        ],
    )
    result = check_recording(content, _window(max_source_gap_ns=20), "0" * 64)
    assert result.verdict == "PASS"
    assert result.details["event_count"] == 4
    assert (result.details["first_timestamp_ns"], result.details["last_timestamp_ns"]) == (
        1001,
        1004,
    )
    alignment = result.details["alignment"]
    assert alignment["status"] == "UNKNOWN"
    assert alignment["max_recorded_sync_error_ns"] == 8
    assert alignment["unknown_sync_error_count"] == 2
    assert alignment["unknown_capture_time_count"] == alignment["unknown_frame_count"] == 0
    assert [context["clock_epoch"] for context in alignment["capture_contexts"]] == [0, 1]
    assert {context["frame_id"] for context in alignment["capture_contexts"]} == {"camera_optical"}
    assert {context["tf_revision"] for context in alignment["capture_contexts"]} == {"tf-v3"}
    diagnostics = {row["kind"]: row for row in alignment["diagnostics"]}
    assert set(diagnostics) == {"source_sequence_gap", "source_time_gap", "clock_epoch_changed"}
    assert diagnostics["source_sequence_gap"]["missing_sequence_count"] == 2
    assert diagnostics["source_time_gap"]["duration_ns"] == 50
    assert diagnostics["source_time_gap"]["before_event_id"] == "event-1"
    assert diagnostics["source_time_gap"]["after_event_id"] == "event-2"
    assert diagnostics["clock_epoch_changed"]["previous_clock_epoch"] == 0
    assert diagnostics["clock_epoch_changed"]["clock_epoch"] == 1


def test_replay_does_not_compare_different_bodies_or_capture_clocks(tmp_path):
    content = _capture_recording(
        tmp_path,
        [
            {"source_timestamp_ns": 99, "source_sequence": 1},
            {"source_timestamp_ns": 44, "source_sequence": 20, "body_id": "other-body-instance"},
            {"source_timestamp_ns": 0, "source_sequence": 41, "clock_id": "other-clock"},
            {"source_timestamp_ns": 555, "source_sequence": 60, "clock_id": None},
            {"source_timestamp_ns": 12, "source_sequence": 90, "clock_id": "other-clock"},
            {"source_timestamp_ns": 11, "source_sequence": 91, "clock_id": "other-clock"},
        ],
    )
    result = check_recording(content, _window(max_source_gap_ns=10), "0" * 64)
    assert result.verdict == "PASS"
    alignment = result.details["alignment"]
    assert alignment["unknown_capture_time_count"] == 1
    assert {row["kind"] for row in alignment["diagnostics"]} == {
        "clock_id_changed",
        "source_clock_regression",
    }
    regression = next(
        row for row in alignment["diagnostics"] if row["kind"] == "source_clock_regression"
    )
    assert regression["before_event_id"] == "event-5"
    assert regression["after_event_id"] == "event-6"


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        ({"body_id": "other-body-instance"}, "RECORDED_OBSERVATION_MATCH_MISSING"),
        ({"stream_id": "CAMERA-A"}, "RECORDED_OBSERVATION_MATCH_MISSING"),
        ({"clock_id": "other-clock"}, "RECORDED_OBSERVATION_MATCH_MISSING"),
        ({"clock_epoch": 1}, "RECORDED_OBSERVATION_MATCH_MISSING"),
        ({"clock_epoch": True}, "RECORDING_INVALID"),
        ({"frame_id": "camera"}, "RECORDED_OBSERVATION_MATCH_MISSING"),
        ({"frame_id": None}, "RECORDED_OBSERVATION_MATCH_MISSING"),
        ({"source_timestamp_ns": None}, "RECORDED_OBSERVATION_MATCH_MISSING"),
        ({"source_timestamp_ns": 2**64}, "RECORDING_INVALID"),
        ({"tf_revision": "tf-v4"}, "RECORDED_OBSERVATION_MATCH_MISSING"),
        ({"calibration_revision": None}, "RECORDED_OBSERVATION_MATCH_MISSING"),
    ],
)
def test_replay_requires_every_requested_capture_field_to_match_exactly(tmp_path, changed, reason):
    match = {
        "body_id": "body-instance-a",
        "stream_id": "camera-a",
        "clock_id": "camera-clock",
        "clock_epoch": 0,
        "frame_id": "camera_optical",
        "tf_revision": "tf-v3",
        "calibration_revision": "calibration-v2",
    }
    sample = {"source_timestamp_ns": 0}
    content = _capture_recording(tmp_path, [sample])
    exact = check_recording(content, _window(match=match), "0" * 64)
    assert exact.verdict == "PASS" and exact.details["event_count"] == 1

    content = _capture_recording(tmp_path, [sample | changed])
    mismatch = check_recording(content, _window(match=match), "0" * 64)
    assert mismatch.verdict == "FAIL"
    assert mismatch.reason == reason


@pytest.mark.parametrize("fragment", [
    '"robot_id":"another-body",',
    '"practice_id":"other-task",',
    '"timestamp_ns":7,',
    '"quality":{"evidence_domain":"REAL","evidence_domain":"SHADOW"},',
    '"measurement":NaN,',
    '"measurement":1e1000,',
    '"measurement":{"range":2,"range":3},',
    r'"frame_id":"\ud800",',
])
def test_ambiguous_recording_never_contributes_a_match(tmp_path, fragment):
    from mcap.writer import Writer

    path = tmp_path / "ambiguous.mcap"
    payload = (
        "{" + fragment + '"event_type":"observation","event_id":"event-a",'
        '"robot_id":"body-a","practice_id":"episode-a","timestamp_ns":1001}'
    )
    with path.open("wb") as f:
        writer = Writer(f)
        writer.start()
        channel = writer.register_channel("/rosclaw/events", "json", 0)
        writer.add_message(channel, 1001, payload.encode(), 1001)
        writer.finish()
    matches = []
    result = check_recording(path.read_bytes(), _window(), "0" * 64, on_match=matches.append)
    assert (result.verdict, result.reason) == ("FAIL", "RECORDING_INVALID")
    assert not matches and not result.details
