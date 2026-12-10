import hashlib
import json
import subprocess
import sys

import pytest

from rosclaw.practice.writers.mcap_writer import McapWriter
from rosclaw.sandbox.replay_analysis import check_recording

pytest.importorskip("mcap")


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
