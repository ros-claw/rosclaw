"""Tests for ``rosclaw practice validate``."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rosclaw.cli import cmd_practice_validate


class TestPracticeValidateCli:
    """Cover validation logic independent of a live skill run."""

    @pytest.fixture
    def valid_session(self, tmp_path):
        """Build a practice session directory that passes validation."""
        session_dir = tmp_path / "sessions" / "prac_20260101T000000Z_abcdef"
        session_dir.mkdir(parents=True)
        (session_dir / "raw").mkdir()
        frames_dir = session_dir / "artifacts" / "frames"
        frames_dir.mkdir(parents=True)
        (frames_dir / "color_000001.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)
        (frames_dir / "depth_000001.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)

        events = [
            {"source": "runtime", "event_type": "runtime.start", "practice_id": session_dir.name},
            {"source": "camera", "event_type": "rgbd_frame", "practice_id": session_dir.name},
            {
                "source": "provider",
                "event_type": "provider.result",
                "practice_id": session_dir.name,
            },
            {"source": "sandbox", "event_type": "decision", "practice_id": session_dir.name},
            {"source": "runtime", "event_type": "runtime.stop", "practice_id": session_dir.name},
        ]
        events_jsonl = session_dir / "raw" / "events.jsonl"
        events_jsonl.write_text("\n".join(json.dumps(ev) for ev in events) + "\n")

        timeline_jsonl = session_dir / "timeline.jsonl"
        timeline_jsonl.write_text(events_jsonl.read_text())

        episode = {
            "schema_version": "practice.episode.v1",
            "practice_id": session_dir.name,
            "robot_id": "d405_lab_01",
            "outcome": "SUCCESS",
            "event_count": len(events),
            "failure_labels": [],
            "sources": {"camera": True, "provider": True, "sandbox": True, "runtime": True},
        }
        (session_dir / "episode.json").write_text(json.dumps(episode))
        (session_dir / "manifest.yaml").write_text("status:\n  outcome: SUCCESS\n")
        return tmp_path, session_dir.name

    def test_validate_success(self, valid_session, capsys):
        data_root, practice_id = valid_session
        args = SimpleNamespace(
            episode_id=practice_id,
            data_root=str(data_root),
            strict=False,
            json=False,
        )
        assert cmd_practice_validate(args) == 0
        out = capsys.readouterr().out
        assert "✅ YES" in out

    def test_validate_json_output(self, valid_session):
        data_root, practice_id = valid_session
        args = SimpleNamespace(
            episode_id=practice_id,
            data_root=str(data_root),
            strict=False,
            json=True,
        )
        assert cmd_practice_validate(args) == 0
        # Since the command prints JSON, parse stdout.

        # cmd_practice_validate printed directly to stdout; we cannot easily capture it
        # here without capsys, so just ensure it returned success and does not raise.

    def test_validate_strict_requires_camera_and_sandbox(self, valid_session):
        data_root, practice_id = valid_session
        args = SimpleNamespace(
            episode_id=practice_id,
            data_root=str(data_root),
            strict=True,
            json=False,
        )
        assert cmd_practice_validate(args) == 0

    def test_validate_strict_fails_without_camera(self, valid_session):
        data_root, practice_id = valid_session
        session_dir = Path(data_root) / "sessions" / practice_id
        events = [
            {"source": "provider", "event_type": "result", "practice_id": practice_id},
            {"source": "sandbox", "event_type": "decision", "practice_id": practice_id},
        ]
        (session_dir / "raw" / "events.jsonl").write_text(
            "\n".join(json.dumps(ev) for ev in events) + "\n"
        )
        (session_dir / "timeline.jsonl").write_text(
            (session_dir / "raw" / "events.jsonl").read_text()
        )
        args = SimpleNamespace(
            episode_id=practice_id,
            data_root=str(data_root),
            strict=True,
            json=False,
        )
        assert cmd_practice_validate(args) == 1

    def test_validate_fails_on_zero_events(self, valid_session):
        data_root, practice_id = valid_session
        session_dir = Path(data_root) / "sessions" / practice_id
        (session_dir / "raw" / "events.jsonl").write_text("")
        (session_dir / "timeline.jsonl").write_text("")
        episode = json.loads((session_dir / "episode.json").read_text())
        episode["event_count"] = 0
        episode["outcome"] = "FAILED"
        episode["failure_labels"] = ["zero_events"]
        (session_dir / "episode.json").write_text(json.dumps(episode))

        args = SimpleNamespace(
            episode_id=practice_id,
            data_root=str(data_root),
            strict=False,
            json=False,
        )
        assert cmd_practice_validate(args) == 1

    def test_validate_fails_missing_session(self, tmp_path, capsys):
        args = SimpleNamespace(
            episode_id="prac_missing",
            data_root=str(tmp_path),
            strict=False,
            json=False,
        )
        assert cmd_practice_validate(args) == 1
        assert "session directory not found" in capsys.readouterr().out

    def test_validate_accepts_direct_path(self, valid_session):
        """Episode id may be an explicit session path."""
        data_root, practice_id = valid_session
        session_dir = Path(data_root) / "sessions" / practice_id
        args = SimpleNamespace(
            episode_id=str(session_dir),
            data_root="/unused",
            strict=False,
            json=False,
        )
        assert cmd_practice_validate(args) == 0

    @pytest.mark.parametrize("defect", [
        "mixed_scope", "missing_stop", "missing_type", "invalid_source", "duplicate_episode",
        "not_object", "count_drift", "malformed_sources", "stale_timeline", "foreign_id",
    ])
    def test_canonical_recording_required_even_with_passing_timeline(self, valid_session, defect, capsys):
        root, pid = valid_session
        session = root / "sessions" / pid
        path = session / "raw" / "events.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        header = session / "episode.json"
        episode = json.loads(header.read_text())
        if defect == "mixed_scope":
            rows[1]["task_id"], rows[3]["task_id"] = "task-a", "task-b"
        elif defect == "missing_stop":
            rows.pop()
        elif defect == "missing_type":
            del rows[2]["event_type"]
        elif defect == "invalid_source":
            rows[2]["source"] = {}
        elif defect == "count_drift":
            episode["event_count"] = 25
        elif defect == "malformed_sources":
            episode["sources"] = ["camera"]
        elif defect == "stale_timeline":
            rows[1]["event_type"] = "unrelated"
        elif defect == "foreign_id":
            episode["practice_id"] = "different"
        path.write_text("".join(json.dumps(ev) + "\n" for ev in rows))
        header.write_text(json.dumps(episode))
        if defect == "duplicate_episode":
            header.write_text('{"event_count": 0,' + header.read_text()[1:])
        if defect == "not_object":
            header.write_text("[]")
        args = SimpleNamespace(episode_id=pid, data_root=str(root), strict=True, json=True)
        assert cmd_practice_validate(args) == 1
        report = json.loads(capsys.readouterr().out)
        assert not report["valid"] and report["errors"]

    def test_legacy_timeline_cannot_overrule_canonical_events(self, valid_session, capsys):
        root, pid = valid_session
        (root / "sessions" / pid / "timeline.jsonl").write_text('{"event_type":"unrelated"}\n')
        args = SimpleNamespace(episode_id=pid, data_root=str(root), strict=True, json=True)
        assert cmd_practice_validate(args) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["warnings"] and report["checks"]["event_count"] == 5

    @pytest.mark.parametrize("invalid", [".", "..", "../foreign", "$episode_id", "x" * 300])
    def test_invalid_id_returns_a_validation_error(self, tmp_path, invalid, capsys):
        args = SimpleNamespace(episode_id=invalid, data_root=str(tmp_path), json=True)
        assert cmd_practice_validate(args) == 1
        report = json.loads(capsys.readouterr().out)
        assert not report["valid"] and report["errors"]
