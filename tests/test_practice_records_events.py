"""Verify that practice start/run record offline camera events."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rosclaw.body.service import BodyInstanceService
from rosclaw.cli import cmd_practice_run, cmd_practice_start
from rosclaw.firstboot.workspace import init_workspace


@pytest.fixture
def practice_home(tmp_path, monkeypatch):
    """Create an isolated ROSClaw home with a linked RealSense D405 body."""
    home = tmp_path / "rosclaw_home"
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
    init_workspace(home)
    service = BodyInstanceService(workspace=home)
    service.create_or_init(
        robot="realsense-d405",
        name="d405_lab_01",
        nickname="d405_lab_01",
        mode="single",
        update_registry=True,
        switch_active=True,
        render_agent_view=True,
        force=True,
    )
    return home


def _run_args(practice_home: Path, **overrides) -> SimpleNamespace:
    defaults = {
        "robot": "d405_lab_01",
        "skill": "realsense_capture_rgbd",
        "mock": True,
        "provider": None,
        "capability": "vlm.scene_understanding",
        "output_root": str(practice_home / "practice_output"),
        "data_root": None,
        "robot_type": None,
        "task": None,
        "workspace": str(practice_home),
        "json": False,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _start_args(practice_home: Path, **overrides) -> SimpleNamespace:
    defaults = {
        "robot": "d405_lab_01",
        "robot_type": None,
        "task": None,
        "skill": "realsense_capture_rgbd",
        "mock": True,
        "provider": None,
        "capability": "vlm.scene_understanding",
        "sources": "agent,runtime",
        "duration": "1s",
        "seekdb": False,
        "data_root": str(practice_home / "practice_output"),
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _event_types(session_dir: Path) -> list[str]:
    # timeline.jsonl is deprecated; read the canonical events.jsonl stream.
    events_jsonl = session_dir / "raw" / "events.jsonl"
    timeline_jsonl = session_dir / "timeline.jsonl"
    target = events_jsonl if events_jsonl.exists() else timeline_jsonl
    if not target.exists():
        return []
    types = []
    for line in target.read_text(encoding="utf-8").strip().splitlines():
        if line:
            types.append(json.loads(line)["event_type"])
    return types


def test_practice_run_records_fixture_events(practice_home):

    args = _run_args(practice_home)
    assert cmd_practice_run(args) == 0

    session_dir = next((practice_home / "practice_output" / "sessions").iterdir())
    types = _event_types(session_dir)

    assert "runtime.start" in types
    assert "skill.start" in types
    assert "skill.result" in types
    assert "rgbd_frame" in types
    assert "decision" in types
    assert "runtime.stop" in types
    assert len(types) >= 6

    # Frame artifact was copied into the episode.
    assert (session_dir / "artifacts" / "frames" / "color_000001.png").exists()


def test_practice_start_records_fixture_events(practice_home):

    args = _start_args(practice_home)
    assert cmd_practice_start(args) == 0

    session_dir = next((practice_home / "practice_output" / "sessions").iterdir())
    types = _event_types(session_dir)

    assert "runtime.start" in types
    assert "skill.start" in types
    assert "skill.result" in types
    assert "rgbd_frame" in types
    assert "decision" in types
    # The start command keeps the session open; runtime.stop is emitted when
    # the session is finalized by the coordinator.
    assert len(types) >= 5

    summary = json.loads((session_dir / "episode.json").read_text())
    assert summary["event_count"] >= 5
    assert summary["outcome"] == "SUCCESS"


def test_practice_start_without_skill_records_zero_events(practice_home):
    args = _start_args(practice_home, skill=None, sources="", duration="1s", mock=False)
    assert cmd_practice_start(args) == 1

    session_dir = next((practice_home / "practice_output" / "sessions").iterdir())
    types = _event_types(session_dir)
    assert types == []

    summary = json.loads((session_dir / "episode.json").read_text())
    assert summary["event_count"] == 0
    assert summary["outcome"] == "FAILED"
    assert "zero_events" in summary["failure_labels"]


def test_camera_fixture_never_ingests_from_environment(practice_home, monkeypatch):
    from rosclaw.practice.coordinator import PracticeCoordinator

    calls = []
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://user@127.0.0.1/db")
    monkeypatch.setattr(PracticeCoordinator, "_ingest_seekdb", lambda self: calls.append(self))
    assert cmd_practice_run(_run_args(practice_home)) == 0
    assert not calls
