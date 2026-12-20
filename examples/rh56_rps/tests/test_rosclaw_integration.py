"""Integration tests for the ROSClaw-native RH56 RPS demo."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from rosclaw_rps.rosclaw_integration import RosclawRpsSession

from rosclaw.body.resolver import BodyResolver
from rosclaw.skill_manager.loader import SkillLoader
from rosclaw.skill_manager.registry import SkillRegistry

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs" / "dual"
MANIFEST_PATH = CONFIG_DIR / "skills" / "rh56_rps.skill.yaml"


def _rosclaw_config(tmp_path: Path) -> dict:
    return {
        "practice": {
            "robot_id": "rh56_rps_robot",
            "robot_type": "dual_rh56",
            "task_id": "rh56_rps",
            "task_name": "RH56 RPS test",
            "skill_id": "rh56_rps",
            "data_root": str(tmp_path / "practice"),
            "sources": {"agent": True, "runtime": True},
            "recorder": {"jsonl_enabled": True},
            "seekdb": {"enabled": False},
        },
        "memory": {"backend": "memory"},
        "body": {"workspace": str(CONFIG_DIR / "body")},
        "skill_manifest": str(MANIFEST_PATH.relative_to(CONFIG_DIR)),
    }


def _event_types(events_jsonl: Path) -> set[str]:
    types: set[str] = set()
    with open(events_jsonl, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            types.add(data.get("event_type", ""))
    return types


@pytest.fixture
def session(tmp_path: Path) -> RosclawRpsSession:
    cfg = _rosclaw_config(tmp_path)
    sess = RosclawRpsSession(config_dir=CONFIG_DIR, rosclaw_config=cfg)
    sess.initialize()
    sess.start()
    yield sess
    sess.stop()


def test_rosclaw_session_lifecycle(session: RosclawRpsSession, tmp_path: Path) -> None:
    practice_id = session.active_practice_id
    assert practice_id is not None
    assert practice_id.startswith("prac_")

    data_root = tmp_path / "practice"
    session_dir = data_root / "sessions" / practice_id
    assert session_dir.exists()
    assert (session_dir / "raw" / "events.jsonl").exists()
    assert (session_dir / "manifest.yaml").exists()
    assert (data_root / "indexes" / "practice_catalog.sqlite").exists()


def test_demo_body_is_linked_and_compatible() -> None:
    resolver = BodyResolver(workspace=CONFIG_DIR)
    assert resolver.is_linked(), "Demo body workspace should be linked"
    report = resolver.check_skill_compatibility("rh56_rps", "1.0.0")
    assert report.status in {"compatible", "degraded"}, f"Unexpected status: {report.status}"


def test_skill_registry_loads_rh56_rps() -> None:
    registry = SkillRegistry()
    registry.initialize()
    SkillLoader(registry).load_skill_manifest(MANIFEST_PATH)

    entry = registry.get("rh56_rps")
    assert entry is not None
    assert entry.name == "rh56_rps"
    assert entry.version == "1.0.0"
    assert "dexterous_hand_control" in entry.requirements.get("capabilities", {}).get("all_of", [])


def test_mock_round_emits_events(session: RosclawRpsSession, tmp_path: Path) -> None:
    result = session.run_skill({"mode": "mock", "rounds": 1, "auto": True})
    assert result.get("handler_result", {}).get("status") == "success"

    practice_id = session.active_practice_id
    events_jsonl = tmp_path / "practice" / "sessions" / practice_id / "raw" / "events.jsonl"
    events_by_type: dict[str, dict] = {}
    with open(events_jsonl, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            events_by_type[data.get("event_type", "")] = data

    expected = {
        "rps.run.started",
        "rps.round.started",
        "rps.robot_choice_committed",
        "rps.human.gesture_detected",
        "rps.gesture.executed",
        "rps.round.resolved",
        "rps.run.summary",
        "rps.run.completed",
        "skill.execution.start",
        "skill.execution.complete",
        "runtime.start",
    }
    missing = expected - set(events_by_type)
    assert not missing, f"Missing event types: {missing}"

    # Lifecycle events must carry meaningful payloads.
    start_ev = events_by_type["skill.execution.start"]
    assert start_ev["payload"].get("skill_name") == "rh56_rps"
    assert "parameters" in start_ev["payload"]

    complete_ev = events_by_type["skill.execution.complete"]
    assert complete_ev["payload"].get("skill_name") == "rh56_rps"
    assert "result" in complete_ev["payload"]

    practice_start = events_by_type["practice.session_started"]
    assert practice_start["payload"].get("practice_id") == practice_id


def test_practice_lifecycle_events_on_bus(tmp_path: Path) -> None:
    cfg = _rosclaw_config(tmp_path)
    sess = RosclawRpsSession(config_dir=CONFIG_DIR, rosclaw_config=cfg)
    try:
        sess.initialize()
        sess.start()
        # practice.start/stop are control-plane events consumed by the recorder;
        # they are visible on the RuntimeBus but are not duplicated to JSONL.
        start_history = sess.runtime_bus.get_history("practice.start", limit=5)
        assert len(start_history) == 1
        assert start_history[0].payload.get("practice_id") == sess.active_practice_id
        sess.run_skill({"mode": "mock", "rounds": 1, "auto": True})
    finally:
        sess.stop()

    stop_history = sess.runtime_bus.get_history("practice.stop", limit=5)
    assert len(stop_history) == 1
    assert stop_history[0].payload.get("outcome") in {"SUCCESS", "FAILED"}


def test_runtime_stop_written_after_stop(tmp_path: Path) -> None:
    cfg = _rosclaw_config(tmp_path)
    sess = RosclawRpsSession(config_dir=CONFIG_DIR, rosclaw_config=cfg)
    sess.initialize()
    sess.start()
    practice_id = sess.active_practice_id
    sess.run_skill({"mode": "mock", "rounds": 1, "auto": True})
    sess.stop()

    events_jsonl = tmp_path / "practice" / "sessions" / practice_id / "raw" / "events.jsonl"
    types = _event_types(events_jsonl)
    assert "runtime.stop" in types
    assert "runtime.start" in types


def test_practice_recorder_writes_jsonl(session: RosclawRpsSession, tmp_path: Path) -> None:
    session.run_skill({"mode": "mock", "rounds": 1, "auto": True})
    practice_id = session.active_practice_id
    events_jsonl = tmp_path / "practice" / "sessions" / practice_id / "raw" / "events.jsonl"

    resolved = []
    with open(events_jsonl, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            if data.get("event_type") == "rps.round.resolved":
                resolved.append(data)
    assert len(resolved) == 1
    assert resolved[0]["payload"]["round"]["result"] in {"robot_win", "robot_lose", "draw"}


def test_continuous_telemetry_is_recorded(session: RosclawRpsSession, tmp_path: Path) -> None:
    """Continuous joint-state telemetry should be written to the practice flywheel."""
    session.run_skill({"mode": "mock", "rounds": 1, "auto": True})
    practice_id = session.active_practice_id
    events_jsonl = tmp_path / "practice" / "sessions" / practice_id / "raw" / "events.jsonl"

    telemetry = []
    with open(events_jsonl, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            if data.get("event_type") == "rps.telemetry":
                telemetry.append(data)

    assert len(telemetry) >= 1, "expected at least one rps.telemetry event"
    sample = telemetry[0]
    assert "right" in sample["payload"] or "left" in sample["payload"]
    hand = sample["payload"].get("right") or sample["payload"].get("left")
    assert hand is not None
    assert "angle_actual" in hand
    assert "summary" in hand


def test_sqlite_backend_is_retired(tmp_path: Path) -> None:
    cfg = _rosclaw_config(tmp_path)
    cfg["memory"] = {"backend": "sqlite", "db_path": str(tmp_path / "seekdb.sqlite")}
    sess = RosclawRpsSession(config_dir=CONFIG_DIR, rosclaw_config=cfg)
    with pytest.raises(ValueError, match="memory.backend"):
        sess.initialize()
    assert not (tmp_path / "seekdb.sqlite").exists()


@pytest.mark.integration
def test_seekdb_skill_metadata(tmp_path: Path, monkeypatch) -> None:
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    port = os.getenv("ROSCLAW_TEST_SEEKDB_RESTORE_PORT")
    if not port:
        pytest.skip("requires disposable loopback SeekDB")
    import uuid

    import pymysql

    database = f"rh56_{uuid.uuid4().hex}"
    url = f"seekdb://root@127.0.0.1:{int(port)}/{database}"
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", url)
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "home"))
    cfg = _rosclaw_config(tmp_path)
    cfg["memory"] = {"backend": "seekdb"}
    store = SeekDBSQLStore(url, initialize_schema=True)
    store.connect()
    try:
        sess = RosclawRpsSession(config_dir=CONFIG_DIR, rosclaw_config=cfg)
        try:
            sess.initialize()
            sess.start()
            result = sess.run_skill({"mode": "mock", "rounds": 1, "auto": True})
            assert result.get("handler_result", {}).get("status") == "success"
        finally:
            sess.stop()
        [row] = store.query("skill_metadata", filters={"skill_id": "rh56_rps"})
        assert row["name"] == "rh56_rps"
        assert row["success_count"] == 1
        assert row["failure_count"] == 0
    finally:
        store.disconnect()
        with (
            pymysql.connect(host="127.0.0.1", port=int(port), user="root") as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(f"DROP DATABASE `{database}`")


def test_example_profile_is_bound_for_mock_only(tmp_path: Path) -> None:
    import shutil

    from rosclaw.body.registry import BodyRegistryError

    shutil.copytree(CONFIG_DIR / "body", tmp_path / "body")
    resolver = BodyResolver(workspace=tmp_path)
    body = resolver.get_effective_body(recompile_if_stale=False)
    assert body.body_instance_id == "rh56_rps_body"
    assert body.source_trace["profile_checksum"]
    assert body.source_trace["calibration_checksum"]
    assert body.effective_body_hash == resolver.get_effective_body_hash()
    assert (
        resolver.get_current_body_yaml().agent_policy["direct_real_robot_execution_allowed"]
        is False
    )
    assert resolver.get_calibration().validation["status"] == "uncalibrated"
    resolver.eurdf_profile_path.write_bytes(resolver.eurdf_profile_path.read_bytes() + b"\n")
    with pytest.raises(BodyRegistryError, match="checksum"):
        resolver.get_effective_body(recompile_if_stale=False)


def test_two_demo_sessions_do_not_steal_handlers(tmp_path: Path) -> None:
    from rosclaw.runtime.plugin import get_runtime_plugin

    before = get_runtime_plugin().get_handler("rh56_rps")
    sessions = [
        RosclawRpsSession(config_dir=CONFIG_DIR, rosclaw_config=_rosclaw_config(tmp_path / name))
        for name in ("a", "b")
    ]
    try:
        for demo in sessions:
            demo.initialize()
            demo.start()
        assert get_runtime_plugin().get_handler("rh56_rps") == before
        for demo in sessions:
            result = demo.run_skill({"mode": "mock", "rounds": 1, "auto": True})
            assert result["status"] == "success"
        for name, demo in zip(("a", "b"), sessions, strict=True):
            practice = tmp_path / name / "practice" / "sessions" / demo.active_practice_id
            assert "rps.run.completed" in _event_types(practice / "raw" / "events.jsonl")
            manifest = (practice / "manifest.yaml").read_text()
            assert "rh56_rps_body" in manifest
    finally:
        for demo in sessions:
            demo.stop()
    assert get_runtime_plugin().get_handler("rh56_rps") == before


@pytest.mark.parametrize("mode", ["hand-test", "full"])
def test_demo_cannot_dispatch_hardware_modes(session, monkeypatch, mode):
    calls = []

    def forbidden(*a, **kw):
        calls.append(True)
        return {}

    handler = session._skill_handler
    for method in ("_run_hand_test", "_run_full"):
        monkeypatch.setattr(handler, method, forbidden, raising=False)
    assert handler.run({"mode": mode})["status"] == "blocked"
    assert not calls
    assert session.run_skill({"mode": mode})["status"] == "blocked"
    assert not calls


@pytest.mark.parametrize(
    "parameters",
    [
        {"rounds": 0},
        {"rounds": -1},
        {"rounds": True},
        {"rounds": "1"},
        {"auto": "false"},
    ],
)
def test_bad_requests_never_start_rounds(session, monkeypatch, parameters):
    handler = session._skill_handler
    calls = []
    monkeypatch.setattr(handler, "_run_mock", lambda **kwargs: calls.append(kwargs) or {})
    result = handler.run(parameters)
    assert result["status"] == "blocked"
    assert calls == []


@pytest.mark.parametrize(
    "summary",
    [
        {"rounds_total": 0},
        {"rounds_total": 1, "valid_rounds": 1, "robot_gesture_verified_rate": 1},
        {"rounds_total": 2, "valid_rounds": 1, "robot_gesture_verified_rate": 1},
        {"rounds_total": 2, "valid_rounds": 2, "robot_gesture_verified_rate": 0.5},
    ],
)
def test_incomplete_demo_cannot_count_as_success(session, monkeypatch, summary):
    handler = session._skill_handler
    monkeypatch.setattr(handler, "_run_mock", lambda **kwargs: summary)
    result = session.run_skill({"rounds": 2, "auto": True})
    assert result["status"] in {"error", "failed", "blocked"}


def test_failed_referee_must_end_the_mock_skill(session, monkeypatch):
    from rosclaw_rps.gesture_schema import GestureExecutionResult
    from rosclaw_rps.hand.gesture_executor import GestureExecutor

    def execute(self, name):
        return GestureExecutionResult(name, True, not name.startswith("left_"))

    monkeypatch.setattr(GestureExecutor, "execute", execute)
    result = session.run_skill({"rounds": 1, "auto": True})
    assert result["status"] == "error"
    assert "left_ready" in result["handler_result"]["error"]


@pytest.mark.parametrize("mode", ["realsense", "usb", "ros2", "unknown"])
def test_factory_refuses_camera_and_serial_selection(mode):
    from rosclaw_rps.hand.rh56_controller import build_hand_controller
    from rosclaw_rps.vision.camera_source import build_camera_source

    with pytest.raises(ValueError, match="mock"):
        build_camera_source({"source": mode})
    with pytest.raises(ValueError, match="mock"):
        build_hand_controller({"controller": "unknown"})


def test_mock_recording_seals_the_exact_practice_session(tmp_path, monkeypatch):
    import yaml

    pytest.importorskip("mcap")
    import hashlib

    from rosclaw_rps.rosclaw_cli import _load_rosclaw_config

    home = tmp_path / "workspace"
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
    monkeypatch.delenv("ROSCLAW_PRACTICE_DATA_ROOT", raising=False)
    monkeypatch.delenv("ROSCLAW_SEEKDB_URL", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "other"))
    cfg = _load_rosclaw_config(CONFIG_DIR / "rps_rosclaw.yaml")
    cfg["memory"] = {"backend": "memory"}
    demo = RosclawRpsSession(config_dir=CONFIG_DIR, rosclaw_config=cfg)
    try:
        demo.initialize()
        demo.start()
        session = demo.coordinator.session
        assert demo.run_skill({"mode": "mock", "rounds": 1, "auto": True})["status"] == "success"
    finally:
        demo.stop()
    assert demo.recorder.summary.recovery_sha256
    assert session.session_dir.is_relative_to(home)
    m = yaml.safe_load((session.session_dir / "manifest.yaml").read_text())
    assert m["body_id"] == "rh56_rps_body"
    for line in (session.session_dir / "raw" / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        for key in ("session_id", "episode_id", "body_id", "practice_id"):
            assert event[key] == m[key]
    assert (
        hashlib.sha256((session.session_dir / "recovery.json").read_bytes()).hexdigest()
        == demo.recorder.summary.recovery_sha256
    )
