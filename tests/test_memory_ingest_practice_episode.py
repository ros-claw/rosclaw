"""Tests for ``rosclaw memory ingest`` and ``MemoryInterface.ingest_episode``."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rosclaw.cli import cmd_memory_ingest
from rosclaw.memory.interface import MemoryInterface
from rosclaw.memory.seekdb_client import InMemoryKnowledgeStore
from rosclaw.storage.factory import StoreConfigurationError, StoreFactory


def _make_episode(data_root: Path, episode_id: str) -> Path:
    """Create a minimal practice episode on disk."""
    root = Path(data_root)
    session_dir = root / "sessions" / episode_id
    raw_dir = session_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    episode = {
        "episode_id": episode_id,
        "robot_id": "d405_lab_01",
        "robot_type": "realsense_d405",
        "outcome": "SUCCESS",
        "duration_ms": 1234,
        "task": {"task_id": "realsense_inspection"},
    }
    (session_dir / "episode.json").write_text(json.dumps(episode), encoding="utf-8")

    events = [
        {
            "event_type": "rgbd_frame",
            "source": "camera",
            "payload": {"rgb_ref": str(session_dir / "color.png")},
        },
        {
            "event_type": "provider_result",
            "source": "provider",
            "payload": {"provider_id": "cosmos-reason2-lan"},
        },
        {
            "event_type": "sandbox_decision",
            "source": "sandbox",
            "payload": {"decision": "ALLOW"},
        },
    ]
    (raw_dir / "events.jsonl").write_text(
        "\n".join(json.dumps(ev) for ev in events), encoding="utf-8"
    )

    provider = {
        "provider_id": "cosmos-reason2-lan",
        "capability": "vlm.risk_assessment",
        "normalized": {"risk_score": 0.1, "requires_guard": False},
    }
    (session_dir / "provider").mkdir(parents=True, exist_ok=True)
    (session_dir / "provider" / "provider_result.json").write_text(
        json.dumps(provider), encoding="utf-8"
    )

    (session_dir / "color.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    return session_dir


class TestMemoryIngestPracticeEpisode:
    """Phase H memory ingestion tests."""

    def test_ingest_episode_stores_experience_and_artifact(self, tmp_path):
        episode_id = "ep_001"
        data_root = tmp_path / "practice"
        _make_episode(data_root, episode_id)

        client = InMemoryKnowledgeStore()
        mem = MemoryInterface(robot_id="d405_lab_01", seekdb_client=client)
        mem._do_initialize()

        result = mem.ingest_episode(episode_id, data_root=str(data_root))

        assert result["status"] == "success"
        assert result["event_count"] == 3
        assert result["outcome"] == "success"
        assert result["experience_id"]

        experiences = client.query("experience_graph")
        assert len(experiences) == 1
        assert experiences[0]["event_type"] == "practice_episode"
        assert "realsense_inspection" in experiences[0]["instruction"]

        artifacts = client.query("artifacts")
        assert len(artifacts) == 1
        assert artifacts[0]["artifact_type"] == "rgb_frame"
        assert artifacts[0]["episode_id"] == episode_id

    def test_ingest_episode_missing_session_returns_error(self, tmp_path):
        client = InMemoryKnowledgeStore()
        mem = MemoryInterface(robot_id="d405_lab_01", seekdb_client=client)
        mem._do_initialize()

        result = mem.ingest_episode("missing", data_root=str(tmp_path))

        assert result["status"] == "error"
        assert "session not found" in result["reason"]

    def test_cli_memory_ingest(self, monkeypatch, tmp_path):
        episode_id = "ep_cli_001"
        data_root = tmp_path / "practice"
        _make_episode(data_root, episode_id)

        client = InMemoryKnowledgeStore()
        url = "seekdb://tester@127.0.0.1:2881/robot"
        monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("ROSCLAW_SEEKDB_URL", url)

        def open_store(**config):
            assert config == {"backend": "mysql", "url": url, "path": None}
            return client

        monkeypatch.setattr(StoreFactory, "create_structured_store", open_store)
        args = SimpleNamespace(episode_id=episode_id, data_root=str(data_root))
        assert cmd_memory_ingest(args) == 0
        assert client.query("experience_graph")[0]["robot_id"] == "d405_lab_01"
        assert client.query("memory_items")[0]["episode_id"] == episode_id
        assert client.count("memory_evidence") == 2
        args.seekdb_path = str(tmp_path / "fixture.sqlite")
        with pytest.raises(StoreConfigurationError, match="Legacy SQLite"):
            cmd_memory_ingest(args)
        assert not Path(args.seekdb_path).exists()


def test_frames_survive_retry_and_changed_source_is_rejected(tmp_path):
    session = _make_episode(tmp_path, "ep")
    events = session / "raw/events.jsonl"
    frame = {
        "event_type": "rgbd_frame",
        "payload": {
            "rgb_ref": "rgb2.png",
            "depth_ref": "depth.png",
            "camera_info_ref": "camera.json",
            "extrinsics_ref": "pose.json",
        },
    }
    events.write_text(events.read_text() + "\n" + json.dumps(frame))
    raw = events.read_bytes()
    client = InMemoryKnowledgeStore()
    mem = MemoryInterface("d405_lab_01", seekdb_client=client)
    mem._do_initialize()
    first = mem.ingest_episode("ep", tmp_path)
    original = mem.get_experience("ep")
    assert first["status"] == "success"
    assert mem.ingest_episode("ep", tmp_path)["replayed"]
    assert events.read_bytes() == raw
    assert len(client.query("artifacts")) == 5
    assert client.count("memory_evidence") == 6
    assert client.count("memory_items") == 1
    assert mem.get_experience("ep") == original
    events.write_bytes(raw.replace(b"rgb2", b"rgb3"))
    assert mem.ingest_episode("ep", tmp_path)["status"] == "error"
    assert mem.get_experience("ep") == original
    assert not client.query("artifacts", {"uri": "rgb3.png"})


def test_robot_cannot_read_delete_or_claim_another_recording(tmp_path):
    _make_episode(tmp_path, "ep")
    client = InMemoryKnowledgeStore()
    owner = MemoryInterface("d405_lab_01", seekdb_client=client)
    owner._do_initialize()
    other = MemoryInterface("other", seekdb_client=client)
    assert owner.ingest_episode("ep", tmp_path)["status"] == "success"
    assert other.ingest_episode("ep", tmp_path)["status"] == "error"
    assert not other.get_experience("ep")
    assert not other.get_statistics()["total_experiences"]
    assert not other.delete_experience("ep")
    assert owner.get_experience("ep")


@pytest.mark.parametrize(
    "source", ["missing_robot", "wrong_episode", "mixed_events", "bad_provider"]
)
def test_invalid_recording_does_not_write_partial_rows(tmp_path, source):
    session = _make_episode(tmp_path, "ep")
    manifest = session / "episode.json"
    episode = json.loads(manifest.read_text())
    if source == "missing_robot":
        del episode["robot_id"]
    elif source == "wrong_episode":
        episode["episode_id"] = "another"
    elif source == "mixed_events":
        with (session / "raw/events.jsonl").open("a") as stream:
            stream.write('\n{"robot_id":"another"}')
    else:
        (session / "provider/provider_result.json").write_text("{")
    manifest.write_text(json.dumps(episode))
    mem = MemoryInterface.in_memory("d405_lab_01")
    mem._do_initialize()
    assert mem.ingest_episode("ep", tmp_path)["status"] == "error"
    for table in ("memory_items", "memory_evidence", "experience_graph", "artifacts"):
        assert mem.seekdb_client.count(table) == 0


def test_existing_experience_id_blocks_import_without_overwriting(tmp_path):
    _make_episode(tmp_path, "ep")
    mem = MemoryInterface.in_memory("d405_lab_01")
    mem._do_initialize()
    mem.store_experience("ep", "praxis", "preserve")
    assert mem.ingest_episode("ep", tmp_path)["status"] == "error"
    assert mem.get_experience("ep")["instruction"] == "preserve"
    assert mem.seekdb_client.count("memory_items") == 0


@pytest.mark.parametrize("times,expected", [([], None), ([None, None], None), ([30, 0], 0.0), ([30, None], 30.0)])
def test_ingest_preserves_missing_and_zero_timestamps(tmp_path, times, expected):
    from rosclaw.memory.ingest import prepare_episode
    from rosclaw.practice.evidence import load_episode_evidence

    _make_episode(tmp_path, "ep")
    evidence = load_episode_evidence("ep", tmp_path)
    evidence.events = [
        {"event_id": f"e{i}", "timestamp_ns": stamp * 10**9 if stamp is not None else None}
        for i, stamp in enumerate(times)
    ]
    memory, summary, _ = prepare_episode(evidence, "d405_lab_01")
    assert memory.event_time == expected
    assert summary["timestamp"] == (expected or 0.0)
    assert summary["metadata"]["event_time_observed"] is (expected is not None)


@pytest.mark.parametrize("bad", ["", ".", "..", "../foreign", "$episode_id", "n" * 300, "bad\x00id"])
def test_invalid_recording_id_fails_before_opening_a_store(tmp_path, bad, monkeypatch, capsys):
    from rosclaw.practice.evidence import load_episode_evidence

    def unexpected(*args, **kwargs):
        pytest.fail("invalid input reached a writer")

    monkeypatch.setattr(StoreFactory, "create_structured_store", unexpected)
    assert cmd_memory_ingest(SimpleNamespace(episode_id=bad, data_root=tmp_path)) == 1
    assert "Memory ingest failed" in capsys.readouterr().err
    evidence = load_episode_evidence(bad, tmp_path)
    assert not evidence.found and evidence.errors and not evidence.events
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("defect", [
    "event_task", "event_site", "event_session", "repeated_event", "duplicate_episode",
    "invalid_task", "foreign_manifest", "duplicate_provider", "linked_event", "linked_header",
])
def test_invalid_recording_never_crosses_the_evidence_bridge(tmp_path, defect):
    from rosclaw.practice.evidence import load_episode_evidence

    session = _make_episode(tmp_path, "ep")
    header = session / "episode.json"
    episode = json.loads(header.read_text())
    events = session / "raw/events.jsonl"
    if defect == "event_task":
        events.write_text(events.read_text() + '\n{"task_id":"other"}')
    elif defect in {"event_site", "event_session"}:
        k = defect.removeprefix("event_") + "_id"
        events.write_text(events.read_text() + "\n" + "\n".join(json.dumps({k: v}) for v in ("a", "b")))
    elif defect == "repeated_event":
        events.write_text(events.read_text() + '\n{"event_id":"e"}\n{"event_id":"e"}')
    elif defect == "duplicate_episode":
        header.write_text('{"robot_id":"other",' + header.read_text()[1:])
    elif defect == "invalid_task":
        header.write_text(json.dumps({**episode, "task": "wrong"}))
    elif defect == "foreign_manifest":
        (session / "manifest.yaml").write_text("robot_id: other\n")
    elif defect == "duplicate_provider":
        (session / "provider/provider_result.json").write_text('{"status":"failed","status":"ok"}')
    else:
        original = events if defect == "linked_event" else header
        foreign = tmp_path / "outside"
        original.rename(foreign)
        original.symlink_to(foreign)
    evidence = load_episode_evidence("ep", tmp_path)
    assert evidence.errors and not evidence.found
    assert not evidence.episode and not evidence.events and evidence.provider is None
    memory = MemoryInterface.in_memory("d405_lab_01")
    memory._do_initialize()
    assert memory.ingest_episode("ep", tmp_path)["status"] == "error"
    assert not memory.get_experience("ep")


def test_scope_from_sparse_events_is_preserved_in_the_stored_episode(tmp_path):
    session = _make_episode(tmp_path, "ep")
    events = session / "raw/events.jsonl"
    values = {"site_id": "North", "tenant_id": "team", "project_id": "alpha",
              "policy_id": "limited", "skill_id": "inspect", "session_id": "session-1"}
    with events.open("a") as f:
        f.write("\n" + json.dumps(values))
    client = InMemoryKnowledgeStore()
    memory = MemoryInterface("d405_lab_01", seekdb_client=client)
    memory._do_initialize()
    assert memory.ingest_episode("ep", tmp_path)["status"] == "success"
    item, = client.query("memory_items")
    assert {k: item.get(k) for k in values} == values
    assert memory.ingest_episode("ep", tmp_path)["replayed"]


def test_changed_in_memory_episode_scope_is_rejected_before_commit(tmp_path):
    from rosclaw.practice.evidence import load_episode_evidence

    _make_episode(tmp_path, "ep")
    memory = MemoryInterface.in_memory("d405_lab_01")
    memory._do_initialize()
    evidence = load_episode_evidence("ep", tmp_path)
    evidence.events[0]["task_id"] = "other"
    assert memory.ingest_evidence(evidence)["status"] == "error"
    assert not memory.get_experience("ep")


@pytest.mark.parametrize("field", ["practice_id", "session_id", "policy_id", "site_id"])
def test_manifest_only_scope_survives_replay_without_changing_raw_hash(tmp_path, field):
    session = _make_episode(tmp_path, "ep")
    evidence = session / "manifest.yaml"
    original = "ep" if field == "practice_id" else "scope-a"
    evidence.write_text(f"{field}: {original}\n")
    client = InMemoryKnowledgeStore()
    mem = MemoryInterface("d405_lab_01", seekdb_client=client)
    mem._do_initialize()
    assert mem.ingest_episode("ep", tmp_path)["status"] == "success"
    item, = client.query("memory_items")
    assert item.get(field) == original
    assert mem.ingest_episode("ep", tmp_path)["replayed"]
    evidence.write_text(f"{field}: scope-b\n")
    assert mem.ingest_episode("ep", tmp_path)["status"] == "error"
    evidence.write_text("{}\n")
    assert mem.ingest_episode("ep", tmp_path)["status"] == "error"
    assert client.query("memory_items") == [item]


@pytest.mark.parametrize("defect", ["no_events", "empty_events", "task_list", "bad_task", "foreign_provider"])
def test_legacy_evidence_never_admits_damaged_recordings(tmp_path, defect):
    from rosclaw.practice.evidence import load_episode_evidence

    session = _make_episode(tmp_path, "ep")
    manifest = session / "manifest.yaml"
    if defect == "no_events":
        (session / "raw/events.jsonl").unlink()
    elif defect == "empty_events":
        (session / "raw/events.jsonl").write_text("\n")
    elif defect == "foreign_provider":
        (session / "provider/provider_result.json").write_text('{"episode_id":"other"}')
    elif defect == "task_list":
        manifest.write_text("task: []\n")
    else:
        manifest.write_text("task: {task_id: task-B}\n")
    result = load_episode_evidence("ep", tmp_path)
    assert result.errors and not result.found and not result.episode
