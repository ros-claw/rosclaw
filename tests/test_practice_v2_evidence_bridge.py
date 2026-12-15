"""Cross-module evidence bridge tests for Practice v2 records."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from rosclaw.cli import cmd_practice_record
from rosclaw.how.engine import HeuristicEngine
from rosclaw.knowledge.legacy.interface import KnowledgeInterface
from rosclaw.memory.interface import MemoryInterface
from rosclaw.memory.seekdb_client import InMemoryKnowledgeStore

FIXTURE = Path(__file__).parent / "fixtures" / "practice" / "rh56_minimal_loop.json"
EPISODE_ID = "episode_rh56_minimal_loop"


def _record_practice_v2_fixture(data_root: Path) -> None:
    args = SimpleNamespace(
        fixture=str(FIXTURE),
        out=str(data_root),
        data_root=None,
        json=True,
    )
    assert cmd_practice_record(args) == 0


def test_memory_ingest_consumes_practice_v2_episode(tmp_path, capsys):
    data_root = tmp_path / "practice"
    _record_practice_v2_fixture(data_root)
    capsys.readouterr()

    client = InMemoryKnowledgeStore()
    memory = MemoryInterface(robot_id="rh56", seekdb_client=client)
    memory._do_initialize()

    result = memory.ingest_episode(EPISODE_ID, data_root=str(data_root))

    assert result["status"] == "success"
    assert result["event_count"] == 9
    assert result["outcome"] == "success"

    experiences = client.query("experience_graph")
    assert len(experiences) == 1
    assert experiences[0]["event_type"] == "practice_episode"
    assert "skill_ok_contact" in experiences[0]["instruction"]

    metadata = experiences[0]["metadata"]
    assert metadata["episode"]["practice_id"] == "practice_rh56_minimal_loop"
    assert metadata["episode"]["robot_id"] == "rh56"
    assert len(metadata["events"]) == 9
    assert all("payload" not in event for event in metadata["events"])
    item = client.query("memory_items")[0]
    assert item["body_id"] == "body_rh56_left"
    assert item["event_time"] == 1783468800.8
    assert item["event_time"] == experiences[0]["timestamp"]
    assert item["episode_id"] == EPISODE_ID


def test_know_compile_consumes_practice_v2_episode(tmp_path, capsys):
    data_root = tmp_path / "practice"
    _record_practice_v2_fixture(data_root)
    capsys.readouterr()

    know = KnowledgeInterface(robot_id="rh56")
    know._do_initialize()

    card = know.compile_task_card(
        "recover from over contact",
        episode_id=EPISODE_ID,
        data_root=str(data_root),
    )

    assert card["episode_id"] == EPISODE_ID
    assert card["robot_id"] == "rh56"
    assert str(card["outcome"]).lower() == "success"
    assert card["evidence"]["event_count"] == 9
    assert {"runtime", "sandbox"}.issubset(set(card["evidence"]["sources"]))


def test_how_advise_consumes_practice_v2_how_intervention(tmp_path, capsys):
    data_root = tmp_path / "practice"
    _record_practice_v2_fixture(data_root)
    capsys.readouterr()

    engine = HeuristicEngine(seekdb_client=InMemoryKnowledgeStore())
    result = asyncio.run(
        engine.advise(
            body_id="body_rh56_left",
            failure="over_contact",
            episode_id=EPISODE_ID,
            data_root=str(data_root),
        )
    )

    assert result["evidence"]["event_count"] == 9
    assert {"runtime", "sandbox"}.issubset(set(result["evidence"]["sources"]))
    assert result["intervention"]["rule_id"] == "how_rh56_001"
    assert result["intervention"]["source"] == "practice_how_intervention"
    assert "back off thumb target" in result["intervention"]["action"]
    assert result["intervention"]["action_taken"]["thumb_target_delta"] == -60.0


def test_rotated_recording_has_one_order_across_consumers(tmp_path, capsys):
    import json

    import pytest

    from rosclaw.cli import cmd_practice_export, cmd_practice_replay
    from rosclaw.memory.distill import load_session_events
    from rosclaw.practice.distiller import EpisodeFactExtractor
    from rosclaw.practice.evidence import load_episode_evidence
    from rosclaw.practice.seekdb_ingestor import PracticeFactIngestor
    from rosclaw.practice.storage.layout import PracticeLayout
    from rosclaw.practice.verifier import PracticeVerifier
    from rosclaw.practice.writers.jsonl_writer import JsonlWriter

    _record_practice_v2_fixture(tmp_path)
    layout = PracticeLayout(tmp_path)
    pid = "practice_rh56_minimal_loop"
    path = layout.events_jsonl_path(pid)
    original = [json.loads(line) for line in path.read_text().splitlines()]
    expected = EpisodeFactExtractor(tmp_path).extract(pid, write_artifacts=False)
    path.unlink()
    writer = JsonlWriter(path, rotate_mb=0.00001)
    for event in original:
        writer.write(event)
    writer.close()
    assert path.stat().st_size == 0
    assert layout.load_export_events(pid) == original
    assert load_session_events(layout.session_dir(pid))[1] == original
    assert load_episode_evidence(EPISODE_ID, tmp_path).events == original
    assert EpisodeFactExtractor(tmp_path).extract(pid, write_artifacts=False) == expected
    verification = PracticeVerifier(tmp_path).verify(pid, required_event_types=["failure_event"])
    assert not [e for e in verification.issues if e.scope in {"event_types", "event_count"}]

    target = tmp_path / "export.jsonl"
    args = SimpleNamespace(
        episode_id=pid, practice_id=pid, data_root=str(tmp_path), format="jsonl", output=target
    )
    assert cmd_practice_export(args) == 0
    assert [json.loads(line) for line in target.read_text().splitlines()] == original
    assert cmd_practice_replay(args) == 0
    assert "Total events: 9" in capsys.readouterr().out

    path.with_suffix(".jsonl.002").unlink()
    assert cmd_practice_replay(args) == 1
    assert cmd_practice_export(args) == 1
    assert [json.loads(line) for line in target.read_text().splitlines()] == original
    with pytest.raises(ValueError, match="002"):
        load_session_events(layout.session_dir(pid))
    assert load_episode_evidence(EPISODE_ID, tmp_path).errors
    assert not PracticeVerifier(tmp_path).verify(pid).passed
    with PracticeFactIngestor(tmp_path, seekdb_client=InMemoryKnowledgeStore()) as ing:
        assert not ing.ingest_practice(pid).committed
