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


def test_relocated_recording_never_reads_original_sessions(tmp_path):
    import shutil

    from rosclaw.practice.evidence import load_episode_evidence

    original, copied = tmp_path / "original", tmp_path / "copy"
    _record_practice_v2_fixture(original)
    shutil.copytree(original, copied)
    pid = "practice_rh56_minimal_loop"
    source = original / "sessions" / pid / "raw" / "events.jsonl"
    source.write_text("corrupt\n")
    evidence = load_episode_evidence(EPISODE_ID, copied)
    assert evidence.found and evidence.event_count == 9
    assert evidence.events_path == copied / "sessions" / pid / "raw" / "events.jsonl"
    evidence.events_path.unlink()
    missing = load_episode_evidence(EPISODE_ID, copied)
    assert not missing.found and not missing.events


def test_wrong_body_or_robot_cannot_borrow_recorded_recovery(tmp_path):
    _record_practice_v2_fixture(tmp_path)
    engine = HeuristicEngine(seekdb_client=InMemoryKnowledgeStore())
    result = asyncio.run(
        engine.advise(
            body_id="body_rh56_right", failure="over_contact",
            episode_id=EPISODE_ID, data_root=str(tmp_path),
        )
    )
    assert result["evidence"] == {"event_count": 0, "sources": []}
    assert result["intervention"].get("source") != "practice_how_intervention"
    know = KnowledgeInterface(robot_id="other")
    know._do_initialize()
    card = know.compile_task_card("inspect surface", EPISODE_ID, data_root=str(tmp_path))
    assert card["robot_id"] is None and card["outcome"] is None
    assert card["evidence"] == {"event_count": 0, "sources": []}


def test_recorded_intervention_requires_resolved_prior_failure_and_matching_body(tmp_path):
    from copy import deepcopy

    from rosclaw.practice.evidence import load_episode_evidence

    _record_practice_v2_fixture(tmp_path)
    events = load_episode_evidence(EPISODE_ID, tmp_path).events
    incident, response = events[3:5]
    assert incident["event_type"] == "failure_event"
    assert response["event_type"] == "how_intervention_event"
    advise = HeuristicEngine(seekdb_client=InMemoryKnowledgeStore())._practice_how_intervention
    pair = [incident, response]
    assert advise("over contact", pair)["rule_id"] == "how_rh56_001"
    for failure in ("contact", "low_fps", "not over_contact", "over_contact_2", ""):
        assert advise(failure, events) is None, failure
    for rows in ([response], pair[::-1], [incident, incident, response]):
        assert advise("over_contact", rows) is None
    for key, value in [
        ("outcome", "failed"), ("outcome", "pending"), ("failure_id", "other"),
        ("episode_id", "next"), ("evidence_refs", ["other"]), ("evidence_refs", []),
        ("evidence_refs", "event_rh56_004"), ("intervention_id", ""),
        ("task_id", "other"), ("description", ""),
    ]:
        changed = deepcopy(response)
        changed["payload"][key] = value
        assert advise("over_contact", [incident, changed]) is None, key
    for key in ("body_id", "episode_id", "trace_id", "task_id", "session_id", "robot_id"):
        assert advise("over_contact", [incident, {**response, key: "other"}]) is None, key
    second = {**response, "event_id": "different"}
    assert advise("over_contact", [incident, response, second]) is None


def test_catalog_identity_cannot_be_shadowed_by_a_legacy_directory(tmp_path):
    import json
    import shutil

    from rosclaw.practice.evidence import load_episode_evidence

    _record_practice_v2_fixture(tmp_path)
    practice_id = "practice_rh56_minimal_loop"
    by_episode = load_episode_evidence(EPISODE_ID, tmp_path)
    by_practice = load_episode_evidence(practice_id, tmp_path)
    assert by_episode.found and by_practice.found
    assert by_practice.episode == by_episode.episode
    memory = MemoryInterface.in_memory("rh56")
    memory._do_initialize()
    assert memory.ingest_episode(EPISODE_ID, tmp_path)["status"] == "success"
    assert memory.ingest_episode(practice_id, tmp_path)["replayed"]
    shadow = tmp_path / "sessions" / EPISODE_ID
    (shadow / "raw").mkdir(parents=True)
    (shadow / "episode.json").write_text(json.dumps({"episode_id": EPISODE_ID, "robot_id": "other"}))
    (shadow / "raw/events.jsonl").write_text("{}\n")
    assert not load_episode_evidence(EPISODE_ID, tmp_path).found
    shutil.rmtree(shadow)
    assert load_episode_evidence(EPISODE_ID, tmp_path).events == by_episode.events
    by_episode.events_path.unlink()
    assert not load_episode_evidence(practice_id, tmp_path).found


def test_no_catalog_links_accepted_on_either_lookup(tmp_path):
    from rosclaw.practice.evidence import load_episode_evidence
    from rosclaw.practice.storage.layout import PracticeLayout

    _record_practice_v2_fixture(tmp_path)
    path = PracticeLayout(tmp_path).catalog_db_path
    original = path.rename(tmp_path / "catalog-link-target")
    path.symlink_to(original)
    for name in (EPISODE_ID, "practice_rh56_minimal_loop"):
        assert not load_episode_evidence(name, tmp_path).found


def test_recovery_requires_valid_identifiers_clocks_and_explicit_scope(tmp_path):
    from copy import deepcopy

    from rosclaw.practice.evidence import load_episode_evidence

    _record_practice_v2_fixture(tmp_path)
    events = load_episode_evidence(EPISODE_ID, tmp_path).events
    advise = HeuristicEngine(seekdb_client=InMemoryKnowledgeStore())._practice_how_intervention
    incident, response = events[3:5]
    result = advise("OVER   contact", events)
    assert result["failure_id"] == "fail_rh56_over_contact_1"
    assert result["failure_event_id"] == "event_rh56_004"
    assert result["event_id"] == "event_rh56_005"
    assert result["evidence_domain"] == "FIXTURE"
    assert result["execution_authority"] is False
    for index in (0, 1):
        for key in ("event_id", "episode_id", "body_id", "task_id", "session_id",
                    "practice_id", "robot_id", "trace_id", "timestamp_ns", "timestamp_utc"):
            changed = deepcopy([incident, response])
            changed[index].pop(key)
            assert advise("over_contact", changed) is None, key
        for key in ("body_id", "skill_id", "practice_id", "trace_id", "task_id", "robot_id"):
            changed = deepcopy([incident, response])
            changed[index]["payload"][key] = "different"
            assert advise("over_contact", changed) is None, key
    for key, value in [
        ("event_id", incident["event_id"]), ("sequence_id", incident["sequence_id"]),
        ("timestamp_ns", incident["timestamp_ns"] - 1), ("quality", {"evidence_domain": "REAL"}),
    ]:
        assert advise("over_contact", [incident, {**response, key: value}]) is None, key
    for refs in ([incident["event_id"], "absent"], [incident["event_id"]] * 2, [" "]):
        changed = deepcopy(response)
        changed["payload"]["evidence_refs"] = refs
        assert advise("over_contact", [incident, changed]) is None
    for key in ("failure_type", "severity", "source", "failure_id"):
        corrupted = deepcopy(incident)
        corrupted["payload"].pop(key)
        assert advise("over_contact", [corrupted, response]) is None
