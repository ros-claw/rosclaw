"""Exercise real recording consumers against the same inconsistent last frame."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import yaml

from rosclaw.cli import cmd_practice_export, cmd_practice_record, cmd_practice_replay
from rosclaw.memory.seekdb_client import InMemoryKnowledgeStore
from rosclaw.practice.distiller import EpisodeFactExtractor
from rosclaw.practice.evidence import load_episode_evidence
from rosclaw.practice.seekdb_ingestor import PracticeFactIngestor, verify_practice_facts
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.practice.verifier import PracticeVerifier
from tests.test_practice_v2_evidence_bridge import EPISODE_ID, FIXTURE

PID = "practice_rh56_minimal_loop"
OWNER = {"project_id": "study", "tenant_id": "lab", "site_id": "west"}


def record(tmp_path, capsys, *, mutate=None):
    doc = {**json.loads(FIXTURE.read_bytes()), **OWNER}
    if mutate:
        mutate(doc)
    path = tmp_path / "input.json"
    path.write_text(json.dumps(doc))
    assert cmd_practice_record(SimpleNamespace(fixture=path, out=tmp_path / "out", json=True)) == 0
    capsys.readouterr()
    return PracticeLayout(tmp_path / "out")


def replace_events(layout, events):
    layout.events_jsonl_path(PID).write_text("".join(json.dumps(e) + "\n" for e in events))


@pytest.mark.parametrize(
    "conflict",
    [
        "practice_id",
        "task_id",
        "skill_id",
        "tenant_id",
        "project_id",
        "site_id",
        "policy_id",
        "episode_id",
        "robot_id",
        "session_id",
        "repeat_id",
        "manifest",
        "episode",
        "truncated",
        "nested_failure",
        "nested_how",
        "payload_body",
        "payload_trace",
        "clock",
        "bool_ns",
        "unknown_schema",
        "bad_tail",
        "bad_domain",
        "array_source",
    ],
)
def test_one_scope_across_projection_replay_export_and_verification(tmp_path, capsys, conflict):
    layout = record(tmp_path, capsys)
    root = layout.data_root
    events = layout.load_export_events(PID)
    last = events[-1]
    if conflict == "repeat_id":
        last["event_id"] = events[0]["event_id"]
    elif conflict == "manifest":
        path = layout.manifest_path(PID)
        path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_bytes()), "site_id": "east"}))
    elif conflict == "episode":
        path = layout.episode_json_path(PID)
        path.write_text(json.dumps({**json.loads(path.read_bytes()), "project_id": "other"}))
    elif conflict == "truncated":
        events.pop()
    elif conflict == "nested_failure":
        events[3]["payload"]["task_id"] = "wrong"
    elif conflict == "nested_how":
        events[4]["payload"]["episode_id"] = "wrong"
    elif conflict in {"payload_body", "payload_trace"}:
        events[4]["payload"][conflict[8:] + "_id"] = "wrong"
    elif conflict == "clock":
        last["timestamp_ns"] += 1
    elif conflict == "bool_ns":
        last["timestamp_ns"] = True
    elif conflict == "unknown_schema":
        last["schema_version"] = "practice.event.v9"
    elif conflict == "bad_domain":
        last["quality"]["evidence_domain"] = "UNKNOWN"
    elif conflict == "array_source":
        last["source"] = ["runtime"]
    elif conflict != "bad_tail":
        last[conflict] = "other"
    replace_events(layout, events)
    if conflict == "bad_tail":
        with layout.events_jsonl_path(PID).open("a") as stream:
            stream.write("{")
    args = SimpleNamespace(
        episode_id=PID, practice_id=PID, data_root=root, format="jsonl", output=None
    )
    target = tmp_path / "backup.jsonl"
    target.write_bytes(b"previous")
    results = [cmd_practice_export(args), cmd_practice_replay(args)]
    args.output = target
    results.append(cmd_practice_export(args))
    assert results == [1, 1, 1]
    assert not capsys.readouterr().out and target.read_bytes() == b"previous"
    with pytest.raises(ValueError):
        layout.load_export_events(PID)
    with pytest.raises(ValueError):
        EpisodeFactExtractor(root).extract(PID, write_artifacts=False)
    report = PracticeVerifier(root).verify(PID)
    assert not report.passed
    assert any(issue.level == "error" and "sha256" not in issue.message for issue in report.issues)
    assert not load_episode_evidence(EPISODE_ID, root).found
    db = InMemoryKnowledgeStore()
    with PracticeFactIngestor(root, seekdb_client=db) as writer:
        assert not writer.ingest_practice(PID).committed
        assert not any(db.query(k) for k in ("episodes", "failures", "how_interventions"))


def test_scoped_sql_metadata_and_stream_roundtrip(tmp_path, capsys):
    layout = record(tmp_path, capsys)
    root = layout.data_root
    args = SimpleNamespace(
        episode_id=PID, practice_id=PID, data_root=root, format="jsonl", output=None
    )
    assert cmd_practice_export(args) == 0
    assert capsys.readouterr().out.encode() == layout.events_jsonl_path(PID).read_bytes()
    db = InMemoryKnowledgeStore()
    with PracticeFactIngestor(root, seekdb_client=db) as writer:
        assert writer.ingest_practice(PID).success
        assert writer.ingest_practice(PID).replayed
        for table in verify_practice_facts(db, root, PID):
            for row in db.query(table):
                assert OWNER.items() <= row["metadata"].items(), table


def test_verify_finds_earliest_invalid_record_after_a_full_page(tmp_path, capsys):
    import hashlib
    import sqlite3

    layout = record(tmp_path, capsys)
    practice = layout.recorded_practice(PID)
    sid = practice["session_id"]
    base = layout.sessions_dir / sid / "episodes" / EPISODE_ID / "artifacts" / "metrics"
    base.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(layout.catalog_db_path) as db:
        for index in range(106):
            key = f"sample_{index}"
            path = base / f"{key}.jsonl"
            path.write_bytes(b"{}\n")
            db.execute(
                "INSERT INTO practice_artifacts (artifact_id, session_id, episode_id, "
                "artifact_type, path, sha256, size_bytes, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    key,
                    sid,
                    EPISODE_ID,
                    "metrics",
                    str(path),
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    3,
                    f"2100-01-{index + 1:03d}",
                ),
            )
    verifier = PracticeVerifier(layout.data_root)
    assert verifier.verify(PID).passed
    (base / "sample_0.jsonl").write_bytes(b"[]\n")
    report = verifier.verify(PID)
    assert not report.passed
    assert any("sample_0" in issue.message and "sha256" in issue.message for issue in report.issues)


@pytest.mark.parametrize("change", ["deleted", "parent_link", "missing_summary", "bad_field"])
def test_derived_manifest_and_declared_artifacts_cannot_disappear(tmp_path, capsys, change):
    from rosclaw.practice.artifact_store import ArtifactStore

    layout = record(tmp_path, capsys)
    practice = layout.recorded_practice(PID)
    sid = practice["session_id"]
    store = ArtifactStore(layout.data_root)
    path = store.manifest_path(sid, EPISODE_ID)
    assert path.is_file()
    if change == "deleted":
        path.unlink()
    elif change == "parent_link":
        original = path.parent
        hidden = tmp_path / "external"
        original.rename(hidden)
        original.symlink_to(hidden, target_is_directory=True)
    else:
        doc = yaml.safe_load(path.read_bytes())
        if change == "missing_summary":
            doc["artifacts"].pop(f"summary_{EPISODE_ID}")
        else:
            doc["artifacts"][f"summary_{EPISODE_ID}"].pop("created_at")
        path.write_text(yaml.safe_dump(doc))
    report = PracticeVerifier(layout.data_root).verify(PID, strict=True)
    assert not report.passed
    assert any(issue.scope == "artifact_manifest" for issue in report.issues)


@pytest.mark.parametrize(
    "change", ["missing_schema", "altered_force", "swap", "same_length", "newline", "incidental"]
)
def test_valid_json_does_not_override_sealed_observations(tmp_path, capsys, change):
    layout = record(tmp_path, capsys)
    path = layout.events_jsonl_path(PID)
    frames = layout.load_export_events(PID)
    if change == "missing_schema":
        frames[2].pop("schema_version")
    elif change == "altered_force":
        frames[2]["payload"]["force_net"] = {"thumb": 0}
    elif change == "swap":
        frames[4], frames[3] = frames[3], frames[4]
    elif change == "same_length":
        frames[3]["payload"]["description"] = frames[3]["payload"]["description"].replace(
            "310g", "120g"
        )
    elif change == "incidental":
        frames[-1]["payload"]["buffer"] = {}
    original = path.read_bytes()
    replace_events(layout, frames)
    if change == "newline":
        path.write_bytes(original + b"\n")
    assert path.read_bytes() != original
    if change == "same_length":
        assert len(original) == path.stat().st_size
    assert not load_episode_evidence(EPISODE_ID, layout.data_root).found
    with pytest.raises(ValueError):
        layout.load_export_events(PID)
    with PracticeFactIngestor(layout.data_root, seekdb_client=InMemoryKnowledgeStore()) as writer:
        assert not writer.ingest_practice(PID).committed


def test_live_rotation_binds_every_segment_and_preserves_replay(tmp_path):
    import hashlib

    from rosclaw.practice.config import PracticeConfig, SourceConfig
    from rosclaw.practice.coordinator import PracticeCoordinator
    from rosclaw.practice.storage.catalog import PracticeCatalog
    from rosclaw.practice.storage.events import recording_parts

    config = PracticeConfig(
        robot_id="test",
        data_root=str(tmp_path),
        task_name="rotation",
        sources=SourceConfig(agent=False, runtime=True),
        mock=True,
        publish_to_event_bus=False,
    )
    config.recorder.jsonl_rotate_mb = 0.00001
    c = PracticeCoordinator(config)
    c.initialize()
    c.start()
    c.stop()
    layout = PracticeLayout(tmp_path)
    pid = c.summary.practice_id
    path = layout.events_jsonl_path(pid)
    parts = recording_parts(path)
    assert len(parts) >= 3 and path.stat().st_size == 0
    joined = b"".join(p.read_bytes() for p in parts)
    with PracticeCatalog.recording_snapshot(tmp_path, layout.catalog_db_path) as cat:
        binding = cat.get_artifact_v2(pid + "_events_jsonl")
        assert binding["size_bytes"] == len(joined)
        assert binding["sha256"] == hashlib.sha256(joined).hexdigest()
    assert PracticeVerifier(tmp_path).verify(pid).passed
    assert layout.load_export_events(pid)
    first = json.loads(parts[0].read_text())
    first["payload"]["unrelated"] = False
    parts[0].write_text(json.dumps(first) + "\n")
    assert not PracticeVerifier(tmp_path).verify(pid).passed
    assert not load_episode_evidence(pid, tmp_path).found
    with pytest.raises(ValueError):
        layout.load_export_events(pid)


@pytest.mark.parametrize(
    "target",
    [
        "episode",
        "manifest",
        "session",
        "catalog",
        "reward",
        "lost_manifest",
        "lost_episode",
        "outcome_field",
        "capture_failed",
        "mask_success",
    ],
)
def test_false_success_cannot_enter_evidence_or_sql(tmp_path, capsys, target):
    import sqlite3

    def failed(doc):
        doc["outcome"] = "FAILED"
        doc["reward"] = 0.0

    layout = record(tmp_path, capsys, mutate=failed)
    root = layout.data_root
    if target in ("episode", "reward", "outcome_field", "lost_episode"):
        path = layout.episode_json_path(PID)
        doc = json.loads(path.read_bytes())
        if target == "outcome_field":
            doc.pop("outcome")
        elif target == "reward":
            doc["reward"] = 100
        else:
            doc["outcome"] = "SUCCESS"
        path.write_text(json.dumps(doc))
        if target == "lost_episode":
            path.unlink()
    elif target in ("manifest", "lost_manifest"):
        path = layout.manifest_path(PID)
        doc = yaml.safe_load(path.read_bytes())
        doc["status"]["outcome"] = "SUCCESS"
        path.write_text(yaml.safe_dump(doc))
        if target == "lost_manifest":
            path.unlink()
    else:
        with sqlite3.connect(layout.catalog_db_path) as db:
            if target == "session":
                db.execute("UPDATE practice_sessions SET outcome='success'")
            elif target == "mask_success":
                db.execute("UPDATE practice_episodes SET success=1")
            elif target == "capture_failed":
                metadata = json.loads(
                    db.execute("SELECT metadata_json FROM practice_sessions").fetchone()[0]
                )
                metadata["flush_barrier"]["ok"] = False
                db.execute("UPDATE practice_sessions SET metadata_json=?", (json.dumps(metadata),))
            else:
                db.execute("UPDATE practices SET outcome='SUCCESS'")
    assert not load_episode_evidence(EPISODE_ID, root).found
    assert not PracticeVerifier(root).verify(PID).passed
    with pytest.raises(ValueError):
        layout.load_export_events(PID)
    db = InMemoryKnowledgeStore()
    with PracticeFactIngestor(root, seekdb_client=db) as writer:
        assert not writer.ingest_practice(PID).committed
        assert not db.count("episodes")


@pytest.mark.parametrize(
    "outcome,success",
    [("success", True), ("FAILED", False), ("partial", False), ("UNKNOWN", False)],
)
def test_recorded_outcome_has_one_meaning(tmp_path, capsys, outcome, success):
    layout = record(tmp_path, capsys, mutate=lambda doc: doc.update(outcome=outcome))
    proof = load_episode_evidence(EPISODE_ID, layout.data_root)
    assert proof.found
    assert proof.episode["practice_episode"]["success"] is success
    assert PracticeVerifier(layout.data_root).verify(PID).passed


@pytest.mark.parametrize(
    "target",
    ["all_outcomes", "manifest_edits", "episode_edits", "barrier_removed", "missing_binding"],
)
def test_claims_must_still_match_original_header_fingerprints(tmp_path, capsys, target):
    import sqlite3

    layout = record(tmp_path, capsys)
    root = layout.data_root
    manifest_path = layout.manifest_path(PID)
    episode_path = layout.episode_json_path(PID)
    with sqlite3.connect(layout.catalog_db_path) as db:
        if target == "all_outcomes":
            db.execute("UPDATE practices SET outcome='FAILED'")
            db.execute("UPDATE practice_sessions SET outcome='failure'")
            db.execute("UPDATE practice_episodes SET outcome='failure',success=0")
            doc = yaml.safe_load(manifest_path.read_bytes())
            doc["status"]["outcome"] = "FAILED"
            manifest_path.write_text(yaml.safe_dump(doc))
            episode_path.write_text(
                json.dumps({**json.loads(episode_path.read_bytes()), "outcome": "FAILED"})
            )
        elif target == "manifest_edits":
            manifest_path.write_text(manifest_path.read_text() + "# edited\n")
        elif target == "episode_edits":
            episode_path.write_text(episode_path.read_text() + "\n")
        elif target == "barrier_removed":
            metadata = json.loads(
                db.execute("SELECT metadata_json FROM practice_sessions").fetchone()[0]
            )
            metadata.pop("flush_barrier")
            db.execute("UPDATE practice_sessions SET metadata_json=?", (json.dumps(metadata),))
        else:
            db.execute("DELETE FROM practice_artifacts WHERE artifact_type='manifest'")
    assert not load_episode_evidence(EPISODE_ID, root).found
    assert not PracticeVerifier(root).verify(PID).passed
    with pytest.raises(ValueError):
        layout.load_export_events(PID)
    db = InMemoryKnowledgeStore()
    with PracticeFactIngestor(root, seekdb_client=db) as writer:
        assert not writer.ingest_practice(PID).committed and not db.count("episodes")


@pytest.mark.parametrize("explicit_path", [False, True])
@pytest.mark.parametrize("defect", ["header", "events", "timeline_only", "catalog", "missing_index"])
def test_local_inspection_reads_the_same_committed_recording(tmp_path, capsys, defect, explicit_path):
    from rosclaw.cli import cmd_practice_show, cmd_practice_validate
    from tests.practice.recording_fixtures import run_session_with_events

    pid = run_session_with_events(str(tmp_path), [])
    layout = PracticeLayout(tmp_path)
    args = SimpleNamespace(
        episode_id=str(layout.session_dir(pid)) if explicit_path else pid,
        data_root=str(tmp_path), json=True,
    )
    assert cmd_practice_show(args) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "SUCCESS"
    assert cmd_practice_validate(args) == 0
    assert json.loads(capsys.readouterr().out)["valid"]
    path = layout.events_jsonl_path(pid)
    if defect == "header":
        header = layout.episode_json_path(pid)
        header.write_bytes(header.read_bytes() + b"\n")
    elif defect == "events":
        path.write_bytes(b" " + path.read_bytes())
    elif defect == "catalog":
        # Outstanding WAL pages can legitimately recover a damaged main file.
        for part in layout.indexes_dir.glob("practice_catalog.sqlite*"):
            part.unlink()
        layout.catalog_db_path.write_bytes(b"invalid catalog")
    elif defect == "missing_index":
        layout.catalog_db_path.unlink()
    else:
        layout.timeline_jsonl_path(pid).write_bytes(path.read_bytes())
        path.unlink()
    assert cmd_practice_show(args) == 1
    assert not capsys.readouterr().out
    assert cmd_practice_validate(args) == 1
    assert not json.loads(capsys.readouterr().out)["valid"]


@pytest.mark.parametrize("destination", [
    "exports", "registered", "catalog", "foreign", "target_link", "linked_folder",
])
def test_export_location_cannot_replace_evidence(tmp_path, capsys, destination):
    layout = record(tmp_path, capsys)
    session = layout.session_dir(PID)
    output_dir = session / "exports"
    output = output_dir / "recording.jsonl"
    if destination == "registered":
        output = layout.episode_json_path(PID)
    elif destination == "catalog":
        output = layout.catalog_db_path
    elif destination == "foreign":
        output = layout.events_jsonl_path("another")
        output.parent.mkdir(parents=True)
        output.write_bytes(b"recorded elsewhere")
    elif destination == "target_link":
        output.symlink_to(layout.events_jsonl_path(PID))
    elif destination == "linked_folder":
        output_dir.rmdir()
        output_dir.symlink_to(layout.raw_dir(PID))
    old = output.read_bytes() if output.exists() else None
    args = SimpleNamespace(
        practice_id=PID, episode_id=PID, data_root=layout.data_root, output=output, format="jsonl",
    )
    if destination == "exports":
        assert cmd_practice_export(args) == 0
        assert output.read_bytes() == layout.events_jsonl_path(PID).read_bytes()
    else:
        assert cmd_practice_export(args) == 1
        if old is None:
            assert not output.exists()
        else:
            assert output.read_bytes() == old


@pytest.mark.parametrize("kind", ["parquet", "lerobot"])
@pytest.mark.parametrize("target", ["recording", "symlink", "hardlink", "index"])
def test_optional_exporters_protect_recording_before_writing(tmp_path, capsys, kind, target):
    import os

    pytest.importorskip("pyarrow")
    from rosclaw.practice.exporters import LeRobotExporter, ParquetExporter

    layout = record(tmp_path, capsys)
    header = layout.episode_json_path(PID)
    old = header.read_bytes()
    root = tmp_path / "destination"
    if target == "recording":
        root = layout.raw_dir(PID)
    elif target == "index":
        root = layout.indexes_dir
    else:
        root.mkdir()
        leaf = root / "rosclaw_extra.jsonl"
        if target == "symlink":
            leaf.symlink_to(header)
        else:
            os.link(header, leaf)
    if kind == "parquet":
        output = root / "rosclaw_extra.jsonl"
        writer = ParquetExporter(layout.data_root)
    else:
        output = root
        writer = LeRobotExporter(layout.data_root)
    with pytest.raises(ValueError, match="export"):
        writer.export(PID, output_path=output)
    assert not (root / "data").exists()
    assert header.read_bytes() == old
