"""A copied practice must stand on its own, including its derived artifacts."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from rosclaw.cli import cmd_practice_export, cmd_practice_replay
from rosclaw.memory.models import practice_source_uri
from rosclaw.memory.seekdb_client import InMemoryKnowledgeStore
from rosclaw.practice.artifact_store import ArtifactStore
from rosclaw.practice.distiller import EpisodeFactExtractor
from rosclaw.practice.evidence import load_episode_evidence
from rosclaw.practice.seekdb_ingestor import PracticeFactIngestor, verify_practice_facts
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.practice.verifier import PracticeVerifier
from tests.test_practice_v2_evidence_bridge import EPISODE_ID, _record_practice_v2_fixture

PID = "practice_rh56_minimal_loop"
SID = "session_rh56_minimal_loop"
SUMMARY = f"summary_{EPISODE_ID}"


@pytest.fixture
def roots(tmp_path):
    source = PracticeLayout(tmp_path / "previous")
    copy = PracticeLayout(tmp_path / "current")
    _record_practice_v2_fixture(source.data_root)
    shutil.copytree(source.data_root, copy.data_root)
    return source, copy


def cli(layout, output):
    return SimpleNamespace(
        data_root=str(layout.data_root),
        episode_id=PID,
        practice_id=PID,
        format="jsonl",
        output=output,
    )


def summary(layout):
    return (
        layout.sessions_dir
        / SID
        / "episodes"
        / EPISODE_ID
        / "artifacts"
        / "summary"
        / f"{SUMMARY}.yaml"
    )


def ingest(layout, store):
    with PracticeFactIngestor(layout.data_root, seekdb_client=store) as writer:
        return writer.ingest_practice(PID)


def test_relocated_recording_must_work_without_original(roots, tmp_path):
    source, copy = roots
    original = source.events_jsonl_path(PID).read_bytes()
    reference = EpisodeFactExtractor(source.data_root).extract(PID, write_artifacts=False)
    shutil.rmtree(source.data_root)
    root = copy.data_root
    assert Path(copy.recorded_practice(PID)["events_jsonl_path"]) == copy.events_jsonl_path(PID)
    assert Path(copy.recorded_practice(PID)["manifest_path"]) == copy.manifest_path(PID)
    assert EpisodeFactExtractor(root).extract(PID, write_artifacts=False) == reference
    report = PracticeVerifier(root).verify(PID)
    assert report.passed, report.issues
    output = tmp_path / "export"
    assert cmd_practice_replay(cli(copy, output)) == 0
    assert cmd_practice_export(cli(copy, output)) == 0
    assert output.read_bytes() == original
    store = InMemoryKnowledgeStore()
    assert ingest(copy, store).success
    assert store.query("episodes")[0]["artifact_uri"] == practice_source_uri(PID, SID)
    assert not source.data_root.exists()


@pytest.mark.parametrize("operation", ["read", "replay", "export", "verify", "distill", "ingest"])
def test_missing_copy_cannot_borrow_events_from_original(roots, tmp_path, operation):
    source, copy = roots
    copy.events_jsonl_path(PID).unlink()
    assert source.events_jsonl_path(PID).exists()
    output = tmp_path / "export"
    output.write_bytes(b"untouched")
    if operation == "read":
        assert copy.recorded_events_path(PID) == copy.events_jsonl_path(PID)
        assert not copy.load_export_events(PID)
    elif operation == "replay":
        assert cmd_practice_replay(cli(copy, output)) == 1
    elif operation == "export":
        assert cmd_practice_export(cli(copy, output)) == 1
        assert output.read_bytes() == b"untouched"
    elif operation == "verify":
        assert not PracticeVerifier(copy.data_root).verify(PID).passed
    elif operation == "distill":
        with pytest.raises((ValueError, OSError)):
            EpisodeFactExtractor(copy.data_root).extract(PID)
    else:
        store = InMemoryKnowledgeStore()
        assert not ingest(copy, store).committed
        assert not store.query("episodes")


@pytest.mark.parametrize("change", ["missing", "tampered", "linked", "foreign"])
def test_distilled_artifacts_resolve_only_inside_the_selected_episode(roots, change):
    source, copy = roots
    target = summary(copy)
    store = ArtifactStore(copy.data_root)
    assert Path(store.get_artifact(SUMMARY, SID, EPISODE_ID).path) == target
    if change == "missing":
        target.unlink()
    elif change == "linked":
        target.unlink()
        target.symlink_to(summary(source))
    elif change == "tampered":
        target.write_bytes(target.read_bytes() + b"\n")
    else:
        manifest = store.manifest_path(SID, EPISODE_ID)
        manifest.write_text(manifest.read_text().replace(f"/{SID}/", "/another-session/"))
    assert not store.verify_artifact(SUMMARY, SID, EPISODE_ID)[0]
    assert not PracticeVerifier(copy.data_root).verify(PID).passed


@pytest.mark.parametrize("column", ["events_jsonl_path", "manifest_path"])
def test_foreign_catalog_reference_invalidates_all_consumers(roots, tmp_path, column):
    source, copy = roots
    ref = str(getattr(source, column)(PID)).replace(f"/{PID}/", "/other-practice/")
    with sqlite3.connect(copy.catalog_db_path) as db:
        db.execute(f"UPDATE practices SET {column}=?", (ref,))
    assert not load_episode_evidence(PID, copy.data_root).found
    with pytest.raises(ValueError):
        copy.recorded_practice(PID)
    output = tmp_path / "refused"
    assert cmd_practice_replay(cli(copy, output)) == 1
    assert cmd_practice_export(cli(copy, output)) == 1 and not output.exists()
    assert not PracticeVerifier(copy.data_root).verify(PID).passed
    store = InMemoryKnowledgeStore()
    assert not ingest(copy, store).committed and not store.query("episodes")


def test_same_immutable_recording_is_idempotent_across_roots(roots):
    source, copy = roots
    store = InMemoryKnowledgeStore()
    first = ingest(source, store)
    assert first.success
    original = store.query("episodes")
    shutil.rmtree(source.data_root)
    second = ingest(copy, store)
    assert second.success and second.replayed and second.table_counts == first.table_counts
    assert verify_practice_facts(store, copy.data_root, PID) == first.table_counts
    assert store.query("episodes") == original
    path = copy.events_jsonl_path(PID)
    events = [json.loads(line) for line in path.read_text().splitlines()]
    events[0]["payload"]["unrelated"] = True
    path.write_text("".join(json.dumps(event) + "\n" for event in events))
    assert not ingest(copy, store).success
    assert store.query("episodes") == original


def test_duplicating_missing_derived_artifact_must_not_return_a_stale_path(roots):
    source, copy = roots
    target = summary(copy)
    import yaml

    document = yaml.safe_load(target.read_bytes())
    target.unlink()
    store = ArtifactStore(copy.data_root)
    record = store.write_yaml(
        SUMMARY, document, session_id=SID, episode_id=EPISODE_ID, artifact_type="summary"
    )
    assert Path(record.path) == target and target.read_bytes() == summary(source).read_bytes()


def test_pre_urn_recording_requires_original_identity_and_event_digest(roots):
    from rosclaw.practice.seekdb_ingestor import _digest, _prepare_facts

    source, copy = roots
    rows = _prepare_facts(source.recorded_practice(PID))
    episode = rows["episodes", EPISODE_ID]
    episode["artifact_uri"] = str(source.events_jsonl_path(PID))
    episode["metadata"].pop("fact_sha256")
    import hashlib

    digest = hashlib.sha256(source.events_jsonl_path(PID).read_bytes()).hexdigest()
    episode["metadata"]["fact_sha256"] = _digest([digest, list(rows.items())])
    store = InMemoryKnowledgeStore()
    store.connect()
    with store.row_transaction():
        for (table, _), record in rows.items():
            assert store.claim_row(table, record)
    shutil.rmtree(source.data_root)
    assert verify_practice_facts(store, copy.data_root, PID)["episodes"] == 1
    retry = ingest(copy, store)
    assert retry.success and retry.replayed
    assert store.query("episodes")[0]["artifact_uri"] == episode["artifact_uri"]
    path = copy.events_jsonl_path(PID)
    path.write_bytes(path.read_bytes().replace(b"runtime", b"other"))
    assert not ingest(copy, store).committed
    with pytest.raises(ValueError):
        verify_practice_facts(store, copy.data_root, PID)


def test_catalog_symlink_is_not_a_relocation(roots, tmp_path):
    source, copy = roots
    copy.catalog_db_path.unlink()
    copy.catalog_db_path.symlink_to(source.catalog_db_path)
    with pytest.raises((OSError, ValueError)):
        copy.recorded_practice(PID)
    output = tmp_path / "export"
    assert cmd_practice_replay(cli(copy, output)) == cmd_practice_export(cli(copy, output)) == 1
    assert not output.exists()
    assert not PracticeVerifier(copy.data_root).verify(PID).passed
    assert not ingest(copy, InMemoryKnowledgeStore()).success
    assert not source.recorded_practice(PID)["fact_ingested"]
