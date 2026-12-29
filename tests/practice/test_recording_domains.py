"""Keep mock data out of unlabeled recordings and all hardware evidence."""

import hashlib
import json
import shutil
import sqlite3

import pytest
import yaml

from rosclaw.memory.seekdb_client import validate_physical_fact
from rosclaw.practice.config import PracticeConfig, RecorderConfig, SourceConfig
from rosclaw.practice.coordinator import PracticeCoordinator
from rosclaw.practice.recorder import PracticeRecorder
from rosclaw.practice.seekdb_ingestor import _prepare_facts
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.practice.writers.mcap_writer import McapWriter
from rosclaw.runtime.bus import RuntimeBus
from rosclaw.runtime.event import RuntimeEvent
from rosclaw.storage.outbox import OutboxStore, _canonical_sha256
from rosclaw.storage.practice_recording_facts import stage_practice_recording
from rosclaw.storage.snapshot_files import _json_bytes


def _save(root, *, mock=True, with_recorder=True, mcap=False):
    bus = RuntimeBus()
    recorder = None
    if with_recorder:
        recorder = PracticeRecorder(
            bus,
            data_root=root,
            publish_to_event_bus=False,
            config=RecorderConfig(telemetry_enabled=False, mcap_enabled=mcap),
        )
    config = PracticeConfig(
        data_root=str(root),
        robot_id="rig",
        body_id="dual",
        mock=mock,
        publish_to_event_bus=False,
        sources=SourceConfig(agent=False, runtime=True),
    )
    coordinator = PracticeCoordinator(config, runtime_bus=bus, recorder=recorder)
    try:
        if recorder:
            recorder.initialize()
            recorder.start()
        coordinator.initialize()
        coordinator.start()
        session = coordinator.session
        config.mock = not mock
        if recorder:
            bus.publish(
                RuntimeEvent(
                    type="runtime.test",
                    source="runtime",
                    robot="rig",
                    body_id="dual",
                    payload={"value": 1},
                    metadata={"quality": {"evidence_domain": "HARDWARE"}},
                )
            )
    finally:
        coordinator.stop()
        if recorder:
            recorder.stop()
    return PracticeLayout(root), session.practice_id


@pytest.mark.parametrize("with_recorder", [True, False])
@pytest.mark.parametrize(("mock", "domain"), [(True, "FIXTURE"), (False, "UNKNOWN")])
def test_closed_practice_carries_frozen_domain(tmp_path, with_recorder, mock, domain):
    layout, pid = _save(tmp_path / "recordings", mock=mock, with_recorder=with_recorder)
    manifest = yaml.safe_load(layout.manifest_path(pid).read_text())
    assert manifest["evidence_domain"] == domain
    assert json.loads(layout.episode_json_path(pid).read_text())["evidence_domain"] == domain
    row = layout.recorded_practice(pid)
    assert row["evidence_domain"] == domain
    events = layout.load_export_events(pid)
    if mock:
        assert events
        assert all(e["quality"]["evidence_domain"] == domain for e in events)
    if with_recorder:
        summary = _prepare_facts(row)["episodes", row["episode_id"]]
        assert summary["metadata"]["evidence_domain"] == domain


def _stage(root, pid, **options):
    queue = OutboxStore(str(root.parent / (root.name + "-queue")))
    try:
        return stage_practice_recording(
            root, pid, scope_id="site-a", outbox=queue, index_chunks=True, **options
        )
    finally:
        queue.close()


mcap = pytest.mark.skipif(not McapWriter.is_available(), reason="MCAP is optional")


@mcap
def test_recording_archive_and_index_remain_identical_fixture_facts(tmp_path):
    from rosclaw.entrypoint import _dispatch

    layout, pid = _save(tmp_path / "recordings", mcap=True)
    original = _stage(layout.data_root, pid)
    assert original["evidence_domain"] == "FIXTURE"
    validate_physical_fact("practice_recording_facts", original)
    for bad in ("HARDWARE", "SHADOW", "SIMULATION", "REPLAY", "mock"):
        forged = dict(original, evidence_domain=bad)
        forged.pop("content_hash")
        forged["content_hash"] = _canonical_sha256(forged)
        with pytest.raises(ValueError):
            validate_physical_fact("practice_recording_facts", forged)
    seal = layout.session_dir(pid) / "recovery.json"
    assert json.loads(seal.read_text())["metadata"]["evidence_domain"] == "FIXTURE"
    sha = hashlib.sha256(seal.read_bytes()).hexdigest()
    shutil.rmtree(layout.indexes_dir)
    assert _stage(layout.data_root, pid, recovery_sha256=sha) == original
    restored = tmp_path / "restored"
    assert (
        _dispatch(
            [
                "db",
                "practice-rebuild",
                "--data-root",
                str(layout.data_root),
                "--practice-id",
                pid,
                "--recovery-sha256",
                sha,
                "--out",
                str(restored),
            ]
        )
        == 0
    )
    assert _stage(restored, pid) == original
    assert PracticeLayout(restored).recorded_practice(pid)["evidence_domain"] == "FIXTURE"


@mcap
@pytest.mark.parametrize("tamper", ["catalog", "receipt", "manifest", "episode"])
def test_recording_rejects_edited_provenance(tmp_path, tamper):
    layout, pid = _save(tmp_path / "recordings", mcap=True)
    if tamper == "catalog":
        with sqlite3.connect(layout.catalog_db_path) as db:
            row = db.execute("SELECT metadata_json FROM practice_sessions").fetchone()
            updated = json.loads(row[0])
            updated["evidence_domain"] = "UNKNOWN"
            db.execute("UPDATE practice_sessions SET metadata_json=?", (json.dumps(updated),))
        with pytest.raises(ValueError):
            _stage(layout.data_root, pid)
        return
    shutil.rmtree(layout.indexes_dir)
    seal = layout.session_dir(pid) / "recovery.json"
    receipt = json.loads(seal.read_text())
    if tamper == "receipt":
        receipt["metadata"]["evidence_domain"] = "HARDWARE"
    else:
        path = layout.manifest_path(pid) if tamper == "manifest" else layout.episode_json_path(pid)
        changed = yaml.safe_load(path.read_text())
        changed["evidence_domain"] = "UNKNOWN"
        path.write_text(json.dumps(changed))
        kind = "manifest" if tamper == "manifest" else "episode_json"
        receipt["files"][kind].update(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(), size_bytes=path.stat().st_size
        )
    seal.write_bytes(_json_bytes(receipt))
    with pytest.raises(ValueError):
        _stage(layout.data_root, pid, recovery_sha256=hashlib.sha256(seal.read_bytes()).hexdigest())


def test_cli_recording_of_fixture_never_gets_promoted_by_payload(tmp_path):
    from tests.test_practice_v2_evidence_bridge import _record_practice_v2_fixture

    _record_practice_v2_fixture(tmp_path)
    (manifest,) = (tmp_path / "sessions").glob("*/manifest.yaml")
    pid = manifest.parent.name
    assert yaml.safe_load(manifest.read_text())["evidence_domain"] == "FIXTURE"
    assert all(
        e["quality"]["evidence_domain"] == "FIXTURE"
        for e in PracticeLayout(tmp_path).load_export_events(pid)
    )


@pytest.mark.parametrize("tamper", ["catalog", "stream", "remove"])
def test_verification_and_ingestion_reject_domain_conflicts(tmp_path, tamper):
    from rosclaw.practice.verifier import PracticeVerifier

    layout, pid = _save(tmp_path / "recordings")
    if tamper == "stream":
        path = layout.events_jsonl_path(pid)
        events = layout.load_export_events(pid)
        events[0]["quality"]["evidence_domain"] = "UNKNOWN"
        path.write_text("".join(json.dumps(e) + "\n" for e in events))
    else:
        with sqlite3.connect(layout.catalog_db_path) as db:
            metadata = json.loads(
                db.execute("SELECT metadata_json FROM practice_sessions").fetchone()[0]
            )
            if tamper == "remove":
                metadata.pop("evidence_domain")
            else:
                metadata["evidence_domain"] = "UNKNOWN"
            db.execute("UPDATE practice_sessions SET metadata_json=?", (json.dumps(metadata),))
    with pytest.raises(ValueError, match="domain"):
        _prepare_facts(layout.recorded_practice(pid))
    report = PracticeVerifier(layout.data_root).verify(pid, strict=True)
    assert not report.passed
    assert any("domain" in issue.message for issue in report.issues)


def test_domain_propagates_to_each_derived_fact(tmp_path):
    from tests.test_practice_v2_evidence_bridge import _record_practice_v2_fixture

    _record_practice_v2_fixture(tmp_path)
    (manifest,) = (tmp_path / "sessions").glob("*/manifest.yaml")
    practice = PracticeLayout(tmp_path).recorded_practice(manifest.parent.name)
    rows = _prepare_facts(practice)
    assert len(rows) > 2
    assert all(row["metadata"]["evidence_domain"] == "FIXTURE" for row in rows.values())


@mcap
@pytest.mark.parametrize("tamper", ["body", "episode", "archive", "indexed"])
def test_consistent_edits_to_catalog_and_metadata_do_not_relabel_frames(tmp_path, tamper):
    layout, pid = _save(tmp_path / "recordings", mcap=True)
    seal = layout.session_dir(pid) / "recovery.json"
    receipt = json.loads(seal.read_bytes())
    receipt["metadata"].pop("evidence_domain")
    with sqlite3.connect(layout.catalog_db_path) as db:
        if tamper == "body":
            for table in ("practice_sessions", "practice_episodes"):
                db.execute(f"UPDATE {table} SET body_id='different'")
        else:
            db.execute(
                "UPDATE practice_sessions SET metadata_json=?", (json.dumps(receipt["metadata"]),)
            )
            for kind, path in [
                ("manifest", layout.manifest_path(pid)),
                ("episode_json", layout.episode_json_path(pid)),
            ]:
                if tamper == "episode" and kind == "episode_json":
                    continue
                doc = yaml.safe_load(path.read_text())
                doc.pop("evidence_domain")
                raw = _json_bytes(doc)
                path.write_bytes(raw)
                digest = hashlib.sha256(raw).hexdigest()
                receipt["files"][kind].update(sha256=digest, size_bytes=len(raw))
                db.execute(
                    "UPDATE practice_artifacts SET sha256=?, size_bytes=? WHERE artifact_type=?",
                    (digest, len(raw), kind),
                )
    if tamper == "archive":
        seal.write_bytes(_json_bytes(receipt))
        shutil.rmtree(layout.indexes_dir)
        with pytest.raises(ValueError, match="domain"):
            _stage(
                layout.data_root, pid, recovery_sha256=hashlib.sha256(seal.read_bytes()).hexdigest()
            )
    elif tamper == "indexed":
        with pytest.raises(ValueError, match="domain"):
            _stage(layout.data_root, pid)
    else:
        queue = OutboxStore(str(tmp_path / "queue"))
        try:
            with pytest.raises(ValueError):
                stage_practice_recording(layout.data_root, pid, scope_id="lab", outbox=queue)
            assert queue.stats()["total"] == 0
        finally:
            queue.close()


@pytest.mark.parametrize("tamper", ["manifest", "episode", "stream", "catalog", "remove", "false_kind"])
def test_memory_bridge_rejects_mixed_domains_and_preserves_source(tmp_path, tamper):
    from rosclaw.memory.interface import MemoryInterface
    from rosclaw.practice.evidence import load_episode_evidence
    from tests.test_practice_v2_evidence_bridge import EPISODE_ID, _record_practice_v2_fixture

    _record_practice_v2_fixture(tmp_path)
    layout = PracticeLayout(tmp_path)
    pid = "practice_rh56_minimal_loop"
    if tamper == "stream":
        events = layout.load_export_events(pid)
        events[-1]["quality"]["evidence_domain"] = "UNKNOWN"
        layout.events_jsonl_path(pid).write_text("".join(json.dumps(e) + "\n" for e in events))
    elif tamper in ("catalog", "remove"):
        with sqlite3.connect(layout.catalog_db_path) as db:
            metadata = json.loads(db.execute("SELECT metadata_json FROM practice_sessions").fetchone()[0])
            if tamper == "remove":
                metadata.pop("evidence_domain")
            else:
                metadata["evidence_domain"] = "UNKNOWN"
            db.execute("UPDATE practice_sessions SET metadata_json=?", (json.dumps(metadata),))
    else:
        path = layout.manifest_path(pid) if tamper == "manifest" else layout.episode_json_path(pid)
        doc = yaml.safe_load(path.read_text())
        doc["evidence_domain"] = "HARDWARE" if tamper == "false_kind" else "UNKNOWN"
        path.write_text(json.dumps(doc))
    assert not load_episode_evidence(EPISODE_ID, tmp_path).found
    mem = MemoryInterface.in_memory("rh56")
    mem._do_initialize()
    assert mem.ingest_episode(pid, tmp_path)["status"] == "error"
    assert not mem.get_experience(EPISODE_ID)


def test_memory_retains_fixture_provenance_for_legacy_and_typed_readers(tmp_path):
    from rosclaw.memory.interface import MemoryInterface
    from rosclaw.memory.models import MemoryItem
    from tests.test_practice_v2_evidence_bridge import EPISODE_ID, _record_practice_v2_fixture

    _record_practice_v2_fixture(tmp_path)
    mem = MemoryInterface.in_memory("rh56")
    mem._do_initialize()
    assert mem.ingest_episode(EPISODE_ID, tmp_path)["status"] == "success"
    memory, = mem.seekdb_client.query("memory_items")
    assert MemoryItem.from_record(memory).metadata["evidence_domain"] == "FIXTURE"
    assert mem.get_experience(EPISODE_ID)["metadata"]["evidence_domain"] == "FIXTURE"
