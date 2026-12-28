"""Rebuild a sealed recorder snapshot without its original SQLite files."""

import hashlib
import json
import shutil
import sqlite3

import pytest
import yaml

from rosclaw.entrypoint import _dispatch
from rosclaw.practice.storage.catalog import PracticeCatalog
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.practice.verifier import PracticeVerifier
from rosclaw.practice.writers.mcap_writer import McapWriter
from rosclaw.storage.outbox import OutboxStore
from rosclaw.storage.practice_recording_facts import stage_practice_recording
from rosclaw.storage.snapshot_files import _json_bytes
from tests.storage.test_practice_recording_facts import _record

pytestmark = pytest.mark.skipif(not McapWriter.is_available(), reason="MCAP is optional")
PID = "practice-a"


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _command(root, target, digest, *args):
    return _dispatch(
        [
            "db",
            "practice-rebuild",
            "--data-root",
            str(root),
            "--practice-id",
            PID,
            "--recovery-sha256",
            digest,
            "--out",
            str(target),
            *args,
        ]
    )


@pytest.mark.parametrize("compression", ["zstd", "none"])
def test_rebuild_without_index_or_jsonl_preserves_fact_and_offsets(tmp_path, compression, capsys):
    layout = _record(tmp_path / "original", capture={"frame_id": "激光"}, compression=compression)
    seal = layout.session_dir(PID) / "recovery.json"
    digest = _digest(seal)
    expected = layout.events_jsonl_path(PID).read_bytes()
    queue = OutboxStore(str(tmp_path / "spool"))
    try:

        def fact(root):
            return stage_practice_recording(
                root, PID, scope_id="lab", outbox=queue, index_chunks=True
            )

        original = fact(layout.data_root)
        shutil.rmtree(layout.indexes_dir)
        layout.events_jsonl_path(PID).unlink()
        new = PracticeLayout(tmp_path / "copy")
        assert _command(layout.data_root, new.data_root, digest) == 0
        assert json.loads(capsys.readouterr().out)["event_count"] == 9
        assert not layout.indexes_dir.exists()
        assert not layout.events_jsonl_path(PID).exists()
        assert new.events_jsonl_path(PID).read_bytes() == expected
        assert fact(new.data_root) == original
        assert queue.stats()["total"] == 1
        assert PracticeVerifier(new.data_root).verify(PID, strict=True).passed
        with PracticeCatalog(new.catalog_db_path, read_only=True) as catalog:
            for entry in catalog.list_event_index():
                offset = entry["byte_offset"]
                assert (
                    json.loads(expected[offset:].splitlines()[0])["event_id"] == entry["event_id"]
                )
                assert entry["artifact_id"] == str(new.events_jsonl_path(PID))
        assert _command(layout.data_root, new.data_root, digest) == 1
        assert fact(new.data_root) == original
    finally:
        queue.close()


@pytest.mark.parametrize(
    "fault",
    [
        "hash",
        "manifest",
        "mcap",
        "jsonl",
        "episode",
        "link",
        "barrier",
        "sealed_data",
        "interrupted",
    ],
)
def test_rebuild_never_publishes_partial_output(tmp_path, fault, monkeypatch):
    layout = _record(tmp_path / "src")
    seal = layout.session_dir(PID) / "recovery.json"
    digest = _digest(seal)
    output = tmp_path / "copy"
    if fault == "hash":
        digest = "0" * 64
    elif fault in {"barrier", "sealed_data"}:
        receipt = json.loads(seal.read_text())
        if fault == "barrier":
            receipt["metadata"]["flush_barrier"]["events_watermark"] = 0
        else:
            receipt["files"]["events_jsonl"]["sha256"] = "a" * 64
            layout.events_jsonl_path(PID).unlink()
        seal.write_text(json.dumps(receipt))
        digest = _digest(seal)
    elif fault == "interrupted":
        monkeypatch.setattr(
            PracticeCatalog,
            "insert_envelope",
            lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")),
        )
    elif fault == "link":
        path = layout.mcap_path(PID)
        path.rename(tmp_path / "outside")
        path.symlink_to(tmp_path / "outside")
    else:
        path = {
            "manifest": layout.manifest_path,
            "mcap": layout.mcap_path,
            "episode": layout.episode_json_path,
            "jsonl": layout.events_jsonl_path,
        }[fault](PID)
        path.write_bytes(path.read_bytes() + b" ")
    assert _command(layout.data_root, output, digest) == 1
    assert not output.exists()
    assert not list(tmp_path.glob(".copy-*"))


def _export(layout, target):
    return _dispatch(
        [
            "db",
            "practice-recovery",
            "--data-root",
            str(layout.data_root),
            "--practice-id",
            PID,
            "--out",
            str(target),
        ]
    )


def test_legacy_export_recovers_portable_recording_without_delivery_state(tmp_path, capsys):
    layout = _record(tmp_path / "original")
    seal = layout.session_dir(PID) / "recovery.json"
    expected = seal.read_bytes()
    seal.unlink()
    with sqlite3.connect(layout.catalog_db_path) as db:
        db.execute("UPDATE practices SET seekdb_committed=1, reconcile_required=1")
        db.execute(
            """UPDATE practice_sessions SET metadata_json=json_set(metadata_json,'$.custom','private')"""
        )
    target = tmp_path / "separate"
    assert _export(layout, target) == 0
    digest = json.loads(capsys.readouterr().out)["recovery_sha256"]
    assert digest == _digest(target)
    assert target.read_bytes() == expected
    assert not seal.exists()
    assert _export(layout, target) == 1
    assert _export(layout, layout.data_root / "export") == 1
    shutil.rmtree(layout.indexes_dir)
    layout.events_jsonl_path(PID).unlink()
    dest = PracticeLayout(tmp_path / "copy")
    assert _command(layout.data_root, dest.data_root, digest, "--receipt", str(target)) == 0
    with PracticeCatalog(dest.catalog_db_path, read_only=True) as catalog:
        practice = catalog.get_practice(PID)
        assert not practice["seekdb_committed"] and not practice["reconcile_required"]
    assert PracticeVerifier(dest.data_root).verify(PID, strict=True).passed


@pytest.mark.parametrize(
    "fault", ["sidecar", "binding", "manifest", "barrier", "index", "no_catalog"]
)
def test_legacy_export_requires_a_trusted_closed_snapshot(tmp_path, fault):
    layout = _record(tmp_path / "original")
    path = layout.catalog_db_path
    if fault == "sidecar":
        path.with_name(path.name + "-journal").symlink_to(tmp_path / "outside")
    elif fault == "manifest":
        layout.manifest_path(PID).write_text("changed")
    elif fault == "no_catalog":
        shutil.rmtree(layout.indexes_dir)
    else:
        with sqlite3.connect(path) as db:
            db.execute(
                {
                    "barrier": "UPDATE practice_sessions SET metadata_json='{}'",
                    "index": "DELETE FROM practice_event_index",
                    "binding": "UPDATE practice_artifacts SET path='other' WHERE artifact_type='summary'",
                }[fault]
            )
    output = tmp_path / "receipt"
    assert _export(layout, output) == 1
    assert not output.exists()
    if fault == "no_catalog":
        assert not layout.indexes_dir.exists()


@pytest.mark.parametrize("indexed", [True, False])
def test_direct_archive_import_needs_no_local_catalog_or_jsonl(tmp_path, indexed, capsys):
    layout = _record(tmp_path / "src", capture={"frame_id": "激光"})
    digest = _digest(layout.session_dir(PID) / "recovery.json")
    outbox = tmp_path / "delivery" / "outbox.sqlite"
    args = [
        "db",
        "practice-recordings",
        "--outbox",
        str(outbox),
        "--data-root",
        str(layout.data_root),
        "--practice-id",
        PID,
        "--scope",
        "lab",
        "--stage-only",
    ]
    if indexed:
        args.append("--index-chunks")
    assert _dispatch(args) == 0
    first = json.loads(capsys.readouterr().out)
    archive = [*args, "--recovery-sha256", digest]
    assert _dispatch(archive) == 1
    shutil.rmtree(layout.indexes_dir)
    layout.events_jsonl_path(PID).unlink()
    assert _dispatch(args) == 1
    capsys.readouterr()
    assert _dispatch(archive) == 0
    second = json.loads(capsys.readouterr().out)
    assert first.pop("outbox")["pending"] == second.pop("outbox")["pending"] == 1
    assert first == second
    assert not layout.indexes_dir.exists()
    assert not layout.events_jsonl_path(PID).exists()


@pytest.mark.parametrize(
    "fault", ["hash", "mcap", "summary", "jsonl", "episode", "barrier", "jsonl_digest", "sidecar"]
)
def test_archive_import_verifies_before_enqueue(tmp_path, fault):
    layout = _record(tmp_path / "src")
    shutil.rmtree(layout.indexes_dir)
    seal = layout.session_dir(PID) / "recovery.json"
    data = json.loads(seal.read_bytes())
    digest = _digest(seal)
    if fault == "hash":
        digest = "0" * 64
    elif fault == "sidecar":
        layout.indexes_dir.mkdir()
        layout.catalog_db_path.with_suffix(".sqlite-wal").touch()
    elif fault in {"barrier", "jsonl_digest"}:
        if fault == "barrier":
            data["metadata"]["flush_barrier"]["ok"] = False
        else:
            data["files"]["events_jsonl"]["sha256"] = "0" * 64
            layout.events_jsonl_path(PID).unlink()
        seal.write_bytes(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())
        digest = _digest(seal)
    else:
        path = {
            "mcap": layout.mcap_path(PID),
            "jsonl": layout.events_jsonl_path(PID),
            "summary": next(layout.sessions_dir.rglob("summary_*.yaml")),
            "episode": layout.episode_json_path(PID),
        }[fault]
        path.write_bytes(path.read_bytes() + b" ")
    queue = OutboxStore(str(tmp_path / "spool"))
    try:
        with pytest.raises(ValueError):
            stage_practice_recording(
                layout.data_root, PID, scope_id="lab", outbox=queue, recovery_sha256=digest
            )
        assert queue.stats()["total"] == 0
    finally:
        queue.close()


def _reseal_identity(layout, changes):
    seal = layout.session_dir(PID) / "recovery.json"
    receipt = json.loads(seal.read_text())
    for kind, key, value in changes:
        path = (
            layout.episode_json_path(PID) if kind == "episode_json" else layout.manifest_path(PID)
        )
        doc = yaml.safe_load(path.read_text())
        if value is None:
            doc.pop(key)
        else:
            doc[key] = value
        path.write_text(json.dumps(doc))
        receipt["files"][kind].update(sha256=_digest(path), size_bytes=path.stat().st_size)
    seal.write_bytes(_json_bytes(receipt))
    return _digest(seal)


_IDENTITY_FIELDS = [
    ("episode_json", "body_id"),
    ("manifest", "episode_id"),
    ("episode_json", "episode_id"),
]


@pytest.mark.parametrize(("kind", "key"), _IDENTITY_FIELDS)
@pytest.mark.parametrize("value", ["other", None])
def test_recovery_requires_matching_body_and_episode_references(tmp_path, kind, key, value):
    layout = _record(tmp_path / "original")
    digest = _reseal_identity(layout, [(kind, key, value)])
    dest = tmp_path / "should-not-exist"
    assert _command(layout.data_root, dest, digest) != 0
    assert not dest.exists()


def test_recovery_accepts_legacy_recording_without_new_references(tmp_path):
    layout = _record(tmp_path / "original")
    digest = _reseal_identity(layout, [(kind, key, None) for kind, key in _IDENTITY_FIELDS])
    assert _command(layout.data_root, tmp_path / "recovered", digest) == 0


@pytest.mark.parametrize("field", ["robot_id", "task_id", "skill_id", "policy_id", "event_id", "header_body", "additional_body"])
def test_resealed_recording_requires_consistent_observation_identities(tmp_path, field):
    """Both files, offsets and the trusted receipt agree byte-for-byte on this input."""
    layout = _record(tmp_path / "src", capture={"frame_id": "imu"})
    shutil.rmtree(layout.indexes_dir)
    seal = layout.session_dir(PID) / "recovery.json"
    receipt = json.loads(seal.read_bytes())
    source = layout.events_jsonl_path(PID)
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    if field == "event_id":
        rows[-1][field] = rows[0][field]
    elif field in {"header_body", "additional_body"}:
        rows[0 if field == "header_body" else -1]["body_id"] = "second"
    else:
        if field != "robot_id":
            rows[0][field] = "first"
        rows[-1][field] = "another"
    archive = layout.mcap_path(PID)
    writer = McapWriter(archive)
    try:
        for row in rows:
            assert writer.write(row)
    finally:
        writer.close()
    source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    for key, path in (("events_mcap", archive), ("events_jsonl", source)):
        receipt["files"][key].update(sha256=_digest(path), size_bytes=path.stat().st_size)
    seal.write_bytes(_json_bytes(receipt))
    digest = _digest(seal)
    source.unlink()
    target = tmp_path / "destination"
    queue = OutboxStore(str(tmp_path / "spool"))
    try:

        def stage():
            return stage_practice_recording(
                layout.data_root, PID, scope_id="lab", outbox=queue, recovery_sha256=digest
            )

        if field == "additional_body":
            assert stage()
            assert _command(layout.data_root, target, digest) == 0
        else:
            with pytest.raises(ValueError, match="recording|event"):
                stage()
            assert queue.stats()["total"] == 0
            assert _command(layout.data_root, target, digest) == 1
            assert not target.exists()
    finally:
        queue.close()


@pytest.mark.parametrize("change", ["repeated_task", "repeated_measurement", "overflow", "utc"])
def test_identical_resealed_bytes_cannot_override_event_identity(tmp_path, change):
    from mcap.writer import Writer

    layout = _record(tmp_path / "src", capture={"frame_id": "imu"})
    shutil.rmtree(layout.indexes_dir)
    seal = layout.session_dir(PID) / "recovery.json"
    receipt = json.loads(seal.read_bytes())
    source = layout.events_jsonl_path(PID)
    lines = source.read_bytes().splitlines()
    if change == "utc":
        row = json.loads(lines[0])
        row["timestamp_utc"] = "1970-01-01T00:00:00.000000001Z"
        lines[0] = json.dumps(row).encode()
    else:
        prefix = {
            "repeated_task": b'"task_id":"other-task",',
            "repeated_measurement": b'"payload":{"state":0,"state":1},',
            "overflow": b'"extra":1e1000,',
        }[change]
        lines[0] = b"{" + prefix + lines[0][1:]
    source.write_bytes(b"\n".join(lines) + b"\n")
    archive = layout.mcap_path(PID)
    with archive.open("wb") as f:
        writer = Writer(f)
        writer.start()
        channel = writer.register_channel("/rosclaw/events", "json", 0)
        for sequence, line in enumerate(lines, 1):
            when = json.loads(line)["timestamp_ns"]
            writer.add_message(channel, when, line, when, sequence=sequence)
        writer.finish()
    for key, path in (("events_mcap", archive), ("events_jsonl", source)):
        receipt["files"][key].update(sha256=_digest(path), size_bytes=path.stat().st_size)
    seal.write_bytes(_json_bytes(receipt))
    digest = _digest(seal)
    source.unlink()
    target = tmp_path / "destination"
    queue = OutboxStore(str(tmp_path / "spool"))
    try:
        with pytest.raises(ValueError, match="envelope|timestamp"):
            stage_practice_recording(
                layout.data_root, PID, scope_id="lab", outbox=queue, recovery_sha256=digest
            )
        assert queue.stats()["total"] == 0
        assert _command(layout.data_root, target, digest) == 1
        assert not target.exists()
    finally:
        queue.close()


@pytest.mark.parametrize("field", ["event_count", "success", "manifest_count", "migration_claim"])
def test_recovery_compares_exact_types_and_migration_inventory(tmp_path, field):
    layout = _record(tmp_path / "src")
    shutil.rmtree(layout.indexes_dir)
    seal = layout.session_dir(PID) / "recovery.json"
    receipt = json.loads(seal.read_bytes())
    if field in {"event_count", "success"}:
        key = "summary"
        path = next(layout.sessions_dir.rglob("summary_*.yaml"))
    else:
        key = "manifest"
        path = layout.manifest_path(PID)
    document = yaml.safe_load(path.read_bytes())
    if field == "success":
        assert type(document["success"]) is bool
        document["success"] = int(document["success"])
    elif field == "migration_claim":
        document["legacy_source"] = {
            "format": "practice.migration.1.3.v1",
            "stream": {k: receipt["files"]["events_jsonl"][k] for k in ("sha256", "size_bytes")},
        }
    else:
        assert document["event_count"] == 1
        document["event_count"] = True
    path.write_bytes(_json_bytes(document))
    receipt["files"][key].update(sha256=_digest(path), size_bytes=path.stat().st_size)
    seal.write_bytes(_json_bytes(receipt))
    queue = OutboxStore(str(tmp_path / "outbox"))
    try:
        with pytest.raises(ValueError, match="manifest|summary|migration"):
            stage_practice_recording(
                layout.data_root, PID, scope_id="lab", outbox=queue, recovery_sha256=_digest(seal)
            )
        assert queue.stats()["total"] == 0
    finally:
        queue.close()


@pytest.mark.parametrize("table, field, replacement", [
    ("practice_episodes", "metrics_json", """'{"measure":1,"measure":2}'"""),
    ("practice_artifacts", "metadata_json", """'{"task":"other","task":"mine"}'"""),
    ("practice_episodes", "success", "2"),
])
def test_live_seal_cannot_ingest_ambiguous_catalog_rows(tmp_path, table, field, replacement):
    layout = _record(tmp_path / "src")
    with sqlite3.connect(layout.catalog_db_path) as conn:
        conn.execute(f"UPDATE {table} SET {field}={replacement}")
    conn.close()
    queue = OutboxStore(str(tmp_path / "outbox"))
    try:
        with pytest.raises(ValueError, match="Duplicate|success|recording"):
            stage_practice_recording(layout.data_root, PID, scope_id="lab", outbox=queue)
        assert queue.stats()["total"] == 0
    finally:
        queue.close()


@pytest.mark.parametrize("field", ["events_jsonl", "events_mcap", "manifest", "extra"])
def test_archive_requires_exact_receipt_file_inventory_and_integer_sizes(tmp_path, field):
    layout = _record(tmp_path / "src")
    shutil.rmtree(layout.indexes_dir)
    seal = layout.session_dir(PID) / "recovery.json"
    receipt = json.loads(seal.read_bytes())
    if field == "extra":
        receipt["files"]["other"] = dict(receipt["files"]["manifest"])
    else:
        receipt["files"][field]["size_bytes"] = float(receipt["files"][field]["size_bytes"])
    seal.write_bytes(_json_bytes(receipt))
    queue = OutboxStore(str(tmp_path / "outbox"))
    try:
        with pytest.raises(ValueError, match="recording|inventory"):
            stage_practice_recording(
                layout.data_root, PID, scope_id="lab", outbox=queue, recovery_sha256=_digest(seal)
            )
        assert queue.stats()["total"] == 0
    finally:
        queue.close()
