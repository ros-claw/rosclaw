"""Stage sealed Practice recordings with immutable identities and portable evidence."""

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from rosclaw.practice.config import RecorderConfig
from rosclaw.practice.recorder import PracticeRecorder
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.practice.writers.mcap_writer import McapWriter
from rosclaw.runtime.bus import RuntimeBus
from rosclaw.runtime.event import RuntimeEvent
from rosclaw.storage.outbox import OutboxStore


def _record(root, *, mcap=True, practice_id="practice-a"):
    bus = RuntimeBus()
    recorder = PracticeRecorder(
        bus, data_root=root, config=RecorderConfig(mcap_enabled=mcap), publish_to_event_bus=False
    )
    recorder.initialize()
    recorder.start()
    try:
        bus.publish(
            RuntimeEvent(
                type="practice.start",
                source="test",
                robot="robot",
                body_id="body-a",
                payload={"practice_id": practice_id},
            )
        )
        bus.publish(
            RuntimeEvent(
                type="observation",
                source="runtime",
                robot="robot",
                body_id="body-a",
                payload={"frame": 1},
            )
        )
        bus.publish(
            RuntimeEvent(type="practice.stop", source="test", payload={"outcome": "SUCCESS"})
        )
    finally:
        recorder.stop()
    return PracticeLayout(root)


@pytest.mark.skipif(not McapWriter.is_available(), reason="MCAP is optional")
def test_records_are_idempotent_scoped_and_portable(tmp_path):
    from rosclaw.storage.practice_recording_facts import stage_practice_recording

    layout = _record(tmp_path / "practice")
    outbox = OutboxStore(str(tmp_path / "outbox.sqlite"))
    sql_before = layout.catalog_db_path.read_bytes()
    try:
        first = stage_practice_recording(
            layout.data_root, "practice-a", scope_id="site-a", outbox=outbox
        )
        copy = stage_practice_recording(
            layout.data_root, "practice-a", scope_id="site-a", outbox=outbox
        )
        another = stage_practice_recording(
            layout.data_root, "practice-a", scope_id="site-b", outbox=outbox
        )
        assert first == copy and first["id"] != another["id"]
        assert first["evidence_domain"] == "UNKNOWN"
        assert first["body_id"] == "body-a"
        assert first["event_count"] == 1
        assert (
            first["asset"]["sha256"]
            == hashlib.sha256(layout.mcap_path("practice-a").read_bytes()).hexdigest()
        )
        assert first["asset"]["path"] == "sessions/practice-a/raw/events.mcap"
        assert Path(first["asset"]["path"]).is_absolute() is False
        assert (
            first["manifest_sha256"]
            == hashlib.sha256(layout.manifest_path("practice-a").read_bytes()).hexdigest()
        )
        assert outbox.stats()["pending"] == 2
        assert layout.catalog_db_path.read_bytes() == sql_before
    finally:
        outbox.close()


@pytest.mark.skipif(not McapWriter.is_available(), reason="MCAP is optional")
@pytest.mark.parametrize("file", ["manifest", "recording", "linked-recording", "catalog-identity"])
def test_missing_binding_or_tampering_does_not_stage(tmp_path, file):
    from rosclaw.storage.practice_recording_facts import stage_practice_recording

    layout = _record(tmp_path / "practice")
    asset = layout.mcap_path("practice-a")
    if file == "manifest":
        with layout.manifest_path("practice-a").open("ab") as handle:
            handle.write(b"# changed\n")
    elif file == "recording":
        with asset.open("ab") as handle:
            handle.write(b"changed")
    elif file == "linked-recording":
        outside = tmp_path / "outside.mcap"
        asset.rename(outside)
        asset.symlink_to(outside)
    else:
        with sqlite3.connect(layout.catalog_db_path) as connection:
            connection.execute("UPDATE practice_episodes SET body_id = ?", ("another-body",))
    outbox = OutboxStore(str(tmp_path / "outbox.sqlite"))
    try:
        with pytest.raises((ValueError, OSError)):
            stage_practice_recording(
                layout.data_root, "practice-a", scope_id="site-a", outbox=outbox
            )
        assert outbox.stats()["total"] == 0
    finally:
        outbox.close()


def test_cli_stage_uses_no_database_and_reports_disabled_recording(tmp_path, monkeypatch, capsys):
    from rosclaw.entrypoint import _dispatch

    layout = _record(tmp_path / "practice", mcap=False)
    monkeypatch.delenv("ROSCLAW_SEEKDB_URL", raising=False)
    assert (
        _dispatch(
            [
                "db",
                "practice-recordings",
                "--outbox",
                str(tmp_path / "queue" / "outbox.sqlite"),
                "--data-root",
                str(layout.data_root),
                "--practice-id",
                "practice-a",
                "--scope",
                "site-a",
                "--stage-only",
            ]
        )
        == 1
    )
    assert "sealed MCAP" in capsys.readouterr().err
    if not McapWriter.is_available():
        return
    layout = _record(tmp_path / "second")
    assert (
        _dispatch(
            [
                "db",
                "practice-recordings",
                "--outbox",
                str(tmp_path / "another" / "outbox.sqlite"),
                "--data-root",
                str(layout.data_root),
                "--practice-id",
                "practice-a",
                "--scope",
                "site-a",
                "--stage-only",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["outbox"]["pending"] == 1
    assert result["asset"]["path"].endswith("/events.mcap")
