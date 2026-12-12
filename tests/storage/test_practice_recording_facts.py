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


@pytest.mark.skipif(not McapWriter.is_available(), reason="MCAP is optional")
@pytest.mark.parametrize("compression", ["zstd", "none"])
def test_indexed_windows_check_selected_chunks_and_budget(tmp_path, compression):
    from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade
    from rosclaw.memory.runtime_retrieval.physical import PhysicalMemoryQuery
    from rosclaw.storage.outbox import _canonical_sha256
    from rosclaw.storage.practice_recording_facts import stage_practice_recording

    layout = _record(tmp_path / "practice")
    path = layout.mcap_path("practice-a")
    capture = {
        "stream_id": "imu",
        "clock_id": "boot",
        "clock_epoch": 3,
        "frame_id": "base",
        "tf_revision": "t1",
        "calibration_revision": "c1",
    }
    with McapWriter(path, compression=compression, chunk_size_bytes=1) as writer:
        for i in range(1, 10):
            writer.write(
                dict(
                    capture,
                    robot_id="robot",
                    practice_id="practice-a",
                    body_id="body-a",
                    event_id=f"event-{i}",
                    event_type="dds.imu",
                    timestamp_ns=i,
                    source_timestamp_ns=i,
                )
            )
    with sqlite3.connect(layout.catalog_db_path) as db:
        db.execute(
            "UPDATE practice_artifacts SET sha256=?, size_bytes=? WHERE artifact_type='events_mcap'",
            (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size),
        )
    queue = OutboxStore(str(tmp_path / "index.db"))
    try:
        fact = stage_practice_recording(
            layout.data_root, "practice-a", scope_id="site-a", outbox=queue, index_chunks=True
        )
    finally:
        queue.close()
    chunks = fact["asset"]["chunks_v1"]
    assert len(chunks) == 9
    from rosclaw.storage.physical_backup import _recording_links
    from rosclaw.storage.practice_recording_facts import read_verified_recording

    assert _recording_links(layout.data_root, {"practice_recording_facts": [fact]})
    with pytest.raises(OverflowError):
        read_verified_recording(layout.data_root, fact, byte_limit=1, window=(1, 9))
    assert (
        read_verified_recording(layout.data_root, fact, byte_limit=path.stat().st_size)
        == path.read_bytes()
    )

    class Reader:
        def read_practice_recording_fact(self, *, scope_id, fact_id):
            assert scope_id == "site-a" and fact_id == fact["id"]
            return fact

    def get(start, end, epoch=3):
        query = PhysicalMemoryQuery.model_validate(
            {
                "body_id": "body-a",
                "allowed_domains": ["UNKNOWN"],
                "recording_id": fact["id"],
                "recording_window": dict(capture, start_ns=start, end_ns=end, clock_epoch=epoch),
            }
        )
        return build_retrieval_facade().retrieve_physical(
            query, trusted_scope_id="site-a", store=Reader(), recordings_root=layout.data_root
        )

    assert get(4, 6)["hits"][0]["value"]["window"]["event_count"] == 3
    assert not get(4, 6, epoch=4)["hits"]
    with path.open("r+b") as f:
        f.seek(chunks[4][2] + 12)
        f.write(b"\xff")
    assert get(6, 6)["hits"][0]["value"]["window"]["event_count"] == 1
    assert get(5, 5)["expert_status"]["recording"] == "RECORDING_INTEGRITY_ERROR"
    chunks[4][2] = -1
    fact["content_hash"] = _canonical_sha256({k: v for k, v in fact.items() if k != "content_hash"})
    assert not get(5, 5)["hits"]
