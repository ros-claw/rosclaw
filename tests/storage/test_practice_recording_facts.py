"""Stage sealed Practice recordings with immutable identities and portable evidence."""

import hashlib
import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from rosclaw.practice.config import RecorderConfig
from rosclaw.practice.recorder import PracticeRecorder
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.practice.writers.mcap_writer import McapWriter
from rosclaw.runtime.bus import RuntimeBus
from rosclaw.runtime.event import RuntimeEvent
from rosclaw.storage.outbox import OutboxStore


def test_stream_pages_keep_equal_timestamps_together():
    from rosclaw.storage.recording_index import discovery_window

    asset = {
        "size_bytes": 1000,
        "chunks_v1": [
            [start, end, offset, 100, 100, "a" * 64]
            for offset, (start, end) in enumerate(
                [(1, 1), (2, 3), (3, 4), (4, 5)], start=1
            )
        ],
    }
    for chunk in asset["chunks_v1"]:
        chunk[2] *= 100
    assert discovery_window(asset, 5, 200) == (5, 4)
    assert discovery_window(asset, 4, 300) == (4, 3)
    assert discovery_window(asset, 3, 300) == (0, None)
    with pytest.raises(OverflowError):
        discovery_window(asset, 4, 200)
    asset["chunks_v1"][-1][0] = 3
    with pytest.raises(ValueError, match="regress"):
        discovery_window(asset, 5, 400)


def _record(root, *, mcap=True, practice_id="practice-a", capture=None, compression="zstd"):
    bus = RuntimeBus()
    recorder = PracticeRecorder(
        bus,
        data_root=root,
        config=RecorderConfig(
            mcap_enabled=mcap,
            mcap_compression=compression,
            mcap_chunk_size_bytes=1 if capture else 4096,
        ),
        publish_to_event_bus=False,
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
        for i in range(1, 10 if capture else 2):
            bus.publish(
                RuntimeEvent(
                    type="dds.imu" if capture else "observation",
                    source="runtime",
                    timestamp=datetime.fromtimestamp(i, UTC),
                    robot="robot",
                    body_id="body-a",
                    payload={"frame": i},
                    metadata=dict(capture, source_timestamp_ns=i) if capture else {},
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
def test_indexed_windows_check_selected_chunks_and_budget(tmp_path, compression, monkeypatch):
    from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade
    from rosclaw.memory.runtime_retrieval.physical import PhysicalMemoryQuery
    from rosclaw.storage.outbox import _canonical_sha256
    from rosclaw.storage.practice_recording_facts import stage_practice_recording

    capture = {
        "stream_id": "imu",
        "clock_id": "boot",
        "clock_epoch": 3,
        "frame_id": "base",
        "tf_revision": "t1",
        "calibration_revision": "c1",
    }
    layout = _record(tmp_path / "practice", capture=capture, compression=compression)
    path = layout.mcap_path("practice-a")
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
    # Even if only the last chunk exceeds the budget, reject before payload I/O.
    budget = sum(max(row[3], row[4]) for row in chunks)
    with monkeypatch.context() as patch:
        patch.setattr("os.pread", lambda *_: pytest.fail("read before validating window budget"))
        with pytest.raises(OverflowError):
            read_verified_recording(
                layout.data_root, fact, byte_limit=budget - 1, window=(10**9, 9 * 10**9)
            )
    assert len(
        read_verified_recording(
            layout.data_root, fact, byte_limit=budget, window=(10**9, 9 * 10**9)
        )
    ) == len(chunks)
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
                "recording_window": dict(
                    capture, start_ns=start * 10**9, end_ns=end * 10**9, clock_epoch=epoch
                ),
            }
        )
        return build_retrieval_facade().retrieve_physical(
            query, trusted_scope_id="site-a", store=Reader(), recordings_root=layout.data_root
        )

    def streams(**page):
        query = PhysicalMemoryQuery(
            body_id="body-a", allowed_domains=["UNKNOWN"],
            recording_id=fact["id"], recording_streams=page,
        )
        return build_retrieval_facade().retrieve_physical(
            query, trusted_scope_id="site-a", store=Reader(), recordings_root=layout.data_root
        )

    # Include the channel chunk in the same read budget. Each page must keep
    # all observations at its boundary timestamp, even across chunk boundaries.
    with monkeypatch.context() as patch:
        patch.setattr(
            "rosclaw.sandbox.replay_analysis.MAX_RECORDING_BYTES",
            max(chunks[0][3:5]) + sum(max(c[3:5]) for c in chunks[-2:]),
        )
        result = streams()
        page = result["hits"][0]["value"]["recording_streams"]
        assert result["omissions"]["recording"] == "EARLIER_RECORDING_PAGE"
        (row,) = page["streams"]
        assert page["earlier_end_ns"] == "7000000000"
        assert row["event_count"] == 2
        assert row["recording_window"] == dict(capture, start_ns="8000000000", end_ns="9000000000")
        next_page = streams(end_ns=page["earlier_end_ns"])["hits"][0]["value"]["recording_streams"]
        assert next_page["streams"][0]["recording_window"]["end_ns"] == "7000000000"
        assert streams(end_ns="0")["status"] == "ABSTAIN"
        patch.setattr("rosclaw.sandbox.replay_analysis.MAX_RECORDING_BYTES", 1)
        patch.setattr("os.pread", lambda *_: pytest.fail("discovery read before validating budget"))
        assert streams()["expert_status"]["recording"] == "RECORDING_SIZE_LIMIT"
    # Simulate a producer modifying a chunk after its verified bytes were
    # copied, before the reader finishes loading the rest of the window.
    pread = os.pread

    def mutate_after_copy(fd, size, offset):
        raw = pread(fd, size, offset)
        if offset == chunks[0][2]:
            with path.open("r+b") as handle:
                handle.seek(offset)
                handle.write(bytes([raw[0] ^ 1]))
        return raw

    original = path.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(os, "pread", mutate_after_copy)
        assert get(4, 6)["expert_status"]["recording"] == "RECORDING_INTEGRITY_ERROR"
    path.write_bytes(original)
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


@pytest.mark.skipif(not McapWriter.is_available(), reason="MCAP is optional")
def test_catalog_failure_cannot_produce_sealed_fact(tmp_path, monkeypatch):
    from rosclaw.practice.storage.catalog import PracticeCatalog
    from rosclaw.storage.practice_recording_facts import stage_practice_recording

    def reject(*args, **kwargs):
        raise OSError("queue unavailable")

    monkeypatch.setattr(PracticeCatalog, "insert_event", reject)
    layout = _record(tmp_path / "practice")
    assert layout.mcap_path("practice-a").exists()
    outbox = OutboxStore(str(tmp_path / "outbox.sqlite"))
    try:
        with pytest.raises(ValueError, match="sealed"):
            stage_practice_recording(
                layout.data_root, "practice-a", scope_id="site-a", outbox=outbox
            )
        assert outbox.stats()["total"] == 0
    finally:
        outbox.close()


@pytest.mark.skipif(not McapWriter.is_available(), reason="MCAP is optional")
@pytest.mark.parametrize("fault", ["barrier", "offset", "missing", "watermark", "count"])
def test_historical_recording_requires_complete_local_evidence(tmp_path, fault):
    from rosclaw.storage.practice_recording_facts import stage_practice_recording

    layout = _record(tmp_path / "practice")
    with sqlite3.connect(layout.catalog_db_path) as db:
        if fault == "offset":
            db.execute("UPDATE practice_event_index SET event_id = 'unrelated'")
        elif fault == "count":
            db.execute("UPDATE practice_sessions SET event_count = 2")
        else:
            meta = json.loads(
                db.execute("SELECT metadata_json FROM practice_sessions").fetchone()[0]
            )
            if fault == "missing":
                meta.pop("flush_barrier")
            elif fault == "watermark":
                meta["flush_barrier"]["event_index_watermark"] = 0
            else:
                meta["flush_barrier"]["ok"] = False
            db.execute("UPDATE practice_sessions SET metadata_json = ?", (json.dumps(meta),))
    outbox = OutboxStore(str(tmp_path / "queue.sqlite"))
    try:
        with pytest.raises(ValueError, match="incomplete"):
            stage_practice_recording(
                layout.data_root, "practice-a", scope_id="site-a", outbox=outbox
            )
        assert outbox.stats()["total"] == 0
    finally:
        outbox.close()


@pytest.mark.skipif(not McapWriter.is_available(), reason="MCAP is optional")
@pytest.mark.parametrize(
    ("fault", "reason"), [("extra", "event count"), ("invalid", "invalid Practice envelope")]
)
def test_indexing_rejects_mcap_count_mismatch_even_with_matching_digest(tmp_path, fault, reason):
    from rosclaw.storage.practice_recording_facts import stage_practice_recording

    layout = _record(tmp_path / "practice")
    path = layout.mcap_path("practice-a")
    (event,) = layout.load_export_events("practice-a")
    with McapWriter(path) as writer:
        for i in (1, 2):
            if fault == "extra":
                # Keep both envelopes valid to exercise the independent count check.
                assert writer.write(dict(event, sequence_id=i, event_id=f"extra-{i}"))
            else:
                assert writer.write(
                    {"practice_id": "practice-a", "event_type": "observation", "timestamp_ns": i}
                )
    with sqlite3.connect(layout.catalog_db_path) as db:
        db.execute(
            "UPDATE practice_artifacts SET sha256=?, size_bytes=? WHERE artifact_type='events_mcap'",
            (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size),
        )
    queue = OutboxStore(str(tmp_path / "index.db"))
    try:
        with pytest.raises(ValueError, match=reason):
            stage_practice_recording(
                layout.data_root, "practice-a", scope_id="site-a", outbox=queue, index_chunks=True
            )
        assert queue.stats()["total"] == 0
    finally:
        queue.close()


@pytest.mark.skipif(not McapWriter.is_available(), reason="MCAP is optional")
def test_follow_tracks_seal_order_across_restarts_and_lost_enqueue_ack(tmp_path, monkeypatch):
    from rosclaw.practice.storage.catalog import PracticeCatalog
    from rosclaw.storage.practice_recording_facts import stage_recording_feed

    root = tmp_path / "practice"
    path = tmp_path / "queue" / "recordings"
    path.parent.mkdir(mode=0o700)
    outbox = OutboxStore(str(path), max_records=1)

    def page(**kwargs):
        return stage_recording_feed(
            root,
            path,
            outbox,
            scope_id=kwargs.get("scope", "site-a"),
            index_chunks=kwargs.get("chunks", True),
            limit=1,
        )

    try:
        assert page()["staged"] == 0
        catalog_path = PracticeLayout(root).catalog_db_path
        catalog_path.parent.mkdir(parents=True)
        catalog_path.touch()
        assert page()["staging"] == "WAITING_FOR_CATALOG"
        _record(root, mcap=False, practice_id="disabled")
        original = PracticeCatalog.insert_artifact_v2
        held = []

        def defer(self, record):
            if record["artifact_id"] == "a_manifest":
                held.append(record)
                return
            original(self, record)

        with monkeypatch.context() as patch:
            patch.setattr(PracticeCatalog, "insert_artifact_v2", defer)
            layout = _record(root, practice_id="a")
        assert page()["staged"] == 0
        _record(root, practice_id="z")
        assert held
        with PracticeCatalog(layout.catalog_db_path) as catalog:
            catalog.insert_artifact_v2(held[0])

        with monkeypatch.context() as patch:
            enqueue = outbox.enqueue

            def lost(*args, **kwargs):
                enqueue(*args, **kwargs)
                raise OSError("lost enqueue ack")

            patch.setattr(outbox, "enqueue", lost)
            with pytest.raises(OSError, match="lost enqueue"):
                page()
        outbox.close()
        outbox = OutboxStore(str(path), max_records=1)
        first = page()
        assert first["staged"] == first["last_sequence"] == 1
        assert first["more"] and first["recordings"][0]["practice_id"] == "z"
        assert outbox.records()[0].payload["asset"]["chunks_v1"]
        with pytest.raises(OverflowError):
            page()
        outbox.mark_delivered(outbox.records()[0].id)
        second = page()
        assert second["recordings"][0]["practice_id"] == "a"
        assert second["last_sequence"] == 2 and not second["more"]
        assert page()["staged"] == 0
        with pytest.raises(ValueError, match="checkpoint"):
            page(scope="site-b")
        with pytest.raises(ValueError, match="checkpoint"):
            page(chunks=False)
        with sqlite3.connect(layout.catalog_db_path) as db:
            db.execute(
                "UPDATE practice_artifacts SET sha256='changed' WHERE artifact_id='a_manifest'"
            )
        with pytest.raises(ValueError, match="checkpoint"):
            page()
    finally:
        outbox.close()


@pytest.mark.skipif(not McapWriter.is_available(), reason="MCAP is optional")
def test_follow_refuses_damaged_asset_and_incomplete_destination(tmp_path, capsys):
    from rosclaw.entrypoint import _dispatch
    from rosclaw.storage.practice_recording_facts import stage_recording_feed

    root = tmp_path / "practice"
    layout = _record(root)
    path = tmp_path / "private" / "recordings"
    path.parent.mkdir(mode=0o700)
    queue = OutboxStore(str(path))
    asset = layout.mcap_path("practice-a")
    before = asset.read_bytes()
    asset.write_bytes(before + b"extra")
    try:
        with pytest.raises(ValueError, match="digest or size"):
            stage_recording_feed(root, path, queue, scope_id="site-a")
        assert not queue.records()
        asset.write_bytes(before)
        assert stage_recording_feed(root, path, queue, scope_id="site-a")["last_sequence"] == 1
    finally:
        queue.close()
    path.rename(path.with_suffix(".old"))
    args = [
        "db",
        "practice-recordings",
        "--follow",
        "--stage-only",
        "--data-root",
        str(root),
        "--scope",
        "site-a",
        "--outbox",
        str(path),
    ]
    assert _dispatch(args) == 1
    assert "incomplete" in capsys.readouterr().err
    assert not path.exists()
    replacement = OutboxStore(str(path))
    replacement.connect()
    replacement.close()
    assert _dispatch(args) == 1
    assert "replaced" in capsys.readouterr().err
    path.unlink()
    for extra in (["--practice-id", "practice-a"], ["--recovery-sha256", "a" * 64]):
        assert _dispatch(args + extra) == 2
        assert not path.exists()


@pytest.mark.skipif(not McapWriter.is_available(), reason="MCAP is optional")
def test_follow_keeps_staging_during_sql_stall(tmp_path, monkeypatch, capsys):
    import threading

    from rosclaw.entrypoint import _dispatch
    from rosclaw.memory.seekdb_client import SeekDBSQLStore
    from rosclaw.storage import fact_delivery

    path = tmp_path / "private" / "queue"
    root = tmp_path / "practice"
    _record(root)
    writing, release = threading.Event(), threading.Event()
    delivered = []
    statuses = []

    def write(self, record):
        writing.set()
        if not release.wait(4):
            raise OSError("blocked SQL")
        delivered.append(record["practice_id"])

    def emit(line, **kwargs):
        status = json.loads(line)
        statuses.append(status)
        if len(statuses) == 1:
            assert writing.wait(2)
            assert status["indexed_through"] is None
            _record(root, practice_id="practice-b")
        elif status["last_sequence"] == 2 and not release.is_set():
            try:
                assert status["outbox"]["inflight"] == status["outbox"]["pending"] == 1
                assert status["indexed_through"] is None
            finally:
                release.set()
        elif status["indexed_through"] == 2:
            raise KeyboardInterrupt
        assert len(statuses) < 12

    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://writer@localhost/robot")
    monkeypatch.setattr(SeekDBSQLStore, "write_practice_recording_fact", write)
    monkeypatch.setattr(fact_delivery, "print", emit, raising=False)
    args = [
        "db",
        "practice-recordings",
        "--follow",
        "--data-root",
        str(root),
        "--scope",
        "site-a",
        "--outbox",
        str(path),
    ]
    assert _dispatch(args) == 0
    assert delivered == ["practice-a", "practice-b"]
    assert statuses[-1]["outbox"]["total"] == 0
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://writer@localhost/other")
    assert _dispatch(args) == 1
    assert "another SeekDB" in capsys.readouterr().err
    fact_delivery.destination_binding(path).unlink()
    assert _dispatch(args) == 1
    assert "destination is incomplete" in capsys.readouterr().err
