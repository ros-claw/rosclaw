"""Integration tests for MCAP output produced by PracticeRecorder."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from rosclaw.practice.config import RecorderConfig
from rosclaw.practice.recorder import PracticeRecorder
from rosclaw.practice.storage.catalog import PracticeCatalog
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.practice.verifier import PracticeVerifier
from rosclaw.practice.writers.mcap_writer import McapWriter
from rosclaw.runtime import RuntimeBus
from rosclaw.runtime.event import RuntimeEvent

pytestmark = pytest.mark.skipif(
    not McapWriter.is_available(), reason="mcap package is not installed"
)


def _read_message_count(mcap_path: Path) -> int:
    from mcap.reader import make_reader

    with open(mcap_path, "rb") as f:
        return len(list(make_reader(f).iter_messages()))


def test_recorder_preserves_exact_utc_microseconds_in_json_and_mcap(tmp_path):
    from mcap.reader import make_reader

    bus = RuntimeBus()
    recorder = PracticeRecorder(
        bus, data_root=tmp_path, config=RecorderConfig(mcap_enabled=True), publish_to_event_bus=False
    )
    recorder.initialize()
    recorder.start()
    epoch = datetime(2026, 1, 1, tzinfo=UTC)
    local = timezone(timedelta(hours=5, minutes=45))
    offsets = [1, 125000, 125001, 999999]
    try:
        bus.publish(RuntimeEvent(
            type="practice.start", timestamp=epoch, source="test", payload={"practice_id": "clock"}
        ))
        for us in offsets:
            bus.publish(RuntimeEvent(
                type="dds.imu", source="runtime",
                timestamp=(epoch + timedelta(microseconds=us)).astimezone(local),
                payload={"angular_velocity_xyz": [0.1, 0.2, 0.3]},
            ))
        bus.publish(RuntimeEvent(
            type="practice.stop", source="test", timestamp=epoch + timedelta(seconds=1),
            payload={"outcome": "SUCCESS"},
        ))
    finally:
        recorder.stop()
    layout = PracticeLayout(tmp_path)
    expected = [1767225600000000000 + us * 1000 for us in offsets]
    with layout.mcap_path("clock").open("rb") as mcap:
        rows = list(make_reader(mcap).iter_messages())
    assert [m.log_time for _, _, m in rows] == expected
    assert [m.publish_time for _, _, m in rows] == expected
    events = [json.loads(line) for line in layout.events_jsonl_path("clock").read_text().splitlines()]
    assert [e["timestamp_ns"] for e in events] == expected
    assert [json.loads(m.data) for _, _, m in rows] == events


def test_recorder_writes_mcap_when_enabled():
    with tempfile.TemporaryDirectory() as tmp:
        bus = RuntimeBus()
        config = RecorderConfig(
            mcap_enabled=True,
            mcap_compression="zstd",
            mcap_chunk_size_bytes=1024 * 1024,
        )
        recorder = PracticeRecorder(
            bus,
            data_root=tmp,
            config=config,
            publish_to_event_bus=False,
        )
        recorder.initialize()
        recorder.start()

        bus.publish(
            RuntimeEvent(
                type="practice.start",
                source="test",
                payload={
                    "practice_id": "prac_mcap_001",
                    "robot_id": "r1",
                    "task_id": "t1",
                },
            )
        )
        for i in range(3):
            bus.publish(
                RuntimeEvent(
                    type="agent.action",
                    source="agent",
                    payload={"iteration": i},
                )
            )
        bus.publish(
            RuntimeEvent(
                type="practice.stop",
                source="test",
                payload={"outcome": "SUCCESS", "duration_ms": 100.0},
            )
        )

        summary = recorder.summary
        recorder.stop()

        layout = PracticeLayout(tmp)
        jsonl_path = layout.events_jsonl_path("prac_mcap_001")
        mcap_path = layout.mcap_path("prac_mcap_001")

        assert jsonl_path.exists()
        assert mcap_path.exists()

        lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
        assert summary is not None
        assert summary.event_count == len(lines)
        assert _read_message_count(mcap_path) == len(lines)

        # The episode summary should point at the MCAP file.
        episode = json.loads(layout.episode_json_path("prac_mcap_001").read_text())
        assert episode["artifacts"]["mcap"] == str(mcap_path)

        # The manifest should also report the MCAP artifact.
        manifest = layout.read_manifest("prac_mcap_001")
        assert manifest is not None
        assert Path(manifest["artifacts"]["mcap"]).resolve() == mcap_path.resolve()
        assert manifest["mcap_recording"] == {
            "status": "sealed",
            "artifact_id": "prac_mcap_001_events_mcap",
        }
        catalog = PracticeCatalog(layout.catalog_db_path)
        try:
            asset = catalog.get_artifact_v2(manifest["mcap_recording"]["artifact_id"])
            assert asset["sha256"] == hashlib.sha256(mcap_path.read_bytes()).hexdigest()
            assert asset["size_bytes"] == mcap_path.stat().st_size
            assert asset["episode_id"] == catalog.get_practice("prac_mcap_001")["episode_id"]
        finally:
            catalog.close()
        assert PracticeVerifier(tmp).verify("prac_mcap_001", strict=True).passed

        with mcap_path.open("ab") as handle:
            handle.write(b"changed")
        report = PracticeVerifier(tmp).verify("prac_mcap_001", strict=True)
        assert not report.passed
        assert any("events_mcap: sha256 mismatch" in issue.message for issue in report.issues)


def test_recorder_skips_mcap_when_disabled():
    with tempfile.TemporaryDirectory() as tmp:
        bus = RuntimeBus()
        config = RecorderConfig(mcap_enabled=False)
        recorder = PracticeRecorder(
            bus,
            data_root=tmp,
            config=config,
            publish_to_event_bus=False,
        )
        recorder.initialize()
        recorder.start()

        bus.publish(
            RuntimeEvent(
                type="practice.start",
                source="test",
                payload={
                    "practice_id": "prac_no_mcap",
                    "robot_id": "r1",
                },
            )
        )
        bus.publish(RuntimeEvent(type="agent.action", source="agent"))
        bus.publish(
            RuntimeEvent(
                type="practice.stop",
                source="test",
                payload={"outcome": "SUCCESS"},
            )
        )

        recorder.stop()

        layout = PracticeLayout(tmp)
        assert layout.events_jsonl_path("prac_no_mcap").exists()
        assert not layout.mcap_path("prac_no_mcap").exists()
        manifest = layout.read_manifest("prac_no_mcap")
        assert manifest["artifacts"]["mcap"] is None
        assert manifest["mcap_recording"] == {"status": "disabled"}


@pytest.mark.parametrize(
    "failure", ["writer_unavailable", "incomplete", "close_failed", "index_failed"]
)
def test_recorder_does_not_seal_failed_mcap(tmp_path, monkeypatch, failure):
    def failed(*_args, **_kwargs):
        raise OSError("recording error")

    if failure == "writer_unavailable":
        monkeypatch.setattr(McapWriter, "__init__", failed)
    elif failure == "incomplete":
        monkeypatch.setattr(McapWriter, "write", failed)
    elif failure == "close_failed":
        fsync = os.fsync
        recording = PracticeLayout(tmp_path).mcap_path("p")

        def sync_recording(fd):
            if recording.exists() and os.path.samestat(os.fstat(fd), recording.stat()):
                failed()
            fsync(fd)

        monkeypatch.setattr(os, "fsync", sync_recording)
    else:
        insert_artifact = PracticeCatalog.insert_artifact_v2

        def insert(catalog, record):
            if record["artifact_type"] == "events_mcap":
                failed()
            insert_artifact(catalog, record)

        monkeypatch.setattr(PracticeCatalog, "insert_artifact_v2", insert)

    bus = RuntimeBus()
    recorder = PracticeRecorder(bus, data_root=tmp_path, config=RecorderConfig(mcap_enabled=True))
    recorder.initialize()
    recorder.start()
    try:
        bus.publish(
            RuntimeEvent(type="practice.start", source="test", payload={"practice_id": "p"})
        )
        bus.publish(RuntimeEvent(type="agent.action", source="agent"))
        bus.publish(
            RuntimeEvent(type="practice.stop", source="test", payload={"outcome": "SUCCESS"})
        )
        assert recorder.summary.mcap_path is None
        assert recorder.summary.outcome == "SUCCESS"
        assert recorder.summary.recovery_sha256 is None
        assert not (PracticeLayout(tmp_path).session_dir("p") / "recovery.json").exists()
        assert not recorder.last_flush_barrier["ok"]
    finally:
        recorder.stop()
    layout = PracticeLayout(tmp_path)
    assert layout.events_jsonl_path("p").exists()
    manifest = layout.read_manifest("p")
    assert manifest["artifacts"]["mcap"] is None
    assert manifest["mcap_recording"] == {"status": failure}
    report = PracticeVerifier(tmp_path).verify("p", strict=True)
    assert any(issue.scope == "mcap_recording" for issue in report.issues)


def test_recorder_mcap_matches_jsonl_event_count():
    with tempfile.TemporaryDirectory() as tmp:
        bus = RuntimeBus()
        config = RecorderConfig(mcap_enabled=True)
        recorder = PracticeRecorder(
            bus,
            data_root=tmp,
            config=config,
            publish_to_event_bus=False,
        )
        recorder.initialize()
        recorder.start()

        bus.publish(
            RuntimeEvent(
                type="practice.start",
                source="test",
                payload={"practice_id": "prac_count", "robot_id": "r1"},
            )
        )
        for i in range(5):
            bus.publish(
                RuntimeEvent(
                    type="rps.round.resolved",
                    source="runtime",
                    payload={"round": i},
                )
            )
        bus.publish(
            RuntimeEvent(
                type="practice.stop",
                source="test",
                payload={"outcome": "SUCCESS"},
            )
        )

        recorder.stop()

        layout = PracticeLayout(tmp)
        jsonl_path = layout.events_jsonl_path("prac_count")
        mcap_path = layout.mcap_path("prac_count")
        jsonl_count = len(jsonl_path.read_text(encoding="utf-8").strip().splitlines())
        mcap_count = _read_message_count(mcap_path)
        assert jsonl_count == mcap_count == 5


@pytest.mark.parametrize("failed_path", ["closed_mcap", "jsonl_fsync", "serialization"])
def test_recorder_does_not_publish_when_file_commit_failed(tmp_path, monkeypatch, failed_path):
    recorder = PracticeRecorder(
        RuntimeBus(), data_root=tmp_path, config=RecorderConfig(mcap_enabled=True)
    )
    recorder.initialize()
    recorder.start()
    try:
        recorder.on_event(
            RuntimeEvent(type="practice.start", source="test", payload={"practice_id": "p"})
        )
        if failed_path == "closed_mcap":
            recorder._mcap_writer.close()
        elif failed_path == "jsonl_fsync":

            def failed():
                raise OSError("JSONL flush failed")

            monkeypatch.setattr(recorder._writer, "flush", failed)
        payload = {"frame": object()} if failed_path == "serialization" else {}
        recorder.on_event(RuntimeEvent(type="observation", source="runtime", payload=payload))
        recorder.on_event(RuntimeEvent(type="practice.stop", source="test"))
        assert recorder.summary.recovery_sha256 is None
        assert not (PracticeLayout(tmp_path).session_dir("p") / "recovery.json").exists()
        assert not recorder.last_flush_barrier["ok"]
        assert recorder.summary.mcap_path is None
        manifest = PracticeLayout(tmp_path).read_manifest("p")
        assert manifest["mcap_recording"]["status"] == "incomplete"
    finally:
        recorder.stop()


def test_writer_preserves_zero_log_time(tmp_path):
    from mcap.reader import make_reader

    path = tmp_path / "epoch.mcap"
    with McapWriter(path) as writer:
        assert writer.write({"practice_id": "p", "event_type": "test", "timestamp_ns": 0})
    with path.open("rb") as source:
        _, _, message = next(make_reader(source).iter_messages())
        assert message.log_time == message.publish_time == json.loads(message.data)["timestamp_ns"]


def test_timed_out_stop_callback_owns_finalization_until_it_completes(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from rosclaw.core.event_bus import EventBus

    events = EventBus(subscriber_timeout=0.1)
    bus = RuntimeBus(event_bus=events)
    recorder = PracticeRecorder(bus, data_root=tmp_path, config=RecorderConfig(mcap_enabled=True))
    recorder.initialize()
    recorder.start()
    recorder.on_event(
        RuntimeEvent(type="practice.start", source="test", payload={"practice_id": "p"})
    )
    recorder.on_event(RuntimeEvent(type="dds.imu", source="runtime"))
    entered, release, duplicate = Event(), Event(), Event()
    original = recorder._seal_mcap

    def slow_seal(*args):
        if entered.is_set():
            duplicate.set()
        entered.set()
        assert release.wait(5)
        return original(*args)

    monkeypatch.setattr(recorder, "_seal_mcap", slow_seal)
    try:
        bus.publish(
            RuntimeEvent(type="practice.stop", source="test", payload={"outcome": "SUCCESS"})
        )
        assert entered.wait(2)
        assert events.get_stats()["metrics"]["subscriber_timeouts"] == 1
        with ThreadPoolExecutor(max_workers=1) as executor:
            closing = executor.submit(recorder.stop)
            try:
                assert not duplicate.wait(0.2)
                assert not closing.done()
            finally:
                release.set()
            closing.result(timeout=5)
    finally:
        release.set()
        events._isolation_pool.shutdown()
    assert recorder.session is None and recorder.summary.outcome == "SUCCESS"
    assert recorder.last_flush_barrier["ok"]
    assert _read_message_count(recorder.summary.mcap_path) == 1
    with PracticeCatalog(PracticeLayout(tmp_path).catalog_db_path, read_only=True) as catalog:
        assert catalog.sealed_recording("p")["event_count"] == 1


def test_large_seal_releases_bus_and_keeps_a_single_owner(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from rosclaw.core.event_bus import EventBus

    events = EventBus(subscriber_timeout=0.4)
    bus = RuntimeBus(event_bus=events)
    recorder = PracticeRecorder(bus, data_root=tmp_path, config=RecorderConfig(mcap_enabled=True))
    recorder.initialize()
    recorder.start()
    entered, release = Event(), Event()
    calls = []
    original = recorder._seal_mcap

    def slow_seal(*args):
        entered.set()
        calls.append(1)
        assert release.wait(6)
        return original(*args)

    def emit(kind, **payload):
        bus.publish(RuntimeEvent(type=kind, source="runtime", payload=payload))

    monkeypatch.setattr(recorder, "_seal_mcap", slow_seal)
    monkeypatch.setattr(recorder, "_ASYNC_SEAL_BYTES", 1, raising=False)
    try:
        emit("practice.start", practice_id="p")
        emit("observation")
        emit("practice.stop", outcome="SUCCESS")
        assert entered.wait(2)
        assert events.get_stats()["metrics"]["subscriber_timeouts"] == 0
        emit("practice.stop", outcome="FAILED")
        emit("observation")
        assert events.get_stats()["metrics"]["subscriber_timeouts"] == 0
        assert recorder.finalizing
        assert recorder.summary is recorder.last_flush_barrier is None
        with pytest.raises(TimeoutError):
            recorder.wait_for_seal(0.01)
        with pytest.raises(TimeoutError):
            recorder.flush_barrier(timeout_sec=0.01)
        assert recorder.finalizing
        with ThreadPoolExecutor(max_workers=1) as executor:
            closing = executor.submit(recorder.stop)
            try:
                assert not closing.done()
            finally:
                release.set()
            closing.result(timeout=5)
        assert not recorder.finalizing
        assert calls == [1]
        assert recorder.summary.outcome == "SUCCESS" and recorder.summary.event_count == 1
        assert recorder.summary.recovery_sha256
    finally:
        release.set()
        recorder.stop()
        events._isolation_pool.shutdown()


def test_async_seal_exception_is_not_a_receipt_or_a_retry(tmp_path, monkeypatch):
    recorder = PracticeRecorder(
        RuntimeBus(), data_root=tmp_path, config=RecorderConfig(mcap_enabled=True)
    )
    recorder.initialize()
    recorder.start()
    monkeypatch.setattr(recorder, "_ASYNC_SEAL_BYTES", 1)
    writes = []

    def fail(*a, **kw):
        writes.append(1)
        raise OSError("disk full")

    recorder.on_event(
        RuntimeEvent(type="practice.start", source="test", payload={"practice_id": "p"})
    )
    monkeypatch.setattr(recorder.layout, "write_manifest", fail)
    recorder.on_event(RuntimeEvent(type="observation", source="test"))
    recorder.on_event(RuntimeEvent(type="practice.stop", source="test"))
    with pytest.raises(OSError, match="disk full"):
        recorder.wait_for_seal(5)
    with pytest.raises(OSError, match="disk full"):
        recorder.stop()
    with pytest.raises(OSError, match="disk full"):
        _ = recorder.summary
    assert writes == [1]
    assert not (recorder.layout.session_dir("p") / "recovery.json").exists()


def test_next_recording_is_independent_of_prior_async_seal(tmp_path, monkeypatch):
    recorder = PracticeRecorder(
        RuntimeBus(), data_root=tmp_path, config=RecorderConfig(mcap_enabled=True)
    )
    recorder.initialize()
    recorder.start()
    monkeypatch.setattr(recorder, "_ASYNC_SEAL_BYTES", 1)
    try:
        for pid in ("one", "two"):
            recorder.on_event(
                RuntimeEvent(type="practice.start", source="test", payload={"practice_id": pid})
            )
            recorder.on_event(RuntimeEvent(type="observation", source="test"))
            recorder.on_event(RuntimeEvent(type="practice.stop", source="test"))
        recorder.wait_for_seal(5)
        assert recorder.flush_barrier()["target"] == 1
        assert recorder.summary.practice_id == "two"
        for pid in ("one", "two"):
            assert PracticeVerifier(tmp_path).verify(pid, strict=True).passed
    finally:
        recorder.stop()


@pytest.mark.parametrize("damage", [False, True])
def test_full_live_queue_defers_contiguous_tail_without_blocking_or_false_seal(tmp_path, damage):
    import threading
    import time
    from queue import Queue

    recorder = PracticeRecorder(
        RuntimeBus(), data_root=tmp_path, config=RecorderConfig(mcap_enabled=True)
    )
    recorder.initialize()
    recorder.start()
    entered, release = threading.Event(), threading.Event()

    def emit(kind, **payload):
        recorder.on_event(RuntimeEvent(type=kind, source="runtime", payload=payload))

    emit("practice.start", practice_id="p")
    writer = recorder._catalog._event_writer
    writer._queue.maxsize = 1
    writer._batch_size = 2
    original = writer._flush_fn
    callers = Queue()

    def pause(batch):
        callers.put(threading.get_ident())
        if not entered.is_set():
            entered.set()
            assert release.wait(5)
        original(batch)

    writer._flush_fn = pause
    try:
        emit("observation", n=1)

        deadline = time.monotonic() + 2
        while not writer._queue.empty() and time.monotonic() < deadline:
            time.sleep(0.001)
        emit("observation", n=2)
        assert entered.wait(2)
        for i in range(3, 45):
            emit("observation", n=i, frame="激光")
        assert callers.qsize() == 1
        assert not recorder.flush_barrier(timeout_sec=0)["ok"]
        if damage:
            recorder.layout.events_jsonl_path("p").write_bytes(b"broken")
        emit("practice.stop", outcome="SUCCESS")
    finally:
        release.set()
        recorder.stop()
    assert recorder.last_flush_barrier["ok"] is not damage
    if damage:
        assert recorder.summary.recovery_sha256 is None
        assert not (recorder.layout.session_dir("p") / "recovery.json").exists()
    else:
        assert recorder.summary.recovery_sha256
        assert recorder.summary.event_count == 44
        with PracticeCatalog(recorder.layout.catalog_db_path, read_only=True) as catalog:
            assert catalog.sealed_recording("p")["event_count"] == 44
            with recorder.layout.events_jsonl_path("p").open("rb") as stream:
                for row in catalog.list_event_index():
                    stream.seek(row["byte_offset"])
                    assert json.loads(stream.readline())["event_id"] == row["event_id"]


@pytest.mark.parametrize("compression", ["none", "zstd"])
@pytest.mark.parametrize("image_first", [False, True])
def test_large_rgbd_does_not_force_later_imu_to_read_neighboring_images(
    tmp_path, compression, image_first
):
    from mcap.reader import make_reader
    from mcap.writer import Writer

    from rosclaw.storage.recording_index import build_chunk_index, read_chunks

    if not hasattr(Writer, "flush"):
        pytest.skip("MCAP writer has no public chunk flush")
    path = tmp_path / "mixed.mcap"
    image = {"event_type": "camera.rgbd_frame", "payload": {"rgb8": "a" * (1024 * 1024)}}
    imu = {"event_type": "dds.imu", "payload": {"angular_velocity_xyz": [1, 2, 3]}}
    records = [image if image_first else imu, image, imu, imu, image]
    with McapWriter(path, compression=compression) as writer:
        for stamp, record in enumerate(records):
            assert writer.write(dict(record, timestamp_ns=stamp, practice_id="mixed"))
    with path.open("rb") as source:
        messages = list(make_reader(source, validate_crcs=True).iter_messages())
        assert [m.sequence for _, _, m in messages] == [1, 2, 3, 4, 5]
        assert [json.loads(m.data)["payload"] for _, _, m in messages] == [
            row["payload"] for row in records
        ]
        source.seek(0)
        rows = build_chunk_index(
            source, hashlib.sha256(path.read_bytes()).hexdigest(), expected_event_count=5
        )
        assert [(r[0], r[1]) for r in rows] == [(0, 0), (1, 1), (2, 3), (4, 4)]
        asset = {"size_bytes": path.stat().st_size, "chunks_v1": rows}
        budget = max(rows[0][3:5]) + 4096
        blocks = read_chunks(source, asset, 2, 3, budget)
        assert [hashlib.sha256(block).hexdigest() for block in blocks] == [
            rows[0][5], rows[2][5]
        ]
        with pytest.raises(OverflowError):
            read_chunks(source, asset, 2, 4, budget)


def test_large_frame_works_without_public_mcap_flush(tmp_path, monkeypatch):
    from mcap.writer import Writer

    path = tmp_path / "compat.mcap"
    monkeypatch.delattr(Writer, "flush", raising=False)
    with McapWriter(path) as writer:
        for i in range(2):
            assert writer.write(
                {"event_type": "camera.rgbd_frame", "timestamp_ns": i, "data": "x" * 2**20}
            )
    assert _read_message_count(path) == 2


def test_long_recording_can_keep_native_chunk_boundaries(tmp_path):
    from mcap.records import Chunk
    from mcap.stream_reader import StreamReader

    config = RecorderConfig(mcap_enabled=True, mcap_split_large_events=False)
    recorder = PracticeRecorder(RuntimeBus(), data_root=tmp_path, config=config)
    recorder.initialize()
    recorder.start()
    try:
        recorder.on_event(
            RuntimeEvent(type="practice.start", source="test", payload={"practice_id": "long"})
        )
        for _ in range(2):
            recorder.on_event(
                RuntimeEvent(type="observation", source="runtime", payload={"data": "x" * 2**20})
            )
        recorder.on_event(RuntimeEvent(type="practice.stop", source="test"))
        assert _read_message_count(recorder.summary.mcap_path) == 2
        with recorder.summary.mcap_path.open("rb") as f:
            records = StreamReader(f, emit_chunks=True, validate_crcs=True).records
            assert sum(isinstance(r, Chunk) for r in records) == 1
    finally:
        recorder.stop()


def test_interrupted_recording_subscription_cannot_publish_a_complete_file(tmp_path, monkeypatch):
    from threading import Event as Signal

    from rosclaw.core.event_bus import EventBus

    events = EventBus(subscriber_timeout=0.1, max_timeouts_per_subscriber=1)
    bus = RuntimeBus(event_bus=events)
    recorder = PracticeRecorder(bus, data_root=tmp_path, config=RecorderConfig(mcap_enabled=True))
    release, completed = Signal(), Signal()
    original = recorder._consume

    def pinned(event, generation):
        if event.type == "dds.imu" and event.payload["frame"] == 1:
            release.wait(5)
            result = original(event, generation)
            completed.set()
            return result
        return original(event, generation)

    monkeypatch.setattr(recorder, "_consume", pinned)
    recorder.initialize()
    recorder.start()
    try:
        recorder.on_event(
            RuntimeEvent(type="practice.start", source="test", payload={"practice_id": "p"})
        )
        bus.publish(RuntimeEvent(type="dds.imu", source="test", payload={"frame": 1}))
        assert events.get_stats()["metrics"]["circuit_breaks"] == 1
        release.set()
        assert completed.wait(2)
        bus.publish(RuntimeEvent(type="dds.imu", source="test", payload={"frame": 2}))
        recorder.on_event(
            RuntimeEvent(type="practice.stop", source="test", payload={"outcome": "SUCCESS"})
        )
        assert not recorder.last_flush_barrier["ok"]
        assert recorder.last_flush_barrier["subscription_interrupted"]
        assert recorder.summary.mcap_path is None
        assert recorder.summary.recovery_sha256 is None
        assert recorder.summary.event_count == 1
        assert (
            PracticeLayout(tmp_path).read_manifest("p")["mcap_recording"]["status"] == "incomplete"
        )
    finally:
        release.set()
        recorder.stop()
        events._isolation_pool.shutdown()


def test_unassigned_sample_failure_blocks_only_its_own_recording(tmp_path, monkeypatch):
    from rosclaw.core.event_bus import EventBus

    events = EventBus()
    bus = RuntimeBus(event_bus=events)
    recorder = PracticeRecorder(bus, data_root=tmp_path, config=RecorderConfig(mcap_enabled=True))
    original = recorder._runtime_to_envelope

    def fail_before_sequence(event):
        if event.payload.get("frame") == 2:
            raise ValueError("invalid measurement")
        return original(event)

    monkeypatch.setattr(recorder, "_runtime_to_envelope", fail_before_sequence)
    recorder.initialize()
    recorder.start()
    try:
        for practice, frames in (("broken", [1, 2, 3]), ("fresh", [4, 5])):
            bus.publish(
                RuntimeEvent(
                    type="practice.start", source="test", payload={"practice_id": practice}
                )
            )
            for frame in frames:
                bus.publish(RuntimeEvent(type="dds.imu", source="test", payload={"frame": frame}))
            bus.publish(
                RuntimeEvent(type="practice.stop", source="test", payload={"outcome": "SUCCESS"})
            )
            assert recorder.last_flush_barrier["ok"] is (practice == "fresh")
            if practice == "broken":
                assert recorder.last_flush_barrier["capture_errors"] == 1
                assert recorder.summary.mcap_path is None
                assert recorder.summary.recovery_sha256 is None
            else:
                assert _read_message_count(recorder.summary.mcap_path) == 2
    finally:
        recorder.stop()
