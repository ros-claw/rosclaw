"""Integration tests for MCAP output produced by PracticeRecorder."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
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
