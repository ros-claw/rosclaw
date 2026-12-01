"""Bounded persistence tests for the runtime JSONL event sink."""

from __future__ import annotations

import errno
import json
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest

from rosclaw.core.event_bus import Event, EventBus
from rosclaw.core.event_sink import JsonlEventSink


def test_event_sink_summarizes_oversized_record(tmp_path) -> None:
    sink = JsonlEventSink(home=tmp_path, max_record_mb=0.001)
    try:
        sink._write(
            {
                "topic": "test.oversized",
                "metadata": {"nested": "y" * 10_000},
                "payload": {"blob": "x" * 10_000, "status": "blocked"},
            }
        )
    finally:
        sink.close()

    path = tmp_path / "events" / "live.jsonl"
    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert persisted["topic"] == "test.oversized"
    assert persisted["metadata"]["persistence_truncated"] is True
    assert persisted["payload"]["keys"] == ["blob", "status"]
    assert path.stat().st_size < 1024


def test_event_sink_rotates_before_crossing_limit(tmp_path) -> None:
    sink = JsonlEventSink(home=tmp_path, rotate_mb=0.001, max_record_mb=1.0)
    try:
        sink._write({"topic": "first", "payload": {"blob": "x" * 700}})
        sink._write({"topic": "second", "payload": {"blob": "y" * 700}})
    finally:
        sink.close()

    events = tmp_path / "events"
    assert (events / "live.jsonl.001").stat().st_size < 1024
    assert (events / "live.jsonl").stat().st_size < 1024


def test_event_sink_rejects_path_escape_and_invalid_limits(tmp_path) -> None:
    with pytest.raises(ValueError, match="plain file name"):
        JsonlEventSink(home=tmp_path, filename="../outside.jsonl")
    with pytest.raises(ValueError, match="finite non-negative"):
        JsonlEventSink(home=tmp_path, rotate_mb=-1)


def test_event_sink_bounds_oversized_payload_keys(tmp_path) -> None:
    sink = JsonlEventSink(home=tmp_path, max_record_mb=0.001)
    try:
        sink._write({"topic": "test", "payload": {"k" * 2_000_000: "value"}})
    finally:
        sink.close()

    path = tmp_path / "events" / "live.jsonl"
    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert persisted["payload"]["persistence_truncated"] is True
    assert len(persisted["payload"]["keys"][0]) == 128
    assert path.stat().st_size < 1024


def test_event_bus_returns_while_dashboard_writer_is_blocked(tmp_path, monkeypatch) -> None:
    bus = EventBus()
    entered = threading.Event()
    release = threading.Event()
    returned = threading.Event()
    original_write = JsonlEventSink._write

    def slow_write(sink, record):
        entered.set()
        assert release.wait(5)
        original_write(sink, record)

    monkeypatch.setattr(JsonlEventSink, "_write", slow_write)
    sink = JsonlEventSink(home=tmp_path)
    sink.attach(bus)

    def publish():
        bus.publish(Event("robot.emergency_stop", {"reason": "fixture"}))
        returned.set()

    publisher = threading.Thread(target=publish)
    publisher.start()
    try:
        assert entered.wait(2)
        assert returned.wait(0.5), "the dashboard writer blocked the stop event"
        assert sink.status()["pending"] == 1
        assert sink.close(timeout=0.01) is False
    finally:
        release.set()
        publisher.join(5)
        sink.close()
    rows = (tmp_path / "events" / "live.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row)["topic"] for row in rows] == ["robot.emergency_stop"]


def test_event_sink_preserves_history_at_archive_capacity(tmp_path) -> None:
    sink = JsonlEventSink(home=tmp_path, rotate_mb=0.002, max_archives=1)
    bus = EventBus()
    sink.attach(bus)
    try:
        for index in range(3):
            bus.publish(Event(f"test.{index}", {"blob": "x" * 1100}, event_id=f"record-{index}"))
        assert sink.flush(2)
        status = sink.status()
        assert status["completed"] == 2
        assert status["failed"] == 1
        assert status["last_failure"] == {
            "job_id": "record-2",
            "reason": "EventArchiveCapacityError",
        }
        events = tmp_path / "events"
        assert (
            json.loads((events / "live.jsonl.001").read_text(encoding="utf-8"))["topic"] == "test.0"
        )
        assert json.loads((events / "live.jsonl").read_text(encoding="utf-8"))["topic"] == "test.1"
    finally:
        sink.close()


def test_partial_dashboard_write_is_reported_and_next_record_is_readable(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "events" / "live.jsonl"
    open_file = Path.open
    write_failed = False

    class PartialWrite:
        def __init__(self, stream):
            self.stream = stream

        def write(self, line):
            nonlocal write_failed
            self.stream.write(line[:8])
            self.stream.flush()
            write_failed = True
            raise OSError(errno.ENOSPC, "fixture disk full")

    @contextmanager
    def fail_first_append(file, mode="r", *args, **kwargs):
        with open_file(file, mode, *args, **kwargs) as stream:
            yield (
                PartialWrite(stream)
                if file == path and mode == "a" and not write_failed
                else stream
            )

    monkeypatch.setattr(Path, "open", fail_first_append)
    sink = JsonlEventSink(home=tmp_path)
    bus = EventBus()
    sink.attach(bus)
    try:
        bus.publish(Event("test.partial", {}, event_id="partial"))
        bus.publish(Event("test.complete", {}, event_id="complete"))
        assert sink.flush()
        assert sink.status()["last_failure"] == {"job_id": "partial", "reason": "OSError"}
        partial, complete = path.read_text(encoding="utf-8").splitlines()
        with pytest.raises(json.JSONDecodeError):
            json.loads(partial)
        assert json.loads(complete)["topic"] == "test.complete"
    finally:
        sink.close()
