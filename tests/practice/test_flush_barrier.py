"""Tests for PracticeRecorder/PracticeCatalog durability watermarks and flush barrier."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from rosclaw.practice.recorder import PracticeRecorder
from rosclaw.practice.storage.catalog import PracticeCatalog
from rosclaw.runtime.bus import RuntimeBus
from rosclaw.runtime.event import RuntimeEvent


def _make_event(event_type: str, payload: dict | None = None) -> RuntimeEvent:
    import datetime

    return RuntimeEvent(
        id=f"evt-{event_type}-{time.monotonic_ns()}",
        timestamp=datetime.datetime.now(datetime.UTC),
        source="test",
        robot="test_bot",
        type=event_type,
        payload=payload or {},
    )


def _start_recorder(tmp: str) -> tuple[RuntimeBus, PracticeRecorder]:
    bus = RuntimeBus()
    recorder = PracticeRecorder(bus, data_root=tmp, publish_to_event_bus=False)
    recorder.initialize()
    recorder.start()
    recorder.on_event(
        _make_event("practice.start", {"practice_id": "prac_test_barrier", "robot_id": "test_bot"})
    )
    return bus, recorder


def test_flush_until_waits_for_batch_commit() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        catalog = PracticeCatalog(
            Path(tmp) / "catalog.sqlite",
            event_batch_size=500,
            event_flush_ms=50.0,
        )
        for i in range(1, 11):
            catalog.insert_event({"event_id": f"e{i}", "practice_id": "p1", "_wm": i})
            catalog.insert_event_index(
                {"event_id": f"e{i}", "session_id": "s1", "summary": {}, "_wm": i}
            )
        result = catalog.flush_until(10, timeout_sec=5.0)
        assert result["ok"]
        assert result["events_watermark"] >= 10
        assert result["event_index_watermark"] >= 10
        assert catalog.count_events("p1") == 10
        catalog.close()


def test_flush_until_times_out_for_missing_sequence() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        catalog = PracticeCatalog(
            Path(tmp) / "catalog.sqlite",
            event_batch_size=500,
            event_flush_ms=50.0,
        )
        catalog.insert_event({"event_id": "e1", "practice_id": "p1", "_wm": 1})
        catalog.insert_event_index({"event_id": "e1", "session_id": "s1", "summary": {}, "_wm": 1})
        start = time.monotonic()
        result = catalog.flush_until(5, timeout_sec=0.3)
        assert not result["ok"]
        assert time.monotonic() - start < 2.0
        catalog.close()


def test_advance_event_index_watermark_skips_missing_rows() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        catalog = PracticeCatalog(
            Path(tmp) / "catalog.sqlite",
            event_batch_size=500,
            event_flush_ms=50.0,
        )
        catalog.insert_event({"event_id": "e1", "practice_id": "p1", "_wm": 1})
        # No index row for sequence 1 (e.g. JSONL write failed upstream).
        catalog.advance_event_index_watermark(1)
        result = catalog.flush_until(1, timeout_sec=5.0)
        assert result["ok"]
        catalog.close()


def test_watermark_key_is_not_persisted() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        catalog = PracticeCatalog(
            Path(tmp) / "catalog.sqlite",
            event_batch_size=1,  # synchronous flush path
        )
        catalog.insert_event({"event_id": "e1", "practice_id": "p1", "_wm": 1})
        row = catalog._conn.execute("SELECT * FROM events WHERE event_id = 'e1'").fetchone()
        assert row is not None
        assert "_wm" not in row.keys()  # noqa: SIM118 - sqlite3.Row lacks __contains__
        assert catalog.watermarks()["events"] >= 1
        catalog.close()


def test_watermark_only_advances_across_contiguous_commits() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        catalog = PracticeCatalog(
            Path(tmp) / "catalog.sqlite",
            event_batch_size=1,
        )
        catalog.insert_event({"event_id": "e2", "practice_id": "p1", "_wm": 2})
        assert not catalog.flush_until(2, timeout_sec=0.01)["ok"]
        catalog.insert_event({"event_id": "e1", "practice_id": "p1", "_wm": 1})
        catalog.advance_event_index_watermark(1)
        catalog.advance_event_index_watermark(2)
        assert catalog.flush_until(2, timeout_sec=1.0)["ok"]
        catalog.close()


def test_synchronous_path_watermark_is_contiguous() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        recorder = PracticeRecorder(
            RuntimeBus(),
            data_root=tmp,
            publish_to_event_bus=False,
        )
        recorder._advance_path_watermark("jsonl", 2)
        assert recorder._jsonl_watermark == 0
        recorder._advance_path_watermark("jsonl", 1)
        assert recorder._jsonl_watermark == 2


def test_flush_barrier_satisfied_after_events() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bus, recorder = _start_recorder(tmp)
        try:
            for i in range(20):
                recorder.on_event(_make_event("skill.invoke", {"seq": i}))
            report = recorder.flush_barrier(timeout_sec=10.0)
            assert report["ok"], report
            assert report["target"] == 20
            assert report["jsonl_watermark"] == 20
            assert report["events_watermark"] >= 20
            assert report["event_index_watermark"] >= 20
        finally:
            recorder.stop()


def test_flush_barrier_called_on_finalize() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bus, recorder = _start_recorder(tmp)
        try:
            for i in range(5):
                recorder.on_event(_make_event("skill.invoke", {"seq": i}))
            recorder.on_event(_make_event("practice.stop", {"outcome": "SUCCESS"}))
            barrier = recorder.last_flush_barrier
            assert barrier is not None
            assert barrier["ok"], barrier
            assert barrier["target"] == 5

            # After a clean finalize the catalog agrees with the JSONL count.
            catalog = PracticeCatalog(Path(tmp) / "indexes" / "practice_catalog.sqlite")
            try:
                assert catalog.count_events("prac_test_barrier") == 5
            finally:
                catalog.close()
        finally:
            recorder.stop()


def test_retired_subscription_cannot_create_session_after_restart(tmp_path):
    from rosclaw.core.event_bus import EventBus

    events = EventBus()
    bus = RuntimeBus(event_bus=events)
    recorder = PracticeRecorder(bus, data_root=tmp_path)
    recorder.initialize()
    recorder.start()
    stale = recorder._subscriptions[0][2]
    recorder.stop()
    stale(_make_event("practice.start", {"practice_id": "stale1"}))
    assert recorder.session is None
    recorder.initialize()
    recorder.start()
    try:
        stale(_make_event("skill.invoke"))
        assert recorder.session is None
        bus.publish(_make_event("practice.start", {"practice_id": "current"}))
        stale(_make_event("practice.stop"))
        assert recorder.session.practice_id == "current"
    finally:
        recorder.stop()
    assert events.get_stats()["total_subscribers"] == 0


def test_shared_bus_ignores_recorder_echo_and_unrelated_stop(tmp_path: Path) -> None:
    from rosclaw.core.event_bus import EventBus

    events = EventBus()
    bus = RuntimeBus(event_bus=events)
    recorder = PracticeRecorder(bus, event_bus=events, data_root=tmp_path)
    recorder.initialize()
    recorder.start()
    try:
        bus.publish(_make_event("practice.start", {"practice_id": "active"}))
        bus.publish(_make_event("observation"))
        bus.publish(_make_event("practice.stop", {"practice_id": "unrelated"}))
        assert recorder.session is not None and recorder.session.practice_id == "active"
        bus.publish(_make_event("practice.stop", {"practice_id": "active", "outcome": "SUCCESS"}))
    finally:
        recorder.stop()
    assert recorder.summary is not None and recorder.summary.event_count == 1
    assert recorder.last_flush_barrier["ok"]
