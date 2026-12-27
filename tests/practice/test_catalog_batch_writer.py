"""Tests for PracticeCatalog batched event/event-index writes."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from rosclaw.practice.storage.catalog import PracticeCatalog, _BatchWriter


def _event_record(i: int, practice_id: str = "p1") -> dict:
    return {
        "event_id": f"e{i:04d}",
        "practice_id": practice_id,
        "source": "runtime",
        "event_type": "test.tick",
        "timestamp_ns": i,
        "timestamp_utc": "2026-01-01T00:00:00Z",
        "action_id": None,
        "task_id": None,
        "skill_id": None,
        "payload_ref": None,
        "tags": json.dumps(["test"]),
    }


def _index_record(i: int, session_id: str = "s1", episode_id: str = "ep1") -> dict:
    return {
        "event_id": f"e{i:04d}",
        "session_id": session_id,
        "episode_id": episode_id,
        "timestamp_ns": i,
        "event_type": "test.tick",
        "artifact_id": None,
        "byte_offset": i * 100,
        "summary_json": json.dumps({"seq": i}),
    }


@pytest.fixture
def catalog(tmp_path: Path) -> PracticeCatalog:
    catalog = PracticeCatalog(tmp_path / "catalog.sqlite")
    try:
        yield catalog
    finally:
        catalog.close()


def test_insert_event_synchronous_when_batch_size_one(tmp_path: Path) -> None:
    cat = PracticeCatalog(tmp_path / "catalog.sqlite", event_batch_size=1)
    cat.insert_event(_event_record(0))
    assert cat.count_events("p1") == 1
    cat.close()


def test_batch_flush_on_size(catalog: PracticeCatalog) -> None:
    for i in range(10):
        catalog.insert_event(_event_record(i))
    # With default batch_size=500, nothing should be flushed yet.
    assert catalog.count_events("p1") == 0
    catalog.flush()
    assert catalog.count_events("p1") == 10


def test_batch_flush_on_interval(tmp_path: Path) -> None:
    cat = PracticeCatalog(tmp_path / "catalog.sqlite", event_batch_size=500, event_flush_ms=50)
    cat.insert_event(_event_record(0))
    assert cat.count_events("p1") == 0
    time.sleep(0.15)
    assert cat.count_events("p1") == 1
    cat.close()


def test_close_flushes_pending_events(catalog: PracticeCatalog) -> None:
    for i in range(10):
        catalog.insert_event(_event_record(i))
    catalog.close()

    # Re-open to verify persistence.
    cat2 = PracticeCatalog(catalog._db_path, event_batch_size=1)
    assert cat2.count_events("p1") == 10
    cat2.close()


def test_close_flushes_pending_event_index(tmp_path: Path) -> None:
    cat = PracticeCatalog(tmp_path / "catalog.sqlite")
    for i in range(5):
        cat.insert_event_index(_index_record(i))
    cat.close()

    cat2 = PracticeCatalog(cat._db_path, event_batch_size=1)
    rows = cat2.list_event_index(session_id="s1")
    assert len(rows) == 5
    cat2.close()


def test_event_index_roundtrip(catalog: PracticeCatalog) -> None:
    catalog.insert_event_index(_index_record(7))
    catalog.flush()
    row = catalog.get_event_index("e0007")
    assert row is not None
    assert row["byte_offset"] == 700
    assert row["summary_json"]["seq"] == 7


def test_event_count_matches_inserted(catalog: PracticeCatalog) -> None:
    for i in range(100):
        catalog.insert_event(_event_record(i))
    catalog.flush()
    assert catalog.count_events("p1") == 100


def test_batch_writer_queue_full_falls_back_without_data_loss(tmp_path: Path) -> None:
    cat = PracticeCatalog(
        tmp_path / "catalog.sqlite",
        event_batch_size=500,
        event_flush_ms=300_000,  # Never flush by interval.
        event_max_queue=2,
    )
    # Saturating the queue must persist overflow records synchronously rather
    # than silently dropping physical-event evidence.
    for i in range(5):
        cat.insert_event(_event_record(i))
    cat.flush()
    assert cat.count_events("p1") == 5
    cat.close()


def test_batch_writer_close_retries_live_thread() -> None:
    entered = threading.Event()
    release = threading.Event()

    def blocked_flush(_batch: list[dict]) -> None:
        entered.set()
        release.wait(timeout=2.0)

    writer = _BatchWriter(
        "blocked",
        blocked_flush,
        batch_size=2,
        flush_interval_ms=1.0,
    )
    writer.put({"_wm": 1})
    assert entered.wait(timeout=1.0)
    assert not writer.close(timeout=0.01)
    release.set()
    assert writer.close(timeout=1.0)


def test_catalog_suspended_queries_durability_and_resume(tmp_path):
    import sqlite3

    cat = PracticeCatalog(tmp_path / "owned.sqlite", event_flush_ms=300_000)
    original = (cat._event_writer._thread,)
    try:
        assert all(worker.is_alive() for worker in original)
        event = dict(_event_record(1), _wm=1)
        index = dict(_index_record(1), _wm=1)
        cat.insert_event(event)
        cat.insert_event_index(index)
        cat.suspend_writers()
        for worker in original:
            worker.join(timeout=1.0)
            assert not worker.is_alive()
        assert cat._event_writer is None
        assert cat.count_events("p1") == 1
        assert cat.get_event_index("e0001")["summary_json"]["seq"] == 1
        assert cat.flush_until(1, timeout_sec=0.1)["ok"]
        cat.flush()
        cat.suspend_writers()
        assert cat._event_writer is None
        with sqlite3.connect(str(cat._db_path)) as reader:
            assert reader.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
            assert reader.execute("SELECT COUNT(*) FROM practice_event_index").fetchone()[0] == 1
        cat.resume_writers()
        replacement = (cat._event_writer._thread,)
        assert all(worker.is_alive() for worker in replacement)
        assert not any(worker is old for worker in replacement for old in original)
        cat.insert_event(dict(_event_record(2), _wm=2))
        cat.insert_event_index(dict(_index_record(2), _wm=2))
        cat.close()
        cat.close()
        for worker in replacement:
            worker.join(timeout=1.0)
            assert not worker.is_alive()
        with sqlite3.connect(str(cat._db_path)) as reader:
            assert reader.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2
            assert reader.execute("SELECT COUNT(*) FROM practice_event_index").fetchone()[0] == 2
        with pytest.raises(RuntimeError, match="closed"):
            cat.flush()
    finally:
        cat.close()


def test_catalog_worker_start_failure_unwinds_real_resources(tmp_path):
    import sqlite3
    from unittest.mock import patch

    import rosclaw.practice.storage.catalog as module

    connections = []
    started = []
    real_connect = sqlite3.connect
    real_start = threading.Thread.start

    def connect(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        connections.append(connection)
        return connection

    def start(worker):
        if worker.name == "catalog-batch-events":
            started.append(worker)
            raise OSError("worker startup injected")
        return real_start(worker)

    with (
        patch.object(module.sqlite3, "connect", side_effect=connect),
        patch.object(threading.Thread, "start", new=start),
        pytest.raises(OSError, match="worker startup injected"),
    ):
        PracticeCatalog(tmp_path / "partial.sqlite")
    assert len(started) == 1
    assert len(connections) == 1
    assert not started[0].is_alive()
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connections[0].execute("SELECT 1")
    # A new real connection can still read the initialized schema.
    with real_connect(str(tmp_path / "partial.sqlite")) as reader:
        assert reader.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0


def test_catalog_mixed_columns_keep_event_identity(tmp_path):
    with PracticeCatalog(tmp_path / "catalog.sqlite", event_flush_ms=60_000) as cat:
        cat.insert_event({"event_id": "one", "practice_id": "p"})
        cat.insert_event({"practice_id": "p", "event_id": "two", "tags": "extra"})
        cat.insert_event_index({"session_id": "s", "event_id": "one"})
        cat.insert_event_index({"event_id": "two", "session_id": "s"})
        cat.flush()
        assert cat.count_events("p") == 2
        assert {row["event_id"] for row in cat.list_event_index(session_id="s")} == {"one", "two"}


def test_catalog_rollback_includes_event_when_index_rejected(tmp_path):
    import sqlite3

    with PracticeCatalog(tmp_path / "catalog.sqlite", event_batch_size=1) as cat:
        cat._conn.execute(
            "CREATE TRIGGER reject_index BEFORE INSERT ON practice_event_index "
            "BEGIN SELECT RAISE(ABORT, 'index rejected'); END"
        )
        event = dict(_event_record(1), _wm=1)
        index = _index_record(1)
        with pytest.raises(sqlite3.IntegrityError, match="index rejected"):
            cat.insert_event(event, index=index)
        assert not cat._conn.in_transaction
        cat.insert_practice({"practice_id": "p1"})
        assert cat.count_events("p1") == 0
        assert cat.get_event_index("e0001") is None
        assert cat.watermarks() == {"events": 0, "event_index": 0}
        cat._conn.execute("DROP TRIGGER reject_index")
        cat.insert_event(event, index=index)
        assert cat.flush_until(1, timeout_sec=0)["ok"]
        assert cat.count_events("p1") == 1
        assert cat.get_event_index("e0001")["session_id"] == "s1"


def test_close_retry_retains_work_queued_after_failed_batch():
    persisted = []
    failed = threading.Event()
    release = threading.Event()
    recovered = threading.Event()

    def write(batch):
        if not recovered.is_set():
            failed.set()
            assert release.wait(timeout=3)
            raise ValueError("cannot commit")
        persisted.extend(row["_wm"] for row in batch)

    writer = _BatchWriter("retry", write, batch_size=2, flush_interval_ms=60_000)
    writer.put({"_wm": 1})
    writer.put({"_wm": 2})
    assert failed.wait(timeout=2)
    writer.put({"_wm": 3})
    release.set()
    writer._thread.join(timeout=2)
    assert not writer._thread.is_alive()
    assert not writer.close()
    recovered.set()
    assert writer.close()
    assert persisted == [1, 2, 3]


def test_catalog_refuses_ambiguous_rows_before_queuing(tmp_path):
    with PracticeCatalog(tmp_path / "catalog.sqlite") as cat:
        with pytest.raises(ValueError, match="event_id"):
            cat.insert_event({"practice_id": "p"})
        with pytest.raises(ValueError, match="event_id"):
            cat.insert_event(_event_record(1), index=_index_record(2))
        with pytest.raises(ValueError, match="columns"):
            cat.insert_event_index(dict(_index_record(1), byte_offest=2))
        cat.flush()
        assert not cat.count_events("p")
        assert not cat.list_event_index(session_id="s1")


def test_worker_failure_wakes_pending_barrier_and_preserves_the_batch(tmp_path):
    with PracticeCatalog(tmp_path / "catalog.sqlite", event_batch_size=2) as cat:
        cat._conn.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON practice_event_index "
            "BEGIN SELECT RAISE(ABORT, 'unavailable'); END"
        )
        for i in (1, 2):
            cat.insert_event(dict(_event_record(i), _wm=i), index=_index_record(i))
        started = time.monotonic()
        try:
            result = cat.flush_until(2, timeout_sec=4)
            assert not result["ok"] and time.monotonic() - started < 3
            assert cat.watermarks() == {"events": 0, "event_index": 0}
            assert cat.count_events("p1") == 0
        finally:
            cat._conn.execute("DROP TRIGGER fail")
        cat.flush()
        assert cat.flush_until(2, timeout_sec=0)["ok"]
        assert cat.count_events("p1") == 2


def test_overflow_cannot_advance_past_a_pending_batch(tmp_path):
    entered, release = threading.Event(), threading.Event()
    with PracticeCatalog(tmp_path / "catalog.sqlite", event_batch_size=2, event_max_queue=1) as cat:
        writer = cat._event_writer
        original = writer._flush_fn

        def pause(batch):
            if len(batch) == 2:
                entered.set()
                assert release.wait(5)
            original(batch)

        writer._flush_fn = pause

        def emit(seq):
            cat.insert_event(dict(_event_record(seq), _wm=seq), index=_index_record(seq))

        try:
            emit(1)
            # The worker must have dequeued event 1 before event 2 can join its batch.
            deadline = time.monotonic() + 2
            while not writer._queue.empty() and time.monotonic() < deadline:
                time.sleep(0.001)
            emit(2)
            assert entered.wait(2)
            emit(3)
            emit(4)
            assert writer._overflow_fallbacks == 1
            assert cat.count_events("p1") == 1
            assert not cat.flush_until(1, timeout_sec=0)["ok"]
        finally:
            release.set()
        cat.flush()
        assert cat.flush_until(4, timeout_sec=0)["ok"]
        assert cat.count_events("p1") == 4


@pytest.mark.parametrize("prior", ["events", "event_index", "both", "same_batch"])
def test_collision_rolls_back_both_halves_and_preserves_neighbor_events(tmp_path, prior):
    """An occupied offset alone must not allow a new event to acquire it."""
    with PracticeCatalog(tmp_path / "ledger", event_flush_ms=60_000) as cat:
        if prior in ("events", "both", "same_batch"):
            cat.insert_event(_event_record(4))
        if prior in ("event_index", "both", "same_batch"):
            cat.insert_event_index(_index_record(4))
        if prior != "same_batch":
            cat.flush()
        for seq, n in enumerate([3, 4, 5], 1):
            cat.insert_event(
                dict(_event_record(n), practice_id="other", _wm=seq),
                index=_index_record(n, "s2", "ep2"),
            )
        cat.suspend_writers()
        assert cat.count_events("other") == 2
        assert {x["event_id"] for x in cat.list_event_index(session_id="s2")} == {"e0003", "e0005"}
        assert cat.count_events("p1") == int(prior != "event_index")
        old = cat.get_event_index("e0004")
        if prior == "events":
            assert old is None
        else:
            assert old["session_id"] == "s1"
        assert cat.flush_until(1, timeout_sec=0)["ok"]
        result = cat.flush_until(3, timeout_sec=0)
        assert not result["ok"] and result["conflict_at"] == 2
        assert cat.watermarks() == {"events": 1, "event_index": 1}


def test_legacy_projection_cannot_silently_replace_another_recording(tmp_path):
    from rosclaw.practice.storage.events import RecordingIdentityError

    path = tmp_path / "ledger"
    with PracticeCatalog(path, event_batch_size=1) as cat:
        cat.insert_event(_event_record(1))
        with pytest.raises(RecordingIdentityError):
            cat.insert_event(dict(_event_record(1), practice_id="other"))
        assert cat.count_events("other") == 0
    with PracticeCatalog(path) as cat:
        cat.insert_event(dict(_event_record(1), practice_id="other"))
        with pytest.raises(RecordingIdentityError):
            cat.flush()
        assert cat.count_events("p1") == 1
