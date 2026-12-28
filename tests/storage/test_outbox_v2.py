"""Tests for outbox schema v2: idempotency, lease claim, delivered retention."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from rosclaw.storage.outbox import OutboxStore, OutboxWorker


@pytest.fixture
def outbox(tmp_path: Path) -> OutboxStore:
    store = OutboxStore(db_path=str(tmp_path / "outbox.sqlite"))
    store.connect()
    return store


def test_enqueue_is_idempotent_on_key(outbox: OutboxStore) -> None:
    first = outbox.enqueue("t", {"a": 1}, idempotency_key="episode:ep1:v1")
    second = outbox.enqueue("t", {"a": 1}, idempotency_key="episode:ep1:v1")
    assert first == second
    assert outbox.stats()["total"] == 1


def test_enqueue_reports_content_conflict_without_replacing_original(outbox: OutboxStore) -> None:
    first = outbox.enqueue("facts", {"a": 1, "b": 2}, idempotency_key="scope:obs:42")
    assert outbox.enqueue("facts", {"b": 2, "a": 1}, idempotency_key="scope:obs:42") == first

    with pytest.raises(ValueError, match="different payload"):
        outbox.enqueue("facts", {"a": 999}, idempotency_key="scope:obs:42")

    (original,) = outbox.records()
    assert original.id == first
    assert original.payload == {"a": 1, "b": 2}


def test_idempotent_enqueue_succeeds_at_capacity(tmp_path: Path) -> None:
    store = OutboxStore(db_path=str(tmp_path / "outbox.sqlite"), max_records=1)
    store.connect()
    first = store.enqueue("fleet", {"a": 1}, idempotency_key="memory:m1")
    assert store.enqueue("fleet", {"a": 1}, idempotency_key="memory:m1") == first
    with pytest.raises(OverflowError):
        store.enqueue("fleet", {"a": 2}, idempotency_key="memory:m2")


def test_idempotency_keys_are_target_scoped(outbox: OutboxStore) -> None:
    first = outbox.enqueue("fleet", {"a": 1}, idempotency_key="memory:m1")
    second = outbox.enqueue("seekdb_projection", {"a": 1}, idempotency_key="memory:m1")
    assert first != second
    assert outbox.stats()["total"] == 2


def test_enqueue_derives_key_and_stores_hash(outbox: OutboxStore) -> None:
    outbox.enqueue("t", {"a": 1}, entity_type="memory", entity_id="m1")
    record = outbox.pending(limit=1)[0]
    assert record.idempotency_key is not None
    assert record.idempotency_key.startswith("memory:m1:")
    assert record.payload_sha256 is not None
    assert len(record.payload_sha256) == 64


def test_claim_sets_inflight_and_lease(outbox: OutboxStore) -> None:
    outbox.enqueue("t", {"a": 1})
    claimed = outbox.claim(10, owner="w1", lease_sec=30.0)
    assert len(claimed) == 1
    record = claimed[0]
    assert record.status == "inflight"
    assert record.lease_owner == "w1"
    assert record.lease_expires_at is not None and record.lease_expires_at > time.time()
    # A second worker cannot claim the leased record.
    assert outbox.claim(10, owner="w2", lease_sec=30.0) == []


def test_claim_recovers_expired_lease(outbox: OutboxStore) -> None:
    outbox.enqueue("t", {"a": 1})
    claimed = outbox.claim(10, owner="w1", lease_sec=0.05)
    assert len(claimed) == 1
    time.sleep(0.08)
    reclaimed = outbox.claim(10, owner="w2", lease_sec=30.0)
    assert len(reclaimed) == 1
    assert reclaimed[0].lease_owner == "w2"


def test_concurrent_workers_claim_disjoint_records(outbox: OutboxStore) -> None:
    for i in range(6):
        outbox.enqueue("t", {"i": i})
    w1 = outbox.claim(3, owner="w1")
    w2 = outbox.claim(3, owner="w2")
    w3 = outbox.claim(3, owner="w3")
    assert len(w1) == 3
    assert len(w2) == 3
    assert w3 == []
    assert {r.id for r in w1}.isdisjoint({r.id for r in w2})


def test_mark_delivered_requires_owner(outbox: OutboxStore) -> None:
    outbox.enqueue("t", {"a": 1})
    claimed = outbox.claim(10, owner="w1")
    outbox.mark_delivered(claimed[0].id, owner="intruder")
    # Not delivered: lease owner mismatch, record still inflight under w1.
    assert outbox.stats()["inflight"] == 1
    outbox.mark_delivered(claimed[0].id, owner="w1", remote_revision="rev-7")
    assert outbox.stats()["inflight"] == 0
    assert outbox.stats()["delivered"] == 1
    record = outbox.records()[0]
    assert record.status == "delivered"
    assert record.remote_revision == "rev-7"


def test_mark_failed_requires_exact_lease_owner(outbox: OutboxStore) -> None:
    record_id = outbox.enqueue("t", {"a": 1})
    outbox.mark_failed(record_id, "stale worker", owner="w1")
    record = outbox.records()[0]
    assert record.status == "pending"
    assert record.retry_count == 0


def test_purge_delivered_respects_retention(outbox: OutboxStore) -> None:
    outbox.enqueue("t", {"a": 1})
    claimed = outbox.claim(10, owner="w1")
    outbox.mark_delivered(claimed[0].id, owner="w1")
    assert outbox.purge_delivered(retention_sec=3600.0) == 0
    assert outbox.purge_delivered(retention_sec=0.0) == 1
    assert outbox.stats()["delivered"] == 0


def test_corrupt_payload_goes_to_dead_letters(outbox: OutboxStore) -> None:
    rid = outbox.enqueue("t", {"a": 1})
    # Simulate on-disk corruption of the stored payload.
    outbox._connection.execute("UPDATE outbox SET payload_json = '{corrupted' WHERE id = ?", (rid,))
    outbox._connection.commit()
    claimed = outbox.claim(10, owner="w1")
    assert claimed == []
    dead = outbox.dead_letters()
    assert len(dead) == 1
    assert dead[0].id == rid
    assert dead[0].error_log == "payload checksum mismatch"


def test_requeue_dead_letter(outbox: OutboxStore) -> None:
    rid = outbox.enqueue("t", {"a": 1})
    outbox.mark_failed(rid, "boom", max_retries=1)
    assert outbox.stats()["dead_letters"] == 1
    assert outbox.requeue_dead_letter(rid)
    assert outbox.stats()["dead_letters"] == 0
    pending = outbox.pending(limit=10)
    assert len(pending) == 1
    assert pending[0].id == rid
    assert pending[0].retry_count == 0
    # Requeueing a missing id is a no-op.
    assert not outbox.requeue_dead_letter("missing")


def test_worker_injects_idempotency_key(outbox: OutboxStore) -> None:
    committer = MagicMock()
    committer.save_to_seekdb_batch = None
    worker = OutboxWorker(outbox, committer, interval_sec=60.0)
    outbox.enqueue("t", {"a": 1}, idempotency_key="fact:f1:v2")
    worker._drain_once()
    worker.stop()
    payload = committer.save_to_seekdb.call_args[0][0]
    assert payload["idempotency_key"] == "fact:f1:v2"
    assert payload["a"] == 1
    # Original stored payload is not mutated.
    assert outbox.records()[0].payload == {"a": 1}


def test_worker_only_claims_its_target(outbox: OutboxStore) -> None:
    committer = MagicMock()
    committer.save_to_seekdb_batch = None
    worker = OutboxWorker(outbox, committer, interval_sec=60.0, target="fleet")
    outbox.enqueue("fleet", {"kind": "fleet"})
    outbox.enqueue("seekdb_http", {"kind": "http"})
    assert worker._drain_once() == 1
    committer.save_to_seekdb.assert_called_once()
    assert committer.save_to_seekdb.call_args[0][0]["kind"] == "fleet"
    remaining = outbox.pending(limit=10)
    assert len(remaining) == 1
    assert remaining[0].target == "seekdb_http"


def test_worker_restart_resumes_unfinished_records(tmp_path: Path) -> None:
    store = OutboxStore(db_path=str(tmp_path / "outbox.sqlite"))
    store.connect()
    committer = MagicMock()
    committer.save_to_seekdb_batch = None
    committer.save_to_seekdb.side_effect = RuntimeError("down")
    worker = OutboxWorker(store, committer, interval_sec=60.0, lease_sec=0.05, max_retries=5)
    store.enqueue("t", {"a": 1})
    worker._drain_once()  # fails, record goes to retry
    worker.stop()
    assert store.stats()["total"] == 1

    # Simulate process restart: new store + worker over the same file.
    store.close()
    store2 = OutboxStore(db_path=str(tmp_path / "outbox.sqlite"))
    store2.connect()
    committer2 = MagicMock()
    committer2.save_to_seekdb_batch = None
    worker2 = OutboxWorker(store2, committer2, interval_sec=60.0)
    # Force the retry to be due.
    store2._connection.execute("UPDATE outbox SET next_retry_at = 0")
    store2._connection.commit()
    worker2._drain_once()
    worker2.stop()
    assert committer2.save_to_seekdb.call_count == 1
    assert store2.stats()["total"] == 0
    assert store2.stats()["delivered"] == 1
    store2.close()


def test_v1_database_migrates_in_place(tmp_path: Path) -> None:
    db = tmp_path / "outbox.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """
        CREATE TABLE outbox (
            id TEXT PRIMARY KEY,
            target TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            retry_count INTEGER DEFAULT 0,
            next_retry_at REAL,
            error_log TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO outbox (id, target, payload_json, created_at, retry_count) "
        "VALUES ('r1', 't', '{}', 1.0, 0)"
    )
    conn.commit()
    conn.close()

    store = OutboxStore(db_path=str(db))
    store.connect()
    record = store.pending(limit=1)[0]
    assert record.id == "r1"
    assert record.status == "pending"
    # New columns exist and are nullable for legacy rows.
    columns = {row[1] for row in store._connection.execute("PRAGMA table_info(outbox)")}
    for expected in ("idempotency_key", "status", "lease_owner", "payload_sha256"):
        assert expected in columns
    store.close()


def test_inspection_never_migrates_or_creates_queue(tmp_path):
    path = tmp_path / "snapshot #?.sqlite"
    assert OutboxStore.inspect(path)["total"] == 0
    assert not path.exists()
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE outbox(id TEXT PRIMARY KEY)")
    before = path.read_bytes()
    with pytest.raises(sqlite3.OperationalError):
        OutboxStore.inspect(path)
    assert path.read_bytes() == before


def test_queue_snapshot_has_same_counts_with_inflight_and_backoff(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    path = tmp_path / "queue #?.sqlite"
    queue = OutboxStore(str(path))
    try:
        queue.enqueue("t", {"i": 1})
        queue.claim(limit=1, owner="worker", lease_sec=60)
        queue.mark_failed(queue.enqueue("t", {"i": 2}), "later")
        queue.mark_failed(queue.enqueue("t", {"i": 3}), "failed", max_retries=1)
        monkeypatch.setattr(time, "time", lambda: 1001.5)
        stats = OutboxStore.inspect(path)
        assert stats["total"] == 2 and stats["inflight"] == stats["retry"] == 1
        assert stats["pending"] == 0 and stats["oldest_pending_sec"] is None
        assert stats["oldest_unacknowledged_sec"] == 1.5
        assert stats["failed"] == stats["dead_letters"] == 1
        assert stats == queue.stats()
    finally:
        queue.close()


def test_replaying_staging_cannot_revive_a_quarantined_key(outbox):
    job = outbox.enqueue("pc", {"i": 1}, idempotency_key="source")
    outbox.mark_failed(job, "conflict", max_retries=1)
    outbox.close()
    assert outbox.enqueue("pc", {"i": 1}, idempotency_key="source") == job
    with pytest.raises(ValueError, match="different payload"):
        outbox.enqueue("pc", {"i": 2}, idempotency_key="source")
    assert not outbox.claim(owner="worker")
    assert outbox.requeue_dead_letter(job)
    assert outbox.claim(owner="worker")[0].id == job


def test_stale_worker_cannot_block_or_overwrite_recovery(tmp_path):
    path = str(tmp_path / "queue")
    first = OutboxStore(path)
    second = OutboxStore(path)
    job = first.enqueue("pc", {"id": 1})
    first.claim(owner="expired", lease_sec=-1)
    assert second.claim(owner="recovery")[0].id == job
    first.mark_delivered(job, owner="expired")
    assert not first._connection.in_transaction
    second.mark_delivered(job, owner="recovery", remote_revision="7")
    first.mark_failed(job, owner="expired", max_retries=1)
    assert first.records()[0].remote_revision == "7"
    assert first.stats()["dead_letters"] == 0
    first.close()
    second.close()


def test_dead_letter_requeue_respects_capacity(tmp_path):
    store = OutboxStore(str(tmp_path / "queue"), max_records=1)
    original = store.enqueue("pc", {"id": 1})
    store.mark_failed(original, "conflict", max_retries=1)
    other = store.enqueue("pc", {"id": 2})
    with pytest.raises(OverflowError):
        store.requeue_dead_letter(original)
    assert store.dead_letters()[0].id == original
    store.mark_delivered(other)
    assert store.requeue_dead_letter(original)
    assert store.pending()[0].id == original
    store.close()


def test_reopen_keeps_target_key_index_and_migrates_global_key_once(tmp_path):
    path = str(tmp_path / "queue")
    store = OutboxStore(path)
    first = store.enqueue("sql", {"n": 1}, idempotency_key="key")
    store.close()
    with closing(sqlite3.connect(path)) as db:
        db.execute("DROP INDEX idx_outbox_idempotency")
        db.execute("CREATE UNIQUE INDEX idx_outbox_idempotency ON outbox(idempotency_key)")
    store.connect()
    assert store.enqueue("sql", {"n": 1}, idempotency_key="key") == first
    assert store.enqueue("pc", {"n": 1}, idempotency_key="key") != first
    version = store._connection.execute("PRAGMA schema_version").fetchone()[0]
    store.close()
    store.connect()
    assert store._connection.execute("PRAGMA schema_version").fetchone()[0] == version
    store.close()


def test_failed_queue_upgrade_preserves_index_and_allows_reconnect(tmp_path, monkeypatch):
    path = str(tmp_path / "queue")
    store = OutboxStore(path)
    store.enqueue("sql", {"n": 1}, idempotency_key="key")
    store.close()
    with closing(sqlite3.connect(path)) as db:
        db.execute("DROP INDEX idx_outbox_idempotency")
        db.execute("CREATE UNIQUE INDEX idx_outbox_idempotency ON outbox(idempotency_key)")
        version = db.execute("PRAGMA schema_version").fetchone()[0]
    original = store._migrate_columns

    def interrupt(table, columns):
        if table == "outbox_dead_letters":
            raise sqlite3.OperationalError("interrupted")
        original(table, columns)

    with monkeypatch.context() as m:
        m.setattr(store, "_migrate_columns", interrupt)
        with pytest.raises(sqlite3.OperationalError, match="interrupted"):
            store.connect()
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA schema_version").fetchone()[0] == version
        assert [r[2] for r in db.execute("PRAGMA index_info(idx_outbox_idempotency)")] == [
            "idempotency_key"
        ]
    assert store._conn is None
    assert store.stats()["total"] == 1
    store.close()


def test_recovery_wakes_only_transient_retries_after_an_ack(outbox, monkeypatch):
    from pymysql.err import OperationalError

    from rosclaw.storage.fact_delivery import fact_retry_limit

    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    monkeypatch.setattr(time, "monotonic", lambda: now)
    attempts = []

    def deliver(payload):
        attempts.append(payload["id"])
        if payload["id"] == "flapping" and attempts.count("flapping") == 1:
            raise OSError("connection lost again")
        if payload["id"] == "connection" and attempts.count("connection") <= 7:
            raise OperationalError(2013, "lost connection")
        if payload["id"] == "schema":
            raise RuntimeError("schema error")
        if payload["id"] == "conflict":
            raise ValueError("conflict")

    worker = OutboxWorker(
        outbox,
        deliver=deliver,
        target="facts",
        batch_size=1,
        retry_limit=fact_retry_limit,
        wake_on_recovery=True,
    )
    outbox.enqueue("facts", {"id": "connection"})
    for attempt in range(1, 8):
        assert worker.flush() == 1
        (record,) = outbox.records()
        assert record.next_retry_at == now + 2**attempt
        if attempt < 7:
            now = record.next_retry_at

    outbox.mark_failed(outbox.enqueue("other", {"id": "other"}), max_retries=None)
    for key in ("schema", "conflict"):
        outbox.enqueue("facts", {"id": key})
    assert worker.flush() == 2
    assert worker.flush() == 0
    assert outbox.stats()["dead_letters"] == 1
    outbox.enqueue("facts", {"id": "ok"})
    assert worker.flush() == 2
    assert attempts[-2:] == ["ok", "connection"]
    assert {r.payload["id"] for r in outbox.records() if r.status == "retry"} == {"schema", "other"}
    assert outbox.stats()["dead_letters"] == 1

    outbox.enqueue("facts", {"id": "flapping"})
    outbox.enqueue("facts", {"id": "another-success"})
    assert worker.flush() == 2
    assert attempts[-2:] == ["flapping", "another-success"]
    assert worker.flush() == 0
    assert outbox.stats()["retry"] == 3


@pytest.mark.parametrize(
    "payload",
    [
        ["not an object"],
        {"a": {1: "integer key"}},
        {"a": [float("nan")]},
        {"a": [float("inf")]},
        {"a": "\ud800"},
        {"idempotency_key": "another"},
    ],
)
def test_outbox_accepts_only_lossless_objects(outbox, payload):
    with pytest.raises(ValueError):
        outbox.enqueue("pc", payload, idempotency_key="source")
    assert not outbox.records()


@pytest.mark.parametrize("quarantined", [False, True])
@pytest.mark.parametrize("changed", ['{"a":0}', '{"a":0,"a":1}', '{"a":true}'])
def test_restage_verifies_original_bytes_before_returning_id(outbox, changed, quarantined):
    job = outbox.enqueue("pc", {"a": 1}, idempotency_key="source")
    table = "outbox"
    if quarantined:
        outbox.mark_failed(job, "conflict", max_retries=1)
        table = "outbox_dead_letters"
    with outbox._connection as db:
        db.execute(f"UPDATE {table} SET payload_json = ? WHERE id = ?", (changed, job))
    with pytest.raises(ValueError, match="checksum"):
        outbox.enqueue("pc", {"a": 1}, idempotency_key="source")
    assert not outbox._connection.in_transaction
    if quarantined:
        with pytest.raises(ValueError, match="checksum"):
            outbox.requeue_dead_letter(job)
    else:
        assert outbox.claim(owner="worker") == []
    assert [item.id for item in outbox.dead_letters()] == [job]


@pytest.mark.parametrize("malformed", ["[]", '{"a":0,"a":1}', '{"a":1e999}', "null", "{}", "{"])
def test_keyed_row_missing_its_checksum_is_never_delivered(outbox, malformed):
    job = outbox.enqueue("pc", {"a": 1}, idempotency_key="source")
    with outbox._connection as db:
        db.execute(
            "UPDATE outbox SET payload_json = ?, payload_sha256 = NULL WHERE id = ?",
            (malformed, job),
        )
    assert outbox.claim(owner="worker") == []
    assert [item.id for item in outbox.dead_letters()] == [job]


def test_upgrade_claims_only_unambiguous_pre_checksum_rows(outbox):
    with outbox._connection as db:
        for n, text in enumerate(['{"a":1}', '{"a":2,"a":3}', "{"]):
            db.execute(
                "INSERT INTO outbox(id,target,payload_json,created_at) VALUES(?,?,?,?)",
                (str(n), "pc", text, 1.0),
            )
    [record] = outbox.claim(owner="worker")
    assert record.payload == {"a": 1}
    assert {r.id for r in outbox.dead_letters()} == {"1", "2"}


@pytest.mark.parametrize("late_error", [False, True])
def test_restarted_worker_with_same_name_fences_stale_commit(tmp_path, late_error):
    path = str(tmp_path / "queue")
    with closing(OutboxStore(path)) as first, closing(OutboxStore(path)) as second:
        job = first.enqueue("pc", {"value": 1})
        recovered = []

        def delayed(_payload):
            with second._connection as db:
                db.execute("UPDATE outbox SET lease_expires_at = 0 WHERE id = ?", (job,))
            recovered.extend(second.claim(owner="shared-name"))
            if late_error:
                raise ValueError("old attempt")
            return "old"

        worker = OutboxWorker(
            first, deliver=delayed, target="pc", owner_id="shared-name", max_retries=1
        )
        assert worker.flush() == 1
        assert [r.id for r in recovered] == [job]
        assert first.stats()["inflight"] == 1 and not first.dead_letters()
        second.mark_delivered(job, owner="shared-name", remote_revision="new")
        assert first.records()[0].remote_revision == "new"


@pytest.mark.parametrize("status", ["inflight", "delivered"])
def test_unowned_settlement_cannot_replace_a_lease_or_receipt(outbox, status):
    job = outbox.enqueue("pc", {"a": 1})
    outbox.claim(owner="new")
    if status == "delivered":
        outbox.mark_delivered(job, owner="new", remote_revision="verified")
    before = outbox.records()
    outbox.mark_delivered(job, remote_revision="stale")
    outbox.mark_failed(job, "stale", max_retries=1)
    assert outbox.records() == before
    assert not outbox.dead_letters()


@pytest.mark.parametrize("field", ["target", "idempotency_key", "entity_type", "entity_id"])
@pytest.mark.parametrize("bad", [1, False, "  "])
def test_reject_ambiguous_outbox_identity(outbox, field, bad):
    params = {"target": "pc", "payload": {"a": 1}, field: bad}
    with pytest.raises(ValueError):
        outbox.enqueue(**params)
    assert not outbox.records()


def test_unambiguous_record_replay_must_match_entity(outbox):
    kwargs = {"target": "pc", "payload": {"a": 1}, "idempotency_key": "source"}
    original = outbox.enqueue(**kwargs, entity_type="receipt", entity_id="a")
    with pytest.raises(ValueError, match="entity"):
        outbox.enqueue(**kwargs, entity_type="receipt", entity_id="b")
    with pytest.raises(ValueError, match="entity"):
        outbox.enqueue(**kwargs, entity_type="recording", entity_id="a")
    assert outbox.enqueue(**kwargs, entity_type="receipt", entity_id="a") == original


def test_target_worker_cannot_purge_receipts_owned_by_other_routes(tmp_path):
    with closing(OutboxStore(str(tmp_path / "queue"), delivered_retention_sec=0)) as store:
        ids = {k: store.enqueue(k, {"a": 1}, idempotency_key="same") for k in ("sql", "pc")}
        for key in ids.values():
            store.mark_delivered(key)
        OutboxWorker(store, MagicMock(), target="pc").flush()
        assert [row.id for row in store.records()] == [ids["sql"]]


def test_expired_quarantine_cannot_erase_a_fresh_claim(outbox):
    job = outbox.enqueue("sql", {"a": 1})
    outbox.claim(owner="old", lease_sec=-1)
    snapshot = outbox._connection.execute("SELECT * FROM outbox").fetchone()
    [current] = outbox.claim(owner="new")
    outbox._move_to_dead_letters(snapshot, retry_count=1, error="late")
    assert outbox.records() == [current] and not outbox.dead_letters()
    assert current.id == job


def test_concurrent_drains_cannot_mix_targets_or_confirm_another_batch(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    path = str(tmp_path / "queue")
    with closing(OutboxStore(path)) as store:
        routes = ("sql", "pc", "active_projection", "seekdb_http")
        entries = {
            (route, n): store.enqueue(route, {"route": route, "n": n}, idempotency_key=str(n))
            for n in range(25)
            for route in routes
        }
        ready = Barrier(8)

        def drain(route):
            delivered = []

            def send(payload):
                delivered.append((route, payload))
                return route

            with closing(OutboxStore(path)) as queue:
                queue.connect()
                worker = OutboxWorker(
                    queue, deliver=send, target=route, batch_size=4, owner_id="shared-name"
                )
                ready.wait(10)
                worker.flush()
            return delivered

        with ThreadPoolExecutor(max_workers=8) as pool:
            seen = [row for batch in pool.map(drain, routes * 2) for row in batch]
        assert len(seen) == len(entries)
        assert {(route, p["n"]) for route, p in seen} == entries.keys()
        assert all(p["route"] == route and p["idempotency_key"] == str(p["n"]) for route, p in seen)
        assert {r.id: r.remote_revision for r in store.records()} == {
            key: route for (route, _), key in entries.items()
        }


@pytest.mark.parametrize("first", ["facts", "runtime"])
def test_dedicated_facts_and_shared_runtime_cannot_adopt_each_other(outbox, first):
    def facts():
        outbox.bind_delivery("receipt", "a" * 64)

    def runtime():
        outbox.bind_route("active_projection", "same index")

    before, after = (facts, runtime) if first == "facts" else (runtime, facts)
    before()
    with pytest.raises(ValueError, match="dedicated"):
        after()


def test_shared_outbox_routes_are_independent_and_explicit(tmp_path):
    path = str(tmp_path / "queue")
    http, sql = "seekdb_http", "active_projection"
    with closing(OutboxStore(path)) as owner, closing(OutboxStore(path)) as stale:
        stale.connect()
        owner.bind_route(http, "http-site-a")
        owner.bind_route(sql, "sql-site-b")
        owner.enqueue(
            http, {"practice_id": "1"}, idempotency_key="praxis_event:1",
            entity_type="praxis_event", entity_id="1",
        )
        owner.enqueue(
            sql, {"id": "1"}, idempotency_key="memory:1:active_projection:" + "a" * 64,
            entity_type="memory", entity_id="1",
        )
        with pytest.raises(ValueError, match="destination"):
            stale.bind_route(sql, "sql-site-other")
        with pytest.raises(ValueError, match="destination"):
            stale.enqueue(sql, {"id": "2"})
        with pytest.raises(ValueError, match="destination"):
            stale.claim(owner="stale", target=sql)
        with pytest.raises(ValueError, match="route"):
            owner.claim(owner="all")
        with pytest.raises(ValueError, match="route"):
            stale.enqueue("other", {"id": "new"})
        stale.bind_route(http, "http-site-a")
        [job] = stale.claim(owner="http", target=http)
        assert job.target == http and owner.stats()["pending"] == 1
        owner.mark_delivered(job.id, owner="http")
        with pytest.raises(ValueError, match="route"):
            stale.purge_delivered(retention_sec=0)
        with pytest.raises(ValueError, match="destination"):
            owner.bind_route(http, "http-site-b")
        assert [r.target for r in owner.claim(owner="sql", target=sql)] == [sql]
        assert owner.stats()["delivered"] == 1
    assert b"http-site-a" not in Path(path).read_bytes()


@pytest.mark.parametrize("state", ["pending", "dead_letter", "delivered"])
def test_unidentified_runtime_queue_requires_deliberate_upgrade(outbox, state):
    target = "active_projection"
    job = outbox.enqueue(target, {"id": "memory"})
    if state == "dead_letter":
        outbox.mark_failed(job, max_retries=1)
    elif state == "delivered":
        outbox.mark_delivered(job)
    before = outbox.stats()
    with pytest.raises(ValueError, match="unbound"):
        outbox.bind_route(target, "new")
    assert outbox.stats()["total"] == before["total"]
    assert outbox.stats()["dead_letters"] == before["dead_letters"]
    assert outbox.stats()["delivered"] == before["delivered"]
