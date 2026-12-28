"""A cursor cannot attest facts from a lost or older local delivery queue."""

import os
from contextlib import closing

import pytest

from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.daemon.receipt_feed import ReceiptFeedPublisher
from rosclaw.storage.outbox import OutboxStore
from rosclaw.storage.practice_recording_facts import stage_recording_feed
from rosclaw.storage.receipt_facts import stage_live_receipt_feed
from tests.storage.test_live_daemon_receipt_feed import append_receipt


@pytest.fixture(params=["receipt", "recording"])
def stream(tmp_path, request):
    path = tmp_path / "private" / "facts"
    path.parent.mkdir(mode=0o700)
    cursor = path.with_suffix(f".{request.param}-cursor")
    source = tmp_path / "input"
    if request.param == "recording":
        pytest.importorskip("mcap")
        from tests.storage.test_practice_recording_facts import _record

        def append(key):
            _record(source, practice_id=key)

        def collect(queue):
            return stage_recording_feed(source, path, queue, scope_id="lab")
    else:
        source.mkdir()
        source.chmod(0o750)

        def append(key):
            with (
                DaemonLedger(tmp_path / "private-ledger" / "db") as ledger,
                ReceiptFeedPublisher(ledger, source, scope_id="lab") as publisher,
            ):
                append_receipt(ledger, key)
                while publisher.publish_page():
                    pass

        def collect(queue):
            return stage_live_receipt_feed(
                source, owner_uid=os.geteuid(), scope_id="lab", outbox=queue, checkpoint=cursor
            )

    def stage():
        with closing(OutboxStore(str(path))) as queue:
            return collect(queue)

    return path, cursor, append, stage


@pytest.mark.parametrize("loss", ["replace", "rollback", "normal"])
def test_resume_never_skips_missing_pending_facts(stream, loss):
    path, cursor, append, stage = stream
    append("first")
    assert stage()["staged"] == 1
    backup = path.read_bytes()
    append("second")
    assert stage()["staged"] == 1
    saved = cursor.read_bytes()
    if loss == "replace":
        path.rename(path.with_suffix(".removed"))
        with closing(OutboxStore(str(path))) as replacement:
            replacement.connect()
    elif loss == "rollback":
        # Restore a valid earlier database into the same inode.
        path.write_bytes(backup)
    else:
        assert stage()["staged"] == 0
        with closing(OutboxStore(str(path))) as queue:
            assert queue.stats()["total"] == 2
        return
    with pytest.raises(ValueError, match="checkpoint|replaced"):
        stage()
    assert cursor.read_bytes() == saved


@pytest.mark.parametrize("cut", ["before_rename", "after_rename"])
def test_resume_recovers_interrupted_cursor_publish(stream, monkeypatch, cut):
    from rosclaw.storage import fact_delivery

    path, cursor, append, stage = stream
    append("one")
    assert stage()["staged"] == 1
    append("two")
    replace = fact_delivery.Path.replace
    faults = []

    def interrupt(self, target):
        if target != cursor:
            return replace(self, target)
        faults.append(cut)
        if cut == "after_rename":
            replace(self, target)
        raise OSError("cursor write interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(fact_delivery.Path, "replace", interrupt)
        with pytest.raises(OSError, match="cursor write interrupted"):
            stage()
    assert faults == [cut]
    assert stage()["staged"] in (0, 1)
    assert stage()["staged"] == 0
    with closing(OutboxStore(str(path))) as queue:
        assert queue.stats()["total"] == 2


def test_checkpoint_cannot_silently_rebind_after_losing_destination(stream, monkeypatch, capsys):
    from rosclaw.entrypoint import _dispatch
    from rosclaw.storage.fact_delivery import bind_sql_destination, destination_binding

    path, cursor, append, stage = stream
    url = "seekdb://writer@localhost/original"
    bind_sql_destination(path, url)
    append("one")
    assert stage()["staged"] == 1
    before = cursor.read_bytes()
    destination_binding(path).unlink()
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://writer@localhost/different")
    command = "receipt-facts" if cursor.name.endswith("receipt-cursor") else "practice-recordings"
    assert _dispatch(["db", command, "--outbox", str(path)]) == 1
    assert "destination is incomplete" in capsys.readouterr().err
    assert not destination_binding(path).exists()
    assert cursor.read_bytes() == before
    with closing(OutboxStore(str(path))) as queue:
        assert queue.stats()["pending"] == 1


def test_cursor_does_not_accept_a_different_or_unbound_document(stream):
    import json
    import sqlite3

    path, cursor, append, stage = stream
    append("one")
    stage()
    original = cursor.read_bytes()
    cursor.write_text(json.dumps({**json.loads(original), "destination": None, "queue": [1, 1]}))
    with pytest.raises(ValueError, match="checkpoint"):
        stage()
    cursor.write_bytes(original)
    # A pre-upgrade spool has facts but no durable marker. Never bless its position.
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TABLE outbox_checkpoint")
    with pytest.raises(ValueError, match="unbound checkpoint"):
        stage()
    assert cursor.read_bytes() == original
    with closing(OutboxStore(str(path))) as queue:
        assert queue.stats()["pending"] == 1


def test_interrupted_initial_publish_restores_the_exact_position(stream, monkeypatch):
    from rosclaw.storage import fact_delivery

    path, cursor, append, stage = stream
    append("one")

    def cut(*args):
        raise OSError("before first rename")

    with monkeypatch.context() as patch:
        patch.setattr(fact_delivery, "save_cursor", cut)
        with pytest.raises(OSError, match="before first rename"):
            stage()
    assert not cursor.exists()
    assert stage()["staged"] == 0
    assert cursor.is_file()
    with closing(OutboxStore(str(path))) as queue:
        assert queue.stats()["pending"] == 1


def test_interrupted_offline_to_online_binding_never_changes_the_target(stream, monkeypatch):
    from rosclaw.storage import fact_delivery
    from rosclaw.storage.practice_recording_facts import TARGET as RECORDING_TARGET
    from rosclaw.storage.receipt_facts import TARGET as RECEIPT_TARGET

    path, cursor, append, stage = stream
    target = RECEIPT_TARGET if cursor.name.endswith("receipt-cursor") else RECORDING_TARGET
    append("one")
    stage()
    original = cursor.read_bytes()
    url = "seekdb://writer@localhost/original"
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", url)

    def cut(*args):
        raise OSError("offline binding interrupted")

    with closing(OutboxStore(str(path))) as queue:
        with monkeypatch.context() as patch:
            patch.setattr(fact_delivery, "save_cursor", cut)
            with pytest.raises(OSError, match="offline binding interrupted"):
                fact_delivery.FactCursor(queue, target, cursor).destination(False)
        assert cursor.read_bytes() == original
        monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://writer@localhost/different")
        with pytest.raises(ValueError, match="another SeekDB"):
            fact_delivery.FactCursor(queue, target, cursor).destination(False)
        assert cursor.read_bytes() != original
        monkeypatch.setenv("ROSCLAW_SEEKDB_URL", url)
        assert fact_delivery.FactCursor(queue, target, cursor).destination(False) == url
        assert queue.stats()["pending"] == 1


@pytest.mark.parametrize("command", ["receipt-facts", "practice-recordings"])
def test_import_without_cursor_cannot_be_rebound(tmp_path, monkeypatch, capsys, command):
    from rosclaw.entrypoint import _dispatch
    from rosclaw.storage.fact_delivery import destination_binding

    path = tmp_path / "private" / "outbox"
    path.parent.mkdir(mode=0o700)
    with closing(OutboxStore(str(path))) as queue:
        queue.connect()
    args = ["db", command, "--outbox", str(path)]
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://writer@localhost/original")
    assert _dispatch(args) == 0
    destination_binding(path).unlink()
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://writer@localhost/different")
    assert _dispatch(args) == 1
    assert "destination is incomplete" in capsys.readouterr().err
    assert not destination_binding(path).exists()


@pytest.mark.parametrize("command", ["receipt-facts", "practice-recordings"])
def test_different_follower_cannot_claim_a_dedicated_queue(tmp_path, monkeypatch, capsys, command):
    from rosclaw.entrypoint import _dispatch

    path = tmp_path / "queue"
    with closing(OutboxStore(str(path))) as queue:
        queue.connect()
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://writer@localhost/original")
    other = "practice-recordings" if command == "receipt-facts" else "receipt-facts"
    assert _dispatch(["db", command, "--outbox", str(path)]) == 0
    assert _dispatch(["db", other, "--outbox", str(path)]) == 1
    assert "dedicated" in capsys.readouterr().err


@pytest.mark.parametrize("quarantined", [False, True])
def test_claim_checks_old_rows_and_quarantine_before_creating_a_binding(
    tmp_path, monkeypatch, capsys, quarantined
):
    from rosclaw.entrypoint import _dispatch
    from rosclaw.storage.fact_delivery import destination_binding
    from rosclaw.storage.receipt_facts import TARGET

    path = tmp_path / "queue"
    with closing(OutboxStore(str(path))) as queue:
        row = queue.enqueue(TARGET, {"id": "prior"})
        if quarantined:
            queue.mark_failed(row, "bad record", max_retries=1)
            assert queue.stats()["dead_letters"] == 1
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://writer@localhost/robot")
    assert _dispatch(["db", "practice-recordings", "--outbox", str(path)]) == 1
    assert "dedicated" in capsys.readouterr().err
    assert not destination_binding(path).exists()


def test_offline_claim_allows_first_destination_and_credential_rotation(tmp_path, monkeypatch):
    from rosclaw.storage.fact_delivery import FactCursor, destination_binding
    from rosclaw.storage.receipt_facts import TARGET

    path = tmp_path / "queue"
    cursor = tmp_path / "queue.receipt-cursor"
    with closing(OutboxStore(str(path))) as queue:
        assert FactCursor(queue, TARGET, cursor).destination(True) is None
        assert not destination_binding(path).exists()
    for writer in ("first", "second"):
        url = f"seekdb://{writer}@localhost/robot"
        monkeypatch.setenv("ROSCLAW_SEEKDB_URL", url)
        with closing(OutboxStore(str(path))) as queue:
            assert FactCursor(queue, TARGET, cursor).destination(False) == url
    assert not cursor.exists()


@pytest.mark.parametrize("other", ["seekdb_http", "active_projection", "practice_recording_facts"])
def test_dedicated_queue_rejects_mixed_writes_after_binding(tmp_path, other):
    from rosclaw.storage.receipt_facts import TARGET

    path = str(tmp_path / "queue")
    with closing(OutboxStore(path)) as owner, closing(OutboxStore(path)) as stale:
        stale.connect()
        owner.bind_delivery(TARGET, "a" * 64)
        for queue in (owner, stale):
            with pytest.raises(ValueError, match="dedicated"):
                queue.enqueue(other, {"id": "misrouted"})
        assert owner.records() == []


@pytest.mark.parametrize("target", [None, "seekdb_http", "daemon_receipt_facts"])
def test_unbound_consumer_cannot_claim_another_destinations_facts(tmp_path, target):
    from rosclaw.storage.receipt_facts import TARGET

    path = str(tmp_path / "queue")
    with closing(OutboxStore(path)) as owner, closing(OutboxStore(path)) as consumer:
        consumer.connect()
        owner.bind_delivery(TARGET, "a" * 64)
        job = owner.enqueue(TARGET, {"id": "first"}, idempotency_key="first")
        with pytest.raises(ValueError, match="dedicated|destination"):
            consumer.claim(owner="unbound", target=target)
        with pytest.raises(ValueError, match="destination"):
            consumer.bind_delivery(TARGET, "b" * 64)
        assert owner.records()[0].status == "pending"
        consumer.bind_delivery(TARGET, "a" * 64)
        [claimed] = consumer.claim(owner="bound", target=TARGET)
        assert claimed.id == job


def test_dedicated_offline_spool_cannot_deliver_until_bound(tmp_path):
    from rosclaw.storage.receipt_facts import TARGET

    path = str(tmp_path / "queue")
    with closing(OutboxStore(path)) as staging, closing(OutboxStore(path)) as follower:
        staging.bind_delivery(TARGET, None)
        job = staging.enqueue(TARGET, {"id": "first"}, idempotency_key="first")
        with pytest.raises(ValueError, match="destination"):
            staging.claim(owner="too-early", target=TARGET)
        follower.bind_delivery(TARGET, "a" * 64)
        with pytest.raises(ValueError, match="destination"):
            staging.claim(owner="stale", target=TARGET)
        with pytest.raises(ValueError, match="destination"):
            staging.enqueue(TARGET, {"id": "other"})
        assert [r.id for r in follower.claim(owner="bound", target=TARGET)] == [job]


@pytest.mark.parametrize("kind", ["receipt", "recording"])
@pytest.mark.parametrize("mutation", ["unknown", "wrong", "missing"])
def test_wrong_queue_identity_never_reaches_sql_or_handoff(tmp_path, kind, mutation):
    from unittest.mock import Mock

    from rosclaw.storage import practice_recording_facts as recording
    from rosclaw.storage import receipt_facts as receipt
    from rosclaw.storage.fact_delivery import fact_retry_limit
    from rosclaw.storage.outbox import OutboxWorker

    target = receipt.TARGET if kind == "receipt" else recording.TARGET
    store = Mock()
    with closing(OutboxStore(str(tmp_path / "queue"))) as queue:
        fact = {} if mutation == "missing" else {"id": "a"}
        key = None if mutation == "unknown" else "b"
        job = queue.enqueue(target, fact, idempotency_key=key)
        writer = (receipt._ReceiptFactWriter(store, None) if kind == "receipt"
                  else recording._RecordingWriter(store))
        OutboxWorker(queue, writer, target=target, retry_limit=fact_retry_limit).flush()
        assert not store.mock_calls
        assert [row.id for row in queue.dead_letters()] == [job]
        assert queue.stats()["delivered"] == 0


def test_binding_cannot_steal_a_live_lease_and_unbound_handles_cannot_settle(tmp_path):
    from rosclaw.storage.receipt_facts import TARGET

    path = str(tmp_path / "queue")
    with closing(OutboxStore(path)) as owner, closing(OutboxStore(path)) as consumer:
        job = consumer.enqueue(TARGET, {"id": "ready"}, idempotency_key="ready")
        consumer.claim(owner="in-progress", target=TARGET)
        with pytest.raises(ValueError, match="lease"):
            owner.bind_delivery(TARGET, "a" * 64)
        consumer.mark_delivered(job, owner="in-progress")
        owner.bind_delivery(TARGET, "a" * 64)
        other = owner.enqueue(TARGET, {"id": "new"}, idempotency_key="new")
        for settle in (consumer.mark_delivered, consumer.mark_failed):
            with pytest.raises(ValueError, match="destination"):
                settle(other)
        with pytest.raises(ValueError, match="dedicated|destination"):
            consumer.purge_delivered(retention_sec=0)
        assert {r.id: r.status for r in owner.records()} == {job: "delivered", other: "pending"}


@pytest.mark.parametrize("corruption", ["duplicate", "float_identity", "oversized", "field"])
def test_ambiguous_durable_cursor_cannot_resume_or_skip(stream, corruption):
    import json
    import sqlite3

    path, cursor, append, stage = stream
    append("first")
    stage()
    checkpoint = json.loads(cursor.read_text())
    if corruption == "float_identity":
        checkpoint["queue"][0] = float(checkpoint["queue"][0])
    if corruption == "field":
        checkpoint["foreign_scope"] = "other"
    raw = json.dumps(checkpoint, sort_keys=True)
    if corruption == "duplicate":
        raw = '{"destination":"different",' + raw[1:]
    elif corruption == "oversized":
        raw += " " * 2048
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE outbox_checkpoint SET cursor=?", (raw,))
    if corruption == "oversized":
        cursor.unlink()
    else:
        cursor.write_text(raw)
    append("second")
    with pytest.raises(ValueError, match="checkpoint"):
        stage()
    with closing(OutboxStore(str(path))) as queue:
        assert queue.stats()["pending"] == 1
    if corruption == "oversized":
        assert not cursor.exists()
    else:
        assert cursor.read_text() == raw
