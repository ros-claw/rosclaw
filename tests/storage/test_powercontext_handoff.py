"""A committed receipt must not disappear between the two delivery queues."""

import os
from contextlib import ExitStack, closing, nullcontext
from unittest.mock import Mock

import pytest

from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.daemon.receipt_feed import ReceiptFeedPublisher
from rosclaw.entrypoint import _dispatch
from rosclaw.storage import pc_receipt_delivery, receipt_facts
from rosclaw.storage.fact_delivery import destination_binding, lock_delivery
from rosclaw.storage.outbox import OutboxStore, OutboxWorker
from tests.storage.test_live_daemon_receipt_feed import append_receipt


@pytest.fixture
def follower(tmp_path, monkeypatch):
    path = tmp_path / "private" / "sql"
    feed = tmp_path / "feed"
    feed.mkdir()
    feed.chmod(0o750)
    socket = tmp_path / "pc.sock"
    store = Mock()
    starts = []
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://writer@localhost/lab")
    monkeypatch.setenv("ROSCLAW_POWERCONTEXT_TOKEN", "fixture")
    monkeypatch.setattr(pc_receipt_delivery, "open_powercontext", lambda *_: nullcontext(Mock()))
    monkeypatch.setattr(OutboxWorker, "start", lambda worker: starts.append(worker.owner_id))

    def drain(outbox, *, stage, writer, target, dsn, **kwargs):
        stage()
        if dsn is None:
            return 0
        OutboxWorker(outbox, writer(store), target=target, batch_size=1).flush()
        return int(outbox.stats()["total"] > 0)

    monkeypatch.setattr(receipt_facts, "drain_facts", drain)

    def follow(key=None, *, scope="pc-a", stage_only=False):
        if key:
            with (
                DaemonLedger(tmp_path / "private-ledger" / "db") as ledger,
                ReceiptFeedPublisher(ledger, feed, scope_id="site-a") as publisher,
            ):
                append_receipt(ledger, key)
                while publisher.publish_page():
                    pass
        args = [
            "db",
            "receipt-facts",
            "--feed",
            str(feed),
            "--feed-owner-uid",
            str(os.geteuid()),
            "--scope",
            "site-a",
            "--outbox",
            str(path),
            "--follow",
        ]
        if stage_only:
            args += ["--stage-only"]
        elif scope:
            args += ["--powercontext-socket", str(socket), "--powercontext-scope", scope]
        return _dispatch(args)

    return follow, path, path.with_suffix(".powercontext"), socket, starts, store


@pytest.mark.parametrize("loss", ["missing", "rollback", "replace", "swapped", "remap", "normal"])
def test_receipt_handoff_rejects_lost_or_unrelated_projection(follower, loss, capsys):
    follow, sql, pc, socket, starts, store = follower
    assert follow("one") == 0
    old = pc.read_bytes()
    assert follow("two") == 0
    with closing(OutboxStore(str(pc))) as queue:
        assert {job.entity_id for job in queue.records()} == {"one", "two"}
    if loss == "normal":
        assert follow() == 0
        assert len(starts) == 3
        assert store.write_receipt_fact.call_count == 2
        return
    binding = destination_binding(pc)
    scope = "pc-a"
    if loss == "missing":
        pc.unlink()
        binding.unlink()
        scope = None
    elif loss == "rollback":
        pc.write_bytes(old)
    elif loss == "replace":
        copy = pc.read_bytes()
        pc.rename(pc.with_suffix(".old"))
        pc.write_bytes(copy)
    elif loss == "swapped":
        pc.rename(pc.with_suffix(".old"))
        with closing(OutboxStore(str(pc))) as replacement:
            replacement.connect()
    else:
        binding.unlink()
        scope = "pc-b"
        pc_receipt_delivery.bind_powercontext(pc, socket, scope, "site-a")
    cursor = sql.with_suffix(".receipt-cursor")
    before = cursor.read_bytes()
    assert follow("three", scope=scope) == 1
    assert "PowerContext" in capsys.readouterr().err
    assert cursor.read_bytes() == before
    assert len(starts) == 2
    assert store.write_receipt_fact.call_count == 2


@pytest.mark.parametrize("cut", ["enqueue", "powercontext", "primary", "delivered"])
def test_interrupted_handoff_replays_the_original_locator_once(follower, monkeypatch, cut):
    follow, sql, pc, _, starts, store = follower
    assert follow("one") == 0
    original = OutboxStore.advance_checkpoint
    interrupted = []

    def publish(self, target, cursor, previous):
        original(self, target, cursor, previous)
        if target == pc_receipt_delivery.TARGET and (self.path, cut) in (
            (pc, "powercontext"),
            (sql, "primary"),
        ):
            interrupted.append(cut)
            raise OSError("lost handoff acknowledgement")

    def interrupt_after(method, path):
        def wrapper(self, *args, **kwargs):
            result = method(self, *args, **kwargs)
            if self.path == path:
                interrupted.append(cut)
                raise OSError("lost spool acknowledgement")
            return result

        return wrapper

    with monkeypatch.context() as patch:
        if cut == "enqueue":
            patch.setattr(OutboxStore, "enqueue", interrupt_after(OutboxStore.enqueue, pc))
        elif cut == "delivered":
            patch.setattr(
                OutboxStore, "mark_delivered", interrupt_after(OutboxStore.mark_delivered, sql)
            )
        else:
            patch.setattr(OutboxStore, "advance_checkpoint", publish)
        assert follow("two") == int(cut != "delivered")
        assert interrupted == [cut]
    with closing(OutboxStore(str(sql))) as primary, closing(OutboxStore(str(pc))) as secondary:
        primary.bind_delivery(receipt_facts.TARGET, destination_binding(sql).read_text())
        primary.wake_retries(receipt_facts.TARGET, {job.id for job in primary.records()})
        before = [(job.id, job.idempotency_key) for job in secondary.records()]
        assert len(before) == 2
    assert follow() == 0
    assert follow("three") == 0
    assert len(starts) == 4
    assert store.write_receipt_fact.call_count == (3 if cut == "delivered" else 4)
    with closing(OutboxStore(str(sql))) as primary, closing(OutboxStore(str(pc))) as secondary:
        assert primary.stats()["delivered"] == 3
        assert secondary.stats()["total"] == 3
        assert [(job.id, job.idempotency_key) for job in secondary.records()][1:] == before
        assert primary.checkpoint(pc_receipt_delivery.TARGET) == secondary.checkpoint(
            pc_receipt_delivery.TARGET
        )


def test_projection_cannot_be_another_live_followers_outbox(follower, capsys):
    follow, _, pc, _, starts, _ = follower
    assert follow("one") == 0
    with ExitStack() as resources:
        lock_delivery(pc, resources)
        assert follow("two") == 1
        assert "active delivery" in capsys.readouterr().err
        assert len(starts) == 1
    assert follow() == 0


def test_purging_delivered_sources_keeps_the_handoff(follower):
    follow, _, pc, _, starts, _ = follower
    assert follow("one") == 0
    with closing(OutboxStore(str(pc))) as queue:
        [job] = queue.records()
        target = pc_receipt_delivery.TARGET
        queue.bind_delivery(target, destination_binding(pc).read_text())
        queue.mark_delivered(job.id)
        assert queue.purge_delivered(retention_sec=0, target=target) == 1
    assert follow("two") == 0
    assert len(starts) == 2
    with closing(OutboxStore(str(pc))) as queue:
        [job] = queue.records()
        assert job.entity_id == "two"


def test_unattended_drain_cannot_bypass_a_paired_source(follower):
    follow, sql, pc, _, _, store = follower
    assert follow("one") == 0
    with closing(OutboxStore(str(sql))) as primary, closing(OutboxStore(str(pc))) as secondary:
        for projection in (None, (secondary, "site-a")):
            with pytest.raises(ValueError, match="PowerContext"):
                receipt_facts.flush_daemon_receipts(primary, store, powercontext=projection)
    assert store.write_receipt_fact.call_count == 1


def test_existing_sql_only_delivery_requires_fresh_feed_replay(follower, capsys):
    follow, sql, pc, _, starts, store = follower
    assert follow("one", scope=None) == 0
    # This cursor can be repaired from the database. Losing the file does not
    # authorize adding a new projection that would skip earlier receipts.
    sql.with_suffix(".receipt-cursor").unlink()
    assert follow("two") == 1
    assert "fresh" in capsys.readouterr().err
    assert not pc.exists()
    assert not starts and store.write_receipt_fact.call_count == 1


def test_reject_old_unpaired_queue_before_first_delivery(follower, capsys):
    follow, sql, pc, socket, starts, store = follower
    assert follow("one", scope=None) == 0
    with closing(OutboxStore(str(pc))) as secondary:
        secondary.connect()
    pc_receipt_delivery.bind_powercontext(pc, socket, "pc-a", "site-a")
    assert follow() == 1
    assert "fresh" in capsys.readouterr().err
    assert not starts and store.write_receipt_fact.call_count == 1


def offline_import(sql, tmp_path, scope="site-a"):
    database = tmp_path / "independent-history" / "db"
    with DaemonLedger(database) as ledger:
        append_receipt(ledger, "unrelated")
    return _dispatch(
        [
            "db",
            "receipt-facts",
            "--ledger",
            str(database),
            "--scope",
            scope,
            "--stage-only",
            "--outbox",
            str(sql),
        ]
    )


@pytest.mark.parametrize("quarantined", [False, True])
def test_unrelated_ledger_cannot_become_a_source_on_first_pair(
    follower, tmp_path, capsys, quarantined
):
    follow, sql, pc, _, starts, store = follower
    assert offline_import(sql, tmp_path) == 0
    with closing(OutboxStore(str(sql))) as queue:
        [job] = queue.pending()
        if quarantined:
            # An offline, unbound spool cannot be settled. Simulate a previous
            # attempt at the configured destination that was quarantined.
            from rosclaw.storage.fact_delivery import FactCursor

            FactCursor(queue, receipt_facts.TARGET, sql.with_suffix(".receipt-cursor")).destination(False)
            queue.mark_failed(job.id, "unavailable", max_retries=1)
    assert follow("one") == 1
    assert "fresh" in capsys.readouterr().err
    assert not pc.exists() and not starts and not store.write_receipt_fact.called
    with closing(OutboxStore(str(sql))) as queue:
        assert queue.stats()["dead_letters" if quarantined else "pending"] == 1
    assert not sql.with_suffix(".receipt-cursor").exists()


@pytest.mark.parametrize("scope", ["site-a", "different"])
def test_offline_ledger_cannot_inject_into_a_live_pair(follower, tmp_path, capsys, scope):
    follow, sql, pc, _, starts, store = follower
    assert follow("live") == 0
    assert offline_import(sql, tmp_path, scope) == 1
    assert "PowerContext" in capsys.readouterr().err
    assert follow("two") == 0
    assert len(starts) == store.write_receipt_fact.call_count == 2
    with closing(OutboxStore(str(pc))) as secondary:
        assert {row.entity_id for row in secondary.records()} == {"live", "two"}


@pytest.mark.parametrize("loss", ["replace", "rollback", "busy", "intact"])
def test_offline_feed_requires_the_original_queue_pair(follower, monkeypatch, capsys, loss):
    follow, sql, pc, _, starts, store = follower
    assert follow("one") == 0
    old = pc.read_bytes()
    assert follow("two") == 0
    cursor = sql.with_suffix(".receipt-cursor")
    before = cursor.read_bytes()
    with ExitStack() as resources:
        if loss == "replace":
            pc.rename(pc.with_suffix(".old"))
            pc.write_bytes(pc.with_suffix(".old").read_bytes())
        elif loss == "rollback":
            pc.write_bytes(old)
        elif loss == "busy":
            lock_delivery(pc, resources)
        with monkeypatch.context() as patch:
            patch.delenv("ROSCLAW_POWERCONTEXT_TOKEN")
            patch.delenv("ROSCLAW_SEEKDB_URL")
            result = follow("three", stage_only=True)
    assert len(starts) == store.write_receipt_fact.call_count == 2
    if loss == "intact":
        assert result == 0 and cursor.read_bytes() != before
        with closing(OutboxStore(str(sql))) as primary:
            assert [row.entity_id for row in primary.pending()] == ["three"]
        assert follow() == 0
        with closing(OutboxStore(str(pc))) as secondary:
            assert {row.entity_id for row in secondary.records()} == {"one", "two", "three"}
        return
    assert result == 1 and cursor.read_bytes() == before
    assert "failed" in capsys.readouterr().err
    with closing(OutboxStore(str(sql))) as primary:
        assert not primary.pending()


def test_uninitialized_pair_requires_online_scope_before_offline_staging(follower, capsys):
    follow, sql, _, _, starts, store = follower
    assert follow() == 0
    assert follow("one", stage_only=True) == 1
    assert "PowerContext" in capsys.readouterr().err
    assert not sql.with_suffix(".receipt-cursor").exists()
    assert len(starts) == 1 and not store.write_receipt_fact.called
    assert follow() == 0
    assert store.write_receipt_fact.call_count == 1
