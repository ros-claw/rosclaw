from __future__ import annotations

import json
import os
from dataclasses import replace

import pytest

from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.daemon.receipt_feed import ReceiptFeedPublisher, project_event
from rosclaw.storage.outbox import OutboxStore
from rosclaw.storage.receipt_facts import stage_live_receipt_feed


@pytest.fixture
def feed(tmp_path):
    path = tmp_path / "feed"
    path.mkdir(mode=0o750)
    path.chmod(0o750)  # The daemon requires this exact mode even under umask 077.
    return path


def append_receipt(ledger, action_id):
    return ledger.append(
        "ACTION_TERMINAL",
        entity_kind="ACTION",
        entity_id=action_id,
        payload={
            "receipt": {
                "action_id": action_id,
                "body_id": "robot-a",
                "capability_id": "fake.motion",
                "body_snapshot_hash": "a" * 64,
                "mode": "SHADOW",
                "evidence_domain": "SHADOW",
                "final_state": "COMPLETED",
                "evidence_level": "TASK_VERIFIED",
                "verified": True,
                "dispatch_result": {"accepted": True, "password": "private-transport"},
                "verification_result": {"success": True, "private": "private-driver"},
                "authorization_decision": {"token": "private-permit"},
                "artifacts": ["file:///private-path"],
                "errors": [{"message": "private-report"}],
                "usable_for_real_execution": True,
            }
        },
    )


def stage(feed, outbox, checkpoint, scope="site-a"):
    return stage_live_receipt_feed(
        feed,
        owner_uid=os.geteuid(),
        scope_id=scope,
        outbox=outbox,
        checkpoint=checkpoint,
    )


def test_live_receipts_are_filtered_and_checkpointed_across_restart(tmp_path, feed):
    checkpoint = tmp_path / "queue" / "checkpoint"
    checkpoint.parent.mkdir(mode=0o700)
    outbox = OutboxStore(str(checkpoint.parent / "outbox.db"))
    with DaemonLedger(tmp_path / "private" / "ledger") as ledger:
        ledger.append(
            "PERMIT_GRANTED",
            entity_kind="PERMIT",
            entity_id="held",
            payload={"token": "never-exported"},
        )
        first = append_receipt(ledger, "first")
        with ReceiptFeedPublisher(ledger, feed, scope_id="site-a") as publisher:
            assert publisher.publish_page()
            assert not publisher.publish_page()
            one = stage(feed, outbox, checkpoint)
            assert one["last_sequence"] == first.sequence
            assert one["staged"] == 1
        newer = append_receipt(ledger, "second")
        with ReceiptFeedPublisher(ledger, feed, scope_id="site-a") as publisher:
            while publisher.publish_page():
                pass
    two = stage(feed, outbox, checkpoint)
    assert two["last_sequence"] == newer.sequence
    assert two["staged"] == stage(feed, outbox, checkpoint)["staged"] + 1
    records = outbox.claim(owner="fixture")
    assert {record.payload["action_id"] for record in records} == {"first", "second"}
    assert records[0].payload["receipt"]["usable_for_real_execution"] is False
    assert records[0].payload["receipt"]["dispatch_result"] == {"accepted": True}
    assert records[0].payload["receipt"]["verification_result"] == {"success": True}
    assert records[0].payload["receipt"]["evidence_domain"] == "SHADOW"
    serialized = json.dumps([record.payload for record in records])
    assert "private-" not in serialized and "never-exported" not in serialized
    assert "private-" not in "".join(page.read_text() for page in feed.glob("*.json"))
    outbox.close()


def test_legacy_page_hash_is_stable_and_new_faults_require_an_attested_primary_code(tmp_path):
    from rosclaw.contracts.receipt_fault import primary_fault

    with DaemonLedger(tmp_path / "private" / "ledger") as ledger:
        event = append_receipt(ledger, "legacy")
    original = project_event(event)
    code = "DRIVER_ACK_TIMEOUT"
    raw = dict(event.payload["receipt"], errors=[{"code": code, "message": "never-exported"}])
    # Old terminal events had no public fault decision. Field injection in
    # the raw receipt and newly recognized private errors cannot change them.
    legacy = replace(event, payload={"receipt": dict(raw, fault_code=code)})
    assert project_event(legacy) == original
    tagged = replace(event, payload={"receipt": raw, "fault_code": code})
    assert project_event(tagged)["receipt"] == {**original["receipt"], "fault_code": code}
    for value in ("PRIVATE_FAULT", "DAEMON_ACTION_FAILED", None, [], {"code": code}):
        with pytest.raises(ValueError):
            project_event(replace(event, payload={"receipt": raw, "fault_code": value}))
    assert primary_fault([{"code": "PRIVATE_FAULT"}, {"code": code}]) is None
    assert primary_fault([{"code": [code]}]) is None


def test_lost_enqueue_ack_replays_same_fact_and_scope_mismatch_does_not_advance(
    tmp_path, feed, monkeypatch
):
    checkpoint = tmp_path / "queue" / "checkpoint"
    checkpoint.parent.mkdir(mode=0o700)
    queue = OutboxStore(str(checkpoint.parent / "outbox.db"))

    enqueue = queue.enqueue

    def lose_ack(*args, **kwargs):
        enqueue(*args, **kwargs)
        raise OSError("lost enqueue acknowledgement")

    with DaemonLedger(tmp_path / "private" / "ledger") as ledger:
        append_receipt(ledger, "first")
        with ReceiptFeedPublisher(ledger, feed, scope_id="site-a") as publisher:
            assert publisher.publish_page()
    with pytest.raises(ValueError, match="scope"):
        stage(feed, queue, checkpoint, scope="site-b")
    with monkeypatch.context() as patch, pytest.raises(OSError, match="lost enqueue"):
        patch.setattr(queue, "enqueue", lose_ack)
        stage(feed, queue, checkpoint)
    assert not checkpoint.exists()
    assert stage(feed, queue, checkpoint)["staged"] == 1
    assert len(queue.claim(owner="fixture")) == 1
    queue.close()


def test_cannot_export_into_a_reader_writable_or_linked_directory(tmp_path, feed):
    with DaemonLedger(tmp_path / "private" / "ledger") as ledger:
        feed.chmod(0o770)
        with (
            pytest.raises(ValueError, match="directory"),
            ReceiptFeedPublisher(ledger, feed, scope_id="site-a"),
        ):
            pass
        feed.chmod(0o750)
        link = tmp_path / "alias"
        link.symlink_to(feed, target_is_directory=True)
        with (
            pytest.raises((ValueError, OSError)),
            ReceiptFeedPublisher(ledger, link, scope_id="site-a"),
        ):
            pass


def test_changed_checkpoint_page_blocks_further_ingestion(tmp_path, feed):
    checkpoint = tmp_path / "queue" / "checkpoint"
    checkpoint.parent.mkdir(mode=0o700)
    queue = OutboxStore(str(checkpoint.parent / "outbox.db"))
    with (
        DaemonLedger(tmp_path / "private" / "ledger") as ledger,
        ReceiptFeedPublisher(ledger, feed, scope_id="site-a") as publisher,
    ):
        append_receipt(ledger, "first")
        assert publisher.publish_page()
        assert stage(feed, queue, checkpoint)["staged"] == 1
        append_receipt(ledger, "second")
        assert publisher.publish_page()
    first, second = sorted(feed.glob("*.json"))
    assert second.exists()
    timestamp = "2026-12-11T11:41:00.123456Z"
    page = json.loads(first.read_text())
    page["receipts"][0]["recorded_at"] = timestamp
    page.pop("sha256")
    import hashlib

    page["sha256"] = hashlib.sha256(
        json.dumps(page, sort_keys=True, separators=(",", ":")).encode(),
    ).hexdigest()
    first.write_text(json.dumps(page))
    with pytest.raises(ValueError, match="checkpoint receipt page"):
        stage(feed, queue, checkpoint)
    assert len(queue.claim(owner="fixture")) == 1
    queue.close()


@pytest.mark.parametrize(
    "fault", ["duplicate-scope", "duplicate-verified", "numeric-false", "verified-zero", "bad-date"]
)
def test_invalid_feed_page_is_atomic_and_repairable(tmp_path, feed, fault):
    from rosclaw.contracts.common import fact_digest, fact_json

    checkpoint = tmp_path / "queue" / "checkpoint"
    checkpoint.parent.mkdir(mode=0o700)
    queue = OutboxStore(str(checkpoint.parent / "outbox.db"))
    with (
        DaemonLedger(tmp_path / "private" / "ledger") as ledger,
        ReceiptFeedPublisher(ledger, feed, scope_id="site-a") as publisher,
    ):
        append_receipt(ledger, "control")
        append_receipt(ledger, "target")
        assert publisher.publish_page()
    (path,) = feed.glob("*.json")
    original = path.read_bytes()
    page = json.loads(original)
    del page["sha256"]
    record = page["receipts"][-1]
    if fault == "numeric-false":
        record["receipt"]["usable_for_real_execution"] = 0
    elif fault == "verified-zero":
        record["receipt"]["verified"] = 0
    elif fault == "bad-date":
        record["recorded_at"] = "2026-02-30T12:00:00Z"
    # Recompute the digest so this exercises the document contract itself.
    page["sha256"] = fact_digest(page)
    raw = fact_json(page)
    if fault == "duplicate-scope":
        raw = raw.replace('"scope_id":', '"scope_id":"other","scope_id":', 1)
    elif fault == "duplicate-verified":
        raw = raw.replace('"verified":', '"verified":false,"verified":', 1)
    path.write_text(raw)
    try:
        with pytest.raises(ValueError):
            stage(feed, queue, checkpoint)
        assert not checkpoint.exists()
        assert not queue.claim(owner="fixture")
        path.write_bytes(original)
        assert stage(feed, queue, checkpoint)["staged"] == 2
        assert stage(feed, queue, checkpoint)["staged"] == 0
        assert {row.payload["action_id"] for row in queue.claim(owner="fixture")} == {
            "target", "control"
        }
    finally:
        queue.close()


def test_background_publisher_stop_does_not_wait_for_export_filesystem(tmp_path, feed, monkeypatch):
    import threading
    import time

    entered = threading.Event()
    unblock = threading.Event()
    returned = threading.Event()
    with DaemonLedger(tmp_path / "private" / "ledger") as ledger:
        publisher = ReceiptFeedPublisher(ledger, feed, scope_id="site-a")
        original = publisher.publish_page

        def blocked():
            entered.set()
            try:
                assert unblock.wait(4)
                return original()
            finally:
                returned.set()

        monkeypatch.setattr(publisher, "publish_page", blocked)
        try:
            with publisher:
                publisher.start()
                assert entered.wait(1)
                started = time.monotonic()
            assert time.monotonic() - started < 0.2
            assert not returned.is_set()
        finally:
            unblock.set()
        assert returned.wait(2)


def test_offline_recovery_reuses_the_live_identity_and_public_projection(tmp_path, feed):
    from rosclaw.storage.receipt_facts import stage_daemon_receipts

    database = tmp_path / "private" / "ledger"
    with DaemonLedger(database) as ledger:
        append_receipt(ledger, "same-action")
        with ReceiptFeedPublisher(ledger, feed, scope_id="site-a") as publisher:
            assert publisher.publish_page()

    work = tmp_path / "queue"
    work.mkdir(mode=0o700)
    queue = OutboxStore(str(work / "events.db"))
    try:
        live = stage(feed, queue, work / "cursor")
        offline = stage_daemon_receipts(database, scope_id="site-a", outbox=queue)
        assert offline["source_id"] == live["source_id"]
        (row,) = queue.claim(owner="observer")
        assert row.payload["action_id"] == "same-action"
        assert "private-" not in json.dumps(row.payload)
        assert row.payload["receipt"]["usable_for_real_execution"] is False
    finally:
        queue.close()


def test_committed_digest_requires_same_json_types_as_terminal_record(tmp_path):
    from rosclaw.daemon.receipt_feed import committed_fact_digest

    with DaemonLedger(tmp_path / "private" / "ledger") as ledger:
        receipt = append_receipt(ledger, "original").payload["receipt"]
        assert committed_fact_digest(ledger, "site-a", "original", receipt)
        for alternate in (
            dict(receipt, verified=1),
            dict(receipt, dispatch_result={**receipt["dispatch_result"], "accepted": 1.0}),
        ):
            with pytest.raises(ValueError, match="differs"):
                committed_fact_digest(ledger, "site-a", "original", alternate)
