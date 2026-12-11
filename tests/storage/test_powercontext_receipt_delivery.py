from unittest.mock import Mock

import pytest

from rosclaw.memory.physical_receipt import SOURCE_TYPE, ReceiptLocator
from rosclaw.storage.outbox import OutboxStore
from rosclaw.storage.pc_receipt_delivery import PowerContextReceiptDelivery, bind_powercontext
from rosclaw.storage.receipt_facts import TARGET, flush_daemon_receipts


@pytest.fixture
def locator():
    return ReceiptLocator(
        body_id="body-a", action_id="action-a", evidence_domain="SHADOW", digest_sha256="a" * 64
    )


def record(locator, scope="pc-a"):
    return {
        "scope_id": scope,
        "source_type": SOURCE_TYPE,
        "source_id": locator.source_id,
        "content": {"payload": {"locator": locator.model_dump(mode="json")}},
        "position": 1,
    }


def test_lost_post_ack_recovers_by_exact_get_without_repeat_post(locator):
    request = Mock(side_effect=[(404, {}), OSError("lost ACK"), (200, record(locator))])
    delivery = PowerContextReceiptDelivery("pc-a", request)
    payload = locator.model_dump(mode="json")
    with pytest.raises(OSError, match="lost ACK"):
        delivery.deliver(payload)
    assert delivery.deliver(payload) == "1"
    assert [args.args[0] for args in request.call_args_list] == ["GET", "POST", "GET"]
    assert request.call_args.args[1].endswith(f"/{SOURCE_TYPE}/{locator.source_id}")


def test_different_scope_or_locator_cannot_acknowledge(locator):
    for report in (record(locator, "other"), record(locator) | {"content": {}}):
        request = Mock(return_value=(200, report))
        delivery = PowerContextReceiptDelivery("pc-a", request)
        with pytest.raises(ValueError, match="acknowledgement"):
            delivery.deliver(locator.model_dump(mode="json"))
        request.assert_called_once()


def test_destination_binding_persists_and_rejects_scope_remapping(tmp_path):
    queue = tmp_path / "queue.sqlite"
    sock = tmp_path / "pc.sock"
    bind_powercontext(queue, sock, "pc-a", "site-a")
    bind_powercontext(queue, sock, "pc-a", "site-a")
    for local, remote in (("site-a", "different"), ("site-b", "pc-a")):
        with pytest.raises(ValueError, match="another PowerContext destination"):
            bind_powercontext(queue, sock, remote, local)


def test_only_committed_facts_enqueue_a_source(tmp_path, locator):
    queue = OutboxStore(str(tmp_path / "outbox.sqlite"))
    pc_queue = OutboxStore(str(tmp_path / "powercontext.sqlite"))
    store = Mock()
    store.write_receipt_fact.side_effect = OSError("SQL offline")
    fact = {
        "scope_id": "site-a",
        "body_id": locator.body_id,
        "action_id": locator.action_id,
        "evidence_domain": str(locator.evidence_domain),
        "content_hash": locator.digest_sha256,
    }
    queue.enqueue(TARGET, fact, idempotency_key="id-a")
    flush_daemon_receipts(queue, store, powercontext=(pc_queue, "site-a"))
    assert queue.stats()["total"] == 1 and queue.stats()["retry"] == 1
    assert pc_queue.stats()["total"] == 0

    other_queue = OutboxStore(str(tmp_path / "other.sqlite"))
    store.write_receipt_fact.side_effect = None
    other_queue.enqueue(TARGET, fact, idempotency_key="id-a")
    flush_daemon_receipts(other_queue, store, powercontext=(pc_queue, "site-a"))
    assert other_queue.stats()["delivered"] == 1
    [job] = pc_queue.claim(owner="test")
    assert job.target == "powercontext_receipt_sources"
    assert job.payload == locator.model_dump(mode="json")
