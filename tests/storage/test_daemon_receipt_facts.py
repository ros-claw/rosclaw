"""Project only committed daemon receipts from an authenticated offline snapshot."""

from pathlib import Path

import pytest

from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.storage.receipt_facts import stage_daemon_receipts


class CollectFacts:
    def __init__(self):
        self.rows = {}

    def enqueue(self, target, row, *, idempotency_key, entity_type, entity_id):
        assert target == "daemon_receipt_facts"
        assert entity_type == "daemon_execution_receipt"
        assert entity_id == row["action_id"]
        assert self.rows.setdefault(idempotency_key, row) == row


def _history(path: Path, key_path: Path | None = None):
    with DaemonLedger(path, key_path=key_path) as ledger:
        ledger.append(
            "ACTION_SUBMITTED",
            entity_kind="ACTION",
            entity_id="action-1",
            payload={"permit": "private"},
        )
        terminal = ledger.append(
            "ACTION_TERMINAL",
            entity_kind="ACTION",
            entity_id="action-1",
            payload={
                "scheduler_state": "FINISHED",
                "receipt": {
                    "action_id": "action-1",
                    "body_id": "limo-fixture",
                    "mode": "SHADOW",
                    "evidence_domain": "SHADOW",
                },
            },
        )
    return terminal


def test_committed_fact_can_be_rescanned_after_a_lost_ack(tmp_path):
    database = tmp_path / "ledger" / "db"
    terminal = _history(database)
    outbox = CollectFacts()
    first = stage_daemon_receipts(database, scope_id="site-a", outbox=outbox, page_size=1)
    again = stage_daemon_receipts(database, scope_id="site-a", outbox=outbox, page_size=1)
    other = stage_daemon_receipts(database, scope_id="site-b", outbox=outbox)

    assert first == again
    assert first["last_sequence"] == other["last_sequence"] == terminal.sequence
    assert first["staged"] == 1
    assert len(outbox.rows) == 2
    assert {row["scope_id"] for row in outbox.rows.values()} == {"site-a", "site-b"}
    for row in outbox.rows.values():
        assert row["source_sequence"] == terminal.sequence
        assert row["body_id"] == "limo-fixture"
        assert row["receipt"] == terminal.payload["receipt"]
        assert "permit" not in row


def test_interrupted_outbox_enqueue_can_be_replayed_from_the_ledger(tmp_path):
    database = tmp_path / "ledger" / "db"
    _history(database)

    class LostACK(CollectFacts):
        def enqueue(self, *args, **kwargs):
            super().enqueue(*args, **kwargs)
            raise OSError("outbox acknowledgement lost")

    fault = LostACK()
    with pytest.raises(OSError, match="acknowledgement lost"):
        stage_daemon_receipts(database, scope_id="site-a", outbox=fault)
    outbox = CollectFacts()
    outbox.rows = fault.rows
    assert stage_daemon_receipts(database, scope_id="site-a", outbox=outbox)["staged"] == 1
    assert len(outbox.rows) == 1


def test_genesis_distinguishes_independent_ledgers_using_one_installed_key(tmp_path):
    shared = tmp_path / "keys" / "daemon.key"
    first = tmp_path / "first" / "ledger"
    second = tmp_path / "second" / "ledger"
    _history(first, shared)
    _history(second, shared)
    outbox = CollectFacts()
    a = stage_daemon_receipts(first, scope_id="site-a", key_path=shared, outbox=outbox)
    b = stage_daemon_receipts(second, scope_id="site-a", key_path=shared, outbox=outbox)
    assert a["source_id"] != b["source_id"]
    assert len(outbox.rows) == 2


def test_memory_exact_receipt_checks_provenance_and_scope(tmp_path):
    from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade

    database = tmp_path / "ledger" / "db"
    _history(database)
    outbox = CollectFacts()
    stage_daemon_receipts(database, scope_id="site-a", outbox=outbox)
    (row,) = outbox.rows.values()

    class History:
        def read_receipt_facts(self, filters):
            assert filters == {
                "scope_id": "site-a",
                "body_id": "limo-fixture",
                "action_id": "action-1",
                "evidence_domain": "SHADOW",
            }
            return [row]

    facade = build_retrieval_facade()
    query = {
        "trusted_scope_id": "site-a",
        "body_id": "limo-fixture",
        "action_id": "action-1",
        "evidence_domain": "SHADOW",
    }
    result = facade.retrieve_action_receipt(History(), **query)
    assert result["status"] == "FOUND"
    assert result["evidence"]["digest_sha256"] == row["content_hash"]
    assert result["value"]["mode"] == "SHADOW"

    row["receipt"]["mode"] = "REAL"
    assert facade.retrieve_action_receipt(History(), **query)["status"] == "FACT_INTEGRITY_ERROR"
    row["scope_id"] = "site-b"
    assert facade.retrieve_action_receipt(History(), **query)["status"] == "FACT_SCOPE_MISMATCH"
