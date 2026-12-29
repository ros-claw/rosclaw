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


@pytest.mark.parametrize(
    "live_body, live_revision, historical_domain, expected",
    [
        ("limo-fixture", "body-old", "SHADOW", "MATCH"),
        ("limo-fixture", "body-current", "SHADOW", "BODY_REVISION_MISMATCH"),
        ("limo-fixture", "body-old", "SIMULATION", "DOMAIN_MISMATCH"),
        ("other-limo", "body-old", "SHADOW", "BODY_MISMATCH"),
        ("limo-fixture", "", "SHADOW", "REVISION_UNKNOWN"),
    ],
)
def test_body_expert_compares_historical_receipt_to_fresh_state(
    tmp_path, live_body, live_revision, historical_domain, expected
):
    from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade

    database = tmp_path / "state" / "ledger.sqlite3"
    with DaemonLedger(database) as ledger:
        ledger.append(
            "ACTION_TERMINAL",
            entity_kind="ACTION",
            entity_id="compare-action",
            payload={"receipt": {
                "action_id": "compare-action",
                "body_id": "limo-fixture",
                "body_snapshot_hash": "body-old",
                "evidence_domain": historical_domain,
                "usable_for_real_execution": True,
            }},
        )
    outbox = CollectFacts()
    stage_daemon_receipts(database, scope_id="scope-a", outbox=outbox)

    class HistoricalStore:
        def read_receipt_facts(self, filters):
            return [
                row for row in outbox.rows.values()
                if all(row.get(key) == value for key, value in filters.items())
            ]

    report = build_retrieval_facade().compare_body_history(
        HistoricalStore(),
        trusted_scope_id="scope-a",
        body_id="limo-fixture",
        action_id="compare-action",
        evidence_domain=historical_domain,
        live_body_state={"body_id": live_body, "body_snapshot_hash": live_revision,
                         "evidence_domain": "SHADOW", "observation_state": "live",
                         "source": "sensor:fixture", "is_stale": False, "age_ms": 0,
                         "binding_current": True},
    )
    assert report["status"] == "FOUND"
    assert report["compatibility"] == expected
    if expected in {"BODY_MISMATCH", "DOMAIN_MISMATCH"}:
        assert report["current_body_state"] is None
    else:
        assert report["current_body_state"]["body_snapshot_hash"] == live_revision
    assert report["historical_body_state"]["body_snapshot_hash"] == "body-old"
    assert report["historical_body_state"]["usable_for_real_execution"] is False


def test_body_comparison_cli_leaves_live_ros_observation_domain_unknown(monkeypatch, capsys):
    import json

    from rosclaw.daemon.client import DaemonClient
    from rosclaw.daemon.receipt_feed import receipt_fact
    from rosclaw.entrypoint import _dispatch
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "site-a")
    monkeypatch.setenv("ROSCLAW_MEMORY_SEEKDB_URL", "seekdb://reader@fixture/rosclaw")
    row = receipt_fact(
        "site-a", "a" * 64, 1, "2026-12-10T00:00:00Z",
        {
            "body_id": "limo-fixture", "action_id": "history-1",
            "body_snapshot_hash": "revision-1", "evidence_domain": "HARDWARE",
        },
    )
    monkeypatch.setattr(SeekDBSQLStore, "read_receipt_facts", lambda *_: [row])
    monkeypatch.setattr(
        DaemonClient, "get_capability_inventory",
        lambda _: {
            "inventory_owner": "rosclawd",
            "daemon_instance_id": "daemon_fixture",
            "body": {"configured": True, "instance_id": "limo-fixture",
                     "body_snapshot_hash": "revision-1"},
            "observation": {"state": "live", "source": "ros:simulation"},
        },
    )
    monkeypatch.setattr("sys.argv", [
        "rosclaw", "memory", "action-receipt", "history-1", "--body", "limo-fixture",
        "--domain", "HARDWARE", "--compare-current-body",
    ])
    assert _dispatch([
        "memory", "action-receipt", "history-1", "--body", "limo-fixture",
        "--domain", "HARDWARE", "--compare-current-body",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["compatibility"] == "DOMAIN_UNKNOWN"
    assert report["current_body_state"]["evidence_domain"] is None
    assert report["historical_body_state"]["evidence_domain"] == "HARDWARE"


def test_offline_import_does_not_copy_private_fields_from_older_receipts(tmp_path):
    database = tmp_path / "private" / "ledger"
    with DaemonLedger(database) as ledger:
        ledger.append(
            "ACTION_TERMINAL",
            entity_kind="ACTION",
            entity_id="legacy",
            payload={"receipt": {
                "action_id": "legacy", "body_id": "a", "evidence_domain": "SHADOW",
                "errors": [{"message": "private-message"}],
                "authorization_decision": {"permit": "private-approval"},
                "usable_for_real_execution": True,
            }},
        )
    queue = CollectFacts()
    stage_daemon_receipts(database, scope_id="site-a", outbox=queue)
    (fact,) = queue.rows.values()
    assert fact["receipt"] == {"action_id": "legacy", "body_id": "a", "evidence_domain": "SHADOW"}


def test_offline_import_never_downgrades_a_malformed_versioned_receipt(tmp_path):
    database = tmp_path / "private" / "ledger"
    with DaemonLedger(database) as ledger:
        ledger.append(
            "ACTION_TERMINAL",
            entity_kind="ACTION",
            entity_id="bad",
            payload={"receipt": {
                "schema_version": "rosclaw.receipt.v1", "action_id": "bad",
                "body_id": "a", "mode": "SHADOW", "evidence_domain": "HARDWARE",
            }},
        )
    queue = CollectFacts()
    with pytest.raises(ValueError):
        stage_daemon_receipts(database, scope_id="site-a", outbox=queue)
    assert not queue.rows


def test_pool_contention_never_quarantines_a_committed_receipt(tmp_path, monkeypatch):
    import time
    from contextlib import closing
    from unittest.mock import MagicMock

    from rosclaw.memory.seekdb_client import SeekDBSQLStore
    from rosclaw.storage.outbox import OutboxStore
    from rosclaw.storage.receipt_facts import flush_daemon_receipts

    database = tmp_path / "private" / "ledger"
    _history(database)
    client = SeekDBSQLStore("seekdb://root@127.0.0.1:12881/fixture", pool_size=1)
    connection = MagicMock()
    monkeypatch.setattr(client._pool, "_creator", lambda: connection)
    monkeypatch.setattr(client._pool, "_timeout", 0.001)
    now = 1234.0
    monkeypatch.setattr(time, "time", lambda: now)
    with closing(OutboxStore(str(tmp_path / "outbox"))) as outbox:
        stage_daemon_receipts(database, scope_id="lab", outbox=outbox)
        (original,) = outbox.records()
        with client._pool.acquire():
            for attempt in range(1, 13):
                stats = flush_daemon_receipts(outbox, client)
                assert stats["dead_letters"] == stats["delivered"] == 0
                (retry,) = outbox.records()
                assert retry.id == original.id and retry.retry_count == attempt
                assert retry.next_retry_at == now + min(2**attempt, 300)
                now = retry.next_retry_at
        connection.commit.assert_not_called()
        assert flush_daemon_receipts(outbox, client)["delivered"] == 1
        connection.commit.assert_called_once_with()
        (delivered,) = outbox.records()
        assert delivered.payload == original.payload and delivered.id == original.id
        assert flush_daemon_receipts(outbox, client)["total"] == 0
        connection.commit.assert_called_once_with()
    client.disconnect()


@pytest.mark.parametrize("fault", ["split-mode", "unknown-state", "nonterminal", "surrogate", "nested"])
def test_historical_import_must_be_readable_and_semantically_consistent(fault):
    from rosclaw.daemon.receipt_feed import receipt_fact
    from rosclaw.memory.runtime_retrieval.physical import receipt_match
    from rosclaw.memory.seekdb_client import validate_physical_fact

    receipt = {
        "body_id": "test", "action_id": "old", "evidence_domain": "FIXTURE",
        "mode": "DRY_RUN", "execution_mode": "DRY_RUN", "final_state": "FAILED",
    }
    if fault == "split-mode":
        receipt["execution_mode"] = "FIXTURE"
    elif fault == "unknown-state":
        receipt["final_state"] = "PRIVATE_TEXT"
    elif fault == "nonterminal":
        receipt["final_state"] = "COMMAND_DISPATCHED"
    elif fault == "surrogate":
        receipt["diagnostic"] = "\ud800"
    else:
        nested = []
        for _ in range(132):
            nested = [nested]
        receipt["diagnostic"] = nested
    row = receipt_fact("site-a", "a" * 64, 1, "2026-12-01T00:00:00Z", receipt)
    with pytest.raises(ValueError):
        validate_physical_fact("daemon_receipt_facts", row)
    assert receipt_match(row) == {"status": "FACT_INTEGRITY_ERROR"}
