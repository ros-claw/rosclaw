"""PR-DF-21 (phase-II §32): Knowledge Usage Ledger — observe before ranking."""

from __future__ import annotations

from rosclaw.knowledge.usage_ledger import KnowledgeUsageLedger
from rosclaw.memory.seekdb_client import InMemoryStructuredStore


def _store():
    s = InMemoryStructuredStore()
    s.connect()
    return s


def test_ledger_record_and_aggregate():
    store = _store()
    ledger = KnowledgeUsageLedger(store)
    # The previous example mixed four packs and an unverified outcome under
    # one handle. Preserve it as a negative case below.
    for i, (unit, verdict) in enumerate(
        [("ku_a", "useful"), ("ku_a", "unknown"), ("ku_b", "misleading"), ("ku_b", "incompatible")],
        1,
    ):
        fields = {
            "usage_id": f"usage_{i:032x}",
            "trace_id": f"{i:064x}",
            "task_id": f"task-{i}",
            "reference_pack_id": f"rp_{i}",
            "knowledge_unit_id": unit,
        }
        assert ledger.record("presented", **fields)
        fields["episode_id"] = f"ep-{i}"
        assert ledger.record("used", **fields)
        fields["receipt_id"] = f"receipt-{i}"
        outcome = "outcome_success" if unit == "ku_a" else "outcome_failure"
        assert ledger.record(outcome, **fields)
        proof = None if verdict == "unknown" else f"{i:064x}"
        assert ledger.record(verdict, **fields, evidence_sha256=proof)

    agg = ledger.aggregate()
    assert agg["ku_a"]["presented_count"] == 2
    assert agg["ku_a"]["used_count"] == 2
    assert agg["ku_a"]["useful_count"] == 1
    assert agg["ku_a"]["unknown_count"] == 1
    assert agg["ku_a"]["verified_success_count"] == 1
    assert agg["ku_a"]["verified_failure_count"] == 0
    assert agg["ku_b"]["misleading_count"] == 1
    assert agg["ku_b"]["incompatible_count"] == 1
    assert agg["ku_b"]["verified_failure_count"] == 2

    only_a = ledger.aggregate("ku_a")
    assert set(only_a) == {"ku_a"}


def test_ledger_write_never_breaks_on_dead_store():
    class _Dead:
        def insert(self, *a, **k):
            raise ConnectionError("down")

        def query(self, *a, **k):
            raise ConnectionError("down")

    ledger = KnowledgeUsageLedger(_Dead())
    assert ledger.record("presented", knowledge_unit_id="ku_x") is None
    assert ledger.aggregate() == {}


def test_legacy_and_unbound_rows_are_retained_outside_utility():
    store = _store()
    ledger = KnowledgeUsageLedger(store)
    for unit in ("unknown_unit", "real_unit"):
        ledger.record("useful", reference_pack_id="rp", knowledge_unit_id=unit, task_id="A")
    assert not ledger.aggregate()
    assert len(store.query("knowledge_usage_events", {})) == 2


def test_unverified_legacy_success_cannot_earn_a_contribution():
    store = _store()
    ledger = KnowledgeUsageLedger(store)
    fields = {
        "usage_id": "usage_" + "a" * 32,
        "task_id": "A",
        "trace_id": "1" * 64,
        "reference_pack_id": "rp",
        "knowledge_unit_id": "unit",
    }
    ledger.record("presented", **fields)
    fields["episode_id"] = "episode"
    ledger.record("used", **fields)
    fields["receipt_id"] = "receipt"
    ledger.record("outcome_success", **fields)
    ledger.record("useful", **fields)
    totals = ledger.aggregate()["unit"]
    assert totals["outcome_success_count"] == 1
    assert totals["used_count"] == 1
    assert totals["verified_success_count"] == totals["useful_count"] == 0
    assert len(store.query("knowledge_usage_events", {})) == 4


def test_replayed_presentation_and_adoption_are_counted_once():
    store = _store()
    ledger = KnowledgeUsageLedger(store)
    fields = {
        "usage_id": "usage_" + "a" * 32,
        "task_id": "A",
        "trace_id": "1" * 64,
        "reference_pack_id": "rp",
        "knowledge_unit_id": "unit",
    }
    for _ in range(2):
        ledger.record("presented", **fields)
        ledger.record("used", **fields, episode_id="episode")
    totals = ledger.aggregate("unit")["unit"]
    assert totals["presented_count"] == totals["used_count"] == 1
    assert len(store.query("knowledge_usage_events", {})) == 4


def test_usage_report_must_distinguish_no_rows_from_unavailable_or_truncated(monkeypatch, capsys):
    from types import SimpleNamespace

    from rosclaw.knowledge import usage_ledger
    from rosclaw.storage import cli

    class Read:
        def query(self, *args, **kwargs):
            if self.entries is None:
                raise ConnectionError("private connection details")
            return [{}] * self.entries

    client = Read()
    monkeypatch.setattr(usage_ledger, "_MAX_ROWS", 2, raising=False)
    monkeypatch.setattr(cli, "_load_storage_config", lambda _: {})
    monkeypatch.setattr(cli, "_create_client", lambda _: client)
    args = SimpleNamespace(unit=None, json=True)
    client.entries = 0
    assert cli.cmd_data_usage(args) == 0
    assert capsys.readouterr().out.strip() == "{}"
    for entries in (None, 3):
        client.entries = entries
        assert cli.cmd_data_usage(args) == 1
        captured = capsys.readouterr()
        assert "private" not in captured.err and captured.err and not captured.out


def test_unscoped_mixed_pack_history_is_visible_only_in_raw_rows():
    store = _store()
    ledger = KnowledgeUsageLedger(store)
    scoped = {"usage_id": "usage_" + "a" * 32, "task_id": "A"}
    ledger.record("presented", reference_pack_id="rp_1", knowledge_unit_id="ku_a", **scoped)
    ledger.record(
        "used", reference_pack_id="rp_1", knowledge_unit_id="ku_a", advice_id="adv_1", **scoped
    )
    ledger.record(
        "useful", reference_pack_id="rp_1", knowledge_unit_id="ku_a", episode_id="ep_1", **scoped
    )
    ledger.record("unknown", reference_pack_id="rp_2", knowledge_unit_id="ku_a", **scoped)
    ledger.record("misleading", reference_pack_id="rp_3", knowledge_unit_id="ku_b", **scoped)
    ledger.record("incompatible", reference_pack_id="rp_4", knowledge_unit_id="ku_b", **scoped)

    assert len(store.query("knowledge_usage_events", {})) == 6
    assert not ledger.aggregate()
