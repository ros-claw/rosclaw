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

    agg = ledger.aggregate()
    assert agg["ku_a"]["presented_count"] == 1
    assert agg["ku_a"]["used_count"] == 1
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
