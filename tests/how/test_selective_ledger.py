"""Statistical checks with synthetic decisions. No execution or hardware evidence here."""

from dataclasses import replace

import pytest

from rosclaw.how.selective import (
    LEDGER_TABLE,
    InterventionAction,
    SelectiveInterventionDecision,
    SelectiveRiskLedger,
)
from rosclaw.memory.seekdb_client import InMemoryStructuredStore


def decision(key, action=InterventionAction.APPLY):
    return SelectiveInterventionDecision(
        decision_id=key,
        action=action,
        failure_signature="joint_not_reached",
        selected_memory_id="mem",
        selected_rule_id=None,
        retrieval_confidence=0.9,
        applicability_score=0.88,
        regime_confidence=0.9,
        evidence_confidence=0.9,
        expected_benefit=0.8,
        estimated_harm=0,
        uncertainty=0.1,
        suggested_patch={"inter_round_cooldown_sec": 3},
    )


@pytest.fixture
def store():
    client = InMemoryStructuredStore()
    client.connect()
    return client


def test_repeated_decision_keeps_first_judgment(store):
    ledger = SelectiveRiskLedger(store, domain="FIXTURE")
    original = decision("d")
    ledger.record_decision(original, body_id="A")
    ledger.record_outcome("d", "harmful", wrong_joint=True)
    before = store.query(LEDGER_TABLE)
    assert ledger.record_decision(original, body_id="A") == "d"
    assert store.query(LEDGER_TABLE) == before
    for changed, body in (
        (original, "a"),
        (replace(original, suggested_patch={"inter_round_cooldown_sec": 4}), "A"),
        (replace(original, applicability_score=0.880001), "A"),
    ):
        with pytest.raises(ValueError, match="conflict"):
            ledger.record_decision(changed, body_id=body)
    assert store.query(LEDGER_TABLE) == [{**before[0], "conflict": 1}]
    assert ledger.gate_report()["metrics"]["conflicts"] == 1


def test_terminal_judgment_is_immutable(store):
    ledger = SelectiveRiskLedger(store, domain="FIXTURE")
    ledger.record_decision(decision("d"))
    assert ledger.record_outcome("d", "harmful", wrong_joint=True)
    assert ledger.record_outcome("d", "harmful", wrong_joint=True)
    for change in ("helpful", "harmful"):
        with pytest.raises(ValueError, match="conflict"):
            ledger.record_outcome("d", change)
    (row,) = store.query(LEDGER_TABLE)
    assert (row["outcome"], row["wrong_joint_apply"]) == ("harmful", 1)


def test_only_apply_can_receive_a_judgment(store):
    ledger = SelectiveRiskLedger(store, domain="FIXTURE")
    ledger.record_decision(decision("d", InterventionAction.SUGGEST))
    assert not ledger.record_outcome("d", "helpful")
    assert not ledger.record_outcome("missing", "helpful")
    assert store.query(LEDGER_TABLE)[0]["outcome"] == "pending"


def test_prior_unattributed_rows_do_not_qualify(store):
    for i in range(80):
        store.insert(LEDGER_TABLE, {"id": str(i), "action": "APPLY", "outcome": "helpful"})
    report = SelectiveRiskLedger(store, domain="FIXTURE").gate_report()
    assert not report["passed"]
    assert report["metrics"]["eligible"] == 0
    assert report["metrics"]["unattributed"] == 80


@pytest.mark.parametrize("case", ["truncated", "pending", "missing-flags", "disputed"])
def test_no_clean_prefix_can_pass_for_a_whole_ledger(store, case):
    ledger = SelectiveRiskLedger(store, domain="FIXTURE")
    for i in range(81):
        ledger.record_decision(decision(str(i)))
        if i != 80:
            ledger.record_outcome(str(i), "helpful")
    if case == "truncated":
        ledger.record_outcome("80", "harmful", wrong_body=True)
    if case == "missing-flags":
        ledger.record_outcome("80", "helpful")
        store.update(LEDGER_TABLE, "80", {"wrong_body_apply": None})
    if case == "disputed":
        ledger.record_outcome("80", "helpful")
        with pytest.raises(ValueError, match="conflict"):
            ledger.record_outcome("80", "harmful")
    report = ledger.gate_report(limit=80 if case == "truncated" else 81)
    assert not report["passed"]


def test_ledger_domain_isolation_before_truncation_and_outcomes(store):
    replay = SelectiveRiskLedger(store, domain="REPLAY")
    fixture = SelectiveRiskLedger(store, domain="FIXTURE")
    key = replay.record_decision(decision("prior"), body_id="arm", source_ref="recording")
    assert not fixture.record_outcome(key, "helpful")
    assert not replay.record_outcome(key, "helpful")
    with pytest.raises(ValueError, match="conflict"):
        fixture.record_decision(decision(key))
    fixture.record_decision(decision("new"))
    assert fixture.record_outcome("new", "helpful")
    assert fixture.metrics(limit=1)["judged_applies"] == 1
    assert not fixture.metrics(limit=1)["truncated"]
    assert replay.metrics()["judged_applies"] == 0
    assert not replay.gate_report()["passed"]


def test_missing_source_is_not_hardware_evidence(store):
    hardware = SelectiveRiskLedger(store, domain="HARDWARE")
    with pytest.raises(ValueError):
        hardware.record_decision(decision("x"))
    assert hardware.metrics()["eligible"] == 0


def test_replay_apply_cannot_be_judged_in_any_domain(store):
    from rosclaw_receipts.states import EvidenceDomain

    replay = SelectiveRiskLedger(store, domain="REPLAY")
    key = replay.record_decision(decision("r"), body_id="arm", source_ref="capture")
    for domain in EvidenceDomain:
        ledger = SelectiveRiskLedger(store, domain=domain)
        assert not ledger.record_outcome(key, "helpful")
        assert ledger.gate_report()["metrics"]["eligible"] == int(domain == EvidenceDomain.REPLAY)
    assert store.query(LEDGER_TABLE)[0]["outcome"] == "pending"


def test_outcome_ack_loss_rolls_back(store, monkeypatch):
    ledger = SelectiveRiskLedger(store, domain="SIMULATION")
    key = ledger.record_decision(decision("r"))
    original = store.update

    def fail(*args):
        original(*args)
        raise OSError("lost write")

    with monkeypatch.context() as patch:
        patch.setattr(store, "update", fail)
        with pytest.raises(OSError):
            ledger.record_outcome(key, "harmful", wrong_joint=True)
    assert ledger.metrics()["pending_applies"] == 1
    assert ledger.record_outcome(key, "harmful", wrong_joint=True)
    assert ledger.metrics()["wrong_joint_apply"] == 1
