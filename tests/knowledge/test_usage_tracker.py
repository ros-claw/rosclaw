"""Public events are observations. Only the host can bind adoption and evidence."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

from rosclaw.core.event_bus import Event, EventBus
from rosclaw.knowledge.facade import KnowledgeFacade
from rosclaw.knowledge.usage_ledger import KnowledgeUsageLedger
from rosclaw.knowledge.usage_tracker import KnowledgeUsageTracker
from rosclaw.memory.seekdb_client import InMemoryStructuredStore

from .conftest import FakeHow, FakeKnow


def setup_usage(pack, **options):
    pack.items[0].knowledge_unit_ids = ["unit_1", "unit_2", "unit_1"]
    know = FakeKnow(pack)
    bus = EventBus()
    facade = KnowledgeFacade(SimpleNamespace(know=know, how=FakeHow(pack, know)), event_bus=bus)
    store = InMemoryStructuredStore()
    store.connect()
    ledger = KnowledgeUsageLedger(store)
    tracker = KnowledgeUsageTracker(bus, facade, usage_ledger=ledger, **options)
    tracker.subscribe()
    return SimpleNamespace(
        bus=bus, facade=facade, tracker=tracker, know=know, ledger=ledger, store=store
    )


def take(s, attempt="A", scope="site"):
    _, ref = s.facade.tracked_reference_pack(
        query="private query", context={}, scope=scope, attempt=attempt, role="operator"
    )
    return ref


def finish(s, ref, episode="ep", **kwargs):
    return s.tracker.settle(
        ref, episode=episode, receipt="receipt-" + episode, success=True, **kwargs
    )


def test_facade_preserves_private_units_and_ignores_unbound_judgment(reference_pack):
    s = setup_usage(reference_pack)
    for key in ("A", "B"):
        s.facade.reference_pack(query=key, context={"task": key})
    s.bus.publish(
        Event(topic="rosclaw.critic.judgment", payload={"episode_id": "ep_A", "status": "SUCCESS"})
    )
    assert s.know.feedback == []
    rows = s.store.query("knowledge_usage_events", {})
    assert sorted(r["knowledge_unit_id"] for r in rows) == ["unit_1", "unit_1", "unit_2", "unit_2"]
    assert {r["verdict"] for r in rows} == {"presented"}
    assert len({r["usage_id"] for r in rows}) == 2
    assert "unit_1" not in repr(s.bus.get_history("know.reference_pack.created")[0].payload)


@pytest.mark.parametrize("reverse", [True, False])
def test_identical_pack_distinct_attempts(reference_pack, reverse):
    s = setup_usage(reference_pack, send_feedback=True)
    a, b = take(s), take(s, "B", "other")
    assert a != b
    if reverse:
        a, b = b, a
    for ref in (a, b):
        assert s.tracker.adopt(ref, episode=ref.attempt, units=["unit_1"])
    assert not finish(s, a, b.attempt)
    assert not finish(s, replace(a, scope=b.scope), a.attempt)
    assert s.tracker.tracked_count == 2
    assert finish(s, a, a.attempt)
    assert s.tracker.tracked_count == 1
    assert not finish(s, a, a.attempt)
    assert finish(s, b, b.attempt)
    assert [f.receipt_ref for f in s.know.feedback] == [
        "receipt-" + a.attempt,
        "receipt-" + b.attempt,
    ]
    assert {f.verdict for f in s.know.feedback} == {"unknown"}
    assert all(f.used_by_agent and f.knowledge_unit_id == "unit_1" for f in s.know.feedback)
    agg = s.ledger.aggregate()
    assert agg["unit_2"]["used_count"] == 0
    assert agg["unit_1"]["outcome_success_count"] == 2
    assert agg["unit_1"]["useful_count"] == 0


def test_forged_bus_and_unadopted_success(reference_pack):
    s = setup_usage(reference_pack, send_feedback=True)
    ref = take(s)
    for topic in ["know.reference_pack.created", "how.advice.created", "rosclaw.critic.judgment"]:
        s.bus.publish(
            Event(
                topic=topic,
                payload={
                    "reference_pack_id": "pack_1",
                    "advice_id": "adv",
                    "knowledge_unit_ids": ["unit_1"],
                    "status": "SUCCESS",
                    "episode_id": "ep",
                    "usage_ref": ref.key,
                },
            )
        )
    assert not finish(s, ref)
    assert not s.tracker.adopt(ref, episode="ep", units=["missing"])
    assert s.tracker.tracked_count == 1
    assert not s.know.feedback
    assert s.ledger.aggregate()["unit_1"]["used_count"] == 0


def test_advice_is_not_adoption(reference_pack, monkeypatch):
    from rosclaw.knowledge.contracts import AdviceRecommendationV2

    s = setup_usage(reference_pack, send_feedback=True)
    ref = take(s)
    how = s.facade.manager.how
    advise = how.advise

    def recommendation(request):
        advice = advise(request)
        advice.recommendations = [
            AdviceRecommendationV2(
                action_type="inspect", description="d", rationale="r", knowledge_unit_ids=["unit_1"]
            )
        ]
        return advice

    monkeypatch.setattr(how, "advise", recommendation)
    s.facade.advise(
        {"request_id": "r", "mode": "consult", "query": "q", "context": {"runtime": {"task": "A"}}},
        usage=ref,
    )
    assert s.ledger.aggregate()["unit_1"]["advised_count"] == 1
    assert s.ledger.aggregate()["unit_1"]["used_count"] == 0
    assert s.ledger.aggregate()["unit_2"]["advised_count"] == 0
    assert s.tracker.adopt(ref, episode="ep", units=["unit_1"])
    assert s.tracker.settle(ref, episode="ep", receipt="receipt", success=False)
    assert s.know.feedback[0].advice_id == "advice_1"
    assert s.know.feedback[0].verdict == "unknown"
    assert s.ledger.aggregate()["unit_1"]["outcome_failure_count"] == 1


def test_concurrent_host_replay_and_independent_proof(reference_pack):
    def verify(ref, episode, receipt, unit):
        assert (ref.scope, episode, receipt) == ("site", "ep", "receipt-ep")
        return "a" * 64 if unit == "unit_1" else None

    s = setup_usage(reference_pack, send_feedback=True, verifier=verify)
    ref = take(s)
    with ThreadPoolExecutor(8) as pool:
        assert (
            sum(
                pool.map(
                    lambda _: s.tracker.adopt(ref, episode="ep", units=["unit_1", "unit_2"]),
                    range(50),
                )
            )
            == 1
        )
        assert sum(pool.map(lambda _: finish(s, ref), range(50))) == 1
    assert [(f.knowledge_unit_id, f.verdict) for f in s.know.feedback] == [
        ("unit_1", "useful"),
        ("unit_2", "unknown"),
    ]
    assert s.tracker.stats["created"] == 2
    assert s.ledger.aggregate()["unit_1"]["verified_success_count"] == 1
    assert s.ledger.aggregate()["unit_2"]["verified_success_count"] == 0
    assert s.know.feedback[0].reason == "evidence_sha256=" + "a" * 64


@pytest.mark.parametrize(
    "change",
    ["index", "revision", "excerpt", "hash", "stale", "missing", "cancel", "process", "detach"],
)
def test_changed_dependency_invalidates_all_adoptions(reference_pack, change, monkeypatch):
    s = setup_usage(reference_pack, send_feedback=True)
    ref = take(s)
    assert s.tracker.adopt(ref, episode="ep", units=["unit_1"])
    item = reference_pack.items[0]
    if change == "index":
        reference_pack.index_version = "v2"
    elif change == "revision":
        item.source_version = "new"
    elif change == "hash":
        item.evidence_refs[0].content_hash = "b" * 64
    elif change == "excerpt":
        item.evidence_refs[0].excerpt = "different"
    elif change == "stale":
        s.know.pack = reference_pack.model_copy(
            update={"stale": True, "cached": True, "warnings": ["expired"]}
        )
    elif change == "missing":
        monkeypatch.setattr(s.know, "get_reference_pack", lambda _: None)
    elif change == "cancel":
        assert s.tracker.cancel(ref)
    elif change == "detach":
        s.tracker.unsubscribe()
    else:
        monkeypatch.setattr(s.tracker, "_pid", -1)
    assert not finish(s, ref)
    assert not s.know.feedback


def test_ack_loss_reuses_frozen_payload_and_never_recounts(reference_pack, monkeypatch):
    s = setup_usage(reference_pack, send_feedback=True)
    ref = take(s)
    calls = []

    def submit(f):
        calls.append(f.to_wire_json())
        if len(calls) == 1:
            raise TimeoutError
        return False

    monkeypatch.setattr(s.facade.manager.how, "submit_feedback", submit)
    assert s.tracker.adopt(ref, episode="ep", units=["unit_1"])
    assert not finish(s, ref)
    assert not finish(s, ref)
    assert s.tracker.retry(ref)
    assert not s.tracker.retry(ref)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert s.tracker.stats["duplicate"] == s.tracker.stats["send_failed"] == 1
    assert s.ledger.aggregate()["unit_1"]["unknown_count"] == 1


def test_capacity_expiry_no_live_eviction(reference_pack, monkeypatch):
    from rosclaw.knowledge import usage_tracker

    clock = 100
    monkeypatch.setattr(usage_tracker, "time", SimpleNamespace(monotonic=lambda: clock))
    s = setup_usage(reference_pack, max_tracked=1, ttl_s=1)
    a = take(s)
    assert take(s, "B") is None
    clock += 1
    b = take(s)
    assert b and b != a and not s.tracker.cancel(a)
    assert s.tracker.tracked_count == 1
    assert s.tracker.cancel(b)


def test_observe_only_and_failed_ledger(reference_pack, monkeypatch):
    s = setup_usage(reference_pack)
    monkeypatch.setattr(s.ledger, "record", lambda *a, **kw: None)
    pack, ref = s.facade.tracked_reference_pack(
        query="q", context={}, scope="site", attempt="A", role="operator"
    )
    assert pack.reference_pack_id == reference_pack.reference_pack_id
    assert ref is None and not s.tracker.tracked_count
    assert not s.know.feedback
    assert s.tracker.stats["ledger_failed"] == 1
    assert not s.tracker.stats["presented"]


def test_explicit_receiver_and_redaction(reference_pack):
    from rosclaw.knowledge.feedback_adapter import build_usage_feedback

    s = setup_usage(reference_pack)
    f = build_usage_feedback(
        reference_pack_id="private",
        knowledge_unit_id="sensitive",
        context_hash="1" * 64,
        verdict="unknown",
    )
    assert s.facade.feedback(f, via_how=False)
    assert not s.bus.get_history("how.feedback.recorded")
    assert dict(s.bus.get_history("know.feedback.recorded")[0].payload) == {
        "status": "created",
        "verdict": "unknown",
    }
    s.facade.manager.know = None
    with pytest.raises(RuntimeError):
        s.facade.feedback(f, via_how=False)


def test_revoked_during_verification(reference_pack):
    def withdraw(*args):
        reference_pack.index_version = "v3"
        return "a" * 64

    s = setup_usage(reference_pack, send_feedback=True, verifier=withdraw)
    ref = take(s)
    assert s.tracker.adopt(ref, episode="ep", units=["unit_1"])
    assert not finish(s, ref)
    assert not s.know.feedback
    assert not s.tracker.tracked_count


@pytest.mark.parametrize("via_how", [True, False])
def test_unadopted_automated_useful_rejected(reference_pack, via_how):
    from rosclaw.knowledge.feedback_adapter import build_usage_feedback

    s = setup_usage(reference_pack)
    feedback = build_usage_feedback(
        reference_pack_id="pack_1",
        knowledge_unit_id="unit_1",
        origin="verifier",
        context_hash="a" * 64,
        verdict="useful",
        receipt_ref="r",
        reason="reported",
    )
    with pytest.raises(ValueError, match="adoption"):
        s.facade.feedback(feedback, via_how=via_how)
    assert s.know.feedback == []


@pytest.mark.parametrize("via_how", [True, False])
def test_http_ack_must_be_boolean(reference_pack, via_how, monkeypatch):
    from rosclaw.knowledge.feedback_adapter import build_usage_feedback
    from rosclaw.knowledge.how_client import HttpHowClient
    from rosclaw.knowledge.know_client import HttpKnowClient

    s = setup_usage(reference_pack)
    client = (HttpHowClient if via_how else HttpKnowClient)("http://fixture.invalid")
    monkeypatch.setattr(client, "_request", lambda *a: b'{"created":"false"}')
    setattr(s.facade.manager, "how" if via_how else "know", client)
    feedback = build_usage_feedback(
        reference_pack_id="pack_1",
        knowledge_unit_id="unit_1",
        context_hash="a" * 64,
        verdict="unknown",
    )
    with pytest.raises(ValueError, match="acknowledgement"):
        s.facade.feedback(feedback, via_how=via_how)


def test_missing_pack_oversize_and_placeholder_are_not_eligible(reference_pack):
    s = setup_usage(reference_pack)
    for units in (["unknown_unit"], [" "], ["x" * 241], [str(i) for i in range(513)]):
        reference_pack.items[0].knowledge_unit_ids = units
        assert take(s) is None
    reference_pack.items = []
    assert take(s) is None
    assert not s.ledger.aggregate()
    assert s.tracker.stats["invalid_pack"] == 5


def test_old_ref_after_workspace_rollover_and_early_source_change(reference_pack):
    s = setup_usage(reference_pack)
    first = take(s)
    old = reference_pack.model_copy(deep=True)
    for n in range(51):
        reference_pack.reference_pack_id = f"other_{n}"
        s.facade.reference_pack(query="q", context={})
    assert old.reference_pack_id not in s.facade.active_references()["reference_pack_ids"]
    s.know.pack = old
    assert s.tracker.adopt(first, episode="ep", units=["unit_2"])
    old.items[0].evidence_refs[0].snapshot_id = "withdrawn"
    assert not finish(s, first)


def test_old_or_missing_receipt_cannot_replace_audit_mapping(reference_pack):
    s = setup_usage(reference_pack)
    ref = take(s)
    assert s.tracker.adopt(ref, episode="ep", units=["unit_1"])
    for receipt in ("ep", "", " "):
        assert not s.tracker.settle(ref, episode="ep", receipt=receipt, success=True)
    assert finish(s, ref)


def bundle(s, monkeypatch, *others):
    packs = {p.reference_pack_id: p for p in [s.know.pack, *others]}
    monkeypatch.setattr(s.know, "get_reference_pack", packs.get)
    _, ref = s.facade.tracked_reference_pack(
        query="private",
        context={},
        scope="station",
        attempt="A",
        role="reader",
        required_packs=others,
    )
    return packs, ref


def test_required_pack_change_only_invalidates_the_dependent_attempt(reference_pack, monkeypatch):
    s = setup_usage(reference_pack, send_feedback=True)
    deps = [
        reference_pack.model_copy(deep=True, update={"reference_pack_id": k}) for k in ("B", "C")
    ]
    packs, ref = bundle(s, monkeypatch, *deps, deps[0])
    independent = take(s, "other")
    assert ref and ref.snapshot != independent.snapshot
    for r in [ref, independent]:
        assert s.tracker.adopt(r, episode=r.attempt, units=["unit_1"])
    packs["C"].items[0].evidence_refs[0].snapshot_id = "same-path-new-revision"
    assert not finish(s, ref, "A")
    assert finish(s, independent, "other")
    assert [f.receipt_ref for f in s.know.feedback] == ["receipt-other"]
    assert s.tracker.stats["dependency_changed"] == 1


@pytest.mark.parametrize("change", ["missing", "stale", "scope", "assumptions", "warning"])
def test_dependency_revalidated_even_after_workspace_eviction(reference_pack, change, monkeypatch):
    s = setup_usage(reference_pack, send_feedback=True)
    deps = [
        reference_pack.model_copy(deep=True, update={"reference_pack_id": str(i)})
        for i in range(51)
    ]
    for pack in deps:
        s.facade.workspace.observe_pack(pack)
    packs, ref = bundle(s, monkeypatch, *deps)
    assert "0" not in s.facade.active_references()["reference_pack_ids"]
    assert s.tracker.adopt(ref, episode="ep", units=["unit_1"])
    first = packs["0"]
    if change == "missing":
        del packs["0"]
    elif change == "stale":
        packs["0"] = first.model_copy(
            update={"cached": True, "stale": True, "warnings": ["withdrawn"]}
        )
    elif change == "scope":
        first.context.robot = "another"
    elif change == "assumptions":
        first.comparison.conflicting_assumptions.append("another site")
    else:
        first.warnings.append("unsupported")
    assert not finish(s, ref)
    assert not s.tracker.tracked_count and not s.know.feedback
    assert s.ledger.aggregate()["unit_1"]["outcome_success_count"] == 0


def test_dependency_reorder_and_conflicting_ids(reference_pack, monkeypatch):
    s = setup_usage(reference_pack)
    b, c = [
        reference_pack.model_copy(deep=True, update={"reference_pack_id": k}) for k in ("B", "C")
    ]
    b.items[0].evidence_refs.append(
        b.items[0].evidence_refs[0].model_copy(update={"evidence_id": "alt"})
    )
    _, one = bundle(s, monkeypatch, b, c)
    b.items[0].evidence_refs.reverse()
    _, two = bundle(s, monkeypatch, c, b, b)
    assert one and two and one.snapshot == two.snapshot
    assert s.tracker.adopt(one, episode="ep", units=["unit_1"])
    changed = b.model_copy(update={"index_version": "new"})
    assert bundle(s, monkeypatch, b, changed)[1] is None
    assert (
        bundle(
            s,
            monkeypatch,
            b.model_copy(update={"cached": True, "stale": True, "warnings": ["old"]}),
        )[1]
        is None
    )
    assert (
        bundle(
            s, monkeypatch, b.model_copy(update={"truncated": True, "continuation_cursor": "next"})
        )[1]
        is None
    )


def test_source_withdrawn_between_feedback_units(reference_pack, monkeypatch):
    s = setup_usage(reference_pack, send_feedback=True)
    ref = take(s)
    assert s.tracker.adopt(ref, episode="ep", units=["unit_1", "unit_2"])
    send = s.facade._submit_feedback

    def withdraw(f):
        result = send(f)
        reference_pack.index_version = "withdrawn"
        return result

    monkeypatch.setattr(s.facade, "_submit_feedback", withdraw)
    assert not finish(s, ref)
    assert [f.knowledge_unit_id for f in s.know.feedback] == ["unit_1"]
    assert not s.tracker.retry(ref)


def test_dependency_diagnostic_is_private_and_cannot_override_revocation(
    reference_pack, monkeypatch
):
    diagnostics = []

    def diagnostic(ref, key, reason):
        diagnostics.append((ref, key, reason))
        raise RuntimeError("no sink")

    s = setup_usage(reference_pack, dependency_issue=diagnostic)
    other = reference_pack.model_copy(deep=True, update={"reference_pack_id": "private-source"})
    other.items[0].knowledge_unit_ids = ["only-support"]
    _, ref = bundle(s, monkeypatch, other)
    assert not s.tracker.adopt(ref, episode="ep", units=["only-support"])
    assert s.tracker.adopt(ref, episode="ep", units=["unit_1"])
    other.items[0].source_version = "new"
    assert not finish(s, ref)
    assert diagnostics == [(ref, "private-source", "dependency_changed")]
    assert s.tracker.stats["diagnostic_failed"] == 1
    assert not s.tracker.tracked_count
    assert "private-source" not in repr(s.bus.get_history("know.reference_pack.created")[0].payload)


def test_supporting_pack_timeout_during_delivery_needs_explicit_retry(reference_pack, monkeypatch):
    s = setup_usage(reference_pack, send_feedback=True)
    other = reference_pack.model_copy(deep=True, update={"reference_pack_id": "support"})
    packs, ref = bundle(s, monkeypatch, other)
    assert s.tracker.adopt(ref, episode="ep", units=["unit_1", "unit_2"])

    def read(key):
        if key == "support" and s.know.feedback:
            raise TimeoutError
        return packs[key]

    monkeypatch.setattr(s.know, "get_reference_pack", read)
    assert not finish(s, ref)
    assert len(s.know.feedback) == 1 and s.tracker.stats["read_failed"] == 1
    monkeypatch.setattr(s.know, "get_reference_pack", packs.get)
    assert s.tracker.retry(ref)
    assert [f.knowledge_unit_id for f in s.know.feedback] == ["unit_1", "unit_2"]
    assert s.tracker.stats["outcome_success"] == 2


def test_rebound_budget_stops_later_feedback_for_the_same_support_pack(reference_pack, monkeypatch):
    s = setup_usage(reference_pack, send_feedback=True)
    support = reference_pack.model_copy(deep=True, update={"reference_pack_id": "support"})
    _, ref = bundle(s, monkeypatch, support)
    assert s.tracker.adopt(ref, episode="ep", units=["unit_1", "unit_2"])
    send = s.facade._submit_feedback

    def rebind(feedback):
        result = send(feedback)
        support.token_budget -= 1
        return result

    monkeypatch.setattr(s.facade, "_submit_feedback", rebind)
    assert not finish(s, ref)
    assert [f.knowledge_unit_id for f in s.know.feedback] == ["unit_1"]
    assert s.tracker.stats["dependency_changed"] == 1
    assert not s.tracker.retry(ref)


def test_cache_age_alone_does_not_invalidate_the_same_budget_and_evidence(reference_pack):
    reference_pack.warnings.append("cached")
    reference_pack.cached = True
    s = setup_usage(reference_pack, send_feedback=True)
    ref = take(s)
    reference_pack.cache_age_seconds = 7
    assert s.tracker.adopt(ref, episode="ep", units=["unit_1"])
    assert finish(s, ref)


def test_revoked_while_resolving_adopted_units(reference_pack):
    s = setup_usage(reference_pack, send_feedback=True)
    ref = take(s)

    def selected():
        yield "unit_1"
        reference_pack.index_version = "withdrawn"

    assert not s.tracker.adopt(ref, episode="ep", units=selected())
    assert s.tracker.stats["dependency_changed"] == 1
    assert not s.tracker.tracked_count
    assert not s.tracker.stats["used"]
    assert {row["verdict"] for row in s.store.query("knowledge_usage_events", {})} == {"presented"}
    assert not s.know.feedback


def test_adoption_never_consumes_input_for_cancelled_attempt(reference_pack):
    s = setup_usage(reference_pack)
    ref = take(s)
    assert s.tracker.cancel(ref)

    def selected():
        pytest.fail("cancelled attempt must not fetch units")
        yield "unit_1"

    assert not s.tracker.adopt(ref, episode="ep", units=selected())


@pytest.mark.parametrize("units", [["unit_1"], ["unit_1", "unit_2"]])
def test_withdrawn_support_during_last_ack_cannot_confirm_feedback(
    reference_pack, monkeypatch, units
):
    s = setup_usage(reference_pack, send_feedback=True)
    support = reference_pack.model_copy(deep=True, update={"reference_pack_id": "support"})
    packs, ref = bundle(s, monkeypatch, support)
    assert s.tracker.adopt(ref, episode="ep", units=units)
    send = s.facade._submit_feedback

    def withdraw_after_write(feedback):
        result = send(feedback)
        if feedback.knowledge_unit_id == units[-1]:
            del packs["support"]
        return result

    monkeypatch.setattr(s.facade, "_submit_feedback", withdraw_after_write)
    assert not finish(s, ref)
    assert s.tracker.stats["invalidated"] == 1
    assert s.tracker.tracked_count == 0
    assert not s.tracker.retry(ref)
    assert [f.knowledge_unit_id for f in s.know.feedback] == units


def test_final_confirmation_retry_does_not_resend_or_replace_the_receipt(
    reference_pack, monkeypatch
):
    s = setup_usage(reference_pack, send_feedback=True)
    ref = take(s)
    assert s.tracker.adopt(ref, episode="ep", units=["unit_1"])
    read = s.know.get_reference_pack

    def timeout_after_write(key):
        if s.know.feedback:
            raise TimeoutError
        return read(key)

    monkeypatch.setattr(s.know, "get_reference_pack", timeout_after_write)
    assert not finish(s, ref)
    assert not s.tracker.retry(ref)
    assert s.tracker.tracked_count == 1
    monkeypatch.setattr(s.know, "get_reference_pack", read)
    assert not s.tracker.settle(ref, episode="ep", receipt="other", success=False)
    assert s.tracker.retry(ref)
    assert not s.tracker.retry(ref)
    assert s.tracker.tracked_count == 0
    assert s.tracker.stats["outcome_success"] == 1
    assert s.tracker.stats["outcome_failure"] == 0
    assert [f.receipt_ref for f in s.know.feedback] == ["receipt-ep"]


@pytest.mark.parametrize("failed", ["presented", "used", "outcome_success", "useful", "unknown"])
def test_missing_ledger_row_blocks_only_affected_attempt(reference_pack, monkeypatch, failed):
    s = setup_usage(reference_pack, send_feedback=True, verifier=lambda *_: "a" * 64)
    other = take(s, "B")
    assert s.tracker.adopt(other, episode="b", units=["unit_1"])
    record = s.ledger.record

    def fail_second(stage, **kwargs):
        if kwargs["knowledge_unit_id"] == "unit_2" and stage == failed:
            return None
        return record(stage, **kwargs)

    if failed == "unknown":
        monkeypatch.setattr(s.tracker, "_verify", lambda *_: None)
    monkeypatch.setattr(s.ledger, "record", fail_second)
    ref = take(s)
    if failed == "presented":
        assert ref is None
    else:
        ok = s.tracker.adopt(ref, episode="ep", units=["unit_1", "unit_2"])
        assert ok is (failed != "used")
        assert not finish(s, ref)
        assert not s.tracker.retry(ref)
    assert s.tracker.stats["ledger_failed"] == 1
    assert s.tracker.stats[failed] == (2 if failed == "presented" else int(failed == "used"))
    assert s.tracker.tracked_count == 1
    assert not s.know.feedback
    rows = s.store.query("knowledge_usage_events", {"task_id": "A"})
    stages = [] if failed == "presented" else ["presented"] * 2
    if failed not in ("presented", "used"):
        stages += ["used"] * 2
    assert sorted(row["verdict"] for row in rows) == stages
    assert finish(s, other, "b")
    assert [f.receipt_ref for f in s.know.feedback] == ["receipt-b"]


def test_unknown_commit_result_never_resends_feedback(reference_pack, monkeypatch):
    from contextlib import contextmanager

    s = setup_usage(reference_pack, send_feedback=True)
    ref = take(s)
    assert s.tracker.adopt(ref, episode="ep", units=["unit_1"])
    tx = s.store.row_transaction

    @contextmanager
    def lost_ack():
        with tx():
            yield
        raise TimeoutError

    monkeypatch.setattr(s.store, "row_transaction", lost_ack)
    assert not finish(s, ref)
    assert not finish(s, ref)
    assert not s.tracker.retry(ref)
    assert s.tracker.stats["ledger_failed"] == 1
    assert not s.know.feedback
    assert s.ledger.aggregate()["unit_1"]["outcome_success_count"] == 1


@pytest.mark.parametrize("bad", ["partial", "empty", "borrow", "wrong_snapshot", "duplicate"])
def test_each_recommendation_must_support_all_its_units(reference_pack, monkeypatch, bad):
    from rosclaw.knowledge.contracts import AdviceRecommendationV2
    from rosclaw.knowledge.know_client import KnowUnavailableError

    s = setup_usage(reference_pack)
    first = reference_pack.items[0]
    first.knowledge_unit_ids = ["unit_1"]
    second = first.model_copy(deep=True)
    second.rank = 2
    second.knowledge_unit_ids = ["unit_2"]
    second.evidence_refs[0].evidence_id = "ev_2"
    reference_pack.items.append(second)
    ref = take(s)
    events = []
    s.bus.subscribe("how.advice.created", events.append)
    how = s.facade.manager.how
    advise = how.advise
    request = {
        "request_id": "r",
        "mode": "consult",
        "query": "q",
        "context": {"runtime": {"task": "A"}},
    }
    both = AdviceRecommendationV2(
        action_type="inspect",
        description="d",
        rationale="r",
        knowledge_unit_ids=["unit_1", "unit_2", "unit_1"],
        evidence_refs=first.evidence_refs + second.evidence_refs,
    )
    broken = both.model_copy(deep=True)
    recommendations = [broken]
    if bad == "empty":
        broken.evidence_refs.clear()
    elif bad == "wrong_snapshot":
        broken.evidence_refs[1].snapshot_id = "other"
    elif bad == "duplicate":
        broken.evidence_refs.append(broken.evidence_refs[0].model_copy(update={"excerpt": "other"}))
    else:
        broken.evidence_refs.pop()
        if bad == "borrow":
            recommendations.insert(0, both)

    def recommend(req):
        bundle = advise(req)
        bundle.recommendations = recommendations
        return bundle

    monkeypatch.setattr(how, "advise", recommend)
    with pytest.raises(KnowUnavailableError):
        s.facade.advise(request, usage=ref)
    assert not events
    assert all(row["advised_count"] == 0 for row in s.ledger.aggregate().values())
    recommendations[:] = [both]
    s.facade.advise(request, usage=ref)
    assert len(events) == 1
    assert {k: v["advised_count"] for k, v in s.ledger.aggregate().items()} == {
        "unit_1": 1,
        "unit_2": 1,
    }


@pytest.mark.parametrize("conflict", ["recommendation", "advice_id", "task", "query", "ledger"])
def test_scoped_advice_replay_cannot_replace_a_claim(reference_pack, monkeypatch, conflict):
    from rosclaw.knowledge.contracts import AdviceRecommendationV2
    from rosclaw.knowledge.know_client import KnowUnavailableError

    s = setup_usage(reference_pack)
    ref = take(s)
    how = s.facade.manager.how
    advise = how.advise
    claim = AdviceRecommendationV2(
        action_type="inspect", description="first", rationale="r", knowledge_unit_ids=["unit_1"]
    )
    advice_id = "advice_1"

    def recommend(req):
        bundle = advise(req)
        bundle.advice_id = advice_id
        bundle.recommendations = [claim]
        return bundle

    monkeypatch.setattr(how, "advise", recommend)
    request = {
        "request_id": "r",
        "mode": "consult",
        "query": "q",
        "context": {"runtime": {"task": "A"}},
    }
    if conflict == "ledger":
        monkeypatch.setattr(s.ledger, "record_batch", lambda *args, **kwargs: False)
    else:
        s.facade.advise(request, usage=ref)
        s.facade.advise(request, usage=ref)
        if conflict == "recommendation":
            claim.description = "replacement"
        elif conflict == "advice_id":
            advice_id = "replacement"
        elif conflict == "task":
            request["context"]["runtime"]["task"] = "B"
        else:
            request["query"] = "other"
    with pytest.raises(KnowUnavailableError):
        s.facade.advise(request, usage=ref)
    assert s.ledger.aggregate()["unit_1"]["advised_count"] == int(conflict != "ledger")
    assert s.tracker.tracked_count == int(conflict != "ledger")


@pytest.mark.parametrize("withdraw", [False, True])
def test_many_required_packs_do_not_turn_valid_advice_into_a_hidden_write(
    reference_pack, monkeypatch, withdraw
):
    from rosclaw.knowledge.contracts import AdviceRecommendationV2
    from rosclaw.knowledge.know_client import KnowUnavailableError

    s = setup_usage(reference_pack)
    supports = [
        reference_pack.model_copy(deep=True, update={"reference_pack_id": f"support-{n}"})
        for n in range(51)
    ]
    packs, ref = bundle(s, monkeypatch, *supports)
    how = s.facade.manager.how
    advise = how.advise

    def recommend(req):
        reply = advise(req)
        reply.recommendations = [
            AdviceRecommendationV2(
                action_type="inspect", description="d", rationale="r", knowledge_unit_ids=["unit_1"]
            )
        ]
        return reply

    monkeypatch.setattr(how, "advise", recommend)
    request = {
        "request_id": "r",
        "mode": "consult",
        "query": "q",
        "context": {"runtime": {"task": "A"}},
    }
    if withdraw:
        del packs["support-0"]
        with pytest.raises(KnowUnavailableError):
            s.facade.advise(request, usage=ref)
        assert s.ledger.aggregate()["unit_1"]["advised_count"] == 0
        return
    response = s.facade.advise(request, usage=ref)
    assert response.advice_id == "advice_1"
    assert s.ledger.aggregate()["unit_1"]["advised_count"] == 1
    assert s.facade.active_references()["reference_pack_ids"] == ["pack_1"]


@pytest.mark.parametrize("send", [False, True])
def test_audit_can_recover_contribution_after_host_exit(reference_pack, send):
    proofs = {"unit_1": "1" * 64, "unit_2": "2" * 64}
    s = setup_usage(reference_pack, verifier=lambda *args: proofs[args[-1]], send_feedback=send)
    ref = take(s)
    assert s.tracker.adopt(ref, episode="ep", units=proofs)
    assert finish(s, ref, "ep")
    s.tracker.unsubscribe()
    rows = s.store.query("knowledge_usage_events", {"usage_id": ref.key})
    assert len(rows) == 8
    assert {
        row["knowledge_unit_id"]: row.get("evidence_sha256")
        for row in rows
        if row["verdict"] == "useful"
    } == proofs
    assert not any(row.get("evidence_sha256") for row in rows if row["verdict"] != "useful")
    assert len(s.know.feedback) == 2 * int(send)


@pytest.mark.parametrize(
    ("stage", "field", "value"),
    [
        ("presented", "task_id", "elsewhere"),
        ("presented", "trace_id", "0" * 64),
        ("presented", "reference_pack_id", "pack_2"),
        ("used", "episode_id", "other-ep"),
        ("used", "knowledge_unit_id", "unit_2"),
        ("outcome_success", "verdict", "outcome_failure"),
        ("useful", "receipt_id", "wrong"),
        ("useful", "receipt_id", "ep"),
        ("useful", "advice_id", "other-advice"),
        ("useful", "evidence_sha256", "invalid"),
        ("useful", "evidence_sha256", "2" * 64),
        ("useful", "usage_id", "usage_" + "f" * 32),
    ],
)
def test_utility_requires_full_matching_chain(reference_pack, stage, field, value):
    s = setup_usage(reference_pack, verifier=lambda *_: "1" * 64)
    for task in ("tampered", "neighbor"):
        ref = take(s, task)
        assert s.tracker.adopt(ref, episode="ep", units=["unit_1"])
        assert finish(s, ref, "ep")
    table = "knowledge_usage_events"
    (row,) = s.store.query(
        table, {"verdict": stage, "task_id": "tampered", "knowledge_unit_id": "unit_1"}
    )
    s.store.insert(table, {**row, field: value})
    report = s.ledger.aggregate()
    assert report["unit_1"]["verified_success_count"] == 1
    assert report["unit_1"]["useful_count"] == 1
    assert report["unit_2"]["verified_success_count"] == 0
    assert s.ledger.aggregate("unit_1")["unit_1"] == report["unit_1"]

@pytest.mark.parametrize("swap", ["unit", "conclusion", "receipt", "proof"])
def test_valid_looking_contribution_cannot_move_between_units(reference_pack, swap):
    proofs = {"unit_1": "1" * 64, "unit_2": "2" * 64}
    s = setup_usage(reference_pack, verifier=lambda *args: proofs[args[-1]])
    ref = take(s)
    assert s.tracker.adopt(ref, episode="ep", units=proofs)
    assert finish(s, ref)
    table = "knowledge_usage_events"
    rows = s.store.query(table, {"verdict": "useful"})
    assert len(rows) == 2
    for i, original in enumerate(rows):
        row = original.copy()
        other = rows[1 - i]
        if swap == "unit":
            row["knowledge_unit_id"] = other["knowledge_unit_id"]
        elif swap == "conclusion":
            row["verdict"] = "misleading"
        elif swap == "receipt":
            row["receipt_id"] = "old"
        else:
            row["evidence_sha256"] = other["evidence_sha256"]
        s.store.insert(table, row)
    report = s.ledger.aggregate(strict=True)
    for counts in report.values():
        assert counts["outcome_success_count"] == counts["used_count"] == 1
        assert counts["verified_failure_count"] == counts["verified_success_count"] == 0
