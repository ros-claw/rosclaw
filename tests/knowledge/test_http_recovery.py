"""Offline loopback integration for the two service adapters and the host tracker."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from urllib.parse import unquote

import pytest

from rosclaw.knowledge.agent_tools import KnowledgeAgentTools
from rosclaw.knowledge.facade import KnowledgeFacade
from rosclaw.knowledge.how_client import HttpHowClient
from rosclaw.knowledge.know_client import HttpKnowClient
from rosclaw.knowledge.usage_tracker import KnowledgeUsageTracker


@pytest.fixture
def service(reference_pack, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    reference_pack.items[0].knowledge_unit_ids = ["a", "b"]
    state = SimpleNamespace(
        pack=reference_pack,
        packs={reference_pack.reference_pack_id: reference_pack},
        reads={},
        replies=[],
        sent=[],
        saved={},
        issues=[],
        withdraw=False,
        redirected=False,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, data=None):
            payload = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            key = unquote(self.path.removeprefix("/know/v2/reference-packs/"))
            if self.path == "/redirect":
                state.redirected = True
            if state.reads.get(key) == 302:
                self.send_response(302)
                self.send_header("Location", "/redirect")
                self.end_headers()
                return
            self.reply(
                state.reads.get(key, 200), state.packs.get(key, state.pack).model_dump(mode="json")
            )

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/know/v2/reference-packs":
                return self.reply(200, state.pack.model_dump(mode="json"))
            assert self.path == "/how/v2/feedback"
            state.sent.append(raw)
            code = state.replies.pop(0) if state.replies else 200
            if code not in (200, "lost"):
                return self.reply(code)
            fid = json.loads(raw)["feedback_id"]
            created = fid not in state.saved
            state.saved[fid] = raw
            if state.withdraw:
                state.reads[state.pack.reference_pack_id] = 404
            if code == "lost":
                self.close_connection = True
                return
            self.reply(200, {"created": created})

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        facade = KnowledgeFacade(SimpleNamespace(know=HttpKnowClient(url), how=HttpHowClient(url)))
        tracker = KnowledgeUsageTracker(
            None,
            facade,
            send_feedback=True,
            dependency_issue=lambda *args: state.issues.append(args),
        )
        tracker.subscribe()
        state.facade = facade
        state.tracker = tracker
        try:
            yield state
        finally:
            tracker.unsubscribe()
            server.shutdown()
            thread.join()


def present(s, attempt="one"):
    _, ref = s.facade.tracked_reference_pack(
        query="q", context={}, scope="site", attempt=attempt, role="r"
    )
    assert ref
    assert s.tracker.adopt(ref, episode=attempt, units=["a", "b"])
    return ref


def finish(s, ref):
    return s.tracker.settle(ref, episode=ref.attempt, receipt="r-" + ref.attempt, success=True)


@pytest.mark.parametrize("code", [429, 503])
def test_temporary_read_outage_keeps_the_original_use(service, code):
    s = service
    ref = present(s)
    s.reads["pack_1"] = code
    assert not finish(s, ref)
    assert s.tracker.tracked_count == 1 and not s.sent
    assert s.issues == [(ref, "pack_1", "read_failed")]
    result = KnowledgeAgentTools(s.facade).call(
        "rosclaw_know_open_reference_pack", {"reference_pack_id": "pack_1"}
    )
    assert result == {"status": "unavailable"}
    s.reads.clear()
    assert finish(s, ref) and len(s.saved) == 2


@pytest.mark.parametrize("code", [401, 403, 404, 409, 410])
def test_withdrawal_during_post_blocks_remaining_items_even_if_read_replica_lags(service, code):
    s = service
    ref = present(s)
    s.replies = [code]
    assert not finish(s, ref)
    assert len(s.sent) == 1 and not s.saved
    assert s.issues == [(ref, "pack_1", "feedback_rejected")]
    assert not s.tracker.retry(ref) and not s.tracker.tracked_count


def test_retry_stops_on_ambiguous_write_and_rechecks_read_before_retry(service):
    s = service
    ref = present(s)
    s.replies = [503]
    assert not finish(s, ref)
    assert len(s.sent) == 1 and not s.saved
    s.reads["pack_1"] = 503
    assert not s.tracker.retry(ref) and len(s.sent) == 1
    s.reads.clear()
    assert s.tracker.retry(ref)
    assert s.sent[0] == s.sent[1] and len(s.saved) == 2
    assert s.tracker.stats["outcome_success"] == 2


def test_same_site_withdrawal_requires_fresh_presentation(service):
    s = service
    a, b = present(s), present(s, "other")
    s.withdraw = True
    assert not finish(s, a) and len(s.saved) == 1
    assert not finish(s, b)
    assert not s.tracker.tracked_count
    s.withdraw = False
    s.pack.reference_pack_id = "new"
    assert not s.tracker.retry(a) and not finish(s, b)
    c = present(s, "rebuilt")
    assert finish(s, c)
    assert [json.loads(x)["receipt_ref"] for x in s.sent] == ["r-one", "r-rebuilt", "r-rebuilt"]


def test_wrong_id_on_open_is_never_exposed(service):
    tools = KnowledgeAgentTools(service.facade)
    assert tools.call("rosclaw_know_open_reference_pack", {"reference_pack_id": "different"}) == {
        "status": "unavailable"
    }


@pytest.mark.parametrize("withdraw", [False, True])
def test_lost_ack_after_receiver_stores_first_unit(service, withdraw):
    s = service
    ref = present(s)
    s.replies = ["lost"]
    s.withdraw = withdraw
    assert not finish(s, ref)
    assert len(s.sent) == len(s.saved) == 1 and s.tracker.stats["send_failed"] == 1
    if withdraw:
        assert not s.tracker.retry(ref)
        assert len(s.sent) == 1 and not s.tracker.tracked_count
    else:
        assert s.tracker.retry(ref)
        assert len(s.saved) == 2 and len(s.sent) == 3 and s.sent[0] == s.sent[1]
        assert s.tracker.stats["duplicate"] == s.tracker.stats["created"] == 1
    assert s.tracker.stats["outcome_success"] == 2


def test_third_source_withdrawn_while_another_task_reuses_primary(service):
    s = service
    for key in ("manual", "correction"):
        s.packs[key] = s.pack.model_copy(deep=True, update={"reference_pack_id": key})
    _, ref = s.facade.tracked_reference_pack(
        query="q",
        context={},
        scope="site",
        attempt="joined",
        role="r",
        required_packs=(s.packs["manual"], s.packs["correction"]),
    )
    independent = present(s, "independent")
    assert s.tracker.adopt(ref, episode="joined", units=["a"])
    s.reads["correction"] = 410
    assert not finish(s, ref) and s.issues == [(ref, "correction", "dependency_missing")]
    assert finish(s, independent)
    assert len(s.saved) == 2
    assert all(json.loads(x)["receipt_ref"] == "r-independent" for x in s.sent)
    s.reads.clear()
    assert not finish(s, ref)


def test_opaque_pack_id_remains_one_path_segment(service):
    s = service
    s.pack.reference_pack_id = "ref?#section/三"
    assert finish(s, present(s))


@pytest.mark.parametrize("code", [403, 404, 409, 503])
def test_active_references_hide_inaccessible_pack_and_its_metadata(service, code):
    s = service
    s.pack.warnings = ["private warning"]
    present(s)
    assert s.facade.active_references()["open_evidence_ids"] == ["ev_1"]
    s.reads["pack_1"] = code
    hidden = KnowledgeAgentTools(s.facade).call("rosclaw_knowledge_active_references", {})
    assert hidden["stale"]
    for field in (
        "reference_pack_ids",
        "project_ids",
        "open_evidence_ids",
        "compatibility_warnings",
    ):
        assert hidden[field] == []
    s.reads.clear()
    assert s.facade.active_references()["reference_pack_ids"] == (["pack_1"] if code == 503 else [])


def test_active_reference_does_not_follow_a_replaced_pack_or_forget_other_sources(service):
    s = service
    present(s)
    second = s.pack.model_copy(deep=True, update={"reference_pack_id": "second"})
    second.items[0].project_id = "project_2"
    second.items[0].evidence_refs[0].evidence_id = "ev_2"
    s.packs["second"] = second
    s.facade.workspace.observe_pack(second)
    s.pack.items[0].evidence_refs[0].snapshot_id = "replacement"
    result = s.facade.active_references()
    assert result["reference_pack_ids"] == ["second"]
    assert result["open_evidence_ids"] == ["ev_2"]
    assert result["project_ids"] == ["project_2"]
    assert result["stale"]


def test_stale_pack_cannot_be_opened_by_id(service):
    s = service
    present(s)
    s.pack.warnings = ["old"]
    s.pack.cached = s.pack.stale = True
    tools = KnowledgeAgentTools(s.facade)
    assert tools.call("rosclaw_know_open_reference_pack", {"reference_pack_id": "pack_1"}) == {
        "status": "unavailable"
    }
    assert not s.facade.active_references()["reference_pack_ids"]


@pytest.mark.parametrize(
    "change", ["policy_down", "revoked", "context", "mode", "unit", "citation", "stale"]
)
def test_how_cannot_bypass_current_know_policy(service, change):
    from rosclaw.knowledge.contracts import AdviceRecommendationV2
    from tests.knowledge.conftest import FakeHow

    s = service
    how = FakeHow(s.pack, s.facade.manager.know)

    def advice(request):
        result = how.advise(request)
        citation = s.pack.items[0].evidence_refs[0].model_copy(deep=True)
        if change == "citation":
            citation.snapshot_id = "other-project"
        result.recommendations = [
            AdviceRecommendationV2(
                action_type="inspect",
                description="private",
                rationale="private",
                knowledge_unit_ids=["outside" if change == "unit" else "a"],
                evidence_refs=[citation],
            )
        ]
        if change == "context":
            result.context_hash = "0" * 64
        if change == "mode":
            result.mode = "diagnose"
        if change == "stale":
            result.reference_pack_cached = result.reference_pack_stale = True
        return result

    s.facade.manager.how = SimpleNamespace(advise=advice)
    if change in {"policy_down", "revoked"}:
        s.reads["pack_1"] = 503 if change == "policy_down" else 403
    tools = KnowledgeAgentTools(s.facade)
    assert tools.call(
        "rosclaw_how_advice",
        {
            "request_id": "request",
            "mode": "consult",
            "query": "q",
            "context": {"runtime": {"task": "current"}},
        },
    ) == {"status": "unavailable"}
    assert not s.facade.active_references()["reference_pack_ids"]


def test_advice_and_explanation_must_keep_unit_and_evidence_together(service):
    from rosclaw.knowledge.contracts import AdviceRecommendationV2, HowExplanationV1
    from rosclaw.knowledge.know_client import KnowUnavailableError
    from tests.knowledge.conftest import FakeHow

    s = service
    other = s.pack.items[0].model_copy(deep=True)
    other.rank = 2
    other.knowledge_unit_ids = ["other"]
    other.evidence_refs[0].evidence_id = "different"
    s.pack.items.append(other)
    provider = FakeHow(s.pack, s.facade.manager.know)
    decision = {
        "knowledge_unit_ids": ["a"],
        "title": "first",
        "compatibility": "compatible",
        "accepted": True,
        "reasons": ["match"],
        "evidence_ids": ["ev_1"],
    }
    explanation = HowExplanationV1(
        advice_id="advice_1", mode="consult", reference_pack_id="pack_1", knowledge_used=[decision]
    )
    suggestion = AdviceRecommendationV2(
        action_type="inspect",
        description="private",
        rationale="source",
        knowledge_unit_ids=["a"],
        evidence_refs=[other.evidence_refs[0]],
    )

    def advise(request):
        bundle = provider.advise(request)
        bundle.recommendations = [suggestion]
        bundle.explanation = explanation
        return bundle

    s.facade.manager.how = SimpleNamespace(
        advise=advise, explain=lambda key: explanation.model_dump()
    )
    request = {
        "request_id": "one",
        "mode": "consult",
        "query": "q",
        "context": {"runtime": {"task": "current"}},
    }
    with pytest.raises(KnowUnavailableError):
        s.facade.advise(request)
    suggestion.knowledge_unit_ids = ["other"]
    assert s.facade.advise(request).advice_id == "advice_1"
    assert s.facade.how_explain("advice_1")["reference_pack_id"] == "pack_1"
    explanation.knowledge_used[0].evidence_ids = ["different"]
    with pytest.raises(KnowUnavailableError):
        s.facade.advise(request)
    with pytest.raises(KnowUnavailableError):
        s.facade.how_explain("advice_1")
    explanation.knowledge_used[0].evidence_ids = ["ev_1"]
    s.reads["pack_1"] = 410
    with pytest.raises(KnowUnavailableError):
        s.facade.how_explain("advice_1")


def test_direct_denial_evicts_workspace_before_policy_recovers(service):
    s = service
    present(s)
    s.reads["pack_1"] = 403
    assert s.facade.get_reference_pack("pack_1") is None
    s.reads.clear()
    assert not s.facade.active_references()["reference_pack_ids"]


def test_opaque_reference_cannot_redirect_the_policy_check(service):
    s = service
    present(s)
    s.reads["pack_1"] = 302
    assert s.facade.active_references()["stale"]
    assert not s.redirected


@pytest.mark.parametrize("code", [403, 409, 410])
def test_denial_seen_by_reader_cannot_revive_adoption_or_deferred_feedback(service, code):
    s = service
    adopted = present(s, "adopted")
    pending = present(s, "pending")
    s.replies = ["lost"]
    assert not finish(s, pending) and len(s.saved) == 1
    s.reads["pack_1"] = code
    assert not s.facade.active_references()["reference_pack_ids"]
    s.reads.clear()  # An old replica can still serve identical bytes.
    assert not finish(s, adopted)
    assert not s.tracker.retry(pending)
    assert not s.tracker.tracked_count and len(s.sent) == 1
    assert not s.facade.active_references()["reference_pack_ids"]
    assert finish(s, present(s, "fresh"))
    assert [json.loads(x)["receipt_ref"] for x in s.sent] == ["r-pending", "r-fresh", "r-fresh"]


def test_reimport_changed_exception_then_old_response_never_restores_a_support(service):
    s = service
    support = s.pack.model_copy(deep=True, update={"reference_pack_id": "exception"})
    s.packs["exception"] = support
    _, joined = s.facade.tracked_reference_pack(
        query="q", context={}, scope="site", attempt="joined", role="r", required_packs=(support,)
    )
    assert s.tracker.adopt(joined, episode="joined", units=["a"])
    other = present(s, "independent")
    replacement = support.model_copy(deep=True)
    replacement.items[0].incompatibilities = ["except in wet conditions"]
    s.packs["exception"] = replacement
    assert s.facade.get_reference_pack("exception") == replacement
    s.packs["exception"] = support
    assert not finish(s, joined)
    assert finish(s, other)
    assert s.issues == [(joined, "exception", "dependency_changed")]
    assert [json.loads(x)["receipt_ref"] for x in s.sent] == ["r-independent"] * 2


def test_late_denial_cannot_cancel_a_fresh_presentation_with_identical_bytes(service, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    s = service
    old = present(s, "old")
    started, resume = threading.Event(), threading.Event()
    know = s.facade.manager.know
    read = know.get_reference_pack

    def delayed(key):
        if started.is_set():
            return read(key)
        started.set()
        assert resume.wait(5)
        return None

    monkeypatch.setattr(know, "get_reference_pack", delayed)
    with ThreadPoolExecutor(max_workers=1) as pool:
        stale = pool.submit(s.facade.active_references)
        try:
            assert started.wait(5)
            fresh = present(s, "fresh")
        finally:
            resume.set()
        assert stale.result(timeout=5)["stale"]
    assert not finish(s, old)
    assert s.facade.active_references()["reference_pack_ids"] == ["pack_1"]
    assert finish(s, fresh) and len(s.sent) == 2


def test_feedback_conflict_is_local_to_one_use(service):
    s = service
    old, other = present(s, "old"), present(s, "other")
    s.replies = [409]
    assert not finish(s, old) and not s.tracker.retry(old)
    assert finish(s, other)
    assert [json.loads(x)["receipt_ref"] for x in s.sent] == ["r-old", "r-other", "r-other"]


def test_direct_replacement_cannot_reopen_old_workspace_metadata(service):
    s = service
    old = present(s, "old")
    replacement = s.pack.model_copy(deep=True)
    replacement.items[0].source_version = "new"
    s.packs["pack_1"] = replacement
    assert s.facade.get_reference_pack("pack_1") == replacement
    s.packs["pack_1"] = s.pack
    assert not s.facade.active_references()["reference_pack_ids"]
    assert not finish(s, old) and not s.saved


@pytest.mark.parametrize("stale", [False, True])
def test_late_search_cannot_replace_newer_display_or_adoption(service, monkeypatch, stale):
    from concurrent.futures import ThreadPoolExecutor

    from rosclaw.knowledge.know_client import KnowUnavailableError

    s = service
    started, resume = threading.Event(), threading.Event()
    know = s.facade.manager.know
    search = know.reference_pack

    def delayed(**kwargs):
        pack = search(**kwargs)
        if not started.is_set():
            started.set()
            assert resume.wait(5)
            if stale:
                pack.warnings = ["expired"]
                pack.cached = pack.stale = True
        return pack

    monkeypatch.setattr(know, "reference_pack", delayed)
    with ThreadPoolExecutor(max_workers=1) as pool:
        old = pool.submit(s.facade.reference_pack, query="q", context={})
        try:
            assert started.wait(5)
            s.pack.items[0].evidence_refs[0].snapshot_id = "reimported"
            s.pack.items[0].evidence_refs[0].evidence_id = "ev_new"
            fresh = present(s, "fresh")
        finally:
            resume.set()
        with pytest.raises(KnowUnavailableError):
            old.result(timeout=5)
    assert s.facade.active_references()["open_evidence_ids"] == ["ev_new"]
    assert finish(s, fresh) and len(s.saved) == 2


def test_tracker_rejects_unvalidated_reads_even_if_adapter_omits_notifications(
    service, monkeypatch
):
    s = service
    first = present(s, "first")
    second = present(s, "other")
    monkeypatch.setattr(s.facade, "get_reference_pack", lambda key: None)
    assert not finish(s, first)
    assert not s.sent and s.issues == [(first, "pack_1", "dependency_missing")]
    replacement = s.pack.model_copy(deep=True)
    replacement.items[0].source_version = "other"
    monkeypatch.setattr(s.facade, "get_reference_pack", lambda key: replacement)
    assert not finish(s, second)
    assert s.issues[-1] == (second, "pack_1", "dependency_changed")
    assert not s.tracker.tracked_count and not s.sent


@pytest.mark.parametrize("entry", ["search", "open"])
@pytest.mark.parametrize("case", ["first", "shown", "renewed", "rollover", "unrelated"])
def test_inflight_response_cannot_reopen_after_conflict(service, monkeypatch, entry, case):
    from rosclaw.knowledge.workspace import ActiveReferenceWorkspace

    s = service
    s.facade.workspace = ActiveReferenceWorkspace(max_items=2)
    if case != "first":
        present(s, "old")
    know = s.facade.manager.know
    method = "reference_pack" if entry == "search" else "get_reference_pack"
    read = getattr(know, method)
    tools = KnowledgeAgentTools(s.facade)
    key = {"reference_pack_id": "pack_1"}
    name = "rosclaw_know_open_reference_pack"
    renewed = None

    def delayed(*args, **kwargs):
        nonlocal renewed
        result = read(*args, **kwargs)
        # Re-enter the facade while the response is in flight, without sleeps.
        with monkeypatch.context() as inner:
            inner.setattr(know, method, read)
            target = "other" if case == "unrelated" else "pack_1"
            s.reads[target] = 409
            assert tools.call(name, {"reference_pack_id": target})["status"] == "not_found"
            s.reads.clear()
            if case == "renewed":
                renewed = present(s, "renewed")
            if case == "rollover":
                for other in ("second", "third"):
                    s.reads[other] = 409
                    assert s.facade.get_reference_pack(other) is None
        return result

    with monkeypatch.context() as patch:
        patch.setattr(know, method, delayed)
        if entry == "search":
            response = tools.call(
                "rosclaw_know_build_reference_pack", {"query": "q", "context": {}}
            )
        else:
            response = tools.call(name, key)
    if case == "unrelated":
        assert response["reference_pack_id"] == "pack_1"
        assert s.tracker.tracked_count == 1
        return
    assert response == {"status": "unavailable"}
    if case == "renewed":
        assert s.facade.active_references()["reference_pack_ids"] == ["pack_1"]
        assert finish(s, renewed)
    else:
        assert not s.facade.active_references()["reference_pack_ids"]
    assert s.tracker.tracked_count == 0
    assert finish(s, present(s, "fresh"))


@pytest.mark.parametrize("phase", ["adopt", "settle", "send", "suffix", "retry", "confirm"])
@pytest.mark.parametrize("fault", [404, 503, "row", "same"])
def test_support_changes_while_reading_primary(service, monkeypatch, phase, fault):
    """The provider changes an earlier dependency without notifying the facade."""
    s = service
    support = s.pack.model_copy(deep=True, update={"reference_pack_id": "exception"})
    s.packs["exception"] = support
    _, ref = s.facade.tracked_reference_pack(
        query="q",
        context={},
        scope="site",
        attempt="joined",
        role="r",
        required_packs=(support, support),
    )
    other = present(s, "independent")

    def adopt():
        return s.tracker.adopt(ref, episode="joined", units=["a", "b"])

    if phase != "adopt":
        assert adopt()
    if phase == "retry":
        s.replies = ["lost"]
        assert not finish(s, ref)
        assert len(s.sent) == len(s.saved) == 1

    know = s.facade.manager.know
    get = know.get_reference_pack
    reads = []

    def read(key):
        result = get(key)
        reads.append(key)
        # Settle, each feedback POST and final confirmation recheck dependencies.
        trigger = {"send": 2, "suffix": 3, "retry": 2, "confirm": 4}.get(phase, 1)
        if key == "pack_1" and reads.count(key) == trigger:
            if fault == "row":
                revised = support.model_copy(deep=True)
                revised.items[0].evidence_refs[0].start_line += 1
                s.packs["exception"] = revised
            elif fault == "same":
                s.packs["exception"] = support.model_copy(deep=True)
            else:
                s.reads["exception"] = fault
        return result

    def run():
        if phase == "adopt":
            return adopt()
        if phase == "retry":
            return s.tracker.retry(ref)
        return finish(s, ref)

    with monkeypatch.context() as patch:
        patch.setattr(know, "get_reference_pack", read)
        assert run() is (fault == "same")
    if fault != "same":
        if phase == "settle":
            assert s.tracker.stats["outcome_success"] == 0
        expected = {"suffix": 1, "retry": 1, "confirm": 2}.get(phase, 0)
        assert len(s.sent) == len(s.saved) == expected
        reason = {404: "dependency_missing", 503: "read_failed", "row": "dependency_changed"}
        assert s.issues == [(ref, "exception", reason[fault])]
        s.reads.clear()
        s.packs["exception"] = support
        if fault == 503:
            if phase in ("suffix", "send", "retry", "confirm"):
                assert s.tracker.retry(ref)
            else:
                assert run()
        else:
            assert not run() and not s.tracker.retry(ref)
    if fault in (503, "same"):
        if phase == "adopt":
            assert finish(s, ref)
        assert s.tracker.stats["outcome_success"] == 2
        assert len(s.saved) == 2
        assert len(s.sent) == 2 + int(phase == "retry")
        if phase == "retry":
            assert s.sent[0] == s.sent[1]
    assert finish(s, other)
    assert [json.loads(x)["receipt_ref"] for x in s.sent[-2:]] == ["r-independent"] * 2
    assert not s.tracker.tracked_count


@pytest.mark.parametrize("accepted", [True, False])
@pytest.mark.parametrize("binding", ["missing", "ambiguous", "shared", "repeated", "complete"])
def test_decision_citations_are_checked_per_unit_on_both_paths(service, accepted, binding):
    from rosclaw.knowledge.contracts import HowExplanationV1
    from rosclaw.knowledge.know_client import KnowUnavailableError
    from tests.knowledge.conftest import FakeHow

    s = service
    first = s.pack.items[0]
    if binding != "shared":
        first.knowledge_unit_ids = ["a"]
        other = first.model_copy(deep=True)
        other.rank = 2
        other.knowledge_unit_ids = ["b"]
        if binding == "ambiguous":
            other.evidence_refs[0].snapshot_id = "elsewhere"
        elif binding != "repeated":
            other.evidence_refs[0].evidence_id = "ev_2"
        s.pack.items.append(other)
    decision = {
        "knowledge_unit_ids": ["b", "a"],
        "title": "combined",
        "compatibility": "compatible" if accepted else "incompatible",
        "accepted": accepted,
        "reasons": ["scope"],
        "evidence_ids": ["ev_2", "ev_1"] if binding == "complete" else ["ev_1"],
    }
    explanation = HowExplanationV1(
        advice_id="advice_1",
        mode="consult",
        reference_pack_id="pack_1",
        knowledge_used=[decision] if accepted else [],
        knowledge_rejected=[] if accepted else [decision],
    )
    provider = FakeHow(s.pack, s.facade.manager.know)

    def advise(request):
        bundle = provider.advise(request)
        bundle.explanation = explanation
        return bundle

    s.facade.manager.how = SimpleNamespace(
        advise=advise, explain=lambda key: explanation.model_dump()
    )
    result = KnowledgeAgentTools(s.facade).call(
        "rosclaw_how_advice",
        {"request_id": "r", "mode": "consult", "query": "q", "context": {"runtime": {"task": "A"}}},
    )
    if binding in {"missing", "ambiguous"}:
        with pytest.raises(KnowUnavailableError):
            s.facade.how_explain("advice_1")
        assert result == {"status": "unavailable"}
        assert not s.facade.active_references()["reference_pack_ids"]
    else:
        assert result["explanation"] == s.facade.how_explain("advice_1")


@pytest.mark.parametrize("entry", ["advice", "explain"])
@pytest.mark.parametrize("change", ["denied", "renewed", "revision", "unrelated", "stable"])
def test_how_response_cannot_cross_a_know_conflict(service, entry, change):
    """How may return a buffered response after an earlier reference was withdrawn."""
    from rosclaw.knowledge.know_client import KnowUnavailableError
    from tests.knowledge.conftest import FakeHow

    s = service
    how = FakeHow(s.pack, s.facade.manager.know)
    tools = KnowledgeAgentTools(s.facade)
    renewed = []

    def during_request():
        if change == "stable":
            return
        if change == "revision":
            s.pack.items[0].source_version = "replacement"
        else:
            key = "other" if change == "unrelated" else "pack_1"
            s.reads[key] = 410
            assert s.facade.get_reference_pack(key) is None
            s.reads.clear()
        if change in {"renewed", "revision"}:
            renewed.append(present(s, "new"))
            # A lagging replica serves the previous text for the next lookup.
            s.pack.items[0].source_version = "commit:abc"

    def advise(req):
        result = how.advise(req)
        during_request()
        return result

    def explain(key):
        during_request()
        return {"advice_id": key, "reference_pack_id": "pack_1", "mode": "consult"}

    s.facade.manager.how = SimpleNamespace(
        advise=advise, explain=explain, submit_feedback=s.facade.manager.how.submit_feedback
    )
    valid = change in {"unrelated", "stable"}
    if entry == "advice":
        response = tools.call(
            "rosclaw_how_advice",
            {
                "request_id": "r",
                "mode": "consult",
                "query": "q",
                "context": {"runtime": {"task": "current"}},
            },
        )
        if valid:
            assert response["advice_id"] == "advice_1"
        else:
            assert response == {"status": "unavailable"}
    elif valid:
        assert s.facade.how_explain("advice_1")["reference_pack_id"] == "pack_1"
    else:
        with pytest.raises(KnowUnavailableError):
            s.facade.how_explain("advice_1")
    if change == "revision":
        s.pack.items[0].source_version = "replacement"
    if renewed:
        assert s.facade.active_references()["reference_pack_ids"] == ["pack_1"]
        assert finish(s, renewed[0])
    elif not valid:
        assert not s.facade.active_references()["reference_pack_ids"]


@pytest.mark.parametrize("fault", [404, 503, "revision", "wrong_handle", "unsubscribed"])
def test_scoped_advice_requires_current_dependencies(service, monkeypatch, fault):
    from rosclaw.knowledge.know_client import KnowUnavailableError
    from tests.knowledge.conftest import FakeHow

    s = service
    s.facade.manager.how = FakeHow(s.pack, s.facade.manager.know)
    support = s.pack.model_copy(deep=True, update={"reference_pack_id": "support"})
    s.packs["support"] = support
    _, ref = s.facade.tracked_reference_pack(
        query="q", context={}, scope="site", attempt="one", role="r", required_packs=(support,)
    )
    assert ref
    request = {
        "request_id": "r",
        "mode": "consult",
        "query": "q",
        "context": {"runtime": {"task": "current"}},
    }
    if fault == "wrong_handle":
        from dataclasses import replace

        ref = replace(ref, attempt="two")
    elif fault == "unsubscribed":
        s.tracker.unsubscribe()
    elif fault == "revision":
        support.items[0].source_version = "replacement"
    else:
        s.reads["support"] = fault
    published = []
    monkeypatch.setattr(s.facade.events, "publish", lambda topic, data: published.append(topic))
    with pytest.raises(KnowUnavailableError):
        s.facade.advise(request, usage=ref)
    assert not published and not s.sent
    if fault == 503:
        s.reads.clear()
        assert s.facade.advise(request, usage=ref).advice_id == "advice_1"
        assert published == ["how.advice.created"]
    if fault in {404, "revision"}:
        s.reads.clear()
        assert not s.tracker.adopt(ref, episode="ep", units=["a"])
    assert s.facade.advise(request).advice_id == "advice_1"


@pytest.mark.parametrize("change", [403, 410, 503, "revised", "stable"])
def test_active_workspace_rechecks_earlier_sources(service, monkeypatch, change):
    s = service
    s.pack.warnings = ["first warning"]
    ref = present(s)
    second = s.pack.model_copy(deep=True, update={"reference_pack_id": "second"})
    second.items[0].project_id = "project_2"
    second.items[0].evidence_refs[0].evidence_id = "ev_2"
    second.warnings = ["second warning"]
    s.packs["second"] = second
    s.facade.workspace.observe_pack(second)
    know = s.facade.manager.know
    get = know.get_reference_pack
    reads = []

    def read(key):
        reads.append(key)
        # The provider changes independently after serving the first pack.
        if key == "second":
            if change == "revised":
                s.pack.items[0].source_version = "other"
            elif isinstance(change, int):
                s.reads["pack_1"] = change
        return get(key)

    with monkeypatch.context() as patch:
        patch.setattr(know, "get_reference_pack", read)
        view = s.facade.active_references()
    assert view["stale"] == (change != "stable")
    indexes = [1, 2] if change == "stable" else [] if change == 503 else [2]
    assert view["reference_pack_ids"] == [{1: "pack_1", 2: "second"}[i] for i in indexes]
    assert view["project_ids"] == [f"project_{i}" for i in indexes]
    assert view["open_evidence_ids"] == [f"ev_{i}" for i in indexes]
    assert view["compatibility_warnings"] == [
        {1: "first warning", 2: "second warning"}[i] for i in indexes
    ]
    assert reads == ["pack_1", "second", "pack_1"]
    s.reads.clear()
    s.pack.items[0].source_version = "commit:abc"
    assert finish(s, ref) == (change in {"stable", 503})
    assert s.facade.active_references()["reference_pack_ids"] == (
        ["pack_1", "second"] if change in {"stable", 503} else ["second"]
    )


@pytest.mark.parametrize(
    "case",
    [
        "used_false",
        "rejected_true",
        "accepted_incompatible",
        "overlap",
        "recommend_rejected",
        "abstain_implement",
        "abstain_configure",
        "abstain_inspect",
        "separate",
        "abstain",
    ],
)
def test_how_decisions_cannot_credit_rejected_evidence(service, monkeypatch, case):
    from rosclaw.knowledge.contracts import AdviceRecommendationV2, HowExplanationV1
    from rosclaw.knowledge.know_client import KnowUnavailableError
    from tests.knowledge.conftest import FakeHow

    s = service
    _, ref = s.facade.tracked_reference_pack(
        query="q", context={}, scope="site", attempt="attempt", role="reader"
    )
    assert ref
    provider = FakeHow(s.pack, s.facade.manager.know)
    used = {
        "knowledge_unit_ids": ["a"],
        "title": "one",
        "compatibility": "incompatible"
        if case == "accepted_incompatible"
        else "partially_compatible",
        "accepted": case != "used_false",
        "reasons": ["scope"],
        "evidence_ids": ["ev_1"],
    }
    rejected = {
        **used,
        "knowledge_unit_ids": ["b", "a"] if case == "overlap" else ["b"],
        "title": "two",
        "compatibility": "incompatible",
        "accepted": case == "rejected_true",
    }
    explanation = HowExplanationV1(
        advice_id="advice_1",
        mode="consult",
        reference_pack_id="pack_1",
        knowledge_used=[] if case.startswith("abstain") else [used],
        knowledge_rejected=[rejected],
    )

    def advise(request):
        bundle = provider.advise(request)
        bundle.explanation = explanation
        if case.startswith("abstain"):
            bundle.abstention_reason = "not enough evidence"
            bundle.abstained = True
        bundle.recommendations = [
            AdviceRecommendationV2(
                action_type={
                    "abstain": "abstain",
                    "abstain_configure": "configure",
                    "abstain_inspect": "inspect",
                }.get(case, "implement"),
                description="private",
                rationale="private",
                knowledge_unit_ids=["b" if case in ("recommend_rejected", "abstain") else "a"],
                evidence_refs=s.pack.items[0].evidence_refs,
            )
        ]
        return bundle

    s.facade.manager.how = SimpleNamespace(
        advise=advise, explain=lambda key: explanation.model_dump()
    )
    published = []
    monkeypatch.setattr(s.facade.events, "publish", lambda topic, data: published.append(topic))
    request = {
        "request_id": "r",
        "mode": "consult",
        "query": "q",
        "context": {"runtime": {"task": "A"}},
    }
    if case in {"separate", "abstain", "abstain_inspect"}:
        assert s.facade.advise(request, usage=ref).explanation == explanation
        assert s.tracker.stats["advised"] == int(case == "separate")
        assert len(published) == 1
        return
    with pytest.raises(KnowUnavailableError):
        s.facade.advise(request, usage=ref)
    assert not published and not s.sent and not s.tracker.stats["advised"]
    assert KnowledgeAgentTools(s.facade).call("rosclaw_how_advice", request) == {
        "status": "unavailable"
    }
    if case in {"used_false", "rejected_true", "accepted_incompatible", "overlap"}:
        with pytest.raises(KnowUnavailableError):
            s.facade.how_explain("advice_1")
    else:
        assert s.facade.how_explain("advice_1") == explanation.model_dump(mode="json")
    # A bad answer does not poison the original attempt or count as a use.
    s.facade.manager.how = provider
    assert s.facade.advise(request, usage=ref).advice_id == "advice_1"
    assert not s.tracker.stats["advised"]


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ({"context_hash": "1" * 64}, {"context_hash": "2" * 64}),
        (
            {"reference_pack_id": "lab:pack", "knowledge_unit_id": "unit"},
            {"reference_pack_id": "lab", "knowledge_unit_id": "pack:unit"},
        ),
        (
            {"receipt_ref": "receipt:a", "practice_ref": "session"},
            {"receipt_ref": "receipt", "practice_ref": "a:session"},
        ),
        ({"origin": "user"}, {"origin": "agent"}),
        (
            {"usage_ref": "shared", "knowledge_unit_id": "unit:a"},
            {"usage_ref": "shared", "knowledge_unit_id": "unit:b"},
        ),
    ],
)
def test_feedback_deduplication_respects_ownership(service, left, right):
    from rosclaw.knowledge.feedback_adapter import build_usage_feedback

    base = {
        "reference_pack_id": "pack",
        "advice_id": "advice",
        "knowledge_unit_id": "unit",
        "context_hash": "a" * 64,
        "origin": "user",
        "verdict": "unknown",
    }
    one, two = [build_usage_feedback(**(base | part)) for part in (left, right)]
    again = build_usage_feedback(**(base | left), reason="retry")
    assert service.facade.feedback(one)
    assert service.facade.feedback(two)
    assert not service.facade.feedback(again)
    assert set(service.saved) == {one.feedback_id, two.feedback_id}
    assert len(service.saved) == 2
