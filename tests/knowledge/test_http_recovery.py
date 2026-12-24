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


@pytest.mark.parametrize("code", [401, 403, 404, 410])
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


@pytest.mark.parametrize("code", [403, 404, 503])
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
