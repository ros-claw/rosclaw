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
