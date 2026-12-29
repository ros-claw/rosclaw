"""Lost approval admission responses must never allocate another proposal or transfer a lease."""

from __future__ import annotations

import asyncio
import json
import threading
from copy import deepcopy

import pytest

from rosclaw.daemon.client import DaemonClient, DaemonRequestError, DaemonResponseLostError
from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import ControlPlaneError, DaemonControlPlane
from rosclaw.kernel import ExecutionMode
from rosclaw.operator.store import proposal_id
from tests.daemon.test_operator_history import OTHER, _shadow
from tests.daemon.test_operator_proposals import _executor, _runtime

DISPLAY = {"title": "Preview", "parameters": {"counter": 1}}
CREATE = "operator.proposal.create_owned"
QUERY = "operator.proposal.reconcile"


@pytest.fixture
def waiting(tmp_path):
    action = _shadow("admission")
    runtime = _runtime()
    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.SHADOW, _executor)
    with DaemonLedger(tmp_path / "store" / "history") as ledger:
        daemon = RosclawDaemon(
            service=DaemonControlPlane(runtime=runtime, ledger=ledger),
            socket_path=tmp_path / "run" / "rosclawd.sock",
        )
        daemon.start()
        try:
            client = DaemonClient(socket_path=daemon.socket_path)
            yield client, daemon.service, action, ledger
            status = client.get_runtime_status()
            assert status["queue"] == {"QUEUED": 0, "RUNNING": 0, "FINISHED": 0, "CANCELLED": 0}
            assert status["hardware_actions_executed"] == 0
            assert status["permits"]["registered"] == 0
        finally:
            daemon.stop()


def _args(action, attempt="my-attempt"):
    return {
        "action": action,
        "display": deepcopy(DISPLAY),
        "ttl_sec": 60,
        "session_creation_id": attempt,
        "client_reference": {"mission_id": "mission"},
    }


@pytest.mark.parametrize(
    "fault",
    [
        "truncated",
        "swapped",
        "bad_body",
        "bad_display",
        "missing_ownership",
        "corrupt_mode",
        "corrupt_intent",
        "corrupt_proposal",
        "bad_owner",
    ],
)
def test_one_lost_reply_reconciles_the_exact_creation(waiting, monkeypatch, fault):
    client, _, action, ledger = waiting
    real = client.call
    calls = []
    args = _args(action)
    frozen = action.detached()

    def receive(method, params=None):
        calls.append(method)
        result = real(method, params)
        if method == CREATE:
            action.arguments["added"] = True
            args["display"]["parameters"]["counter"] = True
            args["client_reference"]["mission_id"] = "changed"
            if fault == "truncated":
                raise DaemonResponseLostError("TRUNCATED_FRAME", "original lost")
            if fault == "missing_ownership":
                result.pop("session_created_by_request")
            elif fault == "bad_display":
                result["proposal"]["display"]["parameters"]["counter"] = True
            elif fault == "bad_owner":
                result["proposal"]["origin"]["uid"] += 1
            else:
                key = {
                    "swapped": "action_id",
                    "bad_body": "body_snapshot_hash",
                    "corrupt_intent": "action_intent_hash",
                    "corrupt_mode": "execution_mode",
                    "corrupt_proposal": "request_id",
                }[fault]
                result["proposal"][key] = "different"
        return result

    monkeypatch.setattr(client, "call", receive)
    response = client.create_operator_proposal(**args)
    assert calls == [CREATE, QUERY]
    proposal = response["proposal"]
    assert response["session_created_by_request"] is True
    assert proposal["state"] in {"CREATED", "PRESENTED"}
    assert proposal["request_id"] == proposal_id(frozen.action_id)
    assert proposal["action_id"] == frozen.action_id
    assert proposal["display"]["parameters"]["counter"] is not True
    assert proposal["client_reference"] == {"mission_id": "mission"}
    assert "my-attempt" not in json.dumps(response)
    assert len(ledger.events(entity_kind="OPERATOR_PROPOSAL")) == 1
    assert len(ledger.events(entity_kind="SESSION")) == 1
    other = real(QUERY, {**_args(frozen, "other-attempt"), "action": frozen.to_dict()})
    assert other["session_created_by_request"] is False
    assert len(ledger.events(entity_kind="SESSION")) == 1


def test_ambiguous_second_reply_returns_lookup_ids_and_never_retries(waiting, monkeypatch):
    client, _, action, ledger = waiting
    real = client.call
    calls = []

    def receive(method, params=None):
        calls.append(method)
        result = real(method, params)
        if method == CREATE:
            raise DaemonResponseLostError("TRUNCATED_FRAME", "lost")
        result["proposal"]["action_id"] = "incorrect"
        return result

    monkeypatch.setattr(client, "call", receive)
    with pytest.raises(DaemonRequestError) as exc:
        client.create_operator_proposal(**_args(action))
    assert calls == [CREATE, QUERY] and exc.value.code == "OPERATOR_DECISION_UNKNOWN"
    assert exc.value.details == {
        "action_id": action.action_id,
        "request_id": proposal_id(action.action_id),
        "dispatch_state": "UNKNOWN",
    }
    assert len(ledger.events(entity_kind="OPERATOR_PROPOSAL")) == 1


def test_query_cannot_create_sessions_or_rebind_a_prior_attempt(waiting):
    client, service, action, ledger = waiting
    args = _args(action)
    params = {**args, "action": action.to_dict()}
    before = len(ledger.events())
    with pytest.raises(DaemonRequestError) as exc:
        client.call(QUERY, params)
    assert exc.value.code == "PROPOSAL_NOT_FOUND"
    assert len(ledger.events()) == before
    client.create_operator_proposal(**args)
    before = len(ledger.events())
    for key, other in [
        ("action", {**action.to_dict(), "session_id": "wrong"}),
        ("action", {**action.to_dict(), "arguments": {"foo": 4}}),
        ("client_reference", {"mission_id": "other"}),
        ("display", {"title": "Preview", "parameters": {"counter": True}}),
    ]:
        with pytest.raises(DaemonRequestError) as exc:
            client.call(QUERY, {**params, key: other})
        assert exc.value.code == "PROPOSAL_ACTION_ID_CONFLICT"
    with pytest.raises(ControlPlaneError) as exc:
        service.reconcile_operator_proposal(**args, peer=OTHER)
    assert exc.value.code == "PROPOSAL_OWNERSHIP_MISMATCH"
    assert len(ledger.events()) == before
    assert client.get_session(action.session_id)["session"]["state"] == "ACTIVE"


def test_ordinary_status_cannot_be_used_as_an_ownership_token(waiting):
    client, _, action, ledger = waiting
    client.create_operator_proposal(**_args(action))
    result = client.get_operator_proposal(proposal_id(action.action_id))
    assert "session_created_by_request" not in result
    assert "my-attempt" not in json.dumps(result)
    assert "my-attempt" not in repr(ledger.events(entity_kind="OPERATOR_PROPOSAL"))
    with pytest.raises(DaemonRequestError, match="session_creation_id"):
        params = _args(action)
        del params["session_creation_id"]
        client.call(QUERY, {**params, "action": action.to_dict()})


@pytest.mark.parametrize(
    "corrupt", ["expires_at", "created_at", "session_owner", "pending_decision"]
)
def test_response_must_match_the_approval_window_and_state(waiting, monkeypatch, corrupt):
    client, _, action, _ = waiting
    real = client.call
    calls = []

    def swap(method, params=None):
        calls.append(method)
        result = real(method, params)
        if method == CREATE:
            if corrupt == "session_owner":
                result["proposal"]["origin"]["uid"] = True
            elif corrupt == "pending_decision":
                result["decision"] = "TERMINAL"
            else:
                result["proposal"][corrupt] = "1900-01-01T00:00:00Z"
        return result

    monkeypatch.setattr(client, "call", swap)
    response = client.create_operator_proposal(**_args(action))
    assert calls == [CREATE, QUERY]
    assert (
        response["decision"] == "APPROVAL_PENDING"
        and response["session_created_by_request"] is True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("defer", [True, False])
@pytest.mark.parametrize("borrowed", [True, False])
async def test_host_exit_during_proposal_cannot_issue_approval_or_take_ownership(
    waiting, tmp_path, monkeypatch, defer, borrowed
):
    from rosclaw.mcp.adapters.runtime_client import RuntimeClient
    from rosclaw.mcp.schemas.common import MCPError

    client, _, _, _ = waiting
    approvals = []

    async def approve(params):
        approvals.append(params)
        return {"ok": False}

    facade = RuntimeClient(
        project_root=tmp_path, robot_id="test", runtime_profile={}, daemon_client=client,
        operator_confirm=approve,
    )
    prepared = facade.prepare_operator_action(
        capability_id="fixture.run", body_id="test", arguments={}, body_snapshot_hash="a" * 64
    )
    action = prepared.action
    if borrowed:
        client.create_operator_proposal(
            action, display={}, ttl_sec=60, session_creation_id="other-owner"
        )
    created = threading.Event()
    reply = threading.Event()
    create = client.create_operator_proposal

    def delayed(*args, **kwargs):
        result = create(*args, **kwargs)
        assert result["session_created_by_request"] is not borrowed
        created.set()
        assert reply.wait(5)
        return result

    monkeypatch.setattr(client, "create_operator_proposal", delayed)
    request = asyncio.create_task(
        facade.defer_operator_action(prepared)
        if defer
        else facade.confirm_operator_action(
            prepared,
            principal_id="operator-1",
            confirmation={"accepted": True, **prepared.approval_request},
        )
    )
    closing = None
    try:
        assert await asyncio.to_thread(created.wait, 2)
        closing = asyncio.create_task(facade.aclose())
        done, _ = await asyncio.wait([closing], timeout=0.1)
    finally:
        reply.set()
        result = (await asyncio.gather(request, return_exceptions=True))[0]
        if closing is not None:
            await closing
        await facade.aclose()
    assert not approvals and not done
    assert isinstance(result, MCPError) and result.code == "OPERATOR_DECISION_UNKNOWN"
    assert result.details["request_id"] == proposal_id(action.action_id)
    assert result.details["action_id"] == action.action_id
    session = client.get_session(action.session_id)["session"]
    assert session["state"] == ("ACTIVE" if borrowed else "CLOSED")
    assert not facade._submitting and not facade._pending_admissions and not facade._action_supervisors


@pytest.mark.asyncio
async def test_compat_deferred_approval_exposes_only_safe_lookup_keys_after_lost_responses(
    waiting, monkeypatch, tmp_path, caplog
):
    from rosclaw.interaction.results import unknown_outcome
    from rosclaw.mcp.adapters.runtime_client import RuntimeClient
    from rosclaw.mcp.schemas.common import MCPError

    client, _, _, _ = waiting
    facade = RuntimeClient(
        project_root=tmp_path,
        robot_id="test",
        runtime_profile={},
        daemon_client=client,
        tool_profile="compat",
    )
    prepared = facade.prepare_operator_action(
        capability_id="fixture.run", body_id="test", arguments={}, body_snapshot_hash="a" * 64
    )
    action_id = prepared.action.action_id
    methods = []

    def lose(method, params=None):
        methods.append(method)
        raise DaemonResponseLostError("TRUNCATED_FRAME", "sensitive transport text")

    monkeypatch.setattr(client, "call", lose)
    with pytest.raises(MCPError) as exc:
        await facade.defer_operator_action(prepared)
    await facade.aclose()
    assert methods == [CREATE, QUERY, "session.close_owned"]
    assert "sensitive" not in str(exc.value)
    data = unknown_outcome(action_id, details=exc.value.details, code=exc.value.code)
    assert data["request_id"] == proposal_id(action_id)
    assert data["error_code"] == "OPERATOR_DECISION_UNKNOWN"
    assert "sensitive" not in json.dumps(data) and "sensitive" not in caplog.text


def test_loss_cannot_reclaim_session_of_an_earlier_creation(waiting, monkeypatch):
    client, _, action, _ = waiting
    first = client.create_operator_proposal(**_args(action))
    real = client.call

    def lose(method, params=None):
        result = real(method, params)
        if method == CREATE:
            raise DaemonResponseLostError("TRUNCATED_FRAME", "lost duplicate")
        return result

    monkeypatch.setattr(client, "call", lose)
    second = client.create_operator_proposal(**_args(action, "different"))
    assert first["proposal"]["request_id"] == second["proposal"]["request_id"]
    assert first["session_created_by_request"] and not second["session_created_by_request"]
    with pytest.raises(DaemonRequestError) as exc:
        real(QUERY, {**_args(action), "action": action.to_dict(), "ttl_sec": 10})
    assert exc.value.code == "PROPOSAL_ACTION_ID_CONFLICT"
    assert client.get_session(action.session_id)["session"]["state"] == "ACTIVE"


@pytest.mark.parametrize("drop", [True, False])
def test_historical_uuid_keeps_its_actual_lookup_id_after_restart(tmp_path, monkeypatch, drop):
    from tests.daemon.test_operator_history import OWNER, _daemon

    action = _shadow("historical")
    old = "proposal_" + "6" * 32
    with _daemon(tmp_path) as first, monkeypatch.context() as key:
        key.setattr("rosclaw.operator.store.proposal_id", lambda _: old)
        created = first.create_operator_proposal(**_args(action), peer=OWNER)
        assert created["proposal"]["request_id"] == old
    with DaemonLedger(tmp_path / "state" / "history") as ledger:
        daemon = RosclawDaemon(
            service=DaemonControlPlane(runtime=_runtime(), ledger=ledger),
            socket_path=tmp_path / "run" / "after.sock",
        )
        daemon.start()
        try:
            client = DaemonClient(socket_path=daemon.socket_path)
            original = client.call
            calls = []

            def maybe_lose(method, params=None):
                calls.append(method)
                result = original(method, params)
                if method == CREATE and drop:
                    raise DaemonResponseLostError("TRUNCATED_FRAME", "previous generation")
                return result

            monkeypatch.setattr(client, "call", maybe_lose)
            before = len(ledger.events())
            result = client.create_operator_proposal(**_args(action))
            assert calls == ([CREATE, QUERY] if drop else [CREATE])
            assert not result["session_created_by_request"]
            assert result["proposal"]["request_id"] == old
            assert result["proposal"]["state"] == "INVALIDATED"
            assert len(ledger.events()) == before
        finally:
            daemon.stop()


def test_a_malformed_wire_response_after_session_creation_is_recovered(waiting, monkeypatch):
    from rosclaw.daemon import client as transport
    from rosclaw.daemon.protocol import DaemonProtocolError

    client, _, action, ledger = waiting
    read = transport.receive_frame
    replies = []

    def corrupt(connection):
        response = read(connection)
        replies.append(response)
        if len(replies) == 1:
            raise DaemonProtocolError("INVALID_JSON", "unreadable reply")
        return response

    monkeypatch.setattr(transport, "receive_frame", corrupt)
    result = client.create_operator_proposal(**_args(action))
    assert len(replies) == 2
    assert result["session_created_by_request"] is True
    assert result["proposal"]["request_id"] == proposal_id(action.action_id)
    assert len(ledger.events(event_type="OPERATOR_PROPOSAL_CREATED")) == 1
    assert len(ledger.events(event_type="SESSION_CREATED")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("defer", [False, True])
async def test_host_mutation_during_proposal_rpc_cannot_retarget_admission(
    waiting, tmp_path, monkeypatch, defer
):
    from rosclaw.mcp.adapters.runtime_client import RuntimeClient
    from rosclaw.mcp.schemas.common import MCPError

    client, service, _, ledger = waiting
    reviewed = []

    async def decline(params):
        reviewed.append(params["request_id"])
        return {"ok": False, "error": "declined in fixture"}

    facade = RuntimeClient(
        project_root=tmp_path, robot_id="test", runtime_profile={}, daemon_client=client,
        operator_confirm=decline,
    )
    prepared = facade.prepare_operator_action(
        capability_id="fixture.run", action_id="shown", arguments={"pose": {"x": 1}},
        body_snapshot_hash="a" * 64, display=deepcopy(DISPLAY),
    )
    expected_hash = prepared.approval_request["action_intent_hash"]
    create = client.create_operator_proposal

    def race(*args, **kwargs):
        # Admission validation is complete, the RPC worker has not written to the socket.
        prepared.action.action_id = prepared.action.session_id = "other"
        prepared.action.arguments["pose"]["x"] = 2
        prepared.approval_request["display"]["parameters"]["counter"] = True
        return create(*args, **kwargs)

    monkeypatch.setattr(client, "create_operator_proposal", race)
    try:
        if defer:
            await facade.defer_operator_action(prepared)
        else:
            with pytest.raises(MCPError):
                await facade.confirm_operator_action(
                    prepared, principal_id="op",
                    confirmation={"accepted": True, "action_intent_hash": expected_hash},
                )
        (stored,) = service.operator_proposals.all()
        assert stored.action.action_id == stored.action.session_id == "shown"
        assert stored.action.arguments == {"pose": {"x": 1}}
        assert stored.action_intent_hash == expected_hash
        assert stored.display["parameters"]["counter"] is not True
        assert stored.display == DISPLAY
        assert reviewed == ([] if defer else [proposal_id("shown")])
        assert not ledger.events(event_type="ACTION_SUBMITTED")
    finally:
        await facade.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("close_attempt", ["my-attempt", "different-attempt", None])
async def test_session_cleanup_during_journal_write_respects_admission(
    waiting, monkeypatch, close_attempt
):
    client, service, action, ledger = waiting
    entered, release = threading.Event(), threading.Event()
    append = ledger.append

    def delayed(event_type, **kwargs):
        if event_type == "SESSION_CREATED":
            entered.set()
            assert release.wait(5)
        return append(event_type, **kwargs)

    monkeypatch.setattr(ledger, "append", delayed)
    first = asyncio.create_task(asyncio.to_thread(client.create_operator_proposal, **_args(action)))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        assert service.operator_proposals.all() == []
        with pytest.raises(DaemonRequestError) as pending:
            client.get_session(action.session_id)
        assert pending.value.code == "SESSION_CREATION_PENDING"
        with pytest.raises(DaemonRequestError) as missing:
            if close_attempt is None:
                client.close_session(action.session_id)
            else:
                client.close_owned_session(
                    action.session_id, creation_id=close_attempt, reason="interrupted"
                )
        assert missing.value.code == "SESSION_NOT_FOUND"
    finally:
        release.set()
    survives = close_attempt == "different-attempt"
    if survives:
        assert (await first)["session_created_by_request"]
    else:
        with pytest.raises(DaemonRequestError) as revoked:
            await first
        assert revoked.value.code == "SESSION_CREATION_REVOKED"
    state = client.get_session(action.session_id)["session"]["state"]
    assert state == ("ACTIVE" if survives else "CLOSED")
    assert len(ledger.events(event_type="SESSION_CREATED")) == 1
    assert len(ledger.events(event_type="SESSION_CLOSED")) == int(not survives)
    assert len(ledger.events(event_type="OPERATOR_PROPOSAL_CREATED")) == int(survives)
