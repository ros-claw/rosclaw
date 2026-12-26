"""MCP caller, separate operator and recorded worker. In-process fixtures only."""

from __future__ import annotations

import asyncio
import json
import threading
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from rosclaw.daemon.client import DaemonClient, DaemonRequestError, DaemonResponseLostError
from rosclaw.daemon.service import ControlPlaneError
from rosclaw.kernel import ActionEnvelope, EvidenceLevel, ExecutionMode
from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.mcp.schemas.common import MCPError
from rosclaw.operator.store import proposal_id
from tests.daemon.test_bound_readiness import station as station
from tests.daemon.test_operator_history import OTHER, OWNER
from tests.daemon.test_operator_proposals import _executor

CREATE = "operator.proposal.create_bound"
CARD = {"title": "Test fixture", "summary": "One step", "physical_effects": ["fixture"]}
pytestmark = pytest.mark.asyncio


@pytest.fixture
def host(station, monkeypatch, tmp_path):
    s = station
    control = s.control
    transport = DaemonClient(socket_path=tmp_path / "unused", expected_daemon_uid=OWNER.uid)
    client = RuntimeClient(
        project_root=tmp_path,
        robot_id="default",
        daemon_client=transport,
        runtime_profile={},
        tool_profile="harness",
    )
    caller_os = SimpleNamespace(geteuid=lambda: OTHER.uid, environ={})
    for module in (
        "rosclaw.daemon.client",
        "rosclaw.interaction.guarded",
        "rosclaw.mcp.adapters.runtime_client",
    ):
        monkeypatch.setattr(module + ".os", caller_os)

    release = threading.Event()

    def execute(request):
        s.calls.append(request.action_id)
        assert release.wait(5)
        result = _executor(request)
        result.evidence_level = EvidenceLevel.PHYSICALLY_OBSERVED
        result.observations = [{"kind": "fixture"}]
        return result

    control.runtime.action_gateway.register_executor(
        s.action.capability_id, ExecutionMode.REAL, execute
    )
    methods = []

    def call(method, params=None, **kw):
        methods.append(method)
        p = dict(params or {})
        try:
            if method == "runtime.status":
                return control.get_runtime_status(OTHER)
            if method == "capability.inventory":
                return control.get_capability_inventory(peer=OTHER, **p)
            if method in (CREATE, "operator.proposal.create_owned", "operator.proposal.reconcile"):
                p["action"] = ActionEnvelope.from_dict(p["action"])
                if method == "operator.proposal.reconcile":
                    return control.reconcile_operator_proposal(
                        peer=OTHER, client_reference=None, **p
                    )
                return control.create_operator_proposal(peer=OTHER, **p)
            if method == "daemon.identity":
                return control.daemon_identity_dict()
            if method == "operator.proposal.status":
                return control.get_operator_proposal(peer=OTHER, **p)
            if method == "session.close_owned":
                return control.close_session(peer=OTHER, **p)
            if method == "action.status":
                return control.get_action_status(peer=OTHER, **p)
            if method == "action.lease.renew_bound":
                assert p["expected_action_ref"] == control.get_action_status(p["action_id"], OTHER)["action_ref"]
                return control.renew_action_lease(peer=OTHER, **p)
            pytest.fail(f"Unexpected RPC {method}")
        except ControlPlaneError as exc:
            raise DaemonRequestError(exc.code, "test") from exc

    monkeypatch.setattr(transport, "call", call)
    monkeypatch.setattr(transport, "security_check", lambda status: {"boundary_ready": True})

    async def prepare(**options):
        return await client.prepare_guarded_action(
            **{
                "display": CARD,
                "capability_id": s.action.capability_id,
                "arguments": s.action.arguments,
                "body_id": s.action.body_id,
                "body_snapshot_hash": "",
                "action_id": "mcptest",
                "timeout_sec": 1.5,
                "required_evidence": "PHYSICALLY_OBSERVED",
                **options,
            }
        )

    yield SimpleNamespace(
        **vars(s),
        client=client,
        transport=transport,
        methods=methods,
        prepare=prepare,
        release=release,
        call=call,
        generation=control.get_runtime_status(OTHER)["daemon_instance_id"],
    )
    release.set()


async def until(test):
    async with asyncio.timeout(3):
        while not test():
            await asyncio.sleep(0.01)


@pytest.mark.parametrize(
    "fault",
    [
        "no_uid",
        "same_uid",
        "wrong_uid",
        "permissions",
        "stale",
        "disarmed",
        "watchdog",
        "missing_pack",
        "observer",
        "shutdown",
        "no_supervision",
        "deadline",
        "private",
        "generation",
    ],
)
async def test_unfit_host_sends_no_request(host, monkeypatch, fault):
    h = host
    options = {}
    if fault == "no_uid":
        h.transport.expected_daemon_uid = None
    if fault == "same_uid":
        h.transport.expected_daemon_uid = OTHER.uid
    if fault == "wrong_uid":
        h.transport.expected_daemon_uid = OTHER.uid + 3
    if fault == "permissions":
        monkeypatch.setattr(h.transport, "security_check", lambda status: {"boundary_ready": False})
    if fault == "stale":
        h.state["mode"] = "stale"
    if fault == "disarmed":
        h.control.disarm_runtime("test", OWNER)
    if fault == "watchdog":
        h.watchdog["healthy"] = False
    if fault == "missing_pack":
        h.control.runtime.robot_pack_status = {}
        options["body_snapshot_hash"] = h.action.body_snapshot_hash
    if fault == "observer":
        h.control.observe_only = "limo-scan"
    if fault == "shutdown":
        await h.client.aclose()
    if fault == "no_supervision":
        h.client._supervise_actions = False
    if fault == "deadline":
        options["deadline_at"] = datetime.now(UTC) - timedelta(seconds=30)
    if fault == "private":
        options["arguments"] = {"token": "secret"}
    if fault == "generation":
        monkeypatch.setattr(
            h.transport,
            "get_runtime_status",
            lambda: {**h.control.get_runtime_status(OTHER), "daemon_instance_id": "later"},
        )
    with pytest.raises(MCPError):
        await h.prepare(**options)
    assert not h.control.operator_proposals.all()
    assert not h.calls


async def test_deadline_covers_review_without_weakening_user_limit(host):
    stamp = datetime.now(UTC)
    prepared = await host.prepare()
    assert prepared.action.deadline_at >= stamp + timedelta(seconds=61.5)
    assert prepared.action.verification_policy.timeout_sec == 1.5
    assert prepared.action.risk_class.lower() == "high"
    earlier = stamp + timedelta(seconds=12)
    explicit = await host.prepare(deadline_at=earlier)
    assert explicit.action.deadline_at == earlier


@pytest.mark.parametrize("mode", ["none", "lost", "read"])
async def test_one_supervised_submission_survives_dropped_replies(host, monkeypatch, mode):
    h = host

    def lose(method, *args, **kwargs):
        result = h.call(method, *args, **kwargs)
        if (
            method == CREATE
            and mode == "lost"
            or method == "operator.proposal.status"
            and mode == "read"
        ) and h.methods.count(method) == 1:
            raise DaemonResponseLostError("TRUNCATED_FRAME", "fixture")
        return result

    monkeypatch.setattr(h.transport, "call", lose)
    before = datetime.now(UTC)
    p = await h.prepare()
    rid = proposal_id(p.action.action_id)
    try:
        result = await h.client.defer_operator_action(p)
        assert h.methods.count(CREATE) == 1
        assert "operator.proposal.create_owned" not in h.methods
        assert result["proposal"]["bound_review"] is True
        assert result["proposal"]["request_id"] == rid
        assert "action_ref" not in result["proposal"]
        assert not h.calls
        await until(lambda: "operator.proposal.status" in h.methods)
        h.decide(rid)
        await until(lambda: "action.lease.renew_bound" in h.methods)
        assert "daemon.identity" in h.methods and "action.status" in h.methods
        assert h.methods.index("daemon.identity") < h.methods.index("action.lease.renew_bound")
        assert h.methods.index("action.status") < h.methods.index("action.lease.renew_bound")
        assert (datetime.now(UTC) - before).total_seconds() < 3
        assert len(h.control.ledger.events(event_type="ACTION_SUBMITTED")) == 1
        approval = await h.client.get_approval_status(rid)
        ref = approval["proposal"]["action_ref"]
        assert ref == h.control.get_action_status("mcptest", OTHER)["action_ref"]
        assert "admission_id" not in str(approval) and "session_id" not in str(approval)
        h.release.set()
        await until(lambda: h.control.get_action_status("mcptest", OTHER)["state"] == "FINISHED")
        report = await h.client.get_action_status("mcptest")
        assert report["final_state"] == "COMPLETED"
        assert (await h.client.get_approval_status(rid))["proposal"]["action_ref"] == ref
        assert h.calls == ["mcptest"]
    finally:
        h.release.set()
        await h.client.aclose()
    assert not h.transport._action_leases
    assert not h.client._action_supervisors


@pytest.mark.parametrize(
    "fault",
    [
        "ticket",
        "replaced_ticket",
        "missing_ref",
        "signature",
        "generation",
        "display",
        "creation",
        "channel",
        "origin",
        "binding",
        "uid",
    ],
)
async def test_altered_decision_never_gets_a_lease(host, monkeypatch, fault):
    h = host

    def mutate(method, *args, **kwargs):
        result = h.call(method, *args, **kwargs)
        if method == "operator.proposal.status" and result["proposal"]["state"] == "SUBMITTED":
            p = result["proposal"]
            if fault == "missing_ref":
                p.pop("action_ref", None)
            if fault == "signature":
                p["decision_receipt"]["signature_b64"] = "test"
            if fault == "generation":
                p["daemon_instance_id"] = "foreign"
            if fault == "display":
                p["display"] = {}
            if fault == "creation":
                p["created_at"] = p["expires_at"]
            if fault == "channel":
                p["decision_channel"] = "other"
            if fault == "origin":
                p["origin"]["uid"] = OWNER.uid
            if fault == "binding":
                p["bound_review"] = False
            if fault == "uid":
                p["operator_principal"] = f"user:local:{OTHER.uid}"
        if method == "action.status" and fault == "replaced_ticket":
            result["action_ref"] = "ref_" + "0" * 32
        if method == "action.status" and fault == "ticket":
            result["session_id"] = "other"
        return result

    monkeypatch.setattr(h.transport, "call", mutate)
    p = await h.prepare()
    try:
        result = await h.client.defer_operator_action(p)
        h.decide(result["proposal"]["request_id"])
        await until(
            lambda: not h.client._action_supervisors or "action.lease.renew_bound" in h.methods
        )
        assert not {"action.lease.renew", "action.lease.renew_bound"} & set(h.methods)
        assert h.methods.count("session.close_owned") == 1
    finally:
        h.release.set()
        await h.client.aclose()


@pytest.mark.parametrize("change", ["closing", "role", "manual", "transport"])
async def test_harness_does_not_fall_back_to_legacy(host, change):
    h = host
    p = await h.prepare()
    if change == "closing":
        await h.client.aclose()
    if change == "role":
        h.transport.expected_daemon_uid = None
    if change == "manual":
        p = h.client.prepare_operator_action(
            capability_id=p.action.capability_id,
            arguments=p.action.arguments,
            body_id=p.action.body_id,
            body_snapshot_hash=p.action.body_snapshot_hash,
            required_evidence="PHYSICALLY_OBSERVED",
        )
    try:
        with pytest.raises(MCPError):
            if change == "transport":
                await h.client.confirm_operator_action(
                    p,
                    principal_id="operator",
                    confirmation={"accepted": True, **p.approval_request},
                )
            else:
                await h.client.defer_operator_action(p)
        assert not h.control.operator_proposals.all()
        assert "operator.proposal.create_owned" not in h.methods
    finally:
        await h.client.aclose()


async def test_loaded_pack_refuses_legacy_operator_contract(host):
    h = host
    h.control.runtime.robot_pack_status["loaded"] = True
    with pytest.raises(ControlPlaneError) as failure:
        h.control.create_operator_proposal(
            h.action, display=CARD, ttl_sec=60, peer=OTHER, session_creation_id="old"
        )
    assert failure.value.code == "BOUND_REVIEW_REQUIRED"
    assert not h.control.operator_proposals.all()


@pytest.mark.parametrize("method", ["cancelled", "shutdown"])
async def test_disconnection_during_proposal_creation_closes_only_this_session(
    host, monkeypatch, method
):
    h = host
    committed = threading.Event()
    reply = threading.Event()

    def pause(name, *args, **kwargs):
        result = h.call(name, *args, **kwargs)
        if name in (CREATE, "operator.proposal.create_owned"):
            committed.set()
            assert reply.wait(4)
        return result

    monkeypatch.setattr(h.transport, "call", pause)
    p = await h.prepare()
    begin = asyncio.create_task(h.client.defer_operator_action(p))
    try:
        await until(committed.is_set)
        if method == "cancelled":
            begin.cancel()
        closing = asyncio.create_task(h.client.aclose())
        # The independent reviewer can see the proposal before MCP receives its ACK.
        await until(
            lambda: h.control.get_session(p.action.session_id, OTHER)["session"]["state"] == "CLOSED"
        )
        reply.set()
        result, closed = await asyncio.gather(begin, closing, return_exceptions=True)
        assert isinstance(result, (MCPError, asyncio.CancelledError))
        assert closed is None
        assert not h.client._action_supervisors and not h.calls
        assert h.control.get_session(p.action.session_id, OTHER)["session"]["state"] == "CLOSED"
        assert h.methods.count("session.close_owned") == 1
    finally:
        reply.set()
        await h.client.aclose()


async def test_mcp_deferred_approval_exposes_only_safe_lookup_keys_after_lost_responses(
    host, monkeypatch, caplog
):
    from rosclaw.interaction.results import unknown_outcome

    h = host
    p = await h.prepare()
    aid = p.action.action_id

    def lost(method, *args, **kwargs):
        if method in {CREATE, "operator.proposal.reconcile", "session.close_owned"}:
            h.methods.append(method)
            raise DaemonResponseLostError("TRUNCATED_FRAME", "sensitive transport text")
        return h.call(method, *args, **kwargs)

    monkeypatch.setattr(h.transport, "call", lost)
    with pytest.raises(MCPError) as exc:
        await h.client.defer_operator_action(p)
    await h.client.aclose()
    assert h.methods[-3:] == [CREATE, "operator.proposal.reconcile", "session.close_owned"]
    assert "sensitive" not in str(exc.value)
    data = unknown_outcome(aid, details=exc.value.details, code=exc.value.code)
    assert data["request_id"] == proposal_id(aid)
    assert data["daemon_instance_id"] == h.generation
    assert data["error_code"] == "OPERATOR_DECISION_UNKNOWN"
    assert "sensitive" not in str(data) and "sensitive" not in caplog.text
    assert not h.calls


async def test_approval_id_survives_host_closing_during_submission(host, monkeypatch):
    h = host
    p = await h.prepare()

    def close_during_submission(method, *args, **kw):
        result = h.call(method, *args, **kw)
        if method == CREATE:
            h.client._closing = True
        return result

    monkeypatch.setattr(h.transport, "call", close_during_submission)
    with pytest.raises(MCPError) as exc:
        await h.client.defer_operator_action(p)
    assert exc.value.code == "OPERATOR_DECISION_UNKNOWN"
    assert exc.value.details["action_id"] == p.action.action_id
    assert exc.value.details["request_id"] == proposal_id(p.action.action_id)
    assert exc.value.details["daemon_instance_id"] == h.generation
    assert not h.calls


async def test_borrowed_review_handle_cannot_transfer_to_another_invocation(host):
    h = host
    try:
        p = await h.prepare()
        first = await h.client.defer_operator_action(p)
        assert first["proposal"]["state"] == "CREATED"
        existing = h.client._action_supervisors["mcptest"]
        second = await h.client.defer_operator_action(p)
        assert second["proposal"]["request_id"] == first["proposal"]["request_id"]
        assert h.client._action_supervisors["mcptest"] is existing
        assert "session.close_owned" not in h.methods
        assert h.control.sessions.status()["total"] == 1
    finally:
        await h.client.aclose()
    assert h.methods.count("session.close_owned") == 1


@pytest.mark.parametrize(
    "key",
    [
        "daemonPeer",
        "apiKey",
        "Authorization",
        "user_Password",
        "confirmationToken",
        "secret",
        "access.token",
        "stepPermitId",
        "principalId",
        "authorizationCode",
        "password ",
        " api_key ",
        "API Key",
        "private-key",
        "deviceCredentials",
        "challengeNonce",
        "approvalId",
        "operatorConfirmation",
        "sessionCreationId",
        "APIKey",
        "robotAPIKey",
        "RPCSessionId",
        "controller.Passphrase",
    ],
)
async def test_caller_handles_are_not_display_data(key):
    from rosclaw.interaction.results import public_action_result, redact_for_audit, safe_arguments

    payload = {"config": [{key: "hidden"}]}
    assert not safe_arguments(payload)
    assert "hidden" not in str(redact_for_audit(payload))
    public = {"key": "frame", "body_key": "robot", "frameId": "map", "action_id": "a"}
    assert public_action_result({**public, **payload}) == {**public, "config": [{}]}
    assert payload["config"][0][key] == "hidden"


async def test_supervisor_cannot_be_replaced_by_different_session(host):
    h = host
    try:
        p = await h.prepare()
        await h.client.defer_operator_action(p)
        previous = h.client._action_supervisors["mcptest"]
        for sid, cid in [("mcptest", "different"), ("other", previous.creation_id)]:
            new = p.action.detached()
            new.session_id = sid
            assert h.client._start_action_supervisor(new, cid, proposal_id="unrelated") is False
            assert h.client._action_supervisors["mcptest"] is previous
    finally:
        await h.client.aclose()
    assert h.methods.count("session.close_owned") == 1


@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_disconnected_mcp_cannot_approve_or_keep_a_proposal_alive(
    host, mode, monkeypatch, tmp_path
):
    from mcp import Client

    from rosclaw.mcp.server import build_server
    from rosclaw.mcp.tools import tool_session

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setattr("rosclaw.mcp.adapters.runtime_client.RuntimeClient", lambda **kw: host.client)
    server = build_server(
        transport="stdio",
        host="localhost",
        port=0,
        robot_id="fixture",
        profile=None,
        project_root=str(tmp_path),
        log_level="ERROR",
    )
    original = tool_session.get()
    async with Client(server, mode=mode) as client:
        result = await client.call_tool(
            "request_guarded_action",
            {
                **CARD,
                "capability_id": host.action.capability_id,
                "arguments": host.action.arguments,
                "body_id": host.action.body_id,
                "action_id": "mcptest",
                "timeout_sec": 1.5,
                "required_evidence": "PHYSICALLY_OBSERVED",
            },
        )
        data = result.structured_content["data"]
        assert data["decision"] == "APPROVAL_PENDING"
        assert data["request_id"] == proposal_id("mcptest")
        assert data["command_dispatched"] is False
        assert data["proposal"]["bound_review"] is True
        assert "action_intent_hash" not in str(result)
        assert host.methods.count(CREATE) == 1 and not host.calls
        deliver = host.prepare_decision(data["request_id"])
        assert tool_session.get() is original
    assert tool_session.get() is original
    assert host.methods.count("session.close_owned") == 1
    assert not host.client._action_supervisors and not host.calls
    assert not host.control.ledger.events(event_type="ACTION_SUBMITTED")
    with pytest.raises(ControlPlaneError) as exc:
        deliver()
    assert exc.value.code == "PROPOSAL_NOT_PENDING"
    proposal = host.control.operator_proposals.get(data["request_id"])
    assert proposal.state.value == "INVALIDATED" and proposal.failure_code == "SESSION_NOT_ACTIVE"
    assert host.control.get_runtime_status(OWNER)["permits"]["registered"] == 0
    assert not host.control.ledger.events(event_type="ACTION_SUBMITTED") and not host.calls

    records = (tmp_path / "logs/mcp/audit.jsonl").read_text().splitlines()
    (record,) = [json.loads(line) for line in records]
    assert "ctx" not in record["input_redacted"]
    assert record["input_redacted"]["action_id"] == "mcptest"


@pytest.mark.parametrize("change", ["session", "parameters", "display"])
async def test_changed_bound_review_never_creates_a_proposal(host, change):
    prepared = await host.prepare()
    display = None
    if change == "session":
        prepared.action.session_id = "other"
    elif change == "parameters":
        prepared.approval_request["display"]["parameters"]["extra"] = True
    else:
        display = {**prepared.approval_request["display"], "title": "Different action"}
    try:
        with pytest.raises(MCPError) as error:
            await host.client.defer_operator_action(prepared, display=display)
        assert error.value.code == "OPERATOR_PROPOSAL_INTENT_MISMATCH"
        assert CREATE not in host.methods
        assert not host.control.operator_proposals.all()
    finally:
        await host.client.aclose()
