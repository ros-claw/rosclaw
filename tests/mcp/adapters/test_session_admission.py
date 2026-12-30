"""Exercise interrupted MCP Session admission through the Unix socket."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from rosclaw.daemon.client import DaemonClient, DaemonRequestError, DaemonUnavailableError
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import ControlPlaneError, DaemonControlPlane
from rosclaw.kernel import (
    ActionExecutionResult,
    ActionGateway,
    ActionState,
    EvidenceLevel,
    ExecutionMode,
)
from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.mcp.schemas.common import MCPError


@pytest.fixture
def boundary(tmp_path, monkeypatch):
    monkeypatch.delenv("ROSCLAW_AGENT_SESSION", raising=False)
    dispatched = []

    def execute(action):
        dispatched.append(action.action_id)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
        )

    gateway = ActionGateway()
    gateway.register_executor(_ACTION["capability_id"], ExecutionMode.SHADOW, execute)
    runtime = SimpleNamespace(
        submit_action=gateway.submit,
        action_gateway=gateway,
        request_emergency_stop=lambda *args, **kwargs: {"physical_evidence": False},
        stop=lambda: None,
    )
    service = DaemonControlPlane(runtime=runtime)
    socket_path = tmp_path / "d.sock"
    daemon = RosclawDaemon(service=service, socket_path=socket_path)
    daemon.start()
    client = DaemonClient(socket_path=socket_path)
    facade = RuntimeClient(
        project_root=tmp_path, robot_id="fixture", runtime_profile={}, daemon_client=client
    )
    try:
        yield facade, client, service, dispatched
    finally:
        daemon.stop()


_ACTION = {
    "capability_id": "fixture.action",
    "arguments": {},
    "body_snapshot_hash": "sha256:fixture",
}


@pytest.mark.parametrize(
    ("action_id", "preexisting"), [(None, False), ("supplied-id", False), ("supplied-id", True)]
)
async def test_lost_create_reply_cleans_up_only_this_attempt(
    boundary, monkeypatch, action_id, preexisting
):
    facade, client, _service, dispatched = boundary
    original = client.create_session
    if preexisting:
        seed_session(facade, client, action_id)
    admitted = []

    def lose_reply(**kwargs):
        admitted.append(original(**kwargs)["session"]["session_id"])
        raise DaemonUnavailableError("DAEMON_UNAVAILABLE", "fixture lost creation reply")

    monkeypatch.setattr(client, "create_session", lose_reply)
    with pytest.raises(MCPError, match="fixture lost creation reply"):
        await facade.request_action(**_ACTION, action_id=action_id)

    assert len(admitted) == 1
    assert client.get_session(admitted[0])["session"]["state"] == (
        "ACTIVE" if preexisting else "CLOSED"
    )
    assert dispatched == []


def seed_session(facade, client, action_id):
    action, _ = facade._build_action(**_ACTION, action_id=action_id, execution_mode="SHADOW")
    client.create_session(
        session_id=action.session_id,
        actor_id=action.actor_id,
        agent_framework=action.agent_framework,
        body_scope=[action.body_id],
        capability_scope=[action.capability_id],
        ttl_ms=60_000,
    )


async def test_terminal_action_preserves_existing_same_scope_session(boundary):
    facade, client, _service, dispatched = boundary
    action_id = "existing-session-id"
    seed_session(facade, client, action_id)

    result = await facade.request_action(**_ACTION, action_id=action_id)

    assert result["state"] == "FINISHED", result
    assert dispatched == [action_id]
    assert client.get_session(action_id)["session"]["state"] == "ACTIVE"


async def test_legacy_daemon_rejects_owned_admission_before_creating_a_session(
    boundary, monkeypatch
):
    facade, client, _service, dispatched = boundary
    original = client.call
    attempted = []

    def legacy_call(method, params=None, **kwargs):
        attempted.append(method)
        if method in {"session.create_owned", "session.close_owned"}:
            raise DaemonRequestError("METHOD_NOT_ALLOWED", f"legacy daemon rejects {method}")
        if method == "session.create":
            # The previous daemon accepts the old method and ignores unfamiliar fields.
            params = {key: value for key, value in params.items() if key != "creation_id"}
        return original(method, params, **kwargs)

    monkeypatch.setattr(client, "call", legacy_call)
    with pytest.raises(MCPError) as unsupported:
        await facade.request_action(**_ACTION, action_id="legacy-daemon-action")
    assert unsupported.value.code == "DAEMON_UPGRADE_REQUIRED"
    assert attempted == ["session.create_owned"]
    assert dispatched == []
    with pytest.raises(DaemonRequestError) as absent:
        client.get_session("legacy-daemon-action")
    assert absent.value.code == "SESSION_NOT_FOUND"


async def test_cancelled_create_cannot_arrive_after_its_cleanup(boundary, monkeypatch):
    facade, client, service, dispatched = boundary
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = service.create_session
    errors = []

    def delayed_create(**kwargs):
        entered.set()
        try:
            assert release.wait(4), "fixture did not release Session create"
            return original(**kwargs)
        except ControlPlaneError as exc:
            errors.append(exc.code)
            raise
        finally:
            finished.set()

    monkeypatch.setattr(service, "create_session", delayed_create)
    action_id = "cancelled-session-id"
    task = asyncio.create_task(facade.request_action(**_ACTION, action_id=action_id))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    assert await asyncio.to_thread(finished.wait, 2)
    assert errors == ["SESSION_CREATION_REVOKED"]
    with pytest.raises(DaemonRequestError) as absent:
        client.get_session(action_id)
    assert absent.value.code == "SESSION_NOT_FOUND"
    assert dispatched == []


@pytest.mark.parametrize("defer", [True, False])
async def test_legacy_daemon_must_never_receive_an_unowned_proposal(boundary, monkeypatch, defer):
    facade, client, _service, dispatched = boundary
    attempted = []

    def legacy(method, params=None):
        attempted.append(method)
        if method == "runtime.status":
            return {"supervision_state": "DISARMED", "daemon_instance_id": "daemon_" + "a" * 32}
        if method == "operator.proposal.create":
            pytest.fail("Legacy proposal creation can ignore session_creation_id")
        raise DaemonRequestError("METHOD_NOT_ALLOWED", method)

    monkeypatch.setattr(client, "call", legacy)
    prepared = facade.prepare_operator_action(**_ACTION)
    with pytest.raises(MCPError) as error:
        if defer:
            await facade.defer_operator_action(prepared)
        else:
            await facade.confirm_operator_action(
                prepared,
                principal_id="operator",
                confirmation={"accepted": True, **prepared.approval_request},
            )
    assert error.value.code == "DAEMON_UPGRADE_REQUIRED"
    assert attempted == ["runtime.status"] * (1 if defer else 2) + ["operator.proposal.create_owned"]
    assert not dispatched and not facade._action_supervisors


async def test_unsupervised_form_requires_wait_through_the_bound_deadline(boundary, monkeypatch):
    facade, client, _service, dispatched = boundary
    monkeypatch.setattr(facade, "_supervise_actions", False)
    prepared = facade.prepare_operator_action(**_ACTION, timeout_sec=30.0)
    assert prepared.action.deadline_at is not None

    def unexpected_transport(*args, **kwargs):
        pytest.fail("A short unsupervised wait must be refused before admission")

    monkeypatch.setattr(client, "call", unexpected_transport)
    with pytest.raises(MCPError) as error:
        await facade.confirm_operator_action(
            prepared, principal_id="operator", wait_timeout_sec=0.1,
            confirmation={"accepted": True, **prepared.approval_request},
        )
    assert error.value.code == "REAL_TRANSPORT_REQUIRES_WAIT"
    assert not dispatched and not facade._action_supervisors


@pytest.mark.parametrize("async_prepare", [False, True])
@pytest.mark.parametrize("when", ["during_form", "during_create"])
async def test_accepted_form_cannot_cross_daemon_replacement(
    boundary, monkeypatch, async_prepare, when
):
    facade, client, _service, dispatched = boundary
    original = "daemon_" + "a" * 32
    other = "daemon_" + "b" * 32
    methods = []

    def call(method, params=None):
        methods.append(method)
        if method == "runtime.status":
            return {
                "daemon_instance_id": other if len(methods) > 1 and when == "during_form" else original
            }
        if method == "session.close_owned":
            return {}
        pytest.fail(f"unexpected method {method}")

    def create(*args, **kwargs):
        methods.append("create")
        assert when == "during_create"
        return {
            "proposal": {"request_id": "proposal_other", "daemon_instance_id": other},
            "session_created_by_request": True,
        }

    monkeypatch.setattr(client, "call", call)
    monkeypatch.setattr(client, "create_operator_proposal", create)
    monkeypatch.setattr(facade, "_send_operator_confirmation", lambda *_: pytest.fail("signed"))
    if async_prepare:
        prepared = await facade.prepare_guarded_action(display={"title": "test"}, **_ACTION)
    else:
        prepared = facade.prepare_operator_action(**_ACTION)
    with pytest.raises(MCPError) as error:
        await facade.confirm_operator_action(
            prepared,
            principal_id="operator",
            confirmation={"accepted": True, **prepared.approval_request},
        )
    assert error.value.code == "PROPOSAL_DAEMON_GENERATION_MISMATCH"
    assert methods == ["runtime.status", "runtime.status"] + (
        ["create", "session.close_owned"] if when == "during_create" else []
    )
    assert not dispatched and not facade._action_supervisors


async def test_host_exit_drains_owned_sessions_without_flooding_daemon(boundary, monkeypatch):
    facade, client, _service, dispatched = boundary
    # Hold the renewal replies until shutdown so all supervisors exit together.
    gate = threading.Event()
    renew = client.renew_action_lease

    def hold(*args, **kwargs):
        gate.wait(10)
        return renew(*args, **kwargs)

    monkeypatch.setattr(client, "renew_action_lease", hold)
    owned = []
    try:
        for index in range(12):
            key = f"drain-{index}"
            await facade.request_action(**_ACTION, action_id=key, wait_timeout_sec=0)
            final = await asyncio.to_thread(client.wait_for_action, key, timeout_sec=2)
            assert final["receipt"]["final_state"] == "COMPLETED"
            owned.append(key)
        assert len(facade._action_supervisors) == len(owned)
        closing = threading.BoundedSemaphore(2)
        close = client.close_owned_session

        def limited(*args, **kwargs):
            if not closing.acquire(blocking=False):
                raise DaemonUnavailableError("DAEMON_BUSY", "no client slots left")
            try:
                threading.Event().wait(0.025)
                return close(*args, **kwargs)
            finally:
                closing.release()

        monkeypatch.setattr(client, "close_owned_session", limited)
        await facade.aclose()
        assert [client.get_session(key)["session"]["state"] for key in owned] == [
            "CLOSED"
        ] * len(owned)
        assert sorted(dispatched) == sorted(owned)
    finally:
        gate.set()
        await facade.aclose()


@pytest.mark.parametrize("fault", ["lease", "evidence", "body", "capability", "deadline", "state"])
async def test_inconsistent_terminal_ticket_cannot_describe_the_accepted_action(
    boundary, monkeypatch, fault
):
    facade, client, _, dispatched = boundary
    wait = client.wait_for_action
    original = []

    def altered(*args, **kwargs):
        ticket = wait(*args, **kwargs)
        original.append(ticket["action_ref"])
        if fault == "lease":
            ticket["action_lease"]["ttl_ms"] += 1
        elif fault == "evidence":
            ticket["required_evidence"] = "REQUESTED"
        elif fault == "deadline":
            ticket["deadline_at"] = "2099-01-01T00:00:00Z"
        elif fault == "state":
            ticket["scheduler_state"] = "RUNNING"
        else:
            # Even a consistent ticket and receipt must match the submitted envelope.
            key = fault + "_id"
            ticket[key] = ticket["receipt"][key] = "another"
        return ticket

    monkeypatch.setattr(client, "wait_for_action", altered)
    try:
        with pytest.raises(MCPError) as error:
            await facade.request_action(**_ACTION, action_id="accepted-once")
        assert error.value.code == "OUTCOME_UNKNOWN"
        assert error.value.details["action_id"] == "accepted-once"
        assert [error.value.details["action_ref"]] == original
        ticket = client.get_action_status("accepted-once", expected_action_ref=original[0])
        assert ticket["state"] == "FINISHED"
        assert ticket["receipt"]["final_state"] == "COMPLETED"
        assert dispatched == ["accepted-once"]
    finally:
        await facade.aclose()
