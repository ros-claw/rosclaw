"""Exercise interrupted MCP Session admission through the Unix socket."""

import asyncio
import threading
from types import SimpleNamespace

import pytest
import pytest_asyncio

from rosclaw.daemon.client import DaemonClient, DaemonRequestError, DaemonUnavailableError
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import ControlPlaneError, DaemonControlPlane
from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.mcp.schemas.common import MCPError


@pytest_asyncio.fixture
async def boundary(tmp_path, monkeypatch):
    monkeypatch.delenv("ROSCLAW_AGENT_SESSION", raising=False)
    dispatched = []

    def submit(action):
        dispatched.append(action.action_id)
        return {"action_id": action.action_id, "final_state": "COMPLETED"}

    runtime = SimpleNamespace(
        submit_action=submit,
        request_emergency_stop=lambda *_args, **_kwargs: {"physical_stop_observed": False},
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
        await facade.aclose()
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


async def test_legacy_daemon_rejects_owned_admission_before_creating_a_session(boundary, monkeypatch):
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
    assert attempted == ["action.reconcile", "session.create_owned"]
    assert dispatched == []
    with pytest.raises(DaemonRequestError) as absent:
        client.get_session("legacy-daemon-action")
    assert absent.value.code == "SESSION_NOT_FOUND"


async def test_older_harness_client_keeps_its_scoped_creation_contract(boundary):
    _facade, client, _service, dispatched = boundary
    session_id, creation_id = "previous-harness-session", "previous-harness-attempt"
    result = client.call(
        "session.create",
        {
            "session_id": session_id,
            "creation_id": creation_id,
            "actor_id": "fixture-owner",
            "agent_framework": "fixture",
            "body_scope": ["fixture"],
            "capability_scope": ["fixture.action"],
            "ttl_ms": 60_000,
        },
    )
    assert result.get("session_created_by_request") is True
    closed = client.close_owned_session(session_id, creation_id=creation_id, reason="fixture")
    assert closed["session"]["state"] == "CLOSED"
    assert dispatched == []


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


async def test_cancelled_waiter_revokes_an_action_queued_for_its_submission_thread(
    boundary, monkeypatch
):
    facade, client, _service, dispatched = boundary
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    original_thread = asyncio.to_thread
    original_call = client.call
    action_requests = []

    def call(method, params=None, **kwargs):
        if method == "action.request":
            action_requests.append(params["action"]["action_id"])
        return original_call(method, params, **kwargs)

    async def wait_for_worker(func, *args, **kwargs):
        if func != client.request_action and client.request_action not in args:
            return await original_thread(func, *args, **kwargs)

        def queued_submission():
            entered.set()
            try:
                assert release.wait(4), "fixture did not release Action submission"
                return func(*args, **kwargs)
            finally:
                finished.set()

        return await original_thread(queued_submission)

    monkeypatch.setattr(client, "call", call)
    monkeypatch.setattr(asyncio, "to_thread", wait_for_worker)
    action_id = "queued-for-submission"
    task = asyncio.create_task(facade.request_action(**_ACTION, action_id=action_id))
    try:
        assert await original_thread(entered.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    assert await original_thread(finished.wait, 2)
    assert action_requests == []
    assert dispatched == []
    assert client.get_session(action_id)["session"]["state"] == "CLOSED"
