"""Exercise wait and admission recovery at the daemon client and console boundary."""

from __future__ import annotations

import io
import json

import pytest

from rosclaw.daemon import client as transport
from rosclaw.daemon.cli import dispatch_daemon_argv
from rosclaw.daemon.client import DaemonClient, DaemonRequestError
from rosclaw.daemon.protocol import DaemonProtocolError
from tests.mcp.adapters.test_shadow_action_lifecycle import shadow_boundary as shadow_boundary


@pytest.mark.parametrize("code", ["INVALID_MESSAGE", "FRAME_TOO_LARGE", "INVALID_JSON"])
def test_corrupt_frame_after_send_is_reconciled_once(shadow_boundary, monkeypatch, code):
    facade, client, released, dispatched = shadow_boundary
    action, _ = facade._build_action(
        capability_id="fixture.shadow",
        body_snapshot_hash="sha256:fixture",
        arguments={},
        execution_mode="SHADOW",
    )
    receive = transport.receive_frame
    methods = []
    original = client.call

    def broken(connection):
        reply = receive(connection)
        if len(methods) == 1:
            raise DaemonProtocolError(code, "corrupt daemon response")
        return reply

    def record(method, params=None):
        methods.append(method)
        return original(method, params)

    monkeypatch.setattr(client, "call", record)
    monkeypatch.setattr(transport, "receive_frame", broken)
    ticket = client.request_action(action)
    assert ticket["action_id"] == action.action_id
    assert methods == ["action.request", "action.reconcile"]
    released.set()
    terminal = client.wait_for_action(action.action_id, timeout_sec=2)
    assert terminal["receipt"]["final_state"] == "COMPLETED"
    assert dispatched == [action.action_id]


def test_invalid_request_before_send_does_not_trigger_reconciliation(shadow_boundary, monkeypatch):
    facade, client, _, dispatched = shadow_boundary
    action, _ = facade._build_action(
        capability_id="fixture.shadow",
        body_snapshot_hash="sha256:fixture",
        arguments={},
        execution_mode="SHADOW",
    )
    attempts = []

    def broken(_, request):
        attempts.append(request["method"])
        raise DaemonProtocolError("FRAME_TOO_LARGE", "oversize")

    monkeypatch.setattr(transport, "send_frame", broken)
    with pytest.raises(DaemonRequestError) as error:
        client.request_action(action)
    assert error.value.code == "FRAME_TOO_LARGE"
    assert attempts == ["action.request"] and not dispatched


def _run_cli(facade, client, monkeypatch, capsys, wait):
    action, _ = facade._build_action(
        capability_id="fixture.shadow",
        body_snapshot_hash="sha256:fixture",
        arguments={},
        execution_mode="SHADOW",
    )
    payload = action.to_dict()
    del payload["deadline_at"], payload["action_id"]
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    code = dispatch_daemon_argv(
        [
            "daemon",
            "request-action",
            "-",
            f"--wait={wait}",
            "--socket",
            str(client.socket_path),
            "--json",
        ]
    )
    return code, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("wait", ["-1", "nan", "+inf", "-inf"])
def test_invalid_cli_wait_rejected_before_admission(shadow_boundary, monkeypatch, capsys, wait):
    facade, client, released, dispatched = shadow_boundary
    released.set()
    code, result = _run_cli(facade, client, monkeypatch, capsys, wait)
    assert code == 2
    assert result["error"]["code"] == "INVALID_ARGUMENT"
    assert client.list_active_actions("fixture")["active_actions"] == []
    assert dispatched == []


@pytest.mark.parametrize("wait", ["0", "0.02"])
def test_cli_partial_returns_original_id_without_claiming_renewal(
    shadow_boundary, monkeypatch, capsys, wait
):
    facade, client, released, dispatched = shadow_boundary
    code, ticket = _run_cli(facade, client, monkeypatch, capsys, wait)
    assert code == 0 and ticket["state"] in ("QUEUED", "RUNNING")
    assert ticket["wait_status"] == ("NOT_REQUESTED" if wait == "0" else "TIMEOUT")
    assert ticket["client_renews_after_exit"] is False
    assert ticket["receipt"] is None
    assert "action_created_by_request" not in ticket
    released.set()
    terminal = client.wait_for_action(ticket["action_id"], timeout_sec=2)
    assert terminal["receipt"]["final_state"] == "COMPLETED"
    assert dispatched == [ticket["action_id"]]


def test_cli_lost_status_preserves_original_id(shadow_boundary, monkeypatch, capsys):
    facade, client, released, dispatched = shadow_boundary
    original = DaemonClient.get_action_status
    reads = []

    def unavailable(self, action_id, *, expected_action_ref=None):
        if reads:
            assert expected_action_ref == original(self, action_id)["action_ref"]
        reads.append(action_id)
        raise transport.DaemonResponseLostError("TRUNCATED_FRAME", "socket unavailable")

    monkeypatch.setattr(DaemonClient, "get_action_status", unavailable)
    code, result = _run_cli(facade, client, monkeypatch, capsys, "1")
    assert code == 2
    assert result["error"]["code"] == "OUTCOME_UNKNOWN"
    action_id = result["error"]["details"]["action_id"]
    assert reads == [action_id, action_id]
    assert result["error"]["details"]["action_ref"] == original(client, action_id)["action_ref"]
    monkeypatch.setattr(DaemonClient, "get_action_status", original)
    released.set()
    terminal = client.wait_for_action(action_id, timeout_sec=2)
    assert terminal["receipt"]["final_state"] == "COMPLETED"
    assert dispatched == [action_id]


@pytest.mark.parametrize("corrupt", ["wrong_id", "wrong_receipt", "non_terminal_receipt"])
def test_status_refuses_misdirected_or_inconsistent_receipt(monkeypatch, corrupt):
    client = DaemonClient()
    response = {
        "action_id": "test",
        "action_ref": "ref_" + "a" * 32,
        "state": "FINISHED",
        "receipt": {"action_id": "test", "final_state": "COMPLETED"},
    }
    if corrupt == "wrong_id":
        response["action_id"] = "other"
    elif corrupt == "wrong_receipt":
        response["receipt"]["action_id"] = "other"
    else:
        response["state"] = "RUNNING"
    monkeypatch.setattr(client, "call", lambda method, params: response)
    with pytest.raises(DaemonRequestError) as error:
        client.track_action_lease("test", expected_action_ref="ref_" + "a" * 32)
    assert error.value.code == "INVALID_RESPONSE"
    assert not client._action_leases


def test_report_only_kernel_observed_daemon_identity(shadow_boundary, monkeypatch):
    _, client, _, _ = shadow_boundary
    receive = transport.receive_frame
    expected = client.get_runtime_status()["daemon_peer"]

    def with_extra_field(connection):
        reply = receive(connection)
        reply["result"]["daemon_peer"] = {"uid": -2, "pid": -2}
        return reply

    monkeypatch.setattr(transport, "receive_frame", with_extra_field)
    assert client.get_runtime_status()["daemon_peer"] == expected


def test_security_check_rejects_wrong_daemon_pid(shadow_boundary, monkeypatch, capsys):
    _, client, _, _ = shadow_boundary
    receive = transport.receive_frame

    def wrong_process(connection):
        reply = receive(connection)
        reply["result"]["daemon_pid"] += 1
        return reply

    monkeypatch.setattr(transport, "receive_frame", wrong_process)
    assert (
        dispatch_daemon_argv(
            ["daemon", "security-check", "--socket", str(client.socket_path), "--json"]
        )
        == 3
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["daemon_peer_matches_status"] is False
    assert payload["process_separated"] is False


@pytest.mark.parametrize(
    "issue",
    [
        "contradiction",
        "ownership",
        "internal_error",
        "rejection_shape",
        "wrong_evidence",
        "wrong_orphan",
    ],
)
def test_contradictory_admission_reconciled_without_replay(shadow_boundary, monkeypatch, issue):
    facade, client, released, dispatched = shadow_boundary
    action, _ = facade._build_action(
        capability_id="fixture.shadow",
        body_snapshot_hash="sha256:fixture",
        arguments={},
        execution_mode="SHADOW",
    )
    methods = []
    original = client.call
    receive = transport.receive_frame

    def record(method, params=None):
        methods.append(method)
        return original(method, params)

    def corrupt(connection):
        reply = receive(connection)
        if len(methods) == 1:
            if issue == "ownership":
                reply["result"].pop("action_created_by_request")
            elif issue == "contradiction":
                reply.update(error={"code": "DENIED", "message": "not admitted"}, ok=False)
            elif issue == "internal_error":
                reply.pop("result")
                reply.update(
                    error={"code": "INTERNAL_ERROR", "message": "Could not serialize"}, ok=False
                )
            elif issue == "wrong_evidence":
                reply["result"]["required_evidence"] = "INVALID"
            elif issue == "wrong_orphan":
                reply["result"]["orphan_policy"] = None
            else:
                reply.pop("result")
                reply.update(error={}, ok=False)
        return reply

    monkeypatch.setattr(client, "call", record)
    monkeypatch.setattr(transport, "receive_frame", corrupt)
    ticket = client.request_action(action)
    assert methods == ["action.request", "action.reconcile"]
    assert ticket["action_id"] == action.action_id
    assert ticket["action_created_by_request"] is True
    released.set()
    assert (
        client.wait_for_action(action.action_id, timeout_sec=2)["receipt"]["final_state"]
        == "COMPLETED"
    )
    assert dispatched == [action.action_id]


@pytest.mark.parametrize(
    "raw",
    [
        '{"a":1,"a":2}',
        '{"a":{"value":1e999}}',
        '{"a":"' + ("x" * (1024 * 1024)) + '"}',
        '{"bad":NaN}',
        '{"arg":' + ("[" * 3000) + ("]" * 3000) + "}",
    ],
    ids=["duplicate", "overflow", "oversize", "nan", "deep"],
)
def test_invalid_action_document_rejected_before_transport(monkeypatch, capsys, raw):
    monkeypatch.setattr("sys.stdin", io.StringIO(raw))
    monkeypatch.setattr(DaemonClient, "request_action", lambda *a: pytest.fail("ambiguous request"))
    assert dispatch_daemon_argv(["daemon", "request-action", "-", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "INVALID_ACTION_JSON"


def test_missing_action_file(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(DaemonClient, "request_action", lambda *a: pytest.fail("missing request"))
    assert (
        dispatch_daemon_argv(["daemon", "request-action", str(tmp_path / "missing"), "--json"]) == 2
    )
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "INVALID_ACTION_JSON"


@pytest.mark.parametrize("changed", ["arguments", "authorization"])
def test_reconcile_compares_json_types_not_numeric_equality(shadow_boundary, changed):
    facade, client, released, dispatched = shadow_boundary
    action, _ = facade._build_action(
        capability_id="fixture.shadow",
        body_snapshot_hash="sha256:fixture",
        arguments={"target": 1},
        execution_mode="SHADOW",
    )
    action.authorization.provenance = {"sequence": 1}
    client.request_action(action)
    if changed == "arguments":
        action.arguments["target"] = True
    else:
        action.authorization.provenance["sequence"] = True
    for method in ("action.reconcile", "action.request"):
        with pytest.raises(DaemonRequestError) as exc:
            client.call(method, {"action": action.to_dict()})
        assert exc.value.code == "ACTION_ID_CONFLICT"
    released.set()
    client.wait_for_action(action.action_id, timeout_sec=2)
    assert dispatched == [action.action_id]


def test_malformed_optional_reference_not_dropped(shadow_boundary):
    facade, client, _, dispatched = shadow_boundary
    action, _ = facade._build_action(
        capability_id="fixture.shadow",
        body_snapshot_hash="sha256:fixture",
        arguments={},
        execution_mode="SHADOW",
    )
    with pytest.raises(DaemonRequestError) as exc:
        client.call(
            "operator.proposal.create",
            {"action": action.to_dict(), "ttl_sec": 30, "display": {}, "client_reference": False},
        )
    assert exc.value.code == "INVALID_ARGUMENT"
    assert not dispatched


def test_invalid_reference_rejected_by_client(monkeypatch):
    client = DaemonClient()
    monkeypatch.setattr(client, "call", lambda *a: pytest.fail("invalid reference"))
    with pytest.raises(DaemonRequestError) as error:
        client.create_operator_proposal({}, display={}, client_reference=[])
    assert error.value.code == "INVALID_ARGUMENT"


def test_oversize_number_rejected_before_proposal(shadow_boundary):
    facade, client, _, _ = shadow_boundary
    action, _ = facade._build_action(
        capability_id="fixture.shadow",
        body_snapshot_hash="sha256:fixture",
        arguments={},
        execution_mode="SHADOW",
    )
    with pytest.raises(DaemonRequestError) as error:
        client.create_operator_proposal(action, display={}, ttl_sec=10**500)
    assert error.value.code == "INVALID_ARGUMENT"


@pytest.mark.parametrize("operation", ["action-status", "receipt"])
def test_cli_status_and_receipt_bind_admission(shadow_boundary, monkeypatch, capsys, operation):
    facade, client, released, dispatched = shadow_boundary
    released.set()
    code, ticket = _run_cli(facade, client, monkeypatch, capsys, "2")
    assert code == 0
    args = [
        "daemon",
        operation,
        ticket["action_id"],
        "--socket",
        str(client.socket_path),
        "--json",
        "--expected-action-ref",
    ]
    assert dispatch_daemon_argv([*args, ticket["action_ref"]]) == 0
    assert json.loads(capsys.readouterr().out)["receipt"] == ticket["receipt"]
    assert dispatch_daemon_argv([*args, "ref_" + "0" * 32]) == 2
    rejection = json.loads(capsys.readouterr().out)
    assert rejection["error"]["code"] == "ACTION_REF_MISMATCH"
    assert "receipt" not in rejection
    assert dispatched == [ticket["action_id"]]


@pytest.mark.parametrize(
    "ack",
    [
        {},
        {"session": {"session_id": "other", "state": "CLOSED"}},
        {"session": {"session_id": "owned", "state": "ACTIVE"}},
        {"session": {"session_id": "owned", "state": "LOST"}},
    ],
)
def test_close_must_acknowledge_the_exact_owned_session(monkeypatch, ack):
    client = DaemonClient()
    monkeypatch.setattr(client, "call", lambda method, params: ack)
    with pytest.raises(DaemonRequestError) as exc:
        client.close_owned_session("owned", creation_id="attempt", reason="terminal")
    assert exc.value.code == "INVALID_RESPONSE"


def test_stale_waiter_cannot_heartbeat_same_id_and_session(shadow_boundary):
    facade, client, released, dispatched = shadow_boundary
    action, _ = facade._build_action(
        capability_id="fixture.shadow",
        body_snapshot_hash="sha256:fixture",
        arguments={},
        execution_mode="SHADOW",
    )
    client.create_session(
        session_id=action.session_id,
        actor_id=action.actor_id,
        agent_framework=action.agent_framework,
        body_scope=[action.body_id],
        capability_scope=[action.capability_id],
    )
    ticket = client.request_action(action)
    stale = DaemonClient(socket_path=client.socket_path)
    stale._remember_action_lease({**ticket, "action_ref": "ref_" + "0" * 32})
    before = client.get_session(action.session_id)["session"]
    for due in (False, True):
        if due:
            lease = stale._action_leases[action.action_id]
            stale._action_leases[action.action_id] = lease._replace(next_renewal=0.0)
        with pytest.raises(DaemonRequestError) as failed:
            stale.wait_for_action(action.action_id, timeout_sec=0)
        assert failed.value.code == "ACTION_REF_MISMATCH"
        assert client.get_action_status(action.action_id)["action_lease"] == ticket["action_lease"]
        assert client.get_session(action.session_id)["session"] == before
    released.set()
    assert client.wait_for_action(action.action_id, timeout_sec=3)["state"] == "FINISHED"
    assert dispatched == [action.action_id]


def test_bound_renewal_never_falls_back_on_old_daemon(monkeypatch):
    client = DaemonClient()
    calls = []

    def legacy(method, params):
        calls.append(method)
        raise DaemonRequestError("METHOD_NOT_ALLOWED", "old daemon")

    monkeypatch.setattr(client, "call", legacy)
    with pytest.raises(DaemonRequestError) as failed:
        client.renew_action_lease("id", "session", expected_action_ref="ref_" + "a" * 32)
    assert failed.value.code == "DAEMON_UPGRADE_REQUIRED"
    assert calls == ["action.lease.renew_bound"]


def test_cli_cancel_and_manual_renew_require_original_ticket(shadow_boundary, capsys):
    facade, client, released, dispatched = shadow_boundary
    action, _ = facade._build_action(
        capability_id="fixture.shadow",
        body_snapshot_hash="sha256:fixture",
        arguments={},
        execution_mode="SHADOW",
    )
    client.create_session(
        session_id=action.session_id,
        actor_id=action.actor_id,
        agent_framework=action.agent_framework,
        body_scope=[action.body_id],
        capability_scope=[action.capability_id],
    )
    ticket = client.request_action(action)
    ref = ticket["action_ref"]
    before = client.get_session(action.session_id)["session"]
    for cmd, extra in (("renew-action", [action.session_id]), ("cancel", [])):
        args = ["daemon", cmd, action.action_id, *extra, "--socket", str(client.socket_path), "--json"]
        with pytest.raises(SystemExit) as err:
            dispatch_daemon_argv(args)
        assert err.value.code == 2
        capsys.readouterr()
        assert dispatch_daemon_argv([*args, "--expected-action-ref", "ref_" + "0" * 32]) == 2
        assert json.loads(capsys.readouterr().out)["error"]["code"] == "ACTION_REF_MISMATCH"
        assert client.get_session(action.session_id)["session"] == before
        code = dispatch_daemon_argv([*args, "--expected-action-ref", ref])
        result = json.loads(capsys.readouterr().out)
        assert result["action_id"] == action.action_id
        if cmd == "renew-action":
            assert code == 0
            before = client.get_session(action.session_id)["session"]
        else:
            assert code == 3 and result["action_ref"] == ref
            assert result["code"] == "ACTIVE_ACTION_REQUIRES_EMERGENCY_STOP"
    released.set()
    assert client.wait_for_action(action.action_id, timeout_sec=2)["final_state"] == "COMPLETED"
    assert dispatched == [action.action_id]


def test_first_renewal_counts_admission_reply_time(shadow_boundary, monkeypatch):
    from types import SimpleNamespace

    facade, client, released, dispatched = shadow_boundary
    action, _ = facade._build_action(
        capability_id="fixture.shadow",
        body_snapshot_hash="sha256:fixture",
        arguments={},
        execution_mode="SHADOW",
    )
    now = 100.0
    original = client.call
    calls = []

    def delayed(method, params=None):
        nonlocal now
        calls.append(method)
        result = original(method, params)
        if method == "action.request":
            now += result["action_lease"]["renew_interval_ms"] / 1000 + 0.01
        return result

    with monkeypatch.context() as clock:
        clock.setattr(transport, "time", SimpleNamespace(monotonic=lambda: now))
        clock.setattr(client, "call", delayed)
        ticket = client.request_action(action)
        client._renew_tracked_action_if_due(action.action_id, ticket["action_ref"])
        assert calls == ["action.request", "action.lease.renew_bound"]
    released.set()
    assert client.wait_for_action(action.action_id, timeout_sec=2)["final_state"] == "COMPLETED"
    assert dispatched == [action.action_id]
