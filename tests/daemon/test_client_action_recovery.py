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

    def unavailable(self, action_id):
        reads.append(action_id)
        raise transport.DaemonResponseLostError("TRUNCATED_FRAME", "socket unavailable")

    monkeypatch.setattr(DaemonClient, "get_action_status", unavailable)
    code, result = _run_cli(facade, client, monkeypatch, capsys, "1")
    assert code == 2
    assert result["error"]["code"] == "OUTCOME_UNKNOWN"
    action_id = result["error"]["details"]["action_id"]
    assert reads == [action_id, action_id]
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
        client.track_action_lease("test")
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
