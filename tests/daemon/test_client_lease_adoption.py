from __future__ import annotations

import time

import pytest

from rosclaw.daemon.client import DaemonClient, DaemonRequestError, _TrackedLease


def test_track_action_lease_reads_owner_checked_status_and_schedules_renewal(
    monkeypatch,
) -> None:
    client = DaemonClient.__new__(DaemonClient)
    client._action_leases = {}
    status = {
        "action_id": "action-via-operatord",
        "session_id": "action-via-operatord",
        "state": "RUNNING",
        "action_lease": {"renew_interval_ms": 250},
    }
    monkeypatch.setattr(client, "get_action_status", lambda action_id: dict(status))

    observed = client.track_action_lease("action-via-operatord")

    assert observed == status
    assert client._action_leases["action-via-operatord"][0] == "action-via-operatord"
    assert client._action_leases["action-via-operatord"][2] == 0.25


def test_status_is_read_only_but_owned_wait_renews_adopted_lease(monkeypatch) -> None:
    client = DaemonClient.__new__(DaemonClient)
    client._action_leases = {
        "action-via-operatord": _TrackedLease("action-via-operatord", time.monotonic() - 1.0, 0.25, None)
    }
    calls = []

    def call(method, params):
        calls.append((method, params))
        if method == "action.lease.renew":
            return {"action_id": params["action_id"], "action_lease": {"active": True}}
        return {"action_id": params["action_id"], "state": "RUNNING"}

    monkeypatch.setattr(client, "call", call)

    status = client.get_action_status("action-via-operatord")

    assert status["state"] == "RUNNING"
    assert [method for method, _params in calls] == ["action.status"]
    calls.clear()
    with pytest.raises(DaemonRequestError, match="Timed out"):
        client.wait_for_action("action-via-operatord", timeout_sec=0)
    assert [method for method, _params in calls] == [
        "action.lease.renew",
        "action.status",
    ]
    assert client._action_leases["action-via-operatord"][1] > time.monotonic()


@pytest.mark.parametrize(
    "code",
    [
        "ACTION_NOT_ACTIVE",
        "ACTION_LEASE_EXPIRED",
        "ACTION_DEADLINE_EXPIRED",
        "SESSION_EXPIRED",
        "SESSION_NOT_ACTIVE",
    ],
)
def test_wait_reads_canonical_status_when_lease_cannot_be_renewed(
    monkeypatch,
    code,
) -> None:
    action_id = "action-completed-before-renewal"
    client = DaemonClient.__new__(DaemonClient)
    client._action_leases = {action_id: _TrackedLease(action_id, time.monotonic() - 1.0, 0.25, None)}
    calls = []

    def call(method, params):
        calls.append((method, params))
        if method == "action.lease.renew":
            raise DaemonRequestError(code, "the action lease can no longer be renewed")
        if len(calls) == 2 and code != "ACTION_NOT_ACTIVE":
            return {"action_id": params["action_id"], "state": "RUNNING"}
        return {
            "action_id": params["action_id"],
            "state": "FINISHED",
            "final_state": "FAILED",
            "receipt": {"action_id": params["action_id"], "final_state": "FAILED"},
        }

    monkeypatch.setattr(client, "call", call)

    status = client.wait_for_action(action_id, timeout_sec=1)

    assert status["state"] == "FINISHED"
    assert status["final_state"] == "FAILED"
    assert action_id not in client._action_leases
    assert [method for method, _params in calls] == [
        "action.lease.renew",
        "action.status",
    ] + (["action.status"] if code != "ACTION_NOT_ACTIVE" else [])


def test_wait_preserves_unexpected_lease_renewal_failures(monkeypatch) -> None:
    action_id = "action-renewal-failed"
    client = DaemonClient.__new__(DaemonClient)
    client._action_leases = {action_id: _TrackedLease(action_id, time.monotonic() - 1.0, 0.25, None)}

    def call(method, _params):
        assert method == "action.lease.renew"
        raise DaemonRequestError("SESSION_OWNERSHIP_MISMATCH", "caller does not own the session")

    monkeypatch.setattr(client, "call", call)

    try:
        client.wait_for_action(action_id)
    except DaemonRequestError as exc:
        assert exc.code == "SESSION_OWNERSHIP_MISMATCH"
    else:
        raise AssertionError("unexpected renewal failure was suppressed")

    assert action_id in client._action_leases
