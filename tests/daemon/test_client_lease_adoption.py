from __future__ import annotations

import time

import pytest

from rosclaw.daemon.client import DaemonClient, DaemonRequestError, _TrackedLease

REF = "ref_" + "a" * 32


def test_track_action_lease_reads_owner_checked_status_and_schedules_renewal(
    monkeypatch,
) -> None:
    client = DaemonClient()
    client._action_leases = {}
    status = {
        "action_id": "action-via-operatord",
        "session_id": "action-via-operatord",
        "state": "RUNNING",
        "action_lease": {"renew_interval_ms": 250},
        "action_ref": REF,
    }
    monkeypatch.setattr(client, "get_action_status", lambda action_id, **kwargs: dict(status))

    with pytest.raises(DaemonRequestError) as missing:
        client.track_action_lease("action-via-operatord")
    assert missing.value.code == "ACTION_REF_REQUIRED" and not client._action_leases
    observed = client.track_action_lease("action-via-operatord", expected_action_ref=REF)

    assert observed == status
    assert client._action_leases["action-via-operatord"][0] == "action-via-operatord"
    assert client._action_leases["action-via-operatord"][2] == 0.25
    assert client._action_leases["action-via-operatord"].next_renewal <= time.monotonic()


def test_renewal_counts_reply_time_towards_interval(monkeypatch) -> None:
    client = DaemonClient()
    client._action_leases = {"action": _TrackedLease("session", 10.0, 0.25, REF)}
    now = 10.0

    def renew(*args, **kwargs):
        nonlocal now
        now += 0.2

    monkeypatch.setattr(time, "monotonic", lambda: now)
    monkeypatch.setattr(client, "renew_action_lease", renew)
    client._renew_tracked_action_if_due("action", REF)
    assert client._action_leases["action"].next_renewal == 10.25


def test_status_is_read_only_but_owned_wait_renews_adopted_lease(monkeypatch) -> None:
    client = DaemonClient()
    client._action_leases = {
        "action-via-operatord": _TrackedLease(
            "action-via-operatord", time.monotonic() - 1.0, 0.25, REF
        )
    }
    calls = []

    def call(method, params):
        calls.append((method, params))
        if method == "action.lease.renew_bound":
            return {"action_id": params["action_id"], "action_lease": {"active": True}}
        return {"action_id": params["action_id"], "state": "RUNNING", "action_ref": REF}

    monkeypatch.setattr(client, "call", call)

    status = client.get_action_status("action-via-operatord")

    assert status["state"] == "RUNNING"
    assert [method for method, _params in calls] == ["action.status"]
    calls.clear()
    with pytest.raises(DaemonRequestError, match="Timed out"):
        client.wait_for_action("action-via-operatord", timeout_sec=0)
    assert [method for method, _params in calls] == [
        "action.lease.renew_bound",
        "action.status",
    ]
    assert calls[0][1]["expected_action_ref"] == REF
    assert client._action_leases["action-via-operatord"][1] > time.monotonic()


@pytest.mark.parametrize(
    "code",
    [
        "ACTION_NOT_ACTIVE",
        "ACTION_CANCEL_PENDING",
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
    client = DaemonClient()
    client._action_leases = {action_id: _TrackedLease(action_id, time.monotonic() - 1.0, 0.25, REF)}
    calls = []

    def call(method, params):
        calls.append((method, params))
        if method == "action.lease.renew_bound":
            raise DaemonRequestError(code, "the action lease can no longer be renewed")
        if len(calls) == 2 and code != "ACTION_NOT_ACTIVE":
            return {"action_id": params["action_id"], "state": "RUNNING", "action_ref": REF}
        return {
            "action_id": params["action_id"],
            "action_ref": REF,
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
        "action.lease.renew_bound",
        "action.status",
    ] + (["action.status"] if code != "ACTION_NOT_ACTIVE" else [])


def test_wait_preserves_unexpected_lease_renewal_failures(monkeypatch) -> None:
    action_id = "action-renewal-failed"
    client = DaemonClient()
    client._action_leases = {action_id: _TrackedLease(action_id, time.monotonic() - 1.0, 0.25, REF)}

    def call(method, _params):
        assert method == "action.lease.renew_bound"
        raise DaemonRequestError("SESSION_OWNERSHIP_MISMATCH", "caller does not own the session")

    monkeypatch.setattr(client, "call", call)

    try:
        client.wait_for_action(action_id)
    except DaemonRequestError as exc:
        assert exc.code == "SESSION_OWNERSHIP_MISMATCH"
    else:
        raise AssertionError("unexpected renewal failure was suppressed")

    assert action_id in client._action_leases


@pytest.mark.parametrize("result", ["renewed", "inactive", "terminal", "replacement_due"])
def test_old_waiter_does_not_renew_overwrite_or_discard_replacement(monkeypatch, result):
    client = DaemonClient()
    action_id = "reused"
    original = _TrackedLease("session", 0, 1, REF)
    replacement = original._replace(action_ref="ref_" + "b" * 32)
    if result == "terminal":
        original = original._replace(next_renewal=time.monotonic() + 10)
    client._action_leases[action_id] = original
    calls = []

    def call(method, params):
        calls.append(method)
        client._action_leases[action_id] = replacement
        if method == "action.lease.renew_bound":
            assert params["expected_action_ref"] == REF
            if result == "inactive":
                raise DaemonRequestError("ACTION_NOT_ACTIVE", "finished")
            return {}
        if result == "replacement_due":
            return {"action_id": action_id, "action_ref": REF, "state": "RUNNING"}
        return {
            "action_id": action_id,
            "action_ref": REF,
            "state": "FINISHED",
            "receipt": {"action_id": action_id, "final_state": "COMPLETED"},
        }

    monkeypatch.setattr(client, "call", call)
    if result == "replacement_due":
        with pytest.raises(DaemonRequestError) as caught:
            client.wait_for_action(action_id, timeout_sec=0.2)
        assert caught.value.code == "ACTION_REF_MISMATCH"
    else:
        assert client.wait_for_action(action_id, timeout_sec=0)["state"] == "FINISHED"
    assert client._action_leases[action_id] == replacement
    assert calls == (
        ["action.status"] if result == "terminal" else ["action.lease.renew_bound", "action.status"]
    )


@pytest.mark.parametrize("interval", [None, 0.025, 1.0])
def test_status_polling_respects_wait_budget_and_renewal_schedule(monkeypatch, interval):
    from types import SimpleNamespace

    import rosclaw.daemon.client as module

    clock = [0.0]
    reads = []
    renewals = []
    client = DaemonClient()
    client._action_leases["test"] = _TrackedLease("session", 0.125, 0.125, REF)

    def sleep(seconds):
        assert seconds > 0
        clock[0] += seconds

    def call(method, params):
        if method == "action.lease.renew_bound":
            assert params["expected_action_ref"] == REF
            renewals.append(clock[0])
            return {}
        assert method == "action.status"
        reads.append(clock[0])
        return {"state": "RUNNING", "action_ref": REF, "action_id": "test"}

    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(client, "call", call)
    kwargs = {} if interval is None else {"poll_interval_sec": interval}
    with pytest.raises(DaemonRequestError) as error:
        client.wait_for_action("test", timeout_sec=2.03, **kwargs)
    assert error.value.code == "ACTION_WAIT_TIMEOUT"
    assert reads[-1] == pytest.approx(2.03)
    assert renewals == pytest.approx([i / 8 for i in range(1, 17)])
    if interval is None:
        assert reads[:3] == pytest.approx([0, 0.01, 0.03])
        assert len(reads) <= 40
    elif interval == 0.025:
        assert reads[1] == pytest.approx(interval)
    else:
        assert len(reads) == len(renewals) + 2
