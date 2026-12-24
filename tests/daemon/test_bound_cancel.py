"""Cancellation must target one admission even if the daemon reuses an action ID."""

import pytest

from rosclaw.daemon.client import DaemonClient, DaemonRequestError, DaemonResponseLostError

REF = "ref_" + "1" * 32
PARAMS = {"action_id": "same", "expected_action_ref": REF}
ACK = {
    "action_id": "same",
    "action_ref": REF,
    "state": "RUNNING",
    "cancelled": False,
    "cancel_requested": True,
    "physical_stop_observed": False,
}


@pytest.mark.parametrize("ref", [None, "", REF + " ", 123])
def test_unbound_cancel_never_calls_daemon(monkeypatch, ref):
    client = DaemonClient()
    client._remember_action_lease(
        {
            "action_id": "same",
            "session_id": "same",
            "action_ref": REF,
            "state": "RUNNING",
            "action_lease": {"renew_interval_ms": 200},
        }
    )
    monkeypatch.setattr(client, "call", lambda *_: pytest.fail("sent an unbound request"))
    with pytest.raises(DaemonRequestError) as caught:
        client.cancel_action("same", expected_action_ref=ref)
    expected = "ACTION_REF_REQUIRED" if ref is None else "INVALID_ACTION_REF"
    assert caught.value.code == expected
    with pytest.raises(DaemonRequestError) as caught:
        client.renew_action_lease("same", "same", expected_action_ref=ref)
    assert caught.value.code == expected


@pytest.mark.parametrize(
    "response",
    [
        {"action_ref": None},
        {"action_ref": "ref_" + "2" * 32},
        {"action_id": "other"},
        {"cancel_requested": 1},
        {"cancelled": True},
        {"physical_stop_observed": True},
        {"receipt": {"action_id": "other"}},
        {"state": "FINISHED"},
        {"code": "ACTIVE_ACTION_REQUIRES_EMERGENCY_STOP"},
        DaemonResponseLostError("DAEMON_UNAVAILABLE", "private"),
        DaemonRequestError("LEDGER_UNAVAILABLE", "private"),
        DaemonRequestError("METHOD_NOT_ALLOWED", "old daemon"),
    ],
)
def test_cancel_never_retries_or_downgrades(monkeypatch, response):
    client = DaemonClient()
    calls = []

    def reply(method, params):
        calls.append((method, params))
        if isinstance(response, Exception):
            raise response
        return {**ACK, **response}

    monkeypatch.setattr(client, "call", reply)
    with pytest.raises(DaemonRequestError) as caught:
        client.cancel_action(**PARAMS)
    assert calls == [("action.cancel_bound", PARAMS)]
    if getattr(response, "code", "") == "METHOD_NOT_ALLOWED":
        assert caught.value.code == "DAEMON_UPGRADE_REQUIRED"
    else:
        assert caught.value.code == "OUTCOME_UNKNOWN"
        assert caught.value.details == {
            "action_id": "same",
            "action_ref": REF,
            "dispatch_state": "UNKNOWN",
        }
