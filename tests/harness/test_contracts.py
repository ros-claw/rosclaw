"""Check admission and dispatch against the evidence available to a host."""

import pytest

from rosclaw.harness.contracts import action_result


@pytest.mark.parametrize(
    ("record", "admission", "dispatch", "legacy"),
    [
        ({"state": "QUEUED"}, "ADMITTED", "NOT_DISPATCHED", False),
        ({"state": "RUNNING", "command_dispatched": True}, "ADMITTED", "UNKNOWN", None),
        (
            {"proposal": {"state": "SUBMITTED"}, "command_dispatched": True},
            "ADMITTED",
            "UNKNOWN",
            None,
        ),
        (
            {"decision": "FAILED", "action_id": "lost", "command_dispatched": False},
            "UNKNOWN",
            "UNKNOWN",
            None,
        ),
        (
            {"receipt": {"errors": [{"code": "ACTION_CANCELLED_BEFORE_DISPATCH"}]}},
            "ADMITTED",
            "NOT_DISPATCHED",
            False,
        ),
        (
            {"receipt": {"transitions": [{"state": "COMMAND_DISPATCHED"}]}},
            "ADMITTED",
            "DISPATCHED",
            True,
        ),
    ],
)
def test_dispatch_requires_action_evidence(record, admission, dispatch, legacy):
    result = action_result(record)
    assert result["admission_state"] == admission
    assert result["dispatch_state"] == dispatch
    assert result["command_dispatched"] is legacy
