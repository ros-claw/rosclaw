import pytest

from rosclaw.product.explain import explain_receipt, format_explanation


@pytest.mark.parametrize(
    ("state", "success", "expected"),
    [
        ("ORPHANED", True, False),
        ("TIMED_OUT", True, False),
        ("FAILED", True, False),
        ("COMPLETED", "false", False),
        ("COMPLETED", True, True),
    ],
)
def test_late_or_untyped_executor_result_cannot_override_terminal_state(state, success, expected):
    explanation = explain_receipt(
        {
            "final_state": state,
            "evidence_level": "TASK_VERIFIED",
            "verified": True,
            "verification_result": {"success": success},
        },
        None,
    )
    assert explanation["verification"]["task_verified"] is expected


@pytest.mark.parametrize(
    ("dispatch", "expected"),
    [
        ({}, "UNKNOWN"),
        ({"accepted": None}, "UNKNOWN"),
        ({"accepted": "true"}, "UNKNOWN"),
        ({"accepted": True}, "ACCEPTED"),
        ({"accepted": False}, "REJECTED"),
    ],
)
def test_explanation_separates_request_ack_from_dispatch(dispatch, expected):
    explanation = explain_receipt(
        {
            "acknowledgement_stage": "REQUEST_ACCEPTED",
            "dispatch_result": dispatch,
            "evidence_domain": "SHADOW",
            "final_state": "FAILED",
        },
        None,
    )
    execution = explanation["execution"]
    assert execution["dispatch_acceptance"] == expected
    assert execution["acknowledgement_stage"] == "REQUEST_ACCEPTED"
    assert execution["evidence_domain"] == "SHADOW"
    text = format_explanation(explanation)
    assert "REQUEST_ACCEPTED" in text and expected in text
