"""Structured failures shared by direct SDK callers and tool hosts."""

from __future__ import annotations

from typing import Any

from rosclaw.harness.contracts import AdmissionState, DispatchState, as_mapping

_CONNECTION_ERRORS = {
    "DAEMON_UNAVAILABLE",
    "DAEMON_RESPONSE_LOST",
    "INVALID_RESPONSE",
    "INVALID_RESPONSE_PROTOCOL",
    "RESPONSE_ID_MISMATCH",
    "ROSCLAWD_UNAVAILABLE",
    "TRUNCATED_FRAME",
}
_PRE_ADMISSION_ERRORS = {
    "ACTION_DEADLINE_EXPIRED",
    "ACTION_ID_CONFLICT",
    "ACTION_QUEUE_FULL",
    "DAEMON_STOPPING",
    "FIXTURE_ACTION_FORBIDDEN",
    "INVALID_ACTION",
    "INVALID_ARGUMENT",
    "INVALID_DEADLINE",
    "INVALID_EVIDENCE_LEVEL",
    "INVALID_EXECUTION_MODE",
    "INTERACTION_REQUIRED",
    "RECOVERY_REVIEW_REQUIRED",
    "SESSION_ID_CONFLICT",
}


class HarnessError(Exception):
    """A client failure with a machine-readable code and daemon context."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    @classmethod
    def from_error(cls, error: Exception, *, operation: str, read_only: bool) -> HarnessError:
        code = str(getattr(error, "code", "INVALID_ARGUMENT"))
        details = as_mapping(getattr(error, "details", None))
        daemon_details = as_mapping(details.get("daemon_error"))
        stopped_before_admission = operation == "submit" and code in _PRE_ADMISSION_ERRORS
        admission = (
            AdmissionState.NOT_ADMITTED if stopped_before_admission else AdmissionState.UNKNOWN
        )
        dispatch = details.get("dispatch_state", daemon_details.get("dispatch_state"))
        if dispatch not in tuple(DispatchState):
            dispatch = (
                DispatchState.NOT_DISPATCHED if stopped_before_admission else DispatchState.UNKNOWN
            )
        facts: dict[str, Any] = {
            "admission_state": admission.value,
            "dispatch_state": str(dispatch),
            "command_dispatched": None
            if dispatch == DispatchState.UNKNOWN
            else (dispatch == DispatchState.DISPATCHED),
            "needs_human": code
            in {
                "INTERACTION_REQUIRED",
                "OUTCOME_UNKNOWN",
                "OPERATOR_DECISION_UNKNOWN",
                "RECOVERY_REVIEW_REQUIRED",
            },
            "retryable": read_only and code in _CONNECTION_ERRORS,
            "evidence": {},
        }
        if action_id := daemon_details.get("action_id"):
            facts["action_id"] = action_id
        return cls(
            code,
            str(error),
            {"operation": operation, **details, **facts},
        )
