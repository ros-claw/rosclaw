"""Stable, public primary fault codes for historical action discovery.

Arbitrary worker errors and free text stay private to the daemon. Expand this
vocabulary only for reviewed, non-identifying codes.
"""

from typing import Literal, get_args

ReceiptFault = Literal[
    "ACTION_CANCELLED_BEFORE_DISPATCH",
    "ACTION_DEADLINE_EXPIRED",
    "ACTION_LEASE_EXPIRED",
    "AGENT_SESSION_LOST",
    "AUTHORIZATION_EVIDENCE_INVALID",
    "AUTHORIZATION_REQUIRED",
    "AUTHORIZATION_SCOPE_MISMATCH",
    "BODY_SNAPSHOT_REQUIRED",
    "CAPABILITY_READINESS_UNAVAILABLE",
    "DAEMON_ACTION_FAILED",
    "DAEMON_RESTART_CANCELLED_BEFORE_DISPATCH",
    "DRIVER_ACK_TIMEOUT",
    "EMERGENCY_STOP_LATCHED",
    "EVIDENCE_DOMAIN_MISMATCH",
    "EXECUTOR_ERROR",
    "EXECUTOR_UNAVAILABLE",
    "INVALID_EXECUTOR_RESULT",
    "LIMO_INITIAL_POSE_FAILED",
    "LIMO_INITIAL_POSE_VERIFICATION_FAILED",
    "LIMO_NAVIGATION_CANCELLED",
    "LIMO_NAVIGATION_FAILED",
    "LIMO_NAVIGATION_STOP_UNVERIFIED",
    "LIMO_NAVIGATION_VERIFICATION_FAILED",
    "LIMO_NAVIGATION_WORKER_FAILED",
    "LIMO_WORKER_LAUNCH_FAILED",
    "PERMIT_EXHAUSTED",
    "PERMIT_EXPIRED",
    "PERMIT_REVOKED",
    "PREFLIGHT_EVIDENCE_STALE",
    "REAL_EXECUTOR_UNAVAILABLE",
    "RESOURCE_LEASE_TIMEOUT",
    "STOP_UNVERIFIED",
    "VERIFICATION_REQUIREMENT_NOT_MET",
]
PUBLIC_FAULTS = frozenset(get_args(ReceiptFault))


def primary_fault(errors: object) -> str | None:
    if not isinstance(errors, list) or not errors or not isinstance(errors[0], dict):
        return None
    code = errors[0].get("code")
    return code if isinstance(code, str) and code in PUBLIC_FAULTS else None
