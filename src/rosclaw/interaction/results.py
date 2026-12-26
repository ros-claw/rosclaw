"""Model-visible action results, separate from the daemon's signed control records."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_PRIVATE_RESULT_KEYS = {
    "action_created_by_request",
    "admission_id",
    "creation_id",
    "session_creation_id",
    "action_intent_hash",
    "approval_id",
    "approval_request",
    "authenticated_peer",
    "authorization",
    "authorized_action",
    "canonical_args_hash",
    "challenge_nonce",
    "client_reference",
    "daemon_peer",
    "decision_reason",
    "decision_receipt",
    "operator_confirmation",
    "operator_principal",
    "review_digest",
    "session_created_by_request",
    "session_id",
}


_SENSITIVE_FIELDS = _PRIVATE_RESULT_KEYS | {
    "api_key",
    "apikey",
    "principal_id",
    "auth",
    "authorization_code",
    "credential",
    "credentials",
    "password",
    "permit",
    "permit_id",
    "private_key",
    "secret",
    "token",
    "access_key",
    "bearer",
    "passphrase",
    "cookie",
    "refresh_token",
}
_SENSITIVE_SUFFIXES = tuple("_" + item for item in _SENSITIVE_FIELDS)


def _private(name: str) -> bool:
    return name in _SENSITIVE_FIELDS or name.endswith(_SENSITIVE_SUFFIXES)


def _field_name(key: Any) -> str:
    if not isinstance(key, str):
        return ""
    key = re.sub(r"([A-Z])([A-Z][a-z])", r"\1_\2", key)
    separated = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key)
    return re.sub(r"[^a-z0-9]+", "_", separated.casefold()).strip("_")


def public_action_result(value: Any) -> Any:
    """Strip internal handles recursively without modifying the canonical receipt."""
    if isinstance(value, Mapping):
        proposal = "request_id" in value and "state" in value
        return {
            key: public_action_result(item)
            for key, item in value.items()
            if not _private(name := _field_name(key))
            and "permit" not in name
            and not (proposal and name in {"origin", "transitions"})
        }
    if isinstance(value, (tuple, list)):
        return [public_action_result(item) for item in value]
    return value


def unknown_outcome(
    action_id: str,
    *,
    details: Any = None,
    code: str = "OUTCOME_UNKNOWN",
) -> dict[str, Any]:
    """Keep the original lookup keys. Never echo raw broker errors or nested payloads."""
    from rosclaw.daemon.protocol import valid_action_ref, valid_daemon_instance_id

    result = {
        "ok": False,
        "action_id": action_id,
        "decision": "OUTCOME_UNKNOWN",
        "dispatch_state": "UNKNOWN",
        "command_dispatched": None,
        "error_code": code if re.fullmatch(r"[A-Z][A-Z0-9_]{1,79}", code) else "OUTCOME_UNKNOWN",
        "message": (
            "Submission is uncertain. Read get_action_status for the original action_id "
            "and get_approval_status if a request_id is present. Use the original action_ref "
            "and daemon_instance_id when available. Do not resubmit."
        ),
        "usable_for_real_execution": False,
    }
    if isinstance(details, Mapping) and details.get("action_id") == action_id:
        request_id = details.get("request_id")
        if isinstance(request_id, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", request_id):
            result["request_id"] = request_id
            if valid_daemon_instance_id(details.get("daemon_instance_id")):
                result["daemon_instance_id"] = details["daemon_instance_id"]
        if valid_action_ref(details.get("action_ref")):
            result["action_ref"] = details["action_ref"]
    return result


def deferred_result(record: dict[str, Any], action_id: str) -> dict[str, Any]:
    """Present a new proposal or reconcile its existing state without reauthorizing."""
    from rosclaw.daemon.protocol import valid_action_ref

    proposal = record.get("proposal")
    ticket = record.get("action")
    if (
        not isinstance(proposal, Mapping)
        or proposal.get("action_id", action_id) != action_id
        or not isinstance(proposal.get("request_id"), str)
        or not proposal["request_id"]
        or ticket is not None
        and (not isinstance(ticket, Mapping) or ticket.get("action_id") != action_id)
    ):
        return unknown_outcome(action_id)
    state = proposal.get("state")
    submitted = state in ("SUBMITTED", "TERMINAL")
    ref = proposal.get("action_ref")
    if (
        record.get("command_dispatched", submitted) is not submitted
        or (submitted and (proposal.get("action_id") != action_id or ticket is None and ref is None))
        or ("action_ref" in proposal and (not submitted or not valid_action_ref(ref)))
        or (ticket is not None and (not submitted or ticket.get("action_ref") != ref))
    ):
        return unknown_outcome(
            action_id,
            details={
                "action_id": proposal.get("action_id"),
                "request_id": proposal["request_id"],
                "daemon_instance_id": proposal.get("daemon_instance_id"),
            },
        )
    result = {
        **public_action_result(record),
        "action_id": action_id,
        "request_id": proposal["request_id"],
        "usable_for_real_execution": False,
    }
    if submitted:
        return {
            **result,
            "ok": True,
            "decision": state,
            "command_dispatched": True,
            "message": (
                "Already submitted to rosclawd. Check the original action receipt "
                "for execution and verification."
            ),
        }
    if state in ("CREATED", "PRESENTED"):
        return {
            **result,
            "ok": False,
            "decision": "APPROVAL_PENDING",
            "error_code": "APPROVAL_PENDING",
            "command_dispatched": False,
            "message": "The exact action is pending in the trusted Operator Broker.",
        }
    if state in ("CANCELLED", "DECLINED", "EXPIRED"):
        return {
            **result,
            "ok": False,
            "decision": state,
            "error_code": f"APPROVAL_{state}",
            "command_dispatched": False,
            "message": "The proposal closed before submission.",
        }
    # Invalidation can follow a submission failure after admission. Never infer no motion.
    return {**result, **unknown_outcome(action_id)}


def redact_for_audit(arguments: dict[str, Any], *, reject: bool = False) -> dict[str, Any]:
    """Return a recursively redacted copy of arguments safe for audit logs."""

    def redact(value: Any, *, depth: int = 0) -> Any:
        if depth >= 12:
            if reject:
                raise ValueError("Argument nesting too deep")
            return "<REDACTED_DEPTH_LIMIT>"
        if isinstance(value, dict):
            redacted: dict[Any, Any] = {}
            for key, item in value.items():
                normalized = _field_name(key)
                if normalized == "key" or _private(normalized):
                    if reject:
                        raise ValueError("Private input field")
                    redacted[key] = "<REDACTED>"
                else:
                    redacted[key] = redact(item, depth=depth + 1)
            return redacted
        if isinstance(value, list):
            return [redact(item, depth=depth + 1) for item in value]
        if isinstance(value, tuple):
            return tuple(redact(item, depth=depth + 1) for item in value)
        return value

    return redact(arguments)


def safe_arguments(arguments: dict[str, Any]) -> bool:
    """Reject sensitive keys even if their values already look redacted."""
    try:
        redact_for_audit(arguments, reject=True)
    except ValueError:
        return False
    return True
