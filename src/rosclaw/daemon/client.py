"""Northbound client for the local rosclawd control socket."""

from __future__ import annotations

import os
import re
import socket
import stat
import threading
import time
import uuid
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any, NamedTuple

from rosclaw.contracts.observation import OBSERVER_SOURCES, valid_observation
from rosclaw.daemon.protocol import (
    MAX_ACTIVE_ACTION_SUMMARIES,
    DaemonProtocolError,
    decode_response,
    get_peer_credentials,
    make_request,
    receive_frame,
    send_frame,
    stop_reason,
    stop_timeout,
    valid_action_ref,
    valid_daemon_instance_id,
)
from rosclaw.firstboot.workspace import get_rosclaw_home
from rosclaw.kernel import ActionEnvelope, EvidenceLevel, ExecutionMode, OrphanPolicy
from rosclaw.kernel.contracts import TERMINAL_ACTION_STATES, action_intent_hash
from rosclaw.kernel.receipt import parse_record_time
from rosclaw.kernel.stop_evidence import physical_stop_confirmed

DEFAULT_DAEMON_TIMEOUT_SEC = 5.0
DEFAULT_FIRST_OBSERVATION_WAIT_SEC = 16.0
SYSTEM_DAEMON_SOCKET_PATH = Path("/run/rosclaw/rosclawd.sock")


class _TrackedLease(NamedTuple):
    session_id: str
    next_renewal: float
    interval_sec: float
    action_ref: str | None


class DaemonClientError(RuntimeError):
    """Base class for structured rosclawd client failures."""

    def __init__(self, code: str, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


class DaemonUnavailableError(DaemonClientError):
    """The daemon socket is absent or not accepting connections."""


class DaemonResponseLostError(DaemonUnavailableError):
    """The daemon may have received the request before the connection failed."""


class DaemonSecurityError(DaemonClientError):
    """The daemon socket path violates a local security invariant."""


class DaemonRequestError(DaemonClientError):
    """rosclawd rejected a well-formed request."""


def submission_outcome_unknown(exc: DaemonClientError) -> bool:
    return isinstance(exc, DaemonResponseLostError) or exc.code in {
        "INTERNAL_ERROR",
        "TRUNCATED_FRAME",
        "INVALID_RESPONSE",
        "INVALID_RESPONSE_PROTOCOL",
        "RESPONSE_ID_MISMATCH",
    }


STOP_WARNING = "Physical stop unconfirmed. Activate the certified physical E-stop immediately."


def check_stop(
    payload: dict[str, Any],
    *,
    reason: str,
    source: str,
    robot_id: str | None = None,
    call_id: str | None = None,
) -> dict[str, Any]:
    """Keep ACK and delivery separate from a witnessed stop on the intended body."""
    result = {**payload, "usable_for_real_execution": False}
    actual = result.get("robot_id")
    expected = robot_id if robot_id not in (None, "", "unknown", "rosclaw_default") else None
    if expected and actual != expected:
        result["requested_robot_id"] = expected
    mismatch = bool(expected and actual and actual != expected)
    bound = (
        isinstance(actual, str)
        and bool(actual.strip())
        and isinstance(result.get("daemon_instance_id"), str)
        and bool(result["daemon_instance_id"].strip())
        and result.get("reason") == stop_reason(reason)
        and result.get("requested_source") == source[:128]
        and result.get("ok", True) is True
        and not result.get("error_code")
        and isinstance(result.get("stop_call_id"), str)
        and len(result["stop_call_id"]) == 32
        and (call_id is None or result["stop_call_id"] == call_id)
    )
    if bound and not mismatch and physical_stop_confirmed(result):
        return {**result, "ok": True}
    if (
        mismatch
        or result.get("stopped") is not False
        or result.get("physical_stop_observed") is not False
        or result.get("final_status") == "PHYSICALLY_VERIFIED"
        or result.get("trust_level") == "VERIFIED"
    ):
        result.update(final_status="UNVERIFIED", trust_level="UNVERIFIED")
    return {
        **result,
        "ok": False,
        "error_code": "STOP_TARGET_MISMATCH" if mismatch else "STOP_UNVERIFIED",
        "message": STOP_WARNING,
        "physical_stop_observed": False,
        "stopped": False,
    }


def stop_failure(exc: Exception) -> dict[str, Any]:
    code = exc.code if isinstance(exc, DaemonClientError) else "ROSCLAWD_REQUEST_FAILED"
    unknown = (
        not isinstance(exc, DaemonClientError)
        or submission_outcome_unknown(exc)
        or code == "INVALID_ESTOP_RECEIPT"
    )
    return {
        "ok": False,
        "error_code": "OUTCOME_UNKNOWN" if unknown else code,
        "message": STOP_WARNING,
        "request_dispatched": None if unknown else False,
        "driver_acknowledged": False,
        "physical_stop_observed": False,
        "stopped": False,
        "execution_mode": "UNKNOWN",
        "final_status": "UNVERIFIED" if unknown else "FAILED",
        "trust_level": "UNAVAILABLE",
        "usable_for_real_execution": False,
    }


def request_stop(
    client: Any,
    reason: str,
    *,
    source: str,
    robot_id: str | None = None,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Always send once before evaluating target identity or receipt evidence."""
    try:
        timeout = {} if timeout_sec is None else {"timeout_sec": timeout_sec}
        receipt = client.emergency_stop(stop_reason(reason), source=source, **timeout)
        if not isinstance(receipt, dict):
            receipt = receipt.to_dict()
        return check_stop(receipt, reason=reason, source=source, robot_id=robot_id)
    except Exception as exc:
        return stop_failure(exc)


def _proposal_generation(expected: str | None) -> str:
    if expected is None or not valid_daemon_instance_id(expected):
        raise DaemonRequestError(
            "PROPOSAL_GENERATION_REQUIRED", "Supply the proposal's original daemon_instance_id."
        )
    return expected


def _check_proposal_link(
    result: dict[str, Any], request_id: str, generation: str | None
) -> dict[str, Any]:
    proposal = result.get("proposal")
    if (
        not isinstance(proposal, dict)
        or proposal.get("request_id") != request_id
        or result.get("permit_exposed") is not False
    ):
        raise DaemonRequestError("INVALID_RESPONSE", "Unrelated approval response")
    if generation is not None and proposal.get("daemon_instance_id") != generation:
        raise DaemonRequestError(
            "PROPOSAL_DAEMON_GENERATION_MISMATCH", "Different approval generation"
        )
    return proposal


def _check_public_proposal(proposal: dict[str, Any]) -> None:
    """Check the public record before exposing a proposal or nested action to a host."""
    from rosclaw.operator.protocol import (
        OPERATOR_PROPOSAL_SCHEMA_VERSION,
        check_proposal_key,
        check_public_decision,
    )

    state = check_proposal_key(proposal, allow_historical=True)
    if (
        proposal["schema_version"] != OPERATOR_PROPOSAL_SCHEMA_VERSION
        or not valid_daemon_instance_id(proposal["daemon_instance_id"])
        or "challenge_nonce" in proposal
        or "permit" in proposal
        or (
            "action_ref" in proposal
            and (state not in {"SUBMITTED", "TERMINAL"} or not valid_action_ref(proposal["action_ref"]))
        )
    ):
        raise ValueError("Inconsistent public proposal")
    check_public_decision(proposal, state)


def _validate_pin(expected: str | None) -> None:
    if expected is not None and not valid_action_ref(expected):
        raise DaemonRequestError("INVALID_ACTION_REF", "Use the original action_ref unchanged.")


def _required_ref(expected: str | None) -> str:
    if expected is None:
        raise DaemonRequestError("ACTION_REF_REQUIRED", "Supply the original action_ref.")
    _validate_pin(expected)
    return expected


def _check_ref(result: dict[str, Any], expected: str | None) -> None:
    if "action_ref" in result and not valid_action_ref(result["action_ref"]):
        raise DaemonRequestError("INVALID_RESPONSE", "Malformed action reference.")
    if expected is not None:
        if "action_ref" not in result:
            raise DaemonRequestError("ACTION_REF_UNAVAILABLE", "No comparable action reference.")
        if result["action_ref"] != expected:
            raise DaemonRequestError(
                "ACTION_REF_MISMATCH", "The action ID refers to another submission."
            )


_ACTIVE_FIELDS = {
    "action_id",
    "state",
    "execution_mode",
    "capability_id",
    "action_intent_hash",
    "required_evidence",
    "deadline_at",
    "orphan_policy",
    "submitted_at",
    "started_at",
    "cancel_requested",
    "body_snapshot_hash",
    "lease_expires_at",
    "stop_requested",
}


def _valid_active_snapshot(result: dict[str, Any], body_id: str) -> bool:
    """Reject ambiguous or out-of-scope discovery before forwarding any action IDs."""
    items = result.get("active_actions")
    instance = result.get("daemon_instance_id")
    if (
        result.keys() - {"daemon_peer"}
        != {
            "body_id",
            "daemon_instance_id",
            "active_actions",
            "truncated",
            "usable_for_real_execution",
            "execution_mode",
            "trust_level",
        }
        or result["body_id"] != body_id
        or not valid_daemon_instance_id(instance)
        or type(result["truncated"]) is not bool
        or result["usable_for_real_execution"] is not False
        or result["execution_mode"] != "NONE"
        or result["trust_level"] != "DAEMON_REPORTED"
        or not isinstance(items, list)
        or len(items) > MAX_ACTIVE_ACTION_SUMMARIES
    ):
        return False
    ids: set[str] = set()
    refs: set[str] = set()
    for item in items:
        if not isinstance(item, dict) or item.keys() - {"action_ref"} != _ACTIVE_FIELDS:
            return False
        for key in ("action_id", "capability_id"):
            value = item[key]
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > 256
                or not value.isprintable()
            ):
                return False
        snapshot = item["body_snapshot_hash"]
        intent = item["action_intent_hash"]
        if (
            item["action_id"] in ids
            or item["state"] not in ("QUEUED", "RUNNING")
            or (item["started_at"] is None) != (item["state"] == "QUEUED")
            or type(item["cancel_requested"]) is not bool
            or type(item["stop_requested"]) is not bool
            or not isinstance(intent, str)
            or not re.fullmatch("sha256:[0-9a-f]{64}", intent)
            or snapshot is not None
            and not (
                isinstance(snapshot, str) and re.fullmatch("(?:sha256:)?[0-9a-f]{64}", snapshot)
            )
        ):
            return False
        ids.add(item["action_id"])
        if "action_ref" in item:
            ref = item["action_ref"]
            if not valid_action_ref(ref) or ref in refs:
                return False
            refs.add(ref)
        try:
            ExecutionMode(item["execution_mode"])
            EvidenceLevel(item["required_evidence"])
            OrphanPolicy(item["orphan_policy"])
            for key in ("deadline_at", "submitted_at", "lease_expires_at", "started_at"):
                if key != "started_at" or item[key] is not None:
                    parse_record_time(item[key], key)
        except (ValueError, TypeError, OverflowError):
            return False
    return True


def _check_cancel_ack(reply: dict[str, Any], action_id: str, ref: str) -> None:
    """Accept only the daemon's queued, terminal, pending or unsupported outcomes."""
    state = reply.get("state")
    valid = (
        reply.get("action_id") == action_id
        and reply.get("action_ref") == ref
        and reply.get("physical_stop_observed", False) is False
        and reply.get("cancelled") is (state == "CANCELLED")
    )
    if state == "RUNNING":
        pending = reply.get("cancel_requested") is True
        valid = valid and "receipt" not in reply and (
            (pending and "code" not in reply and reply.get("physical_stop_observed") is False)
            or (
                "cancel_requested" not in reply
                and reply.get("code") == "ACTIVE_ACTION_REQUIRES_EMERGENCY_STOP"
            )
        )
    else:
        valid = (
            valid and state in ("CANCELLED", "FINISHED")
            and "cancel_requested" not in reply and "code" not in reply
        )
        if "receipt" in reply:
            _check_ticket(reply, action_id, ref)
    if not valid:
        raise DaemonRequestError("INVALID_RESPONSE", "Inconsistent cancellation acknowledgement")


def _check_ticket(
    ticket: dict[str, Any], action_id: str, expected_action_ref: str | None = None
) -> None:
    """A terminal scheduler state must carry a matching execution fact."""
    _check_ref(ticket, expected_action_ref)
    state = ticket.get("state")
    receipt = ticket.get("receipt")
    if state in ("QUEUED", "RUNNING"):
        valid = receipt is None and ticket.get("final_state") is None
    else:
        valid = (
            state in ("FINISHED", "CANCELLED")
            and isinstance(receipt, dict)
            and receipt.get("action_id") == action_id
            and isinstance(receipt.get("final_state"), str)
            and receipt["final_state"] in TERMINAL_ACTION_STATES
            and (state != "CANCELLED" or receipt["final_state"] == "CANCELLED")
            and all(
                ticket[key] == receipt.get(key)
                for key in ("final_state", "body_id", "execution_mode", "capability_id")
                if key in ticket
            )
        )
    if ticket.get("action_id") != action_id or not valid:
        raise DaemonRequestError("INVALID_RESPONSE", "Inconsistent action status or receipt")


def check_action_ticket(
    ticket: dict[str, Any], action: ActionEnvelope, *, admission: bool = False
) -> None:
    """Bind the scheduler response to the immutable request, including its budget."""
    if not isinstance(ticket, dict):
        raise DaemonRequestError("INVALID_RESPONSE", "Missing action ticket")
    _check_ticket(ticket, action.action_id)
    lease = ticket.get("action_lease")
    if (
        ticket.get("session_id") != action.session_id
        or ticket.get("body_id") != action.body_id
        or ticket.get("capability_id") != action.capability_id
        or ticket.get("execution_mode") != action.execution_mode.value
        or ticket.get("action_intent_hash") != action_intent_hash(action)
        or ticket.get("required_evidence") != action.verification_policy.required_evidence.value
        or ticket.get("deadline_at") != action.physical_intent()["deadline_at"]
        or ticket.get("orphan_policy") != action.orphan_policy.value
        or ticket.get("scheduler_state") != ticket.get("state")
        or "final_state" not in ticket
        and ticket.get("receipt") is not None
        or (admission and not isinstance(ticket.get("action_created_by_request"), bool))
        or not isinstance(lease, dict)
        or type(lease.get("ttl_ms")) is not int
        or lease["ttl_ms"] != action.lease_ttl_ms
        or type(lease.get("renew_interval_ms")) is not int
        or lease["renew_interval_ms"] != action.renew_interval_ms
    ):
        raise DaemonRequestError("INVALID_RESPONSE", "Action ticket does not match request")


def recheck_rgbd(client: DaemonClient, reference: str, receipt: dict[str, Any]) -> dict[str, Any]:
    """Match a fresh daemon artifact check to the original private camera receipt."""
    from rosclaw.contracts.common import fact_digest

    body = receipt.get("body_id")
    frame_fields = ("artifacts", "artifact_hashes", "metrics", "captured_at")
    frames = receipt.get("observations")
    if (
        receipt.get("action_id") != reference
        or not isinstance(body, str)
        or not body.strip()
        or receipt.get("capability_id") != "camera.capture_rgbd"
        or receipt.get("execution_mode") != "REAL"
        or receipt.get("evidence_domain") != "HARDWARE"
        or receipt.get("verified") is not True
        or receipt.get("final_state") != "COMPLETED"
        or not isinstance(frames, list)
        or len(frames) != 1
        or not isinstance(frames[0], dict)
        or frames[0].get("kind") != "rgbd_capture"
        or any(key not in frames[0] for key in frame_fields)
        or receipt.get("evidence_level") not in ("PHYSICALLY_OBSERVED", "TASK_VERIFIED")
    ):
        raise DaemonRequestError("RGBD_NOT_BOUND", "No completed hardware RGB-D receipt")
    report = client.verify_rgbd(reference, body)
    expected = {
        key: receipt[key] for key in ("action_id", "body_id", "capability_id", "evidence_level")
    }
    frame = frames[0]
    expected.update({key: frame[key] for key in frame_fields})
    if (
        not isinstance(report, dict)
        or report.get("verified") is not True
        or report.get("receipt_sha256") != fact_digest(receipt)
        or fact_digest({key: report.get(key) for key in expected}) != fact_digest(expected)
    ):
        raise DaemonRequestError(
            "RGBD_EVIDENCE_MISMATCH", "File verification does not match the receipt"
        )
    return {**expected, "verified": True}


def get_daemon_socket_path(path: str | Path | None = None) -> Path:
    """Resolve an explicit, environment, or workspace daemon socket path."""

    configured = path or os.environ.get("ROSCLAW_DAEMON_SOCKET")
    if configured:
        return Path(configured).expanduser()
    # A packaged system daemon uses the shared runtime path.  Prefer it only for the
    # default workspace: an explicit ROSCLAW_HOME remains an isolation boundary for
    # tests, development instances, and multi-runtime deployments.
    if not os.environ.get("ROSCLAW_HOME") and SYSTEM_DAEMON_SOCKET_PATH.exists():
        return SYSTEM_DAEMON_SOCKET_PATH
    return get_rosclaw_home() / "run" / "rosclawd.sock"


def project_daemon_status(result: dict[str, Any]) -> dict[str, Any]:
    """Public, read-only daemon prerequisites shared by CLI and local MCP."""
    if not isinstance(result, dict) or result.get("southbound_owner") != "rosclawd":
        raise DaemonClientError("RUNTIME_UNAVAILABLE", "Missing daemon provenance.")

    # Only return the scalar observations used by the checks. Missing or
    # malformed values remain unknown, including integers pretending to be bools.
    def text(field: str) -> str | None:
        value = result.get(field)
        return value if isinstance(value, str) and value.strip() and value.isprintable() else None

    def flag(field: str, group: str = "") -> bool | None:
        source = result.get(group) if group else result
        value = source.get(field) if isinstance(source, dict) else None
        return value if isinstance(value, bool) else None

    instance = text("daemon_instance_id")
    state = text("supervision_state")
    count = result.get("hardware_actions_executed")
    ledger = {key: flag(key, "ledger") for key in ("integrity_verified", "write_failed")}
    recovery = {"required": flag("required", "recovery")}
    renewals = result.get("lease_renewals")
    writes = result.get("lease_writes")  # Prior daemon versions wrote every heartbeat.
    lease_writes: dict[str, int | None] = {}
    if isinstance(writes, dict):
        for key in ("commits", "write_failures", "late_commits", "max_commit_us"):
            value = writes.get(key)
            lease_writes[key] = value if type(value) is int and value >= 0 else None
    flags = {
        key: flag(key)
        for key in ("running", "process_separated", "privilege_separated", "emergency_stop_latched")
    }
    blockers: dict[str, Any] = {}
    profile = text("observe_only")
    observation = {"observe_only": profile} if profile in OBSERVER_SOURCES else {}
    blockers.update(observation)
    if instance is None:
        blockers["daemon_instance_id"] = None
    if flags["running"] is not True:
        blockers["running"] = flags["running"]
    if state != "ARMED":
        blockers["supervision_state"] = state
    for name, value, expected in (
        ("process_separated", flags["process_separated"], True),
        ("privilege_separated", flags["privilege_separated"], True),
        ("emergency_stop_latched", flags["emergency_stop_latched"], False),
        ("ledger.integrity_verified", ledger["integrity_verified"], True),
        ("ledger.write_failed", ledger["write_failed"], False),
        ("recovery.required", recovery["required"], False),
    ):
        if value is not expected:
            blockers[name] = value
    return {
        **observation,
        "southbound_owner": "rosclawd",
        "daemon_instance_id": instance,
        "robot_id": text("robot_id"),
        **flags,
        "supervision_state": state,
        "hardware_actions_executed": count if type(count) is int and count >= 0 else None,
        "ledger": ledger,
        **({"lease_renewals": renewals} if type(renewals) is int and renewals >= 0 else {}),
        **({"lease_writes": lease_writes} if lease_writes else {}),
        "recovery": recovery,
        "daemon_blockers": list(blockers),
        "daemon_blocker_values": blockers,
        "execution_mode": "NONE",
        "trust_level": "DAEMON_REPORTED",
        "usable_for_real_execution": False,
        "scope": "Daemon prerequisites only. This observation never authorizes an action.",
    }


class DaemonClient:
    """Bounded request/response client; every call uses a fresh Unix socket."""

    def __init__(
        self,
        *,
        socket_path: str | Path | None = None,
        timeout_sec: float = DEFAULT_DAEMON_TIMEOUT_SEC,
        expected_daemon_uid: int | None = None,
    ):
        self.socket_path = get_daemon_socket_path(socket_path)
        if type(timeout_sec) not in (int, float) or not 0 < timeout_sec <= threading.TIMEOUT_MAX:
            raise DaemonClientError("INVALID_DAEMON_CONFIGURATION", "Invalid daemon RPC timeout")
        self.timeout_sec = max(0.01, float(timeout_sec))
        configured_uid = os.environ.get("ROSCLAW_DAEMON_UID")
        if expected_daemon_uid is None and configured_uid:
            try:
                expected_daemon_uid = int(configured_uid)
            except ValueError as exc:
                raise DaemonClientError(
                    "INVALID_DAEMON_CONFIGURATION",
                    "ROSCLAW_DAEMON_UID must be a non-negative integer",
                ) from exc
        if expected_daemon_uid is not None and (
            type(expected_daemon_uid) is not int or expected_daemon_uid < 0
        ):
            raise DaemonClientError(
                "INVALID_DAEMON_CONFIGURATION", "expected_daemon_uid must be non-negative"
            )
        self.expected_daemon_uid = expected_daemon_uid
        self._lease_lock = threading.Lock()
        self._action_leases: dict[str, _TrackedLease] = {}

    def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """Call one allowlisted daemon method."""

        socket_metadata = self._validate_socket_path()
        request = make_request(method, params)
        request_id = str(request["request_id"])
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.settimeout(timeout_sec or self.timeout_sec)
        request_may_have_been_sent = False
        try:
            connection.connect(str(self.socket_path))
            daemon_peer = get_peer_credentials(connection)
            if daemon_peer.uid != socket_metadata.st_uid:
                raise DaemonSecurityError(
                    "DAEMON_UID_MISMATCH",
                    (
                        "rosclawd peer UID does not own its socket "
                        f"({daemon_peer.uid} != {socket_metadata.st_uid})"
                    ),
                    details={
                        "socket_path": str(self.socket_path),
                        "peer_uid": daemon_peer.uid,
                        "socket_uid": socket_metadata.st_uid,
                    },
                )
            if self.expected_daemon_uid is not None and daemon_peer.uid != self.expected_daemon_uid:
                raise DaemonSecurityError(
                    "UNEXPECTED_DAEMON_UID",
                    (
                        f"rosclawd peer UID {daemon_peer.uid} does not match configured "
                        f"UID {self.expected_daemon_uid}"
                    ),
                    details={
                        "socket_path": str(self.socket_path),
                        "peer_uid": daemon_peer.uid,
                        "expected_uid": self.expected_daemon_uid,
                    },
                )
            request_may_have_been_sent = True
            send_frame(connection, request)
            try:
                payload = receive_frame(connection)
            except DaemonProtocolError as exc:
                # The request is on the wire. A malformed response is not a rejection.
                raise DaemonResponseLostError(exc.code, exc.message) from exc
        except DaemonProtocolError as exc:
            raise DaemonRequestError(exc.code, exc.message) from exc
        except (TimeoutError, ConnectionError, OSError) as exc:
            error_class = (
                DaemonResponseLostError if request_may_have_been_sent else DaemonUnavailableError
            )
            raise error_class(
                "DAEMON_UNAVAILABLE",
                f"rosclawd is unavailable at {self.socket_path}: {exc}",
                details={"socket_path": str(self.socket_path)},
            ) from exc
        finally:
            connection.close()

        try:
            result = decode_response(payload, request_id=request_id)
        except DaemonProtocolError as exc:
            raise DaemonRequestError(exc.code, exc.message) from exc
        # Transport identity never comes from a response document.
        result["daemon_peer"] = daemon_peer.to_dict()
        return result

    def _call_required(
        self, method: str, params: dict[str, Any] | None = None, *, timeout_sec: float | None = None
    ) -> dict[str, Any]:
        """Surface version skew only for known methods without a safe fallback."""
        try:
            if timeout_sec is None:
                return self.call(method, params)
            return self.call(method, params, timeout_sec=timeout_sec)
        except DaemonRequestError as exc:
            if exc.code != "METHOD_NOT_ALLOWED":
                raise
            raise DaemonRequestError(
                "DAEMON_UPGRADE_REQUIRED",
                f"Upgrade rosclawd to the same release as the client to use {method}",
            ) from exc

    def get_robot_state(
        self, *, wait_for_first_sec: float = DEFAULT_FIRST_OBSERVATION_WAIT_SEC
    ) -> dict[str, Any]:
        """Only a collector awaiting its first sample can trigger another cached read."""
        if (
            isinstance(wait_for_first_sec, bool)
            or not isinstance(wait_for_first_sec, (int, float))
            or not 0 <= wait_for_first_sec <= 30
        ):
            raise DaemonClientError("INVALID_ARGUMENT", "First sample wait must be in [0, 30] s")
        deadline = time.monotonic() + wait_for_first_sec
        timeout = self.timeout_sec
        while True:
            try:
                result = self._call_required("observation.robot_state", timeout_sec=timeout)
                if not valid_observation(result, now=time.time()):
                    raise DaemonClientError(
                        "STATE_PROVENANCE_UNAVAILABLE", "Invalid daemon observation"
                    )
                return result
            except DaemonRequestError as exc:
                remaining = deadline - time.monotonic()
                if exc.code != "OBSERVATION_STARTING" or remaining <= 0:
                    raise
                time.sleep(min(0.2, remaining))
                timeout = min(self.timeout_sec, deadline - time.monotonic())
                if timeout <= 0:
                    raise

    def get_capability_inventory(self, status: str = "all") -> dict[str, Any]:
        return self._call_required("capability.inventory", {"status": status})

    def get_runtime_status(self) -> dict[str, Any]:
        return self.call("runtime.status")

    def security_check(self, status: dict[str, Any]) -> dict[str, Any]:
        from rosclaw.daemon.boundary import security_check

        return security_check(self, status)

    def request_guarded_action(
        self,
        action: ActionEnvelope,
        *,
        expected_daemon_instance_id: str,
        on_pending: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        """Await an independent decision and the exact terminal ticket in the foreground.

        The callback receives public action and proposal IDs. It cannot grant
        consent. A process exit stops renewal. Use a dedicated client per run.
        """
        from rosclaw.interaction.guarded import request_guarded_action

        return request_guarded_action(self, action, expected_daemon_instance_id, on_pending)

    def request_action(self, action: ActionEnvelope | dict[str, Any]) -> dict[str, Any]:
        # Resolve the UUID and absolute deadline once, including for CLI JSON.
        # A caller can mutate nested arguments while the socket is blocked.
        try:
            frozen = (
                action.detached()
                if isinstance(action, ActionEnvelope)
                else ActionEnvelope.from_dict(action)
            )
            payload = frozen.to_dict()
        except (
            TypeError,
            ValueError,
            AttributeError,
            KeyError,
            OverflowError,
            RecursionError,
        ) as exc:
            raise DaemonRequestError("INVALID_ACTION", "Invalid action envelope") from exc

        params = {"action": payload, "admission_id": uuid.uuid4().hex}

        def checked(method: str) -> dict[str, Any]:
            ticket = self.call(method, params)
            check_action_ticket(ticket, frozen, admission=True)
            return ticket

        requested_at = time.monotonic()
        try:
            result = checked("action.request")
        except DaemonClientError as exc:
            if not submission_outcome_unknown(exc):
                raise
            try:
                result = checked("action.reconcile")
            except DaemonClientError as query_error:
                if query_error.code == "ACTION_ID_CONFLICT":
                    raise
                action_id = frozen.action_id
                raise DaemonRequestError(
                    "OUTCOME_UNKNOWN",
                    f"Admission for action {action_id!r} could not be verified. Query its status.",
                    details={
                        "action_id": action_id,
                        "dispatch_state": "UNKNOWN",
                        "submission_error": exc.code,
                        "reconciliation_error": query_error.code,
                    },
                ) from exc
        if result["action_created_by_request"]:
            self._remember_action_lease(result, requested_at=requested_at)
        return result

    def _remember_action_lease(
        self, result: dict[str, Any], *, requested_at: float | None = None
    ) -> None:
        if result.get("state") in {"FINISHED", "CANCELLED"}:
            return
        action_id = result.get("action_id")
        session_id = result.get("session_id")
        lease = result.get("action_lease")
        if not valid_action_ref(result.get("action_ref")):
            return  # Historical or legacy tickets can be read but cannot confer renewal.
        if isinstance(action_id, str) and isinstance(session_id, str) and isinstance(lease, dict):
            interval_ms = lease.get("renew_interval_ms", 3_000)
            if isinstance(interval_ms, int) and not isinstance(interval_ms, bool):
                interval_sec = max(0.1, interval_ms / 1000.0)
                # Admission and reconciliation consume the first interval. For
                # broker adoption the lease age is unknown, so renew on first wait.
                due = time.monotonic() if requested_at is None else requested_at + interval_sec
                tracked = _TrackedLease(session_id, due, interval_sec, result.get("action_ref"))
                with self._lease_lock:
                    self._action_leases[action_id] = tracked

    def get_action_status(
        self, action_id: str, *, expected_action_ref: str | None = None
    ) -> dict[str, Any]:
        """Check the original submission on the same read, without extending its lease."""
        _validate_pin(expected_action_ref)
        status = self.call("action.status", {"action_id": action_id})
        _check_ticket(status, action_id, expected_action_ref)
        return status

    def list_active_actions(self, body_id: str) -> dict[str, Any]:
        """Discover unfinished actions for this UID and body, without acquiring a lease."""
        result = self._call_required("action.active", {"body_id": body_id})
        if not _valid_active_snapshot(result, body_id):
            raise DaemonRequestError("INVALID_RESPONSE", "Invalid active action snapshot.")
        return result

    def _renew_tracked_action_if_due(self, action_id: str, expected: str | None) -> None:
        with self._lease_lock:
            lease = self._action_leases.get(action_id)
        if lease is None:
            return
        if lease.action_ref != expected:
            raise DaemonRequestError("ACTION_REF_MISMATCH", "Tracked submission changed")
        started = time.monotonic()
        if started >= lease.next_renewal:
            try:
                self.renew_action_lease(action_id, lease.session_id, expected_action_ref=lease.action_ref)
            except DaemonRequestError as exc:
                if exc.code not in {
                    "ACTION_NOT_ACTIVE",
                    "ACTION_CANCEL_PENDING",
                    "ACTION_LEASE_EXPIRED",
                    "ACTION_DEADLINE_EXPIRED",
                    "SESSION_EXPIRED",
                    "SESSION_NOT_ACTIVE",
                }:
                    raise
                # Stop trying to renew, while continuing to read the canonical action
                # status and its eventual terminal receipt.
                self.stop_tracking_action_lease(action_id, expected_action_ref=expected)
            else:
                # Never hold the map lock during socket I/O. The original waiter
                # may have transferred ownership or a new entry may now exist.
                with self._lease_lock:
                    if self._action_leases.get(action_id) is lease:
                        self._action_leases[action_id] = lease._replace(
                            next_renewal=started + lease.interval_sec
                        )

    def track_action_lease(
        self,
        action_id: str,
        *,
        expected: ActionEnvelope | None = None,
        expected_action_ref: str | None = None,
    ) -> dict[str, Any]:
        """Adopt renewal responsibility for an action submitted by a trusted broker.

        The status read is owner-checked by rosclawd before its lease metadata is remembered,
        so a different Unix peer cannot adopt or renew another Agent's action.
        """

        status = self.get_action_status(action_id, expected_action_ref=_required_ref(expected_action_ref))
        if expected is not None:
            check_action_ticket(status, expected)
        self._remember_action_lease(status)
        return status

    def stop_tracking_action_lease(
        self, action_id: str, *, expected_action_ref: str | None
    ) -> None:
        """Release only the local renewal record belonging to this admission."""
        with self._lease_lock:
            lease = self._action_leases.get(action_id)
            if lease is not None and lease.action_ref == expected_action_ref:
                del self._action_leases[action_id]

    def get_execution_receipt(
        self,
        action_id: str,
        *,
        expected_fact_sha256: str | None = None,
        expected_action_ref: str | None = None,
    ) -> dict[str, Any]:
        """Reconcile the admission and historical fact independently on a single read."""
        _validate_pin(expected_action_ref)
        if expected_fact_sha256 is not None and not (
            isinstance(expected_fact_sha256, str) and re.fullmatch("[0-9a-f]{64}", expected_fact_sha256)
        ):
            raise DaemonRequestError("INVALID_FACT_DIGEST", "Expected a lowercase SHA-256 digest.")
        result = self.call("action.receipt", {"action_id": action_id})
        _check_ref(result, expected_action_ref)
        receipt = result.get("receipt")
        if (
            result.get("action_id") != action_id
            or not isinstance(receipt, dict)
            or receipt.get("action_id") != action_id
        ):
            raise DaemonRequestError("RECEIPT_ID_MISMATCH", "Receipt identity does not match the request.")
        if expected_fact_sha256 is not None:
            digest = result.get("receipt_fact_sha256")
            if not digest:
                raise DaemonRequestError("RECEIPT_FACT_UNAVAILABLE", "No comparable ledger projection.")
            if expected_fact_sha256 != digest:
                raise DaemonRequestError("RECEIPT_FACT_MISMATCH", "This ledger does not match the selected history.")
        return result

    def verify_rgbd(self, action_id: str, body_id: str) -> dict[str, Any]:
        """Ask the camera's owner to decode and verify the original private files."""
        from rosclaw.evidence.rgbd import capture_timestamp, rgbd_dimensions

        report = self._call_required(
            "action.verify_rgbd", {"action_id": action_id, "body_id": body_id}
        )
        hashes = report.get("artifact_hashes")
        artifacts = report.get("artifacts")
        if (
            report.get("verified") is not True
            or not isinstance(report.get("receipt_sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", report["receipt_sha256"])
            or report.get("action_id") != action_id
            or report.get("body_id") != body_id
            or report.get("capability_id") != "camera.capture_rgbd"
            or report.get("evidence_level") not in ("PHYSICALLY_OBSERVED", "TASK_VERIFIED")
            or rgbd_dimensions(report.get("metrics")) is None
            or capture_timestamp(report.get("captured_at")) is None
            or not isinstance(hashes, dict)
            or set(hashes) != {"color", "depth"}
            or not all(
                isinstance(h, str) and re.fullmatch("sha256:[0-9a-f]{64}", h)
                for h in hashes.values()
            )
            or not isinstance(artifacts, dict)
            or artifacts.keys() != hashes.keys()
            or not all(
                isinstance(uri, str) and uri.startswith("file:///") and uri.endswith(f"/{name}.png")
                for name, uri in artifacts.items()
            )
            or len({uri.rpartition("/")[0] for uri in artifacts.values()}) != 1
        ):
            raise DaemonRequestError("INVALID_RESPONSE", "Invalid RGB-D verification report")
        return report

    def read_rgbd(self, action_id: str, body_id: str) -> tuple[dict[str, Any], dict[str, bytes]]:
        """Retrieve a verified historical pair. No new capture, client path or device handle."""
        import base64
        import hashlib

        from rosclaw.contracts.common import fact_digest
        from rosclaw.evidence.rgbd import MAX_PNG_BYTES, PNG_CHUNK_BYTES

        receipt = self.get_execution_receipt(action_id)["receipt"]
        if receipt.get("body_id") != body_id:
            raise DaemonRequestError(
                "RGBD_NOT_BOUND", "The camera receipt belongs to a different body"
            )
        report = recheck_rgbd(self, action_id, receipt)
        hashes = report.get("artifact_hashes")
        if (
            not isinstance(hashes, dict)
            or set(hashes) != {"color", "depth"}
            or not all(
                isinstance(h, str) and re.fullmatch("sha256:[0-9a-f]{64}", h)
                for h in hashes.values()
            )
        ):
            raise DaemonRequestError("INVALID_RESPONSE", "Invalid RGB-D artifact hashes")
        digest = fact_digest(receipt)
        images = {}
        for plane in ("color", "depth"):
            data = bytearray()
            total = None
            while total is None or len(data) < total:
                request = {
                    "action_id": action_id,
                    "body_id": body_id,
                    "receipt_sha256": digest,
                    "plane": plane,
                    "offset": len(data),
                }
                reply = self._call_required("action.read_rgbd", request)
                size = reply.get("total_bytes")
                encoded = reply.get("data")
                try:
                    if (
                        not all(reply.get(k) == v for k, v in request.items())
                        or type(reply.get("offset")) is not int
                        or type(size) is not int
                        or not 0 < size <= MAX_PNG_BYTES
                        or (total is not None and total != size)
                        or not isinstance(encoded, str)
                    ):
                        raise ValueError
                    total = size
                    chunk = base64.b64decode(encoded, validate=True)
                    if len(chunk) != min(PNG_CHUNK_BYTES, total - len(data)):
                        raise ValueError
                except ValueError:
                    raise DaemonRequestError(
                        "INVALID_RESPONSE", "Invalid RGB-D image chunk"
                    ) from None
                data.extend(chunk)
            if "sha256:" + hashlib.sha256(data).hexdigest() != hashes[plane]:
                raise DaemonRequestError(
                    "INVALID_RESPONSE", "RGB-D bytes differ from the verified capture"
                )
            images[plane] = bytes(data)
        return {
            **report,
            "receipt_sha256": digest,
            "body_snapshot_hash": receipt.get("body_snapshot_hash"),
        }, images

    def cancel_action(
        self, action_id: str, *, expected_action_ref: str | None = None
    ) -> dict[str, Any]:
        """Cancel one admission. Never discover a replacement reference by ID."""
        ref = _required_ref(expected_action_ref)
        try:
            # Old daemons ignore extra fields on action.cancel. Never downgrade.
            reply = self._call_required(
                "action.cancel_bound",
                {"action_id": action_id, "expected_action_ref": ref},
            )
            _check_cancel_ack(reply, action_id, ref)
            return reply
        except DaemonClientError as exc:
            if not submission_outcome_unknown(exc) and exc.code != "LEDGER_UNAVAILABLE":
                raise
            raise DaemonRequestError(
                "OUTCOME_UNKNOWN",
                "Cancellation unconfirmed. Read the original action with its reference.",
                details={
                    "action_id": action_id,
                    "action_ref": ref,
                    "dispatch_state": "UNKNOWN",
                },
            ) from exc

    def create_session(
        self,
        *,
        session_id: str,
        actor_id: str,
        agent_framework: str,
        body_scope: list[str],
        capability_scope: list[str],
        ttl_ms: int = 10_000,
        creation_id: str | None = None,
    ) -> dict[str, Any]:
        params = {
            "session_id": session_id,
            "actor_id": actor_id,
            "agent_framework": agent_framework,
            "body_scope": body_scope,
            "capability_scope": capability_scope,
            "ttl_ms": ttl_ms,
        }
        if creation_id is None:
            return self.call("session.create", params)
        params["creation_id"] = creation_id
        return self._call_owned("session.create_owned", params)

    def _call_owned(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        result = self._call_required(method, params)
        if not isinstance(result.get("session_created_by_request"), bool):
            raise DaemonRequestError(
                "INVALID_RESPONSE", "Missing Session creation ownership acknowledgement"
            )
        return result

    def heartbeat_session(self, session_id: str) -> dict[str, Any]:
        return self.call("session.heartbeat", {"session_id": session_id})

    def get_session(self, session_id: str) -> dict[str, Any]:
        return self.call("session.status", {"session_id": session_id})

    def close_session(self, session_id: str, *, reason: str = "client_closed") -> dict[str, Any]:
        return self.call("session.close", {"session_id": session_id, "reason": reason})

    def close_owned_session(
        self, session_id: str, *, creation_id: str, reason: str
    ) -> dict[str, Any]:
        """Close only the Session admitted by this creation attempt."""
        result = self._call_required(
            "session.close_owned",
            {"session_id": session_id, "creation_id": creation_id, "reason": reason},
        )
        session = result.get("session") if isinstance(result, dict) else None
        if (
            not isinstance(session, dict)
            or session.get("session_id") != session_id
            or session.get("state") != "CLOSED"
        ):
            raise DaemonRequestError("INVALID_RESPONSE", "Missing matching closed Session")
        return result

    def renew_action_lease(
        self, action_id: str, session_id: str, *, expected_action_ref: str | None = None
    ) -> dict[str, Any]:
        return self._call_required(
            "action.lease.renew_bound",
            {
                "action_id": action_id,
                "session_id": session_id,
                "expected_action_ref": _required_ref(expected_action_ref),
            },
        )

    def arm_runtime(self, reason: str) -> dict[str, Any]:
        return self.call("runtime.arm", {"reason": reason})

    def issue_execution_permit(
        self,
        action: ActionEnvelope | dict[str, Any],
        *,
        principal_id: str,
        target_peer_uid: int,
        expires_in_sec: float = 60.0,
        reason: str,
    ) -> dict[str, Any]:
        """Request an audited permit; rosclawd accepts only its service UID."""

        payload = action.to_dict() if isinstance(action, ActionEnvelope) else action
        return self.call(
            "permit.issue",
            {
                "action": payload,
                "principal_id": principal_id,
                "target_peer_uid": target_peer_uid,
                "expires_in_sec": expires_in_sec,
                "reason": reason,
            },
        )

    def create_operator_proposal(
        self,
        action: ActionEnvelope | dict[str, Any],
        *,
        display: dict[str, Any],
        ttl_sec: float = 60.0,
        client_reference: dict[str, str] | None = None,
        session_creation_id: str | None = None,
        expected_daemon_instance_id: str | None = None,
    ) -> dict[str, Any]:
        """Create an exact pending proposal; this never accepts or dispatches it."""

        from rosclaw.operator.protocol import check_proposal
        from rosclaw.operator.store import proposal_id

        if client_reference is not None and not isinstance(client_reference, dict):
            raise DaemonRequestError("INVALID_ARGUMENT", "client_reference must be an object")
        try:
            frozen = (
                action.detached()
                if isinstance(action, ActionEnvelope)
                else ActionEnvelope.from_dict(action)
            )
        except (
            TypeError,
            ValueError,
            AttributeError,
            KeyError,
            ArithmeticError,
            RecursionError,
        ) as exc:
            raise DaemonRequestError("INVALID_ACTION", "Invalid action envelope") from exc
        params: dict[str, Any] = {
            "action": frozen.to_dict(),
            "display": deepcopy(display),
            "ttl_sec": ttl_sec,
        }
        if client_reference is not None:
            params["client_reference"] = dict(client_reference)
        if expected_daemon_instance_id is not None:
            if not all(
                isinstance(value, str) and value.strip()
                for value in (session_creation_id, expected_daemon_instance_id)
            ):
                raise DaemonRequestError(
                    "INVALID_ARGUMENT", "Bound reviews require a generation and creation ID"
                )
            params["expected_daemon_instance_id"] = expected_daemon_instance_id

        def checked(method: str) -> dict[str, Any]:
            result = self._call_owned(method, params)
            try:
                _check_public_proposal(result["proposal"])
                check_proposal(
                    result["proposal"],
                    frozen,
                    uid=os.geteuid(),
                    display=params["display"],
                    reference=params.get("client_reference") or {},
                    ttl_sec=ttl_sec if result["session_created_by_request"] else None,
                    allow_historical=not result["session_created_by_request"],
                )
                state = result["proposal"]["state"]
                pending = state in {"CREATED", "PRESENTED"}
                submitted = state in {"SUBMITTED", "TERMINAL"}
                if "action" in result:
                    ticket = result["action"]
                    if not submitted:
                        raise ValueError("Unexpected proposal ticket")
                    check_action_ticket(ticket, frozen)
                    if (
                        result["proposal"].get("action_ref") != ticket.get("action_ref")
                        or state == "TERMINAL" and ticket["state"] not in {"FINISHED", "CANCELLED"}
                    ):
                        raise ValueError("Mismatched proposal ticket")
                if (
                    result["decision"] != ("APPROVAL_PENDING" if pending else state)
                    or (
                        expected_daemon_instance_id is not None
                        and (
                            result["proposal"]["daemon_instance_id"] != expected_daemon_instance_id
                            or result["proposal"].get("bound_review") is not True
                        )
                    )
                    or result["command_dispatched"] is not submitted
                    or result["permit_exposed"] is not False
                    or "permit" in result
                    or (session_creation_id is None and result["session_created_by_request"])
                ):
                    raise ValueError("Inconsistent proposal state")
            except (
                TypeError,
                ValueError,
                KeyError,
                AttributeError,
                ArithmeticError,
                RecursionError,
            ) as exc:
                raise DaemonRequestError("INVALID_RESPONSE", "Unrelated operator proposal") from exc
            return result

        if session_creation_id is None:
            return checked("operator.proposal.create")
        params["session_creation_id"] = session_creation_id
        try:
            return checked(
                "operator.proposal.create_bound"
                if expected_daemon_instance_id is not None
                else "operator.proposal.create_owned"
            )
        except DaemonClientError as exc:
            if not submission_outcome_unknown(exc):
                raise
            try:
                return checked("operator.proposal.reconcile")
            except DaemonClientError as query_error:
                raise DaemonRequestError(
                    "OPERATOR_DECISION_UNKNOWN",
                    "Check the original proposal and action IDs before continuing.",
                    details={
                        "action_id": frozen.action_id,
                        "request_id": proposal_id(frozen.action_id),
                        **(
                            {"daemon_instance_id": expected_daemon_instance_id}
                            if valid_daemon_instance_id(expected_daemon_instance_id) else {}
                        ),
                        "dispatch_state": "UNKNOWN",
                    },
                ) from query_error

    def get_operator_proposal(
        self, request_id: str, *, expected_daemon_instance_id: str | None = None
    ) -> dict[str, Any]:
        """Compare the recorded generation so verified history survives restart."""
        if expected_daemon_instance_id is not None:
            _proposal_generation(expected_daemon_instance_id)
        result = self.call("operator.proposal.status", {"request_id": request_id})
        proposal = _check_proposal_link(result, request_id, expected_daemon_instance_id)
        try:
            if result.keys() - {"proposal", "permit_exposed", "daemon_peer"}:
                raise ValueError("Unexpected proposal status fields")
            _check_public_proposal(proposal)
        except (TypeError, ValueError, KeyError, AttributeError, ArithmeticError, RecursionError) as exc:
            raise DaemonRequestError("INVALID_RESPONSE", "Inconsistent approval status") from exc
        return result

    def cancel_operator_proposal(
        self, request_id: str, *, expected_daemon_instance_id: str | None = None
    ) -> dict[str, Any]:
        """Never discover a replacement generation or downgrade to ID-only withdrawal."""
        from rosclaw.operator.store import proposal_id

        generation = _proposal_generation(expected_daemon_instance_id)
        try:
            result = self._call_required(
                "operator.proposal.cancel_bound",
                {"request_id": request_id, "expected_daemon_instance_id": generation},
            )
        except DaemonClientError as exc:
            if not submission_outcome_unknown(exc) and exc.code != "LEDGER_UNAVAILABLE":
                raise
        else:
            try:
                proposal = _check_proposal_link(result, request_id, generation)
                action_id = proposal.get("action_id")
                if (
                    isinstance(action_id, str)
                    and action_id
                    and proposal_id(action_id) == request_id
                    and proposal.get("state") == result.get("decision") == "CANCELLED"
                    and "decision_receipt" in proposal
                    and proposal["decision_receipt"] is None
                    and "challenge_nonce" not in proposal
                    and "permit" not in result
                    and "action_ref" not in proposal
                    and "action" not in result
                    and result.get("command_dispatched") is False
                    and result.get("permit_injected") is False
                ):
                    return result
            except (DaemonRequestError, ValueError):
                pass
        raise DaemonRequestError(
            "OPERATOR_DECISION_UNKNOWN",
            "Withdrawal unconfirmed. Read the original proposal and generation. Do not retry.",
            details={
                "request_id": request_id,
                "daemon_instance_id": generation,
                "dispatch_state": "UNKNOWN",
            },
        )

    def list_pending_operator_proposals(self) -> dict[str, Any]:
        """Read decision challenges as the rosclawd service/operator UID."""

        return self.call("operator.proposal.pending")

    def decide_operator_proposal(
        self,
        request_id: str,
        *,
        decision: str,
        principal_id: str,
        channel: str,
        reason: str,
        proof: dict[str, Any],
    ) -> dict[str, Any]:
        """Apply a decision（R1：唯一凭证是 Ed25519 OperatorDecisionProofV1）。"""

        requested_at = time.monotonic()
        result = self.call(
            "operator.proposal.decide",
            {
                "request_id": request_id,
                "decision": decision,
                "principal_id": principal_id,
                "channel": channel,
                "reason": reason,
                "proof": dict(proof),
            },
        )
        action = result.get("action")
        if isinstance(action, dict):
            self._remember_action_lease(action, requested_at=requested_at)
        return result

    def disarm_runtime(self, reason: str) -> dict[str, Any]:
        return self.call("runtime.disarm", {"reason": reason})

    def get_worker_status(self, worker_id: str | None = None) -> dict[str, Any]:
        return self.call("worker.status", {"worker_id": worker_id} if worker_id else {})

    def control_worker(self, operation: str, worker_id: str) -> dict[str, Any]:
        if operation not in {"start", "stop", "restart"}:
            raise ValueError("operation must be start, stop, or restart")
        return self.call(f"worker.{operation}", {"worker_id": worker_id})

    def wait_for_action(
        self,
        action_id: str,
        *,
        timeout_sec: float = 30.0,
        poll_interval_sec: float | None = None,
        expected_action_ref: str | None = None,
    ) -> dict[str, Any]:
        """Wait for a terminal state and maintain any lease owned by this waiter.

        Default reads back off from 10 to 100 ms. Explicit intervals stay fixed.
        Neither delay may put the caller to sleep past a renewal or its wait budget.
        """

        _validate_pin(expected_action_ref)
        deadline = time.monotonic() + max(0.0, timeout_sec)
        with self._lease_lock:
            lease = self._action_leases.get(action_id)
        expected = expected_action_ref or (lease.action_ref if lease is not None else None)
        interval = 0.01 if poll_interval_sec is None else max(0.001, poll_interval_sec)
        while True:
            if lease is not None:
                self._renew_tracked_action_if_due(action_id, expected)
            status = self.get_action_status(action_id)
            _check_ref(status, expected)
            if expected is None:
                expected = status.get("action_ref")
            if status.get("state") in {"FINISHED", "CANCELLED"}:
                if lease is not None:
                    self.stop_tracking_action_lease(action_id, expected_action_ref=expected)
                return status
            if time.monotonic() >= deadline:
                raise DaemonRequestError(
                    "ACTION_WAIT_TIMEOUT",
                    f"Timed out waiting for action {action_id!r}.",
                    details={"action_id": action_id, "state": status["state"]},
                )
            wake = deadline
            if lease is not None:
                # A renewal replaces the tracked lease. Use the latest due time,
                # never the schedule captured when the wait began.
                with self._lease_lock:
                    current = self._action_leases.get(action_id)
                if current is not None:
                    wake = min(wake, current.next_renewal)
            delay = min(interval, wake - time.monotonic())
            if delay > 0:
                time.sleep(delay)
            if poll_interval_sec is None:
                interval = min(0.1, interval * 2)

    def register_operator_enrollment(
        self,
        enrollment_id: str,
        *,
        public_key_pem: str,
        operator_uid: int,
        purpose: str = "operator-decision",
    ) -> dict[str, Any]:
        return self.call(
            "operator.enrollment.register",
            {
                "enrollment_id": enrollment_id,
                "public_key_pem": public_key_pem,
                "operator_uid": operator_uid,
                "purpose": purpose,
            },
        )

    def revoke_operator_enrollment(self, enrollment_id: str) -> dict[str, Any]:
        return self.call("operator.enrollment.revoke", {"enrollment_id": enrollment_id})

    def list_operator_enrollments(self) -> dict[str, Any]:
        return self.call("operator.enrollment.list")

    def get_operator_challenge(self, request_id: str) -> dict[str, Any]:
        """operatord 取一次性 DecisionChallengeV1（P0-3：nonce 同源）。"""
        return self.call("operator.challenge.get", {"request_id": request_id})

    def daemon_identity(self) -> dict[str, Any]:
        """daemon 签名公钥（验证 DecisionReceiptV1 用）。"""
        return self.call("daemon.identity")

    def emergency_stop(
        self,
        reason: str = "emergency stop",
        *,
        source: str = "daemon.client",
        timeout_sec: float = 1.0,
    ) -> dict[str, Any]:
        call_id = uuid.uuid4().hex
        reason = stop_reason(reason)
        source = source[:128].encode("utf-8", "replace").decode()
        timeout_sec = stop_timeout(timeout_sec)
        result = self.call(
            "safety.emergency_stop",
            {
                "reason": reason,
                "source": source,
                "timeout_sec": timeout_sec,
                "stop_call_id": call_id,
            },
            timeout_sec=max(self.timeout_sec, timeout_sec + 1.0),
        )
        return check_stop(result, reason=reason, source=source, call_id=call_id)

    def acknowledge_recovery(self, reason: str, *, review_id: str) -> dict[str, Any]:
        """Persist operator review; the daemon accepts only its service UID."""

        # Older daemons ignore extra fields on the unbound method. Never fall back.
        return self._call_required(
            "runtime.recovery.acknowledge_bound", {"reason": reason, "review_id": review_id}
        )

    def shutdown(self) -> dict[str, Any]:
        """Request shutdown; rosclawd permits this only to its own service UID."""

        reply = self.call("runtime.shutdown")
        if reply.get("shutdown_requested") is not True:
            raise DaemonRequestError("INVALID_RESPONSE", "Missing daemon shutdown acknowledgment")
        return reply

    def _validate_socket_path(self) -> os.stat_result:
        encoded_length = len(os.fsencode(self.socket_path))
        if encoded_length >= 104:
            raise DaemonSecurityError(
                "SOCKET_PATH_TOO_LONG",
                f"Unix socket path is too long ({encoded_length} bytes): {self.socket_path}",
            )
        try:
            metadata = self.socket_path.lstat()
        except FileNotFoundError as exc:
            raise DaemonUnavailableError(
                "DAEMON_UNAVAILABLE",
                f"rosclawd socket does not exist: {self.socket_path}",
                details={"socket_path": str(self.socket_path)},
            ) from exc
        if not stat.S_ISSOCK(metadata.st_mode):
            raise DaemonSecurityError(
                "UNSAFE_SOCKET_PATH",
                f"Refusing non-socket rosclawd path: {self.socket_path}",
            )
        if stat.S_IMODE(metadata.st_mode) & stat.S_IWOTH:
            raise DaemonSecurityError(
                "WORLD_WRITABLE_SOCKET",
                f"Refusing world-writable rosclawd socket: {self.socket_path}",
            )
        parent = self.socket_path.parent
        parent_metadata = parent.lstat()
        parent_mode = stat.S_IMODE(parent_metadata.st_mode)
        if not stat.S_ISDIR(parent_metadata.st_mode) or parent.is_symlink():
            raise DaemonSecurityError(
                "UNSAFE_SOCKET_DIRECTORY",
                f"Refusing unsafe rosclawd socket directory: {parent}",
            )
        if parent_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise DaemonSecurityError(
                "WRITABLE_SOCKET_DIRECTORY",
                f"Refusing group/world-writable rosclawd socket directory: {parent}",
            )
        if parent_metadata.st_uid not in {0, metadata.st_uid}:
            raise DaemonSecurityError(
                "SOCKET_DIRECTORY_OWNER_MISMATCH",
                (f"rosclawd socket directory is not owned by root or the socket owner: {parent}"),
            )
        return metadata


__all__ = [
    "STOP_WARNING",
    "check_stop",
    "check_action_ticket",
    "request_stop",
    "stop_failure",
    "DEFAULT_DAEMON_TIMEOUT_SEC",
    "DaemonClient",
    "DaemonClientError",
    "DaemonRequestError",
    "DaemonSecurityError",
    "DaemonUnavailableError",
    "get_daemon_socket_path",
]
