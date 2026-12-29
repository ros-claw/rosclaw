"""Daemon-owned action queue, permit gate, E-Stop, leases, and receipts."""

from __future__ import annotations

import base64
import contextlib
import heapq
import hmac
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from itertools import chain, groupby
from math import isfinite
from pathlib import Path
from typing import Any

from rosclaw.contracts.common import fact_digest, fact_json
from rosclaw.contracts.observation import OBSERVER_SOURCES
from rosclaw.contracts.operator.decision import (
    DecisionChallengeV1,
    DecisionReceiptV1,
    OperatorDecisionProofV1,
    verify_b64,
)
from rosclaw.contracts.receipt_fault import primary_fault
from rosclaw.daemon.health import SupervisionState
from rosclaw.daemon.identity import DaemonIdentity
from rosclaw.daemon.ledger import (
    DaemonLedger,
    LedgerError,
    LedgerEvent,
    LedgerIntegrityError,
)
from rosclaw.daemon.operator_registry import OperatorRegistry, RegistryError
from rosclaw.daemon.permits import (
    ExecutionPermit,
    PermitAuthority,
)
from rosclaw.daemon.proposal_history import read_history
from rosclaw.daemon.protocol import (
    CAPABILITY_STATUS_FILTERS,
    DAEMON_PROTOCOL_VERSION,
    MAX_ACTIVE_ACTION_SUMMARIES,
    PeerCredentials,
    valid_action_ref,
)
from rosclaw.daemon.session_manager import (
    AgentSession,
    SessionError,
    SessionManager,
    SessionState,
)
from rosclaw.daemon.watchdog import RuntimeWatchdog
from rosclaw.daemon.worker_manager import WorkerError, WorkerManager
from rosclaw.kernel import (
    ActionEnvelope,
    ActionState,
    AuthorizationContext,
    EvidenceLevel,
    ExecutionMode,
    OrphanPolicy,
)
from rosclaw.kernel.action_gateway import PendingReceipt
from rosclaw.kernel.contracts import (
    ExecutionReceipt,
    PackContractError,
    StateTransition,
    action_intent_hash,
    pack_action_blocker,
    require_ready,
    utc_now,
    valid_goal_id,
)
from rosclaw.kernel.preflight_evidence import STALE_EVIDENCE, PreflightWindow
from rosclaw.kernel.receipt import (
    parse_record_time,
    valid_publication_attempt,
    validate_terminal_receipt,
)
from rosclaw.operator import (
    OperatorDecision,
    OperatorProposal,
    OperatorProposalError,
    OperatorProposalStore,
    ProposalState,
)
from rosclaw.operator.protocol import proposal_challenge
from rosclaw.operator.store import proposal_id
from rosclaw.utils.files import check_json_fields

logger = logging.getLogger("rosclaw.daemon.service")

MIN_OPERATOR_PERMIT_TTL_SEC = 1.0
MAX_OPERATOR_PERMIT_TTL_SEC = 300.0
_LEDGER_FAILURE = (
    ActionState.FAILED,
    "DAEMON_LEDGER_WRITE_FAILED",
    "The execution ledger is unavailable. Action supervision was interrupted.",
)
_BINDING_CHANGED = (
    "ROBOT_PACK_BINDING_CHANGED",
    "Cannot verify the loaded Robot Pack, adapter or Body. Inspect the instance and restart rosclawd after review.",
)


class ControlPlaneError(RuntimeError):
    """Structured daemon service error."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class _Cancellation:
    """Join concurrent callers and keep a terminal append behind cancellation."""

    done: threading.Event = field(default_factory=threading.Event)
    requested: bool = False
    write_failed: bool = False


@dataclass
class _ActionJob:
    action: ActionEnvelope
    peer: PeerCredentials
    intent_hash: str
    envelope_digest: str
    # Stable across restarts. Legacy submissions have no public reference.
    action_ref: str | None
    # Correlates a lost reply with the one transport that submitted the job.
    # Never export this handle or restore live ownership from the ledger.
    admission_id: str | None = field(default=None, repr=False)
    # Only the daemon's admission path can require an operator permit for a
    # rehearsal. Never infer this from caller-controlled authorization fields.
    reviewed_shadow: bool = False
    bound_real: bool = False
    execution_expires_monotonic: float = float("inf")
    state: str = "QUEUED"
    submitted_at: datetime = field(default_factory=utc_now)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    receipt: dict[str, Any] | None = None
    future: Future[dict[str, Any]] | None = None
    lease_expires_at: datetime | None = None
    lease_expires_monotonic: float = 0.0
    last_lease_renewed_at: datetime | None = None
    lease_activated_at: datetime | None = None
    renewal_count: int = 0
    lease_history_complete: bool = True
    session_lost: bool = False
    terminal_override: tuple[ActionState, str, str] | None = None
    executor_dispatch_started: bool = False
    preflight_window: PreflightWindow | None = None
    permit_revoked: threading.Event | None = field(default=None, repr=False)
    publication_reserved: bool = False
    publication_attempt: dict[str, str] | None = None
    publication_rejection: str | None = None
    publication_sent: bool = False
    cancel_requested: bool = False
    cancellation: _Cancellation | None = None
    finishing: bool = False
    committing: bool = False
    starting: bool = False
    stop_requested: bool = False
    stop_receipt: dict[str, Any] | None = None
    stop_completed: threading.Event = field(default_factory=threading.Event)
    mirror_done: threading.Event = field(default_factory=threading.Event)

    def lease_checkpoint(self) -> dict[str, Any]:
        """Audit progress only. No monotonic clock or authority survives restart."""
        return {
            "renewal_count": self.renewal_count,
            "last_renewed_at": _iso(self.last_lease_renewed_at),
            **({"activated_at": _iso(self.lease_activated_at)} if self.lease_activated_at else {}),
        }

    def restore_checkpoint(self, payload: dict[str, Any], *, terminal: bool = False) -> None:
        if "lease_checkpoint" not in payload:
            return  # Legacy history has no reliable final heartbeat count.
        try:
            checkpoint = payload["lease_checkpoint"]
            if not isinstance(checkpoint, dict):
                raise ValueError("expected lease checkpoint")
            count = _persisted_int(checkpoint.get("renewal_count"), "renewal_count")
            stamp = parse_record_time(checkpoint.get("last_renewed_at"), "last_renewed_at")
            if count < self.renewal_count or (
                count == self.renewal_count and stamp != self.last_lease_renewed_at
            ):
                raise ValueError("inconsistent lease checkpoint")
            if "activated_at" in checkpoint:
                activated = parse_record_time(checkpoint["activated_at"], "activated_at")
                if self.action.execution_mode is not ExecutionMode.SHADOW or (
                    self.lease_activated_at is not None and activated != self.lease_activated_at
                ):
                    raise ValueError("invalid lease activation")
                self.lease_activated_at = activated
            expiry_base = (
                self.lease_activated_at if self.lease_activated_at and count == 0 else stamp
            )
            self.lease_expires_at = expiry_base + timedelta(milliseconds=self.action.lease_ttl_ms)
            self.last_lease_renewed_at = stamp
            self.renewal_count = count
            self.lease_history_complete = terminal
        except (ValueError, TypeError, OverflowError) as exc:
            raise LedgerIntegrityError("invalid persisted lease checkpoint") from exc

    def check_ref(self, expected: str | None) -> None:
        if expected is None:
            return
        if not valid_action_ref(expected):
            raise ControlPlaneError("INVALID_ACTION_REF", "Invalid action reference")
        if self.action_ref is None:
            raise ControlPlaneError("ACTION_REF_UNAVAILABLE", "No comparable action reference")
        if self.action_ref != expected:
            raise ControlPlaneError("ACTION_REF_MISMATCH", "Submission changed")

    def deadline_passed(self, now: datetime, monotonic_now: float) -> bool:
        return (
            self.action.deadline_at is None
            or now >= self.action.deadline_at
            or monotonic_now >= self.execution_expires_monotonic
        )

    def summary(self) -> dict[str, Any]:
        """Read-only action references, without credentials, arguments or session handles."""
        return {
            "action_id": self.action.action_id,
            **({"action_ref": self.action_ref} if self.action_ref is not None else {}),
            "state": self.state,
            "execution_mode": self.action.execution_mode.value,
            "capability_id": self.action.capability_id,
            "action_intent_hash": self.intent_hash,
            "required_evidence": self.action.verification_policy.required_evidence.value,
            "deadline_at": _iso(self.action.deadline_at),
            "orphan_policy": self.action.orphan_policy.value,
            "submitted_at": _iso(self.submitted_at),
            "started_at": _iso(self.started_at),
            "cancel_requested": self.cancel_requested,
        }

    def to_dict(self, *, admission_id: str | None = None) -> dict[str, Any]:
        receipt = self.receipt if isinstance(self.receipt, dict) else {}
        errors = receipt.get("errors")
        first_error = errors[0] if isinstance(errors, list) and errors else {}
        return {
            **self.summary(),
            **(
                {"action_created_by_request": admission_id == self.admission_id}
                if admission_id is not None
                else {}
            ),
            "scheduler_state": self.state,
            "final_state": receipt.get("final_state"),
            "error_code": (first_error.get("code") if isinstance(first_error, dict) else None),
            "body_id": self.action.body_id,
            "finished_at": _iso(self.finished_at),
            **(
                {"publication_attempt": dict(self.publication_attempt)}
                if self.publication_attempt
                else {}
            ),
            "session_id": self.action.session_id,
            "action_lease": {
                "ttl_ms": self.action.lease_ttl_ms,
                "renew_interval_ms": self.action.renew_interval_ms,
                **self.lease_checkpoint(),
                "history_complete": self.lease_history_complete,
                "expires_at": _iso(self.lease_expires_at),
                "active": (
                    self.state in {"QUEUED", "RUNNING"}
                    and not self.committing
                    and not self.finishing
                    and not self.cancel_requested
                    and self.terminal_override is None
                ),
            },
            "receipt": deepcopy(self.receipt),
        }


class DaemonControlPlane:
    """Own the only canonical queue feeding a daemon Runtime ActionGateway."""

    def __init__(
        self,
        *,
        runtime: Any,
        permits: PermitAuthority | None = None,
        ledger: DaemonLedger | None = None,
        receipt_feed_scope: str | None = None,
        rgbd_export_uid: int | None = None,
        sessions: SessionManager | None = None,
        worker_manager: WorkerManager | None = None,
        operator_proposals: OperatorProposalStore | None = None,
        max_workers: int = 4,
        max_queued_actions: int = 64,
        max_retained_actions: int = 1024,
        state_dir: Path | None = None,
    ):
        self.runtime = runtime
        if rgbd_export_uid is not None and (
            type(rgbd_export_uid) is not int or not 0 <= rgbd_export_uid < 2**32 - 1
        ):
            raise ValueError("Invalid RGB-D export UID")
        self._rgbd_export_uid = rgbd_export_uid
        pack = getattr(runtime, "robot_pack_status", None)
        self._check_binding = getattr(runtime, "check_robot_pack_binding", None)
        self.observe_only = pack.get("observe_only") if isinstance(pack, dict) else None
        self._check_ownership = getattr(runtime, "check_robot_pack_ownership", None)
        if isinstance(pack, dict) and pack.get("loaded") and not callable(self._check_binding):
            raise ValueError("Loaded Robot Pack requires a live binding check")
        if self._check_ownership is not None:
            self._check_ownership()
        elif isinstance(pack, dict) and pack.get("loaded") and not self.observe_only:
            raise ValueError("Loaded Robot Pack requires device ownership")
        if self.observe_only and ledger is not None:
            raise ValueError("Observation-only runtime cannot own an action ledger")
        self.ledger = ledger
        self._receipt_feed_scope = receipt_feed_scope
        self._rgbd_reader = threading.Lock()
        if permits is None:
            permits = PermitAuthority(ledger=ledger)
        elif ledger is not None and permits.ledger is not ledger:
            raise ValueError("DaemonControlPlane permit authority must use the same ledger")
        self.permits = permits
        self.sessions = sessions or SessionManager()
        self.operator_proposals = operator_proposals or OperatorProposalStore()
        self._legacy_proposal_ids: dict[str, str] = {}
        self._operator_decision_lock = threading.RLock()
        # 二次复核 R2/P0-5：持久化 Ed25519 enrollment registry（空表=全拒，
        # 无首调抢注窗口；重启不丢）。state_dir=None 时纯内存（仅测试）。
        if state_dir is None and ledger is not None:
            ledger_path = getattr(ledger, "path", None)
            if ledger_path:
                state_dir = Path(ledger_path).parent
        self._operator_registry = OperatorRegistry(
            (state_dir / "operator-enrollments.json") if state_dir else None
        )
        # 二次复核 R1：daemon 自己的签名身份（DecisionReceiptV1）。
        self._daemon_identity = DaemonIdentity.load_or_create(state_dir)
        queue_capacity = max(1, max_queued_actions)
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, max_workers),
            thread_name_prefix="rosclawd-action",
        )
        # A stuck adapter may occupy at most one slot per cancellation. Never
        # enqueue behind it or consume a slot in the executor or E-stop path.
        self._cancel_slots = threading.BoundedSemaphore(max(1, max_workers))
        self._queue_capacity = queue_capacity
        self._max_retained_actions = max(
            queue_capacity,
            max(1, max_retained_actions),
        )
        self._mirrors: deque[tuple[PendingReceipt, ExecutionReceipt, threading.Event]] = deque()
        self._mirror_thread: threading.Thread | None = None
        self._mirror_dropped = 0
        self._mirror_failed = 0
        self._evicted_actions = 0
        self._jobs: dict[str, _ActionJob] = {}
        # Physical ownership extends beyond the gateway's executor lock until
        # the outcome is durable or a failed write has fenced further work.
        self._physical_owners: dict[str, _ActionJob] = {}
        # Serialize ID allocation and journal lookup without excluding the watchdog.
        # Never acquire this gate while holding the scheduler lock.
        self._admission_lock = threading.Lock()
        # Order recovery journal writes without holding the scheduler across I/O.
        # Acquire before _lock. Startup may record interrupted actions recursively.
        self._recovery_writer = threading.RLock()
        self._submitting: str | None = None
        self._lock = threading.RLock()
        self._transition = threading.Condition(self._lock)
        self._started_at = utc_now()
        self._publication_capabilities: set[str] = set()
        self._instance_id = f"daemon_{uuid.uuid4().hex}"
        self._supervision_state = SupervisionState.STARTING
        self._started = False
        self._stopping = False
        self._shutdown_lock = threading.RLock()
        self._stop_started = False
        self._closed = False
        self._hardware_actions_executed = 0
        # Never hold across runtime calls, scheduler locks, callbacks, or I/O.
        self._stop_lock = threading.Lock()
        self._emergency_stop_requests = 0
        self._emergency_stop_in_flight = 0
        self._recovery_required = False
        self._recovery_action_ids: list[str] = []
        self._recovery_real_action_ids: list[str] = []
        self._lease_renewals = 0
        self._ledger_write_failed = False
        self._ledger_failure: str | None = None
        self.workers = worker_manager or WorkerManager()
        self.workers.bind_disconnect(self._on_worker_generation_change)
        # At most one expiry batch. Backpressure stays in the existing job
        # and session tables, never in an unbounded queue of timer ticks.
        self._expiry_writer = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="rosclawd-expiry"
        )
        self._expiry_batch: Future[None] | None = None
        self._watchdog = RuntimeWatchdog(self._watchdog_tick)
        if self.ledger is not None:
            self._operator_registry.reconcile(self.ledger.recovery_events("OPERATOR_ENROLLMENT"))
            self._restore_jobs_from_ledger()
            self._invalidate_previous_generation_operator_proposals()

    @property
    def _running(self) -> bool:
        return self._started and not self._stopping

    def start(self) -> None:
        with self._recovery_writer, self._lock:
            if self._stopping:
                raise RuntimeError("DaemonControlPlane cannot restart after close")
            if self._running:
                return
            if self.observe_only and (
                self.runtime.driver_names or self.runtime.action_gateway.registered_executors
            ):
                raise ValueError("An observer cannot own drivers or executors")
            if self._check_ownership is not None:
                self._check_ownership()
            self._gateway_owner = self.runtime.action_gateway.bind_supervisor()
            with self._stop_lock:
                if self._supervision_state is SupervisionState.STARTING:
                    self._supervision_state = SupervisionState.DISARMED
            if self.observe_only:
                self._started = True
                return
            self._bind_publication_drivers()
            self._recover_incomplete_jobs_locked()
            self._evict_terminal_jobs_locked(reserve_slot=False)
            # Publish readiness only after both owners can safely be closed.
            self.workers.start()
            self._watchdog.start()
            self._started = True

    def _bind_publication_drivers(self) -> None:
        """Bind only registered drivers with a one-shot publication barrier."""
        get_driver = getattr(self.runtime, "get_driver", None)
        if not callable(get_driver):
            return
        for capability in getattr(self.runtime, "driver_names", ()):
            driver = get_driver(capability)
            if getattr(driver, "requires_publication_barrier", False) is not True:
                continue
            if self.ledger is None:
                raise RuntimeError("Publication requires a durable daemon ledger")
            driver.bind_publication_authority(
                self._instance_id, partial(self._admit_publication, capability)
            )
            self._publication_capabilities.add(capability)
            # Match the exact body snapshot before sending recovery to a device.
            interrupted = {
                job.action.action_id: job.publication_attempt["ros_goal_id"]
                for job in self._jobs.values()
                if (
                    job.state == "RUNNING" or job.action.action_id in self._recovery_real_action_ids
                )
                and job.publication_attempt is not None
                and job.action.capability_id == capability
                and job.action.body_id == driver.instance.instance_id
                and job.action.body_snapshot_hash == driver.instance.body_snapshot_hash
            }
            recovery = driver.reconcile_publications(interrupted)
            if recovery is not None:
                self.runtime.robot_pack_status.setdefault("publication_recovery", {})[
                    capability
                ] = recovery
                descriptor = self.runtime.robot_pack_capabilities[capability]
                descriptor["supported_modes"] = [
                    mode for mode in descriptor["supported_modes"] if mode != "REAL"
                ]
                descriptor.setdefault("unavailable_modes", {})["REAL"] = {
                    "code": "RECOVERY_REQUIRED",
                    "message": "Check interrupted goal recovery before restarting.",
                }

    def get_robot_state(self, peer: PeerCredentials) -> dict[str, Any]:
        """Project already-configured Sense without action or collector creation."""
        from rosclaw.sense.observation import SenseObservationError, project_robot_state

        self._require_running()
        try:
            state = project_robot_state(
                getattr(self.runtime, "sense", None),
                str(getattr(getattr(self.runtime, "config", None), "robot_id", "unknown")),
            )
        except SenseObservationError as exc:
            raise ControlPlaneError(exc.code, str(exc)) from exc
        if self.observe_only and (
            state["mode"] != "diagnostic"
            or state["body_state"].get("source") != OBSERVER_SOURCES.get(self.observe_only)
        ):
            raise ControlPlaneError("STATE_PROVENANCE_UNAVAILABLE", "Unexpected diagnostic source.")
        return {**state, "observation_owner": "rosclawd", "daemon_instance_id": self._instance_id}

    def get_capability_inventory(self, status: str, peer: PeerCredentials) -> dict[str, Any]:
        """List the verified Body contract, actual registrations, and cached observation."""
        if not isinstance(status, str) or status.lower() not in CAPABILITY_STATUS_FILTERS:
            raise ControlPlaneError(
                "INVALID_PARAMS",
                f"Unknown capability status filter. Choose one of {', '.join(CAPABILITY_STATUS_FILTERS)}",
            )
        status = status.lower()
        self._require_running()
        return self._project_inventory(
            status, peer, current=bool(self.observe_only or self._binding_current())
        )

    def _project_inventory(
        self, status: str, peer: PeerCredentials, *, current: bool
    ) -> dict[str, Any]:
        """Project cached Sense after the caller has checked the on-disk binding."""
        pack = getattr(self.runtime, "robot_pack_status", None) or {}
        descriptors = getattr(self.runtime, "robot_pack_capabilities", {})
        registered = set(self.runtime.action_gateway.registered_executors)
        try:
            state = self.get_robot_state(peer)
        except ControlPlaneError as exc:
            state = {}
            observation = {"state": "unavailable", "reason": exc.code}
            if pack.get("observation", {}).get("status") == "endpoint_unconfigured_or_mismatched":
                observation["reason"] = "OBSERVATION_ENDPOINT_UNCONFIGURED_OR_MISMATCHED"
        else:
            sample = state["body_state"]
            observation = {
                "state": state["mode"],
                "source": sample.get("source"),
                "timestamp": sample.get("timestamp"),
                "age_ms": state["age_ms"],
                "is_stale": state.get("is_stale"),
            }
        readiness = state.get("readiness", {}).get("capabilities", {})
        capabilities = {}
        for capability_id, descriptor in sorted(descriptors.items()):
            modes = [
                mode
                for mode in descriptor["supported_modes"]
                if f"{capability_id}:{mode}" in registered
            ]
            if not current:
                code, message = _BINDING_CHANGED
                capability_status = "disabled"
                evidence = {"status": "not_ready", "reason": code}
                descriptor = {
                    **descriptor,
                    "supported_modes": [],
                    "unavailable_modes": {
                        **descriptor.get("unavailable_modes", {}),
                        **{mode: {"code": code, "message": message} for mode in modes},
                    },
                }
                modes = []
            elif not modes:
                capability_status = "disabled"
                evidence = {
                    "status": "unknown",
                    "reason": "OBSERVATION_ONLY" if self.observe_only else "EXECUTOR_UNAVAILABLE",
                }
            elif observation["state"] != "live":
                capability_status = "enabled"
                observation_reason = observation.get("reason")
                evidence = {
                    "status": "unknown",
                    "reason": observation_reason or f"OBSERVATION_{observation['state'].upper()}",
                }
            else:
                evidence = readiness.get(capability_id) or {
                    "status": "unknown",
                    "reason": "CAPABILITY_READINESS_UNAVAILABLE",
                }
                match evidence.get("status"):
                    case "not_ready":
                        capability_status = "disabled"
                    case "degraded":
                        capability_status = "degraded"
                    case _:
                        capability_status = "enabled"
            if status in {"all", capability_status}:
                capabilities[capability_id] = {
                    **descriptor,
                    "status": capability_status,
                    "registered_modes": modes,
                    "readiness": evidence,
                }
        body = {
            "configured": bool(pack),
            "binding_current": current,
            "instance_id": pack.get("instance_id"),
            "pack_ref": pack.get("pack_ref"),
            "manifest_digest": pack.get("manifest_digest"),
            "body_snapshot_hash": pack.get("body_snapshot_hash"),
            "frames": pack.get("frames", []),
            "adapter_status": pack.get("adapter_status", "unconfigured"),
            "adapter_revision": pack.get("adapter_revision"),
            "support_tier": pack.get("support_tier"),
            "actuation": pack.get("safety", {}).get("actuation"),
        }
        if "preflight_calibration_digest" in pack:
            body["preflight_calibration_digest"] = pack["preflight_calibration_digest"]
        return {
            "schema_version": "rosclaw.capability_inventory.v1",
            "inventory_owner": "rosclawd",
            # This scope belongs to the daemon's receipt publisher, never the reader.
            "receipt_feed_scope": self._receipt_feed_scope,
            "daemon_instance_id": self._instance_id,
            "robot_id": str(getattr(getattr(self.runtime, "config", None), "robot_id", "")),
            "body": body,
            "observation": observation,
            "capabilities": capabilities,
            "usable_for_real_execution": False,
        }

    def get_runtime_status(self, peer: PeerCredentials) -> dict[str, Any]:
        # A ledger snapshot can queue behind fsync. Never hold the scheduler
        # lock while reading it, or the watchdog cannot enforce a lease expiry.
        ledger = self._read_ledger_status()
        permits = self.permits.status()
        with self._lock:
            if ledger is not None:
                ledger["write_failed"] = self._ledger_write_failed
                ledger["failure"] = self._ledger_failure
            counts = {"QUEUED": 0, "RUNNING": 0, "FINISHED": 0, "CANCELLED": 0}
            for job in self._jobs.values():
                counts[job.state] = counts.get(job.state, 0) + 1
            runtime_state = getattr(getattr(self.runtime, "state", None), "name", "UNKNOWN")
            driver_names = list(getattr(self.runtime, "driver_names", ()))
            executors = list(getattr(self.runtime.action_gateway, "registered_executors", ()))
            latched = bool(getattr(self.runtime, "emergency_stop_latched", False))
            with self._stop_lock:
                supervision = SupervisionState.ESTOPPED if latched else self._supervision_state
                requests = self._emergency_stop_requests
                in_flight = self._emergency_stop_in_flight
            return {
                **({"observe_only": self.observe_only} if self.observe_only else {}),
                "protocol_version": DAEMON_PROTOCOL_VERSION,
                "running": self._running,
                "daemon_pid": __import__("os").getpid(),
                "daemon_uid": __import__("os").geteuid(),
                "client_peer": peer.to_dict(),
                "process_separated": peer.pid != __import__("os").getpid(),
                "privilege_separated": peer.uid != __import__("os").geteuid(),
                "southbound_owner": "rosclawd",
                "daemon_instance_id": self._instance_id,
                "supervision_state": (
                    SupervisionState.STOPPING if self._stopping else supervision
                ).value,
                # E-stop retains its own state even though REAL dispatch is disarmed.
                "real_armed": (
                    self._running
                    and supervision is SupervisionState.ARMED
                    and not self._recovery_required
                    and not self._ledger_write_failed
                ),
                **(
                    {"recovery_review_id": self._review_id_locked()}
                    if self._recovery_required and peer.uid == os.geteuid()
                    else {}
                ),
                "runtime_state": runtime_state,
                "robot_id": str(getattr(getattr(self.runtime, "config", None), "robot_id", "")),
                "emergency_stop_latched": latched,
                "emergency_stop_generation": getattr(
                    self.runtime, "emergency_stop_generation", None
                ),
                "drivers": driver_names,
                "registered_executors": executors,
                "robot_pack": getattr(self.runtime, "robot_pack_status", None),
                "queue": counts,
                "receipt_mirror": {
                    "queued": len(self._mirrors),
                    "running": self._mirror_thread is not None,
                    "dropped": self._mirror_dropped,
                    "failed": self._mirror_failed,
                },
                "history": {
                    "retained": len(self._jobs),
                    "capacity": self._max_retained_actions,
                    "evicted": self._evicted_actions,
                },
                "permits": permits,
                "sessions": self.sessions.status(),
                "operator_proposals": self.operator_proposals.status(),
                "watchdog": self._watchdog.status(),
                "lease_renewals": self._lease_renewals,
                "workers": self.workers.status(),
                "ledger": ledger,
                "recovery": {
                    "required": self._recovery_required,
                    "action_ids": list(self._recovery_action_ids),
                    "real_action_ids": list(self._recovery_real_action_ids),
                },
                "hardware_actions_executed": self._hardware_actions_executed,
                "emergency_stop_requests": requests,
                "emergency_stop_in_flight": in_flight,
                "emergency_stop_notifications_dropped": getattr(
                    self.runtime, "emergency_stop_notifications_dropped", 0
                ),
                "started_at": _iso(self._started_at),
            }

    def create_session(
        self,
        *,
        session_id: str,
        actor_id: str,
        agent_framework: str,
        body_scope: list[str],
        capability_scope: list[str],
        ttl_ms: int,
        peer: PeerCredentials,
        creation_id: str | None = None,
    ) -> dict[str, Any]:
        self._require_running()
        try:
            session = self.sessions.create_session(
                session_id=session_id,
                actor_id=actor_id,
                agent_framework=agent_framework,
                body_scope=body_scope,
                capability_scope=capability_scope,
                ttl_ms=ttl_ms,
                peer=peer,
                creation_id=creation_id,
            )
        except SessionError as exc:
            self._propagate_expired_session(session_id, peer, exc)
            raise ControlPlaneError(exc.code, exc.message) from exc
        self._append_session_event("SESSION_CREATED", session)
        result: dict[str, Any] = {"session": session.to_dict()}
        if creation_id is not None:
            result["session_created_by_request"] = session.creation_id == creation_id
        return result

    def _binding_current(self) -> bool:
        """Check disk inputs outside the scheduler, watchdog and stop paths."""
        if self._check_binding is None:
            return True
        try:
            self._check_binding()
        except Exception as exc:
            logger.warning("Loaded Robot Pack check failed (%s)", type(exc).__name__)
            return False
        return True

    def _check_pack_action(
        self, action: ActionEnvelope, *, issuance_binding: bool | None = None
    ) -> None:
        pack = getattr(self.runtime, "robot_pack_status", None)
        if pack:
            blocker = pack_action_blocker(action, pack, self.runtime.robot_pack_capabilities)
            if blocker:
                raise ControlPlaneError(*blocker)
            current = self._binding_current() if issuance_binding is None else issuance_binding
            if not current:
                raise ControlPlaneError(*_BINDING_CHANGED)
        elif issuance_binding is None:
            # Standalone executors do not publish a Pack descriptor.
            return
        mode = action.execution_mode.value
        registered = getattr(self.runtime.action_gateway, "registered_executors", ())
        if f"{action.capability_id}:{mode}" not in registered:
            raise ControlPlaneError(
                "REAL_EXECUTOR_UNAVAILABLE",
                f"No daemon-side {mode} executor is registered for {action.capability_id!r}",
            )

    def _bound_real_blocker(
        self, action: ActionEnvelope, peer: PeerCredentials
    ) -> tuple[str, str] | None:
        """Check the foreground contract again after every human or worker delay.

        Run outside the scheduler lock. Never start a collector from this path.
        """
        if action.orphan_policy is not OrphanPolicy.STOP_ON_CLIENT_LOSS or (
            action.renew_interval_ms * 2 > action.lease_ttl_ms
        ):
            return "INVALID_ARGUMENT", "Foreground execution requires a supervised lease"
        if not action.verification_policy.required_evidence.meets(
            EvidenceLevel.PHYSICALLY_OBSERVED
        ):
            return "ROBOT_PACK_EVIDENCE_MISMATCH", "Physical evidence required"
        try:
            inventory = self._project_inventory("all", peer, current=True)
            if not inventory["body"]["configured"] or not re.fullmatch(
                "[0-9a-f]{64}", action.body_snapshot_hash
            ):
                return "BODY_SNAPSHOT_REQUIRED", "Configure the exact Body and Pack"
            require_ready(
                inventory["capabilities"].get(action.capability_id),
                inventory["observation"]["state"],
            )
        except PackContractError as exc:
            return exc.code, str(exc)
        except (ValueError, TypeError, AttributeError, KeyError, RecursionError):
            return "CAPABILITY_NOT_READY", "Cannot verify current capability readiness"
        watchdog = self._watchdog.status()
        if (
            peer.uid == os.geteuid()
            or self.observe_only
            or watchdog["running"] is not True
            or watchdog["healthy"] is not True
            or watchdog["failures"] != 0
        ):
            return "GUARDED_BOUNDARY_UNAVAILABLE", "Check requester isolation and watchdog health"
        return None

    def _check_review(self, proposal: OperatorProposal) -> None:
        real = proposal.bound_review and proposal.action.execution_mode is ExecutionMode.REAL
        if real:
            with self._lock:
                if self._supervision_state is not SupervisionState.ARMED:
                    raise ControlPlaneError("RUNTIME_DISARMED", "Operator preflight required")
        self._check_pack_action(proposal.action)
        if (
            proposal.action.execution_mode is ExecutionMode.REAL
            and not proposal.bound_review
            and (getattr(self.runtime, "robot_pack_status", None) or {}).get("loaded")
        ):
            raise ControlPlaneError(
                "BOUND_REVIEW_REQUIRED", "Use a generation-bound review for installed hardware"
            )
        if real:
            blocker = self._bound_real_blocker(proposal.action, proposal.origin_peer)
            if blocker:
                raise ControlPlaneError(*blocker)

    def create_operator_proposal(
        self,
        action: ActionEnvelope,
        *,
        display: dict[str, Any],
        ttl_sec: float,
        peer: PeerCredentials,
        client_reference: dict[str, str] | None = None,
        session_creation_id: str | None = None,
        expected_daemon_instance_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a daemon-owned pending proposal without accepting caller approval claims."""

        self._require_running()
        ledger = self.ledger
        if ledger is None:
            raise ControlPlaneError(
                "PROPOSAL_LEDGER_REQUIRED",
                "Operator proposals require the durable daemon ledger",
            )
        action = _validated_action(action)
        bound = expected_daemon_instance_id is not None
        if bound:
            if expected_daemon_instance_id != self._instance_id:
                raise ControlPlaneError(
                    "PROPOSAL_DAEMON_GENERATION_MISMATCH", "Inventory belongs to another daemon"
                )
            if not session_creation_id:
                raise ControlPlaneError("INVALID_ARGUMENT", "Missing Session creation ID")
        owns_session: bool | None = None
        attempt_id = session_creation_id if session_creation_id is not None else uuid.uuid4().hex

        def commit_new(proposal: OperatorProposal) -> None:
            nonlocal owns_session
            proposal.bound_review = bound
            self._check_review(proposal)
            session_ttl_ms = min(
                3_600_000,
                max(60_000, int(float(ttl_sec) * 1000) + 10_000, action.lease_ttl_ms),
            )
            session = self.sessions.create_session(
                session_id=proposal.action.session_id,
                actor_id=proposal.action.actor_id,
                agent_framework=proposal.action.agent_framework,
                body_scope=[proposal.action.body_id],
                capability_scope=[proposal.action.capability_id],
                ttl_ms=session_ttl_ms,
                peer=peer,
                creation_id=attempt_id,
                exclusive=bound,
            )
            try:
                ledger.append(
                    "SESSION_CREATED",
                    entity_kind="SESSION",
                    entity_id=session.session_id,
                    payload={"session": session.to_dict()},
                )
                ledger.append(
                    "OPERATOR_PROPOSAL_CREATED",
                    entity_kind="OPERATOR_PROPOSAL",
                    entity_id=proposal.request_id,
                    payload={
                        "proposal": proposal.operator_dict(),
                        "action": proposal.action.to_dict(),
                    },
                )
                proposal.audited_transition_count = len(proposal.transitions)
                if session.creation_id == attempt_id:
                    proposal.owned_session_creation_id = attempt_id
                owns_session = session_creation_id is not None and session.creation_id == attempt_id
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._mark_ledger_failure_locked(exc)
                if session.creation_id == attempt_id:
                    self.close_session(
                        session.session_id,
                        peer,
                        reason="proposal_write_failed",
                        creation_id=attempt_id,
                    )
                raise ControlPlaneError(
                    "LEDGER_UNAVAILABLE",
                    "rosclawd could not durably record the operator proposal",
                ) from exc

        try:
            proposal = self.operator_proposals.create(
                action,
                display=display,
                origin_peer=peer,
                daemon_instance_id=self._instance_id,
                ttl_sec=ttl_sec,
                client_reference=client_reference,
                lookup=self._lookup_operator_action,
                commit_new=commit_new,
            )
        except (OperatorProposalError, SessionError) as exc:
            if isinstance(exc, SessionError):
                self._propagate_expired_session(action.session_id, peer, exc)
            raise ControlPlaneError(exc.code, exc.message) from exc
        with self._operator_decision_lock:
            self._require_proposal_reader(proposal, peer)
            if bound and (
                not proposal.bound_review or proposal.daemon_instance_id != self._instance_id
            ):
                raise ControlPlaneError("PROPOSAL_ACTION_ID_CONFLICT", "Different review contract")
            return self._proposal_admission(proposal, bool(owns_session))

    def _proposal_admission(self, proposal: OperatorProposal, owns_session: bool) -> dict[str, Any]:
        self._refresh_pending_proposal(proposal)
        self._synchronize_operator_proposal(proposal)
        result = self._operator_submission_result(proposal)
        if proposal.state in {ProposalState.CREATED, ProposalState.PRESENTED}:
            result["decision"] = "APPROVAL_PENDING"
        result["session_created_by_request"] = owns_session
        return result

    def reconcile_operator_proposal(
        self,
        action: ActionEnvelope,
        *,
        display: dict[str, Any],
        client_reference: dict[str, str] | None,
        ttl_sec: float,
        session_creation_id: str,
        expected_daemon_instance_id: str | None = None,
        peer: PeerCredentials,
    ) -> dict[str, Any]:
        """Read a prior admission. Never create, adopt or extend a session."""
        checked = _validated_action(action)
        checked.authorization = AuthorizationContext()
        try:
            ttl = self.operator_proposals.validate_ttl(ttl_sec)
        except OperatorProposalError as exc:
            raise ControlPlaneError(exc.code, exc.message) from exc
        with self._operator_decision_lock:
            proposal = self._read_proposal(self._proposal_key(checked.action_id))
            if proposal.origin_peer.uid != peer.uid:
                raise ControlPlaneError(
                    "PROPOSAL_OWNERSHIP_MISMATCH", "Only the original requester may reconcile"
                )
            if (
                fact_json(checked.to_dict()) != fact_json(proposal.action.to_dict())
                or (
                    expected_daemon_instance_id is not None
                    and (
                        not proposal.bound_review
                        or proposal.daemon_instance_id != expected_daemon_instance_id
                    )
                )
                or fact_json(display) != fact_json(proposal.display)
                or proposal.client_reference != (client_reference or {})
                or checked.deadline_at is None
                or min(proposal.created_at + timedelta(seconds=ttl), checked.deadline_at)
                != proposal.expires_at
            ):
                raise ControlPlaneError(
                    "PROPOSAL_ACTION_ID_CONFLICT", "Proposal does not match original admission"
                )
            return self._proposal_admission(
                proposal,
                bool(session_creation_id)
                and proposal.owned_session_creation_id == session_creation_id,
            )

    def _read_proposal(self, request_id: str) -> OperatorProposal:
        try:
            return self.operator_proposals.get(request_id)
        except OperatorProposalError as exc:
            prior = self._historical_proposal(request_id, check_live=True)
            if prior is None:
                raise ControlPlaneError(exc.code, exc.message) from exc
            return prior

    def get_operator_proposal(
        self,
        request_id: str,
        peer: PeerCredentials,
    ) -> dict[str, Any]:
        """Read a proposal as its Agent owner or as the daemon/operator UID."""
        with self._operator_decision_lock:
            proposal = self._read_proposal(request_id)
            if peer.uid not in self._operator_registry.active_operator_uids():
                self._require_proposal_reader(proposal, peer)
            self._refresh_pending_proposal(proposal)
            self._synchronize_operator_proposal(proposal)
            self._check_withdrawal_record(proposal)
            return {"proposal": proposal.public_dict(), "permit_exposed": False}

    def cancel_operator_proposal(
        self,
        request_id: str,
        peer: PeerCredentials,
        *,
        expected_daemon_instance_id: str,
    ) -> dict[str, Any]:
        """Withdraw only the proposal created on this daemon generation."""

        self._require_running()
        with self._operator_decision_lock:
            try:
                proposal = self.operator_proposals.get(request_id)
            except OperatorProposalError as exc:
                raise ControlPlaneError(exc.code, exc.message) from exc
            self._require_proposal_reader(proposal, peer)
            # The request ID is derived from action_id and may recur on a fresh ledger.
            if (
                expected_daemon_instance_id != self._instance_id
                or proposal.daemon_instance_id != self._instance_id
            ):
                raise ControlPlaneError(
                    "PROPOSAL_DAEMON_GENERATION_MISMATCH", "Different approval generation"
                )
            self._refresh_pending_proposal(proposal)
            if proposal.state is ProposalState.CANCELLED:
                return self._operator_submission_result(proposal)
            if proposal.state not in {ProposalState.CREATED, ProposalState.PRESENTED}:
                raise ControlPlaneError(
                    "PROPOSAL_NOT_PENDING",
                    f"Proposal is no longer cancellable ({proposal.state.value})",
                )
            self.operator_proposals.transition(proposal, ProposalState.CANCELLED)
            try:
                self._append_operator_event("OPERATOR_PROPOSAL_CANCELLED", proposal)
            finally:
                self._release_proposal_session(proposal)
            return self._operator_submission_result(proposal)

    def list_pending_operator_proposals(self, peer: PeerCredentials) -> dict[str, Any]:
        """Return trusted broker views（P0-4.1：管理员或已登记 operator UID）。"""

        with self._operator_decision_lock:
            self._require_operator_reader(peer, "read pending operator proposals")
            proposals = []
            for proposal in self.operator_proposals.all():
                self._refresh_pending_proposal(proposal)
                if proposal.state not in {ProposalState.CREATED, ProposalState.PRESENTED}:
                    continue
                proposals.append(proposal)
                if proposal.state is ProposalState.CREATED:
                    self.operator_proposals.transition(proposal, ProposalState.PRESENTED)
                    self._append_operator_event("OPERATOR_PROPOSAL_PRESENTED", proposal)
            return {
                "schema_version": "rosclaw.operator.pending-list.v1",
                "proposals": [proposal.operator_dict() for proposal in proposals],
                "count": len(proposals),
            }

    def register_operator_enrollment(
        self,
        enrollment_id: str,
        *,
        public_key_pem: str,
        operator_uid: int,
        purpose: str = "operator-decision",
        peer: PeerCredentials,
    ) -> dict[str, Any]:
        """登记 operator Ed25519 公钥（二次复核 R2/P0-5）。

        仅 daemon 服务 UID（管理员，经 `rosclaw operatord register-daemon`）。
        **没有 bootstrap 首调窗口**——空 registry 一样只认管理员。
        registry 持久化：daemon 重启不丢、不重新开放抢注。
        """
        self._require_daemon_uid(peer, "register operator enrollments")
        normalized_id = self._identifier(enrollment_id, "enrollment_id")
        if isinstance(operator_uid, bool) or not isinstance(operator_uid, int) or operator_uid < 0:
            raise ControlPlaneError(
                "INVALID_ARGUMENT", "operator_uid must be a non-negative integer"
            )
        try:
            with self._operator_decision_lock:
                record = self._operator_registry.register(
                    normalized_id,
                    public_key_pem=public_key_pem,
                    operator_uid=operator_uid,
                    purpose=purpose,
                    audit=partial(
                        self._append_operator_enrollment_event, "OPERATOR_ENROLLMENT_REGISTERED"
                    ),
                )
        except RegistryError as exc:
            raise ControlPlaneError(exc.code, exc.message) from exc
        return {
            "schema_version": "rosclaw.operator.enrollment.v2",
            **record.public_dict(),
            "registered": True,
        }

    def revoke_operator_enrollment(
        self,
        enrollment_id: str,
        *,
        peer: PeerCredentials,
    ) -> dict[str, Any]:
        """吊销 operator enrollment（管理员）——被吊销者立即失去决定权。"""
        self._require_daemon_uid(peer, "revoke operator enrollments")
        normalized_id = self._identifier(enrollment_id, "enrollment_id")
        try:
            with self._operator_decision_lock:
                record = self._operator_registry.revoke(
                    normalized_id,
                    audit=partial(
                        self._append_operator_enrollment_event, "OPERATOR_ENROLLMENT_REVOKED"
                    ),
                )
        except RegistryError as exc:
            raise ControlPlaneError(exc.code, exc.message) from exc
        return {"schema_version": "rosclaw.operator.enrollment.v2", **record.public_dict()}

    def list_operator_enrollments(self, *, peer: PeerCredentials) -> dict[str, Any]:
        """列出 enrollments 的公开元数据（管理员；公钥指纹不含私钥材料）。"""
        self._require_daemon_uid(peer, "list operator enrollments")
        return {
            "schema_version": "rosclaw.operator.enrollment-list.v1",
            "enrollments": [r.public_dict() for r in self._operator_registry.list()],
        }

    def _append_operator_enrollment_event(self, kind: str, record: Any) -> None:
        if self.ledger is None:
            return
        try:
            self.ledger.append(
                kind,
                entity_kind="OPERATOR_ENROLLMENT",
                entity_id=record.enrollment_id,
                payload={
                    "enrollment": record.public_dict(),
                    "record_sha256": fact_digest(asdict(record)),
                },
            )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._mark_ledger_failure_locked(exc)
            raise ControlPlaneError(
                "LEDGER_UNAVAILABLE", "could not durably record enrollment change"
            ) from exc

    def daemon_identity_dict(self) -> dict[str, Any]:
        """daemon 签名公钥（公开信息，任何 peer 可读；信任锚是 socket 隔离）。"""
        return {
            "schema_version": "rosclaw.daemon.identity.v1",
            "daemon_instance_id": self._instance_id,
            "daemon_key_id": self._daemon_identity.key_id,
            "public_key_pem": self._daemon_identity.public_key_pem,
        }

    def _operator_challenge_for(self, proposal: OperatorProposal) -> DecisionChallengeV1:
        return proposal_challenge(proposal.public_dict(), proposal.challenge_nonce)

    def get_operator_challenge(
        self,
        request_id: str,
        peer: PeerCredentials,
    ) -> dict[str, Any]:
        """operatord 取一次性挑战（P0-3：nonce 与 daemon 存储同源）。"""
        with self._operator_decision_lock:
            self._require_operator_reader(peer, "read operator challenge")
            try:
                proposal = self.operator_proposals.get(request_id)
            except OperatorProposalError as exc:
                raise ControlPlaneError(exc.code, exc.message) from exc
            self._refresh_pending_proposal(proposal)
            if proposal.state not in {ProposalState.CREATED, ProposalState.PRESENTED}:
                raise ControlPlaneError(
                    "PROPOSAL_NOT_PENDING",
                    f"Proposal is no longer pending ({proposal.state.value})",
                )
            return {
                "challenge": self._operator_challenge_for(proposal).payload(),
                "action": proposal.action.detached().to_dict(),
                "proposal": proposal.public_dict(),
            }

    def _require_operator_reader(self, peer: PeerCredentials, operation: str) -> None:
        """daemon 管理员或已登记且 active 的 operator UID（P0-4.1）。"""
        if peer.uid == os.geteuid():
            return
        if peer.uid in self._operator_registry.active_operator_uids():
            return
        raise ControlPlaneError(
            "PERMISSION_DENIED",
            f"Only the rosclawd service UID or an enrolled operator may {operation}",
        )

    def decide_operator_proposal(
        self,
        request_id: str,
        *,
        decision: str,
        principal_id: str,
        channel: str,
        reason: str,
        peer: PeerCredentials,
        proof: dict[str, Any],
    ) -> dict[str, Any]:
        """Apply a trusted exact decision and submit an accepted proposal atomically.

        二次复核 R1/P0-3/P0-4/P0-6：唯一决策凭证是 Ed25519 签名的
        ``OperatorDecisionProofV1``——proof 内嵌 daemon 签发的同一个
        challenge（nonce 同源）；**没有 daemon-UID 直通**（同 UID 一样
        要 proof，消除同 UID 测试假阳性）；验证成功后的 arm/permit 走
        不暴露 socket 的内部方法。
        """
        normalized_principal = self._identifier(principal_id, "principal_id")
        normalized_channel = self._identifier(channel, "channel")
        normalized_reason = self._reason(reason, "decision reason")
        try:
            normalized_decision = OperatorDecision(str(decision).upper())
        except ValueError as exc:
            raise ControlPlaneError(
                "INVALID_OPERATOR_DECISION", "decision must be ACCEPT or DECLINE"
            ) from exc
        try:
            parsed_proof = OperatorDecisionProofV1.from_dict(proof)
            if (
                parsed_proof.to_dict() != proof
                or not parsed_proof.human_confirmation_method.strip()
            ):
                raise ValueError("noncanonical operator proof")
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ControlPlaneError(
                "INVALID_OPERATOR_PROOF", f"invalid operator proof: {exc}"
            ) from exc
        if parsed_proof.decision != normalized_decision.value:
            raise ControlPlaneError(
                "OPERATOR_PROOF_DECISION_MISMATCH",
                "proof decision does not match the requested decision",
            )
        enrollment = self._operator_registry.active(parsed_proof.enrollment_id)
        if enrollment is None:
            raise ControlPlaneError(
                "PERMISSION_DENIED",
                "unknown or revoked operator enrollment — decisions require an "
                "active enrollment registered by the daemon administrator",
            )
        # 纵深防御：proof 有效且调用方就是登记的 operator UID——其他 UID
        # 即使拿到拷贝的公开元数据也无法决定（T1 负向）。
        if peer.uid != enrollment.operator_uid:
            raise ControlPlaneError(
                "PERMISSION_DENIED",
                "caller UID does not match the enrollment's operator UID",
            )
        if not verify_b64(
            enrollment.public_key_pem,
            parsed_proof.signing_payload(),
            parsed_proof.signature_b64,
        ):
            raise ControlPlaneError(
                "PERMISSION_DENIED", "operator proof signature verification failed"
            )
        with self._operator_decision_lock:
            if self._operator_registry.active(enrollment.enrollment_id) != enrollment:
                raise ControlPlaneError("PERMISSION_DENIED", "Operator enrollment was revoked")
            try:
                proposal = self.operator_proposals.get(request_id)
            except OperatorProposalError as exc:
                raise ControlPlaneError(exc.code, exc.message) from exc
            self._refresh_pending_proposal(proposal)
            if proposal.daemon_instance_id != self._instance_id:
                raise ControlPlaneError(
                    "PROPOSAL_DAEMON_GENERATION_MISMATCH",
                    "Proposal belongs to a previous daemon generation",
                )
            if proposal.origin_peer.uid != os.geteuid() and (
                peer.uid in {proposal.origin_peer.uid, os.geteuid()}
                or normalized_principal != f"user:local:{peer.uid}"
                or (
                    proposal.action.execution_mode.value == "REAL"
                    and (
                        parsed_proof.human_confirmation_method != "tty-yn"
                        or normalized_channel != "tty"
                    )
                )
            ):
                raise ControlPlaneError(
                    "PERMISSION_DENIED", "Independent operator decision required"
                )
            expected = self._operator_challenge_for(proposal)
            if parsed_proof.challenge != expected:
                raise ControlPlaneError(
                    "OPERATOR_PROOF_CHALLENGE_MISMATCH",
                    "proof challenge fields do not match the live proposal",
                )
            if proposal.state in {
                ProposalState.SUBMITTED,
                ProposalState.TERMINAL,
                ProposalState.DECLINED,
            }:
                expected_receipt = DecisionReceiptV1.for_proof(
                    parsed_proof, normalized_principal, self._daemon_identity.key_id
                )
                if (
                    proposal.decision_channel != normalized_channel
                    or not proposal.decision_receipt
                    or expected_receipt.to_dict(include_signature=False)
                    != {k: v for k, v in proposal.decision_receipt.items() if k != "signature_b64"}
                ):
                    raise ControlPlaneError(
                        "PROPOSAL_ALREADY_DECIDED", "Use the original decision to reconcile"
                    )
                self._synchronize_operator_proposal(proposal)
                return {
                    **self._operator_submission_result(proposal),
                    "decision_receipt": dict(proposal.decision_receipt),
                }
            if proposal.state not in {ProposalState.CREATED, ProposalState.PRESENTED}:
                raise ControlPlaneError(
                    "PROPOSAL_NOT_PENDING",
                    f"Proposal is no longer pending ({proposal.state.value})",
                )
            self._require_decided_within_window(parsed_proof, proposal)
            if action_intent_hash(proposal.action) != proposal.action_intent_hash:
                self._invalidate_operator_proposal(
                    proposal,
                    code="PROPOSAL_MUTATED",
                    message="Stored action changed after proposal creation",
                )
                raise ControlPlaneError("PROPOSAL_MUTATED", "Stored proposal action changed")

            # An unrecordable or replayed nonce must never reach arm or permit issuance.
            try:
                self._operator_registry.burn_nonce(proposal.challenge_nonce)
            except RegistryError as exc:
                self._invalidate_operator_proposal(proposal, code=exc.code, message=exc.message)
                raise ControlPlaneError(exc.code, exc.message) from exc

            if normalized_decision is OperatorDecision.DECLINE:
                self.operator_proposals.transition(
                    proposal,
                    ProposalState.DECLINED,
                    operator_principal=normalized_principal,
                    decision_channel=normalized_channel,
                    decision_reason=normalized_reason,
                )
                self._append_operator_event("OPERATOR_PROPOSAL_DECLINED", proposal)
                receipt = self._finalize_decision(proposal, parsed_proof, normalized_principal)
                self._release_proposal_session(proposal)
                result = self._operator_submission_result(proposal)
                result["decision_receipt"] = receipt.to_dict()
                return result

            try:
                self.sessions.require_action(proposal.action, proposal.origin_peer)
            except SessionError as exc:
                self._propagate_expired_session(
                    proposal.action.session_id, proposal.origin_peer, exc
                )
                self._invalidate_operator_proposal(
                    proposal,
                    code=exc.code,
                    message=exc.message,
                )
                raise ControlPlaneError(exc.code, exc.message) from exc

            armed_by_decision = False
            try:
                self._check_review(proposal)
                self.operator_proposals.transition(
                    proposal,
                    ProposalState.ACCEPTED,
                    operator_principal=normalized_principal,
                    decision_channel=normalized_channel,
                    decision_reason=normalized_reason,
                )
                self._append_operator_event("OPERATOR_PROPOSAL_ACCEPTED", proposal)
                with self._lock:
                    armed = self._supervision_state is SupervisionState.ARMED
                if not armed and proposal.action.execution_mode is ExecutionMode.REAL:
                    if proposal.bound_review:
                        raise ControlPlaneError("RUNTIME_DISARMED", "Operator preflight required")
                    # P0-4：内部 arm——外部 peer 不再冒充 daemon。
                    self._arm_after_operator_decision(
                        f"Operator accepted proposal {proposal.request_id}"
                    )
                    armed_by_decision = True
                issued = self._issue_permit_after_operator_decision(
                    proposal.action,
                    principal_id=normalized_principal,
                    target_peer_uid=proposal.origin_peer.uid,
                    authorization_expires_at=proposal.expires_at,
                    reason=normalized_reason,
                    approval_context={
                        "proposal_request_id": proposal.request_id,
                        "action_intent_hash": proposal.action_intent_hash,
                        "decision_channel": normalized_channel,
                        "operator_principal": normalized_principal,
                        "operator_enrollment_id": parsed_proof.enrollment_id,
                        "human_confirmation_method": parsed_proof.human_confirmation_method,
                        "decided_at": proposal.public_dict()["decided_at"],
                    },
                )
                self.operator_proposals.transition(proposal, ProposalState.PERMIT_ISSUED)
                self._append_operator_event(
                    "OPERATOR_PROPOSAL_PERMIT_ISSUED",
                    proposal,
                    extra={"permit_id": issued["permit"]["permit_id"]},
                )
                authorized = issued.get("authorized_action")
                if not isinstance(authorized, dict):
                    raise ControlPlaneError(
                        "PERMIT_INJECTION_FAILED", "rosclawd produced no authorized action"
                    )
                ticket = self.request_action(
                    ActionEnvelope.from_dict(authorized),
                    proposal.origin_peer,
                    authorization_expires_at=proposal.expires_at,
                    proposal=proposal,
                )
                proposal.action_ref = ticket.get("action_ref")
                self.operator_proposals.transition(proposal, ProposalState.SUBMITTED)
                self._append_operator_event(
                    "OPERATOR_PROPOSAL_SUBMITTED",
                    proposal,
                    extra={"action_id": proposal.action.action_id},
                )
            except Exception as exc:
                dispatch_may_have_started = proposal.state is ProposalState.SUBMITTED
                with contextlib.suppress(Exception):
                    self.permits.revoke_session(
                        proposal.action.session_id,
                        reason="operator_proposal_submission_failed",
                    )
                with contextlib.suppress(Exception):
                    self._invalidate_operator_proposal(
                        proposal,
                        code=str(getattr(exc, "code", "PROPOSAL_SUBMISSION_FAILED")),
                        message=str(getattr(exc, "message", exc)),
                    )
                if armed_by_decision or (
                    dispatch_may_have_started
                    and proposal.action.execution_mode is ExecutionMode.REAL
                ):
                    with contextlib.suppress(Exception):
                        self._disarm_after_operator_rollback(
                            f"Rollback after proposal {proposal.request_id} failed"
                        )
                if isinstance(exc, ControlPlaneError):
                    raise
                raise ControlPlaneError(
                    "PROPOSAL_SUBMISSION_FAILED",
                    "Accepted proposal could not be submitted",
                ) from exc
            receipt = self._finalize_decision(proposal, parsed_proof, normalized_principal)
            result = self._operator_submission_result(proposal)
            result["action"] = ticket
            result["decision_receipt"] = receipt.to_dict()
            return result

    def _require_decided_within_window(
        self, proof: OperatorDecisionProofV1, proposal: OperatorProposal
    ) -> None:
        """Check local operator time only on first admission. Late receipts remain historical."""
        try:
            decided = datetime.fromisoformat(proof.decided_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ControlPlaneError(
                "INVALID_OPERATOR_PROOF", f"decided_at is not ISO-8601: {exc}"
            ) from exc
        if decided.tzinfo is None or decided < proposal.created_at or decided > datetime.now(UTC):
            raise ControlPlaneError(
                "INVALID_OPERATOR_PROOF", "decided_at outside the live challenge"
            )
        if decided >= proposal.expires_at or datetime.now(UTC) >= proposal.expires_at:
            raise ControlPlaneError(
                "PROPOSAL_EXPIRED", "decision was made after the proposal expired"
            )

    def _finalize_decision(
        self,
        proposal: OperatorProposal,
        proof: OperatorDecisionProofV1,
        principal: str,
    ) -> DecisionReceiptV1:
        receipt = DecisionReceiptV1.for_proof(proof, principal, self._daemon_identity.key_id).sign(
            self._daemon_identity.private_key
        )
        self._append_operator_event(
            "OPERATOR_DECISION_RECEIPT_ISSUED",
            proposal,
            extra={
                "receipt_id": receipt.receipt_id,
                "decision": proof.decision,
                "decision_receipt": receipt.to_dict(),
            },
        )
        proposal.decision_receipt = receipt.to_dict()
        return receipt

    def heartbeat_session(self, session_id: str, peer: PeerCredentials) -> dict[str, Any]:
        self._require_running()
        try:
            session = self.sessions.heartbeat(session_id, peer)
        except SessionError as exc:
            self._propagate_expired_session(session_id, peer, exc)
            raise ControlPlaneError(exc.code, exc.message) from exc
        return {"session": session.to_dict()}

    def close_session(
        self,
        session_id: str,
        peer: PeerCredentials,
        *,
        reason: str = "client_closed",
        creation_id: str | None = None,
    ) -> dict[str, Any]:
        self._require_running()
        try:
            session, closed = self.sessions.close_once(
                session_id, peer, reason=reason, creation_id=creation_id
            )
        except SessionError as exc:
            raise ControlPlaneError(exc.code, exc.message) from exc
        if closed:
            self._handle_lost_session(session)
        return {"session": session.to_dict()}

    def get_session(self, session_id: str, peer: PeerCredentials) -> dict[str, Any]:
        try:
            session = self.sessions.get_session(session_id, peer)
        except SessionError as exc:
            raise ControlPlaneError(exc.code, exc.message) from exc
        return {"session": session.to_dict()}

    def renew_action_lease(
        self,
        action_id: str,
        session_id: str,
        peer: PeerCredentials,
        *,
        expected_action_ref: str | None = None,
    ) -> dict[str, Any]:
        self._require_running()
        session_peer = peer
        try:
            with self._locked_job(action_id) as job:
                if job is None:
                    raise ControlPlaneError("ACTION_NOT_FOUND", f"No action {action_id!r} exists")
                self._require_job_owner(job, peer)
                if job.action.session_id != session_id:
                    raise ControlPlaneError(
                        "ACTION_SESSION_MISMATCH",
                        "Action lease belongs to a different Agent Session",
                    )
                job.check_ref(expected_action_ref)
                self._check_renewal_locked(job, utc_now(), time.monotonic())
                session_peer = job.peer if peer.uid == os.geteuid() else peer
                # Sample after acquiring both locks. Closing a session and expiry
                # cannot race this transition. Never wait for disk on a heartbeat.
                with self.sessions.guard_action(job.action, session_peer):
                    now = utc_now()
                    monotonic_now = time.monotonic()
                    self._check_renewal_locked(job, now, monotonic_now)
                    self.sessions.heartbeat(session_id, session_peer)
                    job.last_lease_renewed_at = now
                    job.lease_expires_at = now + timedelta(milliseconds=job.action.lease_ttl_ms)
                    job.lease_expires_monotonic = monotonic_now + job.action.lease_ttl_ms / 1000.0
                    job.renewal_count += 1
                    self._lease_renewals += 1
                    lease = job.to_dict()["action_lease"]
        except SessionError as exc:
            self._propagate_expired_session(session_id, session_peer, exc)
            raise ControlPlaneError(exc.code, exc.message) from exc
        return {"action_id": action_id, "session_id": session_id, "action_lease": lease}

    def _check_renewal_locked(self, job: _ActionJob, now: datetime, monotonic_now: float) -> None:
        if (
            job.committing
            or job.state not in {"QUEUED", "RUNNING"}
            or job.terminal_override is not None
        ):
            raise ControlPlaneError("ACTION_NOT_ACTIVE", "Action lease is no longer active")
        if job.cancel_requested:
            raise ControlPlaneError(
                "ACTION_CANCEL_PENDING", "Cancellation awaits a terminal receipt"
            )
        if (
            not self._running
            or job.finishing
            or (job.permit_revoked is not None and job.permit_revoked.is_set())
            or (
                job.action.execution_mode is ExecutionMode.REAL
                and (
                    self._supervision_state is not SupervisionState.ARMED
                    or getattr(self.runtime, "emergency_stop_latched", False)
                )
            )
        ):
            raise ControlPlaneError("ACTION_NOT_ACTIVE", "Action is stopping")
        if self._ledger_write_failed:
            raise ControlPlaneError("LEDGER_UNAVAILABLE", "Ledger failure prevents renewal")
        if job.deadline_passed(now, monotonic_now):
            raise ControlPlaneError("ACTION_DEADLINE_EXPIRED", "Action deadline has passed")
        if monotonic_now >= job.lease_expires_monotonic:
            raise ControlPlaneError("ACTION_LEASE_EXPIRED", "Action lease has expired")

    def _propagate_expired_session(
        self, session_id: str, peer: PeerCredentials, error: SessionError
    ) -> None:
        # Only the operation that transitions ACTIVE to LOST reports expiry.
        # The watchdog cannot rediscover that transition on a later tick.
        if error.code == "SESSION_EXPIRED":
            with contextlib.suppress(SessionError):
                expired = self.sessions.get_session(session_id, peer)
                self._handle_lost_session(expired)

    def arm_runtime(self, reason: str, peer: PeerCredentials) -> dict[str, Any]:
        self._require_daemon_uid(peer, "arm rosclawd")
        return self._arm_core(reason, peer)

    def _arm_after_operator_decision(self, reason: str) -> dict[str, Any]:
        """P0-4：operator 决定后的内部 arm——proof 已在 decide 路径验证；
        本方法不注册到 socket dispatch，外部 peer 无法冒充 daemon 调用。"""
        daemon_self = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
        return self._arm_core(reason, daemon_self)

    def _arm_core(self, reason: str, peer: PeerCredentials) -> dict[str, Any]:
        self.require_control()
        normalized = self._reason(reason, "arm reason")
        with self._lock:
            if self._recovery_required:
                raise ControlPlaneError(
                    "RECOVERY_REVIEW_REQUIRED",
                    "Interrupted REAL work must be reviewed before arming",
                )
            if not self._running:
                raise ControlPlaneError("DAEMON_STOPPING", "rosclawd is not running")
            latched = bool(getattr(self.runtime, "emergency_stop_latched", False))
            with self._stop_lock:
                if latched or self._supervision_state is SupervisionState.ESTOPPED:
                    raise ControlPlaneError(
                        "EMERGENCY_STOP_LATCHED",
                        "Restart rosclawd and complete preflight before re-arming",
                    )
                self._supervision_state = SupervisionState.ARMED
        self._append_supervision_event("RUNTIME_ARMED", normalized, peer)
        return {
            "supervision_state": self._supervision_state.value,
            "reason": normalized,
            "daemon_instance_id": self._instance_id,
        }

    def issue_execution_permit(
        self,
        action: ActionEnvelope,
        *,
        principal_id: str,
        target_peer_uid: int,
        expires_in_sec: float,
        reason: str,
        peer: PeerCredentials,
        approval_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Issue one audited, exact-action REAL permit as the daemon service UID."""

        self._require_daemon_uid(peer, "issue REAL execution permits")
        return self._issue_permit_core(
            action,
            principal_id=principal_id,
            target_peer_uid=target_peer_uid,
            expires_in_sec=expires_in_sec,
            reason=reason,
            operator_peer=peer,
            approval_context=approval_context,
        )

    def _issue_permit_after_operator_decision(
        self,
        action: ActionEnvelope,
        *,
        principal_id: str,
        target_peer_uid: int,
        authorization_expires_at: datetime,
        reason: str,
        approval_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """P0-4：operator 决定后的内部 permit——proof 已在 decide 路径验证；
        本方法不注册到 socket dispatch，外部 peer 无法冒充 daemon 调用。"""
        daemon_self = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
        context = dict(approval_context or {})
        context["via"] = "operator_decision"
        return self._issue_permit_core(
            action,
            principal_id=principal_id,
            target_peer_uid=target_peer_uid,
            expires_in_sec=60.0,
            reason=reason,
            operator_peer=daemon_self,
            approval_context=context,
            authorization_expires_at=authorization_expires_at,
        )

    def _permits_allowed_locked(self, *, reviewed_shadow: bool) -> bool:
        return self._supervision_state is SupervisionState.ARMED or (
            reviewed_shadow and self._supervision_state is SupervisionState.DISARMED
        )

    def _issue_permit_core(
        self,
        action: ActionEnvelope,
        *,
        principal_id: str,
        target_peer_uid: int,
        expires_in_sec: float,
        reason: str,
        operator_peer: PeerCredentials,
        approval_context: dict[str, Any] | None = None,
        authorization_expires_at: datetime | None = None,
    ) -> dict[str, Any]:
        self.require_control()
        self._require_running()
        normalized_reason = self._reason(reason, "permit reason")
        normalized_principal = self._identifier(principal_id, "principal_id")
        if isinstance(target_peer_uid, bool) or not isinstance(target_peer_uid, int):
            raise ControlPlaneError("INVALID_ARGUMENT", "target_peer_uid must be an integer")
        if target_peer_uid < 0:
            raise ControlPlaneError(
                "INVALID_ARGUMENT",
                "target_peer_uid must be non-negative",
            )
        if isinstance(expires_in_sec, bool) or not isinstance(expires_in_sec, (int, float)):
            raise ControlPlaneError(
                "INVALID_ARGUMENT",
                "expires_in_sec must be numeric",
            )
        permit_ttl = float(expires_in_sec)
        if (
            not isfinite(permit_ttl)
            or not MIN_OPERATOR_PERMIT_TTL_SEC <= permit_ttl <= MAX_OPERATOR_PERMIT_TTL_SEC
        ):
            raise ControlPlaneError(
                "INVALID_ARGUMENT",
                (
                    "expires_in_sec must be finite and between "
                    f"{MIN_OPERATOR_PERMIT_TTL_SEC:g} and "
                    f"{MAX_OPERATOR_PERMIT_TTL_SEC:g} seconds"
                ),
            )
        action = _validated_action(action)
        if action.execution_mode not in {ExecutionMode.REAL, ExecutionMode.SHADOW}:
            raise ControlPlaneError(
                "PERMIT_REAL_ACTION_REQUIRED",
                "Operator permits may be issued only for explicit REAL or SHADOW actions "
                "(FTC-100: SHADOW exercises the permission chain with actuation blocked)",
            )
        if not action.body_snapshot_hash.strip():
            raise ControlPlaneError(
                "INVALID_ACTION",
                "REAL permit proposals require a non-empty body_snapshot_hash",
            )
        if self.ledger is None:
            raise ControlPlaneError(
                "PERMIT_LEDGER_REQUIRED",
                "Official operator permit issuance requires the durable daemon ledger",
            )

        target_peer = PeerCredentials(pid=0, uid=target_peer_uid, gid=0)
        current = self._binding_current()
        try:
            session = self.sessions.require_action(action, target_peer)
        except SessionError as exc:
            self._propagate_expired_session(action.session_id, target_peer, exc)
            raise ControlPlaneError(exc.code, exc.message) from exc

        # Keep supervision errors ahead of capability diagnostics, without
        # holding the scheduler lock while validating the Pack or intent.
        contract_error: ControlPlaneError | None = None
        try:
            self._check_pack_action(action, issuance_binding=current)
        except ControlPlaneError as exc:
            contract_error = exc
        try:
            intent_hash = action_intent_hash(action)
        except (ValueError, TypeError, RecursionError) as exc:
            raise ControlPlaneError("INVALID_ACTION", "Cannot bind physical intent") from exc
        with self._lock:
            # Slow contract checks and lock contention must not extend approval.
            # A read-only expiry check leaves lost-session handling to the watchdog.
            if session.state is not SessionState.ACTIVE:
                raise ControlPlaneError("SESSION_NOT_ACTIVE", "Agent Session is not active")
            if time.monotonic() >= session.expires_monotonic:
                raise ControlPlaneError("SESSION_EXPIRED", "Agent Session heartbeat expired")
            now = utc_now()
            deadline = action.deadline_at
            if deadline is None or now >= deadline:
                raise ControlPlaneError(
                    "ACTION_DEADLINE_EXPIRED",
                    "Action deadline expired before operator permit issuance",
                )
            expires_at = min(now + timedelta(seconds=permit_ttl), deadline)
            if authorization_expires_at is not None:
                if now >= authorization_expires_at:
                    raise ControlPlaneError("PROPOSAL_EXPIRED", "Operator proposal has expired")
                expires_at = min(expires_at, authorization_expires_at)
            # A reviewed SHADOW rehearsal exercises the exact permit path,
            # including consumption. It never arms the physical runtime.
            rehearsal = (
                action.execution_mode is ExecutionMode.SHADOW
                and authorization_expires_at is not None
            )
            if rehearsal and self._supervision_state is SupervisionState.ESTOPPED:
                raise ControlPlaneError("EMERGENCY_STOP_LATCHED", "Stop review required")
            if not self._permits_allowed_locked(reviewed_shadow=rehearsal):
                raise ControlPlaneError(
                    "RUNTIME_DISARMED",
                    "rosclawd must be armed before an operator can issue a REAL permit",
                )
            if self._recovery_required:
                raise ControlPlaneError(
                    "RECOVERY_REVIEW_REQUIRED",
                    "Interrupted REAL work must be reviewed before permit issuance",
                )
            if self._ledger_write_failed:
                raise ControlPlaneError(
                    "LEDGER_UNAVAILABLE",
                    "rosclawd durable ledger failed; no REAL permit can be issued",
                )
            if bool(getattr(self.runtime, "emergency_stop_latched", False)):
                raise ControlPlaneError(
                    "EMERGENCY_STOP_LATCHED",
                    "Restart rosclawd and complete preflight before permit issuance",
                )
            if contract_error is not None:
                raise contract_error
            issued_at = _iso(now)
            permit = ExecutionPermit(
                permit_id=f"permit_{uuid.uuid4().hex}",
                principal_id=normalized_principal,
                peer_uid=target_peer_uid,
                body_id=action.body_id,
                body_snapshot_hash=action.body_snapshot_hash,
                capabilities=(action.capability_id,),
                action_intent_hash=intent_hash,
                expires_at=expires_at,
                max_uses=1,
                session_id=action.session_id,
                authorization_provenance=dict(approval_context or {}),
            )
            approval = {
                "schema_version": "rosclaw.daemon.operator_approval.v1",
                "reason": normalized_reason,
                "operator_peer": operator_peer.to_dict(),
                "target_peer_uid": target_peer_uid,
                "daemon_instance_id": self._instance_id,
                "issued_at": issued_at,
            }
            if approval_context:
                approval["provenance"] = dict(approval_context)

        def check_current() -> None:
            # Permit lock -> scheduler, never the reverse. No I/O under both.
            with self._lock:
                self._require_running()
                if self._ledger_write_failed:
                    raise ControlPlaneError(
                        "LEDGER_UNAVAILABLE", "Cannot issue permits after a ledger failure"
                    )
                if self._recovery_required:
                    raise ControlPlaneError("RECOVERY_REVIEW_REQUIRED", "Review interrupted work")
                if self._supervision_state is SupervisionState.ESTOPPED or getattr(
                    self.runtime, "emergency_stop_latched", False
                ):
                    raise ControlPlaneError("EMERGENCY_STOP_LATCHED", "Stop review required")
                if not self._permits_allowed_locked(reviewed_shadow=rehearsal):
                    raise ControlPlaneError(
                        "RUNTIME_DISARMED", "Runtime disarmed during permit issuance"
                    )
                if session.state is not SessionState.ACTIVE:
                    raise ControlPlaneError(
                        "SESSION_NOT_ACTIVE", "Agent Session ended during issuance"
                    )
                if time.monotonic() >= session.expires_monotonic:
                    raise ControlPlaneError(
                        "SESSION_EXPIRED", "Agent Session expired during issuance"
                    )
                if utc_now() >= expires_at:
                    raise ControlPlaneError("PERMIT_EXPIRED", "Permit expired during issuance")

        try:
            self.permits.register(permit, audit_context=approval, check_current=check_current)
        except ControlPlaneError:
            raise
        except Exception as exc:
            with self._lock:
                self._mark_ledger_failure_locked(exc)
            raise ControlPlaneError(
                "LEDGER_UNAVAILABLE",
                "rosclawd could not durably record the operator permit",
            ) from exc

        authorized_action = action.to_dict()
        authorized_action["authorization"] = AuthorizationContext(
            principal_id=normalized_principal,
            approved=True,
            approval_id=permit.permit_id,
            scopes=[action.capability_id],
        ).to_dict()
        return {
            "permit": permit.to_dict(),
            "authorized_action": authorized_action,
            "operator_approval": approval,
            "session": session.to_dict(),
        }

    def _proposal_key(self, action_id: str) -> str:
        return self._legacy_proposal_ids.get(action_id) or proposal_id(action_id)

    def _lookup_operator_action(self, action_id: str) -> OperatorProposal | None:
        """Called with the ID reserved, before session creation and outside the store lock."""
        prior = self._historical_proposal(self._proposal_key(action_id))
        if prior is not None:
            return prior
        with self._admission_lock:
            with self._lock:
                in_use = action_id in self._legacy_proposal_ids or action_id in self._jobs
            if (
                in_use
                or self._load_persisted_job(action_id) is not None
                or self.runtime.action_gateway.has_receipt(action_id)
            ):
                raise ControlPlaneError(
                    "PROPOSAL_ACTION_ID_CONFLICT", "Action ID is already in use"
                )
        if self.operator_proposals.under_pressure():
            with self._operator_decision_lock:
                for proposal in self.operator_proposals.all():
                    self._refresh_pending_proposal(proposal)
                    self._synchronize_operator_proposal(proposal)
        return None

    def _historical_proposal(
        self, request_id: str, *, check_live: bool = False
    ) -> OperatorProposal | None:
        if self.ledger is None:
            return None
        try:
            events = self.ledger.events(entity_kind="OPERATOR_PROPOSAL", entity_id=request_id)
            if check_live:
                # A proposal may become visible between the first cache miss
                # and the indexed read. Never parse a partially published record.
                if self.operator_proposals.creating(request_id):
                    raise ControlPlaneError("PROPOSAL_CREATION_PENDING", "Admission is pending")
                with contextlib.suppress(OperatorProposalError):
                    return self.operator_proposals.get(request_id)
            if not events:
                return None
            proposal, permit_id = read_history(events, self._daemon_identity.public_key_pem)
            if permit_id is not None:
                self._reconcile_historical_submission(proposal, permit_id)
            elif proposal.state in {ProposalState.SUBMITTED, ProposalState.TERMINAL}:
                raise LedgerIntegrityError("Missing approval binding")
            proposal.audited_transition_count = len(proposal.transitions)
            return proposal
        except ControlPlaneError:
            raise
        except Exception as exc:
            with self._lock:
                self._mark_ledger_failure_locked(exc)
            raise ControlPlaneError("LEDGER_UNAVAILABLE", "Cannot verify operator history") from exc

    def _reconcile_historical_submission(self, proposal: OperatorProposal, permit_id: str) -> None:
        # ACTION_SUBMITTED is durable before OPERATOR_PROPOSAL_SUBMITTED. A crash
        # between them cannot turn a possibly executed action into a fresh grant.
        action_id = proposal.action.action_id
        with self._locked_job(action_id) as job:
            if job is None:
                if proposal.state is ProposalState.INVALIDATED:
                    return
                raise LedgerIntegrityError("Missing approved action")
            if (
                job.peer.uid != proposal.origin_peer.uid
                or job.intent_hash != proposal.action_intent_hash
                or job.action.authorization.approval_id != permit_id
                or job.action.authorization.principal_id != proposal.operator_principal
                or not job.action.authorization.approved
                or {**job.action.to_dict(), "authorization": {}}
                != {**proposal.action.to_dict(), "authorization": {}}
            ):
                raise LedgerIntegrityError("Inconsistent approved action")
            # Restore only the reference from the verified ACTION_SUBMITTED record.
            proposal.action_ref = job.action_ref
            if job.finished_at is not None and proposal.state is not ProposalState.TERMINAL:
                proposal.state = ProposalState.TERMINAL
                proposal.transitions.append(
                    {"state": proposal.state.value, "at": _iso(job.finished_at)}
                )
            elif job.finished_at is None:
                raise LedgerIntegrityError("Incomplete daemon action recovery")

    def _synchronize_operator_proposal(self, proposal: OperatorProposal) -> None:
        if proposal.state is not ProposalState.SUBMITTED:
            return
        try:
            status = self.get_action_status(proposal.action.action_id, proposal.origin_peer)
        except ControlPlaneError:
            return
        if status.get("state") not in {"FINISHED", "CANCELLED"}:
            return
        self.operator_proposals.transition(proposal, ProposalState.TERMINAL)
        self._append_operator_event(
            "OPERATOR_PROPOSAL_TERMINAL",
            proposal,
            extra={
                "action_id": proposal.action.action_id,
                "action_state": status.get("state"),
                "final_state": status.get("final_state"),
            },
        )

    @staticmethod
    def _check_withdrawal_record(proposal: OperatorProposal) -> None:
        if proposal.state is ProposalState.CANCELLED and proposal.audited_transition_count < len(
            proposal.transitions
        ):
            # Never turn an in-memory fence into a durable acknowledgement on retry.
            raise ControlPlaneError("LEDGER_UNAVAILABLE", "Withdrawal could not be recorded")

    def _operator_submission_result(self, proposal: OperatorProposal) -> dict[str, Any]:
        self._check_withdrawal_record(proposal)
        result: dict[str, Any] = {
            "proposal": proposal.public_dict(),
            "decision": proposal.state.value,
            "command_dispatched": proposal.state
            in {
                ProposalState.SUBMITTED,
                ProposalState.TERMINAL,
            },
            "permit_injected": proposal.state
            in {
                ProposalState.PERMIT_ISSUED,
                ProposalState.SUBMITTED,
                ProposalState.TERMINAL,
            },
            "permit_exposed": False,
        }
        if proposal.state in {ProposalState.SUBMITTED, ProposalState.TERMINAL}:
            with contextlib.suppress(ControlPlaneError):
                result["action"] = self.get_action_status(
                    proposal.action.action_id,
                    proposal.origin_peer,
                )
        return result

    def _invalidate_operator_proposal(
        self,
        proposal: OperatorProposal,
        *,
        code: str,
        message: str,
    ) -> None:
        self.operator_proposals.transition(
            proposal,
            ProposalState.INVALIDATED,
            failure_code=code,
            failure_message=message[:1024],
        )
        self._append_operator_event("OPERATOR_PROPOSAL_INVALIDATED", proposal)

    def _append_operator_event(
        self,
        event_type: str,
        proposal: OperatorProposal,
        *,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if self.ledger is None:
            raise ControlPlaneError(
                "PROPOSAL_LEDGER_REQUIRED",
                "Operator proposal transitions require the durable daemon ledger",
            )
        payload = {
            "request_id": proposal.request_id,
            "action_id": proposal.action.action_id,
            "action_intent_hash": proposal.action_intent_hash,
            "state": proposal.state.value,
            "operator_principal": proposal.operator_principal,
            "decision_channel": proposal.decision_channel,
            "decision_reason": proposal.decision_reason,
            "decided_at": proposal.public_dict()["decided_at"],
            "daemon_instance_id": proposal.daemon_instance_id,
            "transition_at": proposal.transitions[-1]["at"],
            "failure_code": proposal.failure_code,
            "failure_message": proposal.failure_message,
        }
        if extra:
            payload.update(extra)
        try:
            self.ledger.append(
                event_type,
                entity_kind="OPERATOR_PROPOSAL",
                entity_id=proposal.request_id,
                payload=payload,
            )
            proposal.audited_transition_count = len(proposal.transitions)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._mark_ledger_failure_locked(exc)
            raise ControlPlaneError(
                "LEDGER_UNAVAILABLE",
                "rosclawd could not durably record the operator proposal transition",
            ) from exc

    def _refresh_pending_proposal(self, proposal: OperatorProposal) -> None:
        if proposal.state in {ProposalState.CREATED, ProposalState.PRESENTED}:
            try:
                self.sessions.require_action(proposal.action, proposal.origin_peer)
            except SessionError as exc:
                self._propagate_expired_session(
                    proposal.action.session_id, proposal.origin_peer, exc
                )
                self._invalidate_operator_proposal(proposal, code=exc.code, message=exc.message)
        if proposal.state is ProposalState.EXPIRED and proposal.audited_transition_count < len(
            proposal.transitions
        ):
            self._append_operator_event("OPERATOR_PROPOSAL_EXPIRED", proposal)
            self._release_proposal_session(proposal)

    def _release_proposal_session(self, proposal: OperatorProposal) -> None:
        if proposal.owned_session_creation_id is not None:
            self.close_session(
                proposal.action.session_id,
                proposal.origin_peer,
                reason=f"operator_proposal_{proposal.state.value.lower()}",
                creation_id=proposal.owned_session_creation_id,
            )

    def _invalidate_previous_generation_operator_proposals(self) -> None:
        """Durably close pending consent from every earlier daemon generation."""

        assert self.ledger is not None
        pending: dict[str, dict[str, Any]] = {}
        invalidatable = {
            ProposalState.CREATED.value,
            ProposalState.PRESENTED.value,
            ProposalState.ACCEPTED.value,
            ProposalState.PERMIT_ISSUED.value,
        }
        for event in self.ledger.recovery_events("OPERATOR_PROPOSAL"):
            if event.event_type == "OPERATOR_PROPOSAL_CREATED":
                action_id = event.payload["action"]["action_id"]
                # Earlier releases assigned random IDs. Retain only this legacy
                # map and reject duplicate historical keys as ambiguous.
                if event.entity_id != proposal_id(action_id):
                    self._legacy_proposal_ids[action_id] = (
                        "" if action_id in self._legacy_proposal_ids else event.entity_id
                    )
            state = event.payload.get("state")
            if not isinstance(state, str):
                raw_proposal = event.payload.get("proposal")
                state = raw_proposal.get("state") if isinstance(raw_proposal, dict) else None
            if isinstance(state, str):
                if state in invalidatable:
                    pending[event.entity_id] = event.payload
                else:
                    pending.pop(event.entity_id, None)
        for request_id, payload in pending.items():
            self.ledger.append(
                "OPERATOR_PROPOSAL_INVALIDATED",
                entity_kind="OPERATOR_PROPOSAL",
                entity_id=request_id,
                payload={
                    "request_id": request_id,
                    "action_id": payload.get("action_id")
                    or (
                        payload.get("proposal", {}).get("action_id")
                        if isinstance(payload.get("proposal"), dict)
                        else None
                    ),
                    "state": ProposalState.INVALIDATED.value,
                    "failure_code": "PROPOSAL_DAEMON_RESTARTED",
                    "failure_message": (
                        "Pending operator decision was invalidated by daemon generation change"
                    ),
                    "daemon_instance_id": self._instance_id,
                },
            )

    @staticmethod
    def _require_proposal_reader(
        proposal: OperatorProposal,
        peer: PeerCredentials,
    ) -> None:
        if peer.uid in {proposal.origin_peer.uid, os.geteuid()}:
            return
        raise ControlPlaneError(
            "PROPOSAL_OWNERSHIP_MISMATCH",
            "Authenticated Unix peer does not own this operator proposal",
        )

    def disarm_runtime(self, reason: str, peer: PeerCredentials) -> dict[str, Any]:
        self._require_daemon_uid(peer, "disarm rosclawd")
        return self._disarm_core(reason, peer)

    def _disarm_after_operator_rollback(self, reason: str) -> dict[str, Any]:
        """P0-4：proposal 提交失败回滚时的内部 disarm（不经 socket）。"""
        daemon_self = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
        return self._disarm_core(reason, daemon_self)

    def _disarm_core(self, reason: str, peer: PeerCredentials) -> dict[str, Any]:
        normalized = self._reason(reason, "disarm reason")
        stop_receipt = self._request_safety_stop(f"runtime disarmed: {normalized}")
        self._append_supervision_event("RUNTIME_DISARMED", normalized, peer)
        return {
            "supervision_state": self._supervision_state.value,
            "reason": normalized,
            "stop_receipt": stop_receipt,
        }

    def get_worker_status(
        self,
        peer: PeerCredentials,
        *,
        worker_id: str | None = None,
    ) -> dict[str, Any]:
        self._require_running()
        try:
            if worker_id is None:
                return self.workers.status()
            return {"worker": self.workers.get_status(worker_id)}
        except WorkerError as exc:
            raise ControlPlaneError(exc.code, exc.message) from exc

    def control_worker(
        self,
        operation: str,
        worker_id: str,
        peer: PeerCredentials,
    ) -> dict[str, Any]:
        self.require_control()
        self._require_daemon_uid(peer, f"{operation} Adapter workers")
        self._require_running()
        try:
            if operation == "start":
                status = self.workers.start_worker(worker_id)
            elif operation == "stop":
                status = self.workers.stop_worker(worker_id)
            elif operation == "restart":
                status = self.workers.restart_worker(worker_id)
            else:
                raise ControlPlaneError(
                    "INVALID_WORKER_OPERATION",
                    f"Unsupported worker operation {operation!r}",
                )
        except WorkerError as exc:
            raise ControlPlaneError(exc.code, exc.message) from exc
        return {"worker": status}

    @contextlib.contextmanager
    def _admission(self, action: ActionEnvelope, peer: PeerCredentials) -> Iterator[None]:
        try:
            with self._admission_lock:
                try:
                    yield
                finally:
                    with self._lock:
                        self._submitting = None
        except SessionError as exc:
            self._propagate_expired_session(action.session_id, peer, exc)
            raise ControlPlaneError(exc.code, exc.message) from exc

    def _reserved_for_operator(self, action_id: str) -> bool:
        if self.operator_proposals.reserved(action_id) or action_id in self._legacy_proposal_ids:
            return True
        if self.ledger is None:
            return False
        try:
            return bool(
                self.ledger.events(
                    entity_kind="OPERATOR_PROPOSAL", entity_id=proposal_id(action_id), limit=1
                )
            )
        except Exception as exc:
            with self._lock:
                self._mark_ledger_failure_locked(exc)
            raise ControlPlaneError("LEDGER_UNAVAILABLE", "Cannot verify proposal history") from exc

    def request_action(
        self,
        action: ActionEnvelope,
        peer: PeerCredentials,
        *,
        authorization_expires_at: datetime | None = None,
        admission_id: str | None = None,
        proposal: OperatorProposal | None = None,
    ) -> dict[str, Any]:
        """Idempotently enqueue an action without executing on the socket thread."""

        self.require_control()
        # The in-process API is subject to the same ownership boundary as IPC.
        action = _validated_action(action)
        # Bind the admitted intent once, outside the scheduler lock. Readers
        # must not re-serialize potentially large arguments while monitoring.
        try:
            intent_hash = action_intent_hash(action)
            envelope_digest = fact_digest(action.to_dict())
        except (ValueError, TypeError, RecursionError) as exc:
            raise ControlPlaneError("INVALID_ACTION", "Cannot bind physical intent") from exc
        pack = getattr(self.runtime, "robot_pack_status", None)
        blocker = (
            pack_action_blocker(action, pack, self.runtime.robot_pack_capabilities)
            if pack
            else None
        )
        with self._admission(action, peer):
            self._require_running()
            with self._lock:
                existing = self._jobs.get(action.action_id)
            if existing is None:
                existing = self._load_persisted_job(action.action_id)
            reserved = (
                existing is None
                and proposal is None
                and self._reserved_for_operator(action.action_id)
            )
            with self._lock:
                self._require_running()
                if existing is not None:
                    self._require_job_owner(existing, peer)
                    if existing.envelope_digest != envelope_digest:
                        raise ControlPlaneError(
                            "ACTION_ID_CONFLICT",
                            (
                                f"Action id {action.action_id!r} is already bound to a "
                                "different immutable request."
                            ),
                        )
                    return existing.to_dict(admission_id=admission_id)
                if proposal is None:
                    if reserved:
                        raise ControlPlaneError(
                            "PROPOSAL_ACTION_ID_CONFLICT",
                            "Action ID is reserved for operator review",
                        )
                elif (
                    proposal.state is not ProposalState.PERMIT_ISSUED
                    or proposal.action.action_id != action.action_id
                    or proposal.origin_peer != peer
                    or proposal.action_intent_hash != intent_hash
                    or proposal.expires_at != authorization_expires_at
                    or self.operator_proposals.get(proposal.request_id) is not proposal
                ):
                    raise ControlPlaneError("PROPOSAL_ACTION_ID_CONFLICT", "Unexpected proposal")
                if blocker:
                    raise ControlPlaneError(*blocker)
                if self.runtime.action_gateway.has_receipt(action.action_id):
                    raise ControlPlaneError(
                        "ACTION_ID_CONFLICT", "Gateway already has an unrelated result for this ID."
                    )
                if authorization_expires_at is not None and utc_now() >= authorization_expires_at:
                    raise ControlPlaneError(
                        "PROPOSAL_EXPIRED", "Operator proposal expired before admission"
                    )
                if action.deadline_at is None or utc_now() >= action.deadline_at:
                    raise ControlPlaneError(
                        "ACTION_DEADLINE_EXPIRED",
                        "Action deadline expired before rosclawd accepted it for dispatch",
                    )
                if self._ledger_write_failed:
                    raise ControlPlaneError(
                        "LEDGER_UNAVAILABLE",
                        "rosclawd durable ledger failed; no new actions are accepted",
                    )
                if action.execution_mode is ExecutionMode.REAL and self._recovery_required:
                    raise ControlPlaneError(
                        "RECOVERY_REVIEW_REQUIRED",
                        (
                            "rosclawd recovered an interrupted REAL action. A daemon-UID "
                            "operator must review and acknowledge recovery before new REAL work."
                        ),
                    )
                # Count only work owned by the scheduler. The worker may
                # still be mirroring a receipt after the terminal state is visible.
                if (
                    len(self._jobs) >= self._queue_capacity
                    and sum(job.state in {"QUEUED", "RUNNING"} for job in self._jobs.values())
                    >= self._queue_capacity
                ):
                    raise ControlPlaneError("ACTION_QUEUE_FULL", "rosclawd action queue is full")
                self._evict_terminal_jobs_locked()
                if len(self._jobs) >= self._max_retained_actions:
                    raise ControlPlaneError(
                        "ACTION_HISTORY_FULL",
                        (
                            "rosclawd retained-action capacity is full. Configure a durable "
                            "ledger or archive evidence under operator control."
                        ),
                    )
                try:
                    self.sessions.require_action(action, peer)
                except SessionError as exc:
                    if exc.code != "SESSION_NOT_FOUND" or proposal is not None:
                        raise
                    self.sessions.adopt_action(action, peer)
                    self.sessions.require_action(action, peer)
                admitted = time.monotonic()
                now = utc_now()
                # The bound-review RPC caps execution by the signed verification
                # budget starting at admission. Human review never extends it.
                expires = float("inf")
                if proposal is not None and proposal.bound_review:
                    expires = admitted + min(
                        action.verification_policy.timeout_sec,
                        (action.deadline_at - now).total_seconds(),
                    )
                    if expires <= admitted:
                        raise ControlPlaneError("ACTION_DEADLINE_EXPIRED", "Review deadline passed")
                job = _ActionJob(
                    action=action,
                    peer=peer,
                    intent_hash=intent_hash,
                    envelope_digest=envelope_digest,
                    action_ref=f"ref_{uuid.uuid4().hex}",
                    admission_id=admission_id,
                    submitted_at=now,
                    preflight_window=(
                        PreflightWindow.capture(action)
                        if action.execution_mode is ExecutionMode.REAL
                        else None
                    ),
                    execution_expires_monotonic=expires,
                    bound_real=proposal is not None
                    and proposal.bound_review
                    and action.execution_mode is ExecutionMode.REAL,
                    reviewed_shadow=proposal is not None
                    and action.execution_mode is ExecutionMode.SHADOW,
                    last_lease_renewed_at=now,
                    lease_expires_at=now + timedelta(milliseconds=action.lease_ttl_ms),
                    lease_expires_monotonic=time.monotonic() + action.lease_ttl_ms / 1000.0,
                )
                # Only an unreviewed simulation may start its first interval
                # after durable admission. Never extend a signed execution budget.
                deferred = proposal is None and action.execution_mode is ExecutionMode.SHADOW
                lease = job.to_dict()["action_lease"]
                if deferred:
                    # Keep grant timestamps readable by older ledger readers.
                    # Only the first checkpoint can attest actual activation.
                    lease.update(activation="after_commit", active=False)
                self._submitting = action.action_id
            if self.ledger is not None:
                try:
                    self.ledger.append(
                        "ACTION_SUBMITTED",
                        entity_kind="ACTION",
                        entity_id=action.action_id,
                        payload={
                            "action": action.to_dict(),
                            "peer": peer.to_dict(),
                            "submitted_at": _iso(job.submitted_at),
                            "action_ref": job.action_ref,
                            "action_lease": lease,
                        },
                    )
                except Exception as exc:  # noqa: BLE001
                    with self._lock:
                        self._mark_ledger_failure_locked(exc)
                    raise ControlPlaneError(
                        "LEDGER_UNAVAILABLE",
                        "rosclawd could not durably record the action submission",
                    ) from exc
            with self._lock:
                if deferred:
                    job.lease_activated_at = utc_now()
                    job.lease_expires_at = job.lease_activated_at + timedelta(
                        milliseconds=action.lease_ttl_ms
                    )
                    job.lease_expires_monotonic = time.monotonic() + action.lease_ttl_ms / 1000.0
                ticket = job.to_dict(admission_id=admission_id)
                self._jobs[action.action_id] = job
                try:
                    job.future = self._executor.submit(self._run_action, job)
                except Exception:  # noqa: BLE001
                    logger.exception("rosclawd could not schedule action %s", action.action_id)
                    job.committing = True
                else:
                    return ticket
            self._reject(
                job,
                ActionState.FAILED,
                "DAEMON_SCHEDULING_FAILED",
                "rosclawd could not schedule the action. No executor dispatch occurred.",
            )
            return job.to_dict(admission_id=admission_id)

    def list_active_actions(self, body_id: str, peer: PeerCredentials) -> dict[str, Any]:
        """Snapshot this Unix principal's unfinished work. Never adopt or renew it."""
        self.require_control()
        if not body_id.strip() or len(body_id) > 256 or not body_id.isprintable():
            raise ControlPlaneError("INVALID_ARGUMENT", "An exact body_id is required")
        items: list[dict[str, Any]] = []
        truncated = False
        with self._lock:
            self._require_running()
            for job in self._jobs.values():
                action = job.action
                if (
                    job.state not in {"QUEUED", "RUNNING"}
                    or job.peer.uid != peer.uid
                    or action.body_id != body_id
                ):
                    continue
                if len(items) >= MAX_ACTIVE_ACTION_SUMMARIES:
                    truncated = True
                    break
                if any(
                    len(value) > 256 or not value.isprintable()
                    for value in (action.action_id, action.capability_id)
                ):
                    truncated = True
                    continue
                snapshot = action.body_snapshot_hash
                items.append(
                    {
                        **job.summary(),
                        "body_snapshot_hash": (
                            snapshot
                            if re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", snapshot)
                            else None
                        ),
                        "lease_expires_at": _iso(job.lease_expires_at),
                        "stop_requested": job.stop_requested,
                    }
                )
            return {
                "daemon_instance_id": self._instance_id,
                "body_id": body_id,
                "active_actions": items,
                "truncated": truncated,
                "execution_mode": "NONE",
                "trust_level": "DAEMON_REPORTED",
                "usable_for_real_execution": False,
            }

    def get_action_status(
        self,
        action_id: str,
        peer: PeerCredentials | None = None,
        *,
        expected: ActionEnvelope | None = None,
        admission_id: str | None = None,
    ) -> dict[str, Any]:
        expected_digest = fact_digest(expected.to_dict()) if expected is not None else None
        with self._locked_job(action_id) as job:
            if job is None:
                raise ControlPlaneError(
                    "ACTION_NOT_FOUND",
                    f"No rosclawd action exists with id {action_id!r}",
                )
            self._require_job_owner(job, peer)
            if expected_digest is not None and job.envelope_digest != expected_digest:
                raise ControlPlaneError(
                    "ACTION_ID_CONFLICT",
                    f"Action {action_id!r} is already bound to a different immutable request.",
                )
            return job.to_dict(admission_id=admission_id)

    def get_execution_receipt(
        self,
        action_id: str,
        peer: PeerCredentials | None = None,
    ) -> dict[str, Any]:
        status = self.get_action_status(action_id, peer)
        receipt = status.get("receipt")
        if not isinstance(receipt, dict):
            raise ControlPlaneError(
                "ACTION_NOT_FINISHED",
                f"Action {action_id!r} has not produced an ExecutionReceipt",
            )
        result: dict[str, Any] = {"action_id": action_id, "receipt": receipt}
        if "action_ref" in status:
            result["action_ref"] = status["action_ref"]
        if self.ledger is not None and self._receipt_feed_scope is not None:
            from rosclaw.daemon.receipt_feed import committed_fact_digest

            # Reconcile on read, after owner checks, outside the scheduler lock.
            try:
                result["receipt_fact_sha256"] = committed_fact_digest(
                    self.ledger, self._receipt_feed_scope, action_id, receipt
                )
            except ValueError:
                # An unprojectable receipt is still useful for local failure diagnosis.
                result["receipt_fact_sha256"] = None
        return result

    def read_rgbd(
        self,
        action_id: str,
        body_id: str,
        receipt_sha256: str,
        plane: str,
        offset: int,
        peer: PeerCredentials,
    ) -> dict[str, Any]:
        """Return one bounded slice of the original bytes checked by the bound Pack."""
        from rosclaw.evidence.rgbd import MAX_PNG_BYTES, PNG_CHUNK_BYTES

        if self._rgbd_export_uid is None or peer.uid != self._rgbd_export_uid:
            raise ControlPlaneError(
                "RGBD_EXPORT_DENIED", "Image export is not enabled for this account"
            )
        if (
            plane not in ("color", "depth")
            or type(offset) is not int
            or not 0 <= offset < MAX_PNG_BYTES
            or offset % PNG_CHUNK_BYTES
            or not re.fullmatch("[0-9a-f]{64}", receipt_sha256)
        ):
            raise ControlPlaneError("INVALID_ARGUMENT", "Invalid RGB-D chunk selector")
        self._require_running()
        with self._locked_job(action_id) as job:
            if job is None:
                raise ControlPlaneError("ACTION_NOT_FOUND", "No matching action")
            # Daemon administration alone does not confer permission to export a frame.
            if job.peer.uid != peer.uid:
                raise ControlPlaneError(
                    "ACTION_OWNERSHIP_MISMATCH", "Only the action owner can export images"
                )
            receipt = deepcopy(job.receipt)
        if (
            not isinstance(receipt, dict)
            or receipt.get("action_id") != action_id
            or receipt.get("body_id") != body_id
            or fact_digest(receipt) != receipt_sha256
        ):
            raise ControlPlaneError("RGBD_NOT_BOUND", "Check the original receipt and body")
        planes: dict[str, bytes] = {}
        self._verify_camera(receipt, body_id, planes)
        self._require_running()
        data = planes.get(plane)
        if not data or offset >= len(data):
            raise ControlPlaneError("INVALID_ARGUMENT", "Invalid RGB-D plane offset")
        return {
            "action_id": action_id,
            "body_id": body_id,
            "receipt_sha256": receipt_sha256,
            "plane": plane,
            "offset": offset,
            "total_bytes": len(data),
            "data": base64.b64encode(data[offset : offset + PNG_CHUNK_BYTES]).decode("ascii"),
        }

    def verify_rgbd(self, action_id: str, body_id: str, peer: PeerCredentials) -> dict[str, Any]:
        """Re-read only the named owner's committed observation, outside the scheduler lock."""
        receipt = self.get_action_status(action_id, peer).get("receipt")
        if not isinstance(receipt, dict):
            raise ControlPlaneError("ACTION_NOT_FINISHED", "No terminal receipt is available")
        return self._verify_camera(receipt, body_id)

    def _verify_camera(
        self, receipt: dict[str, Any], body_id: str, planes: dict[str, bytes] | None = None
    ) -> dict[str, Any]:
        verify = getattr(self.runtime, "verify_rgbd_receipt", None)
        if (
            receipt.get("body_id") != body_id
            or receipt.get("capability_id") != "camera.capture_rgbd"
            or not callable(verify)
        ):
            raise ControlPlaneError("RGBD_NOT_BOUND", "No matching camera receipt and instance")
        if not self._rgbd_reader.acquire(blocking=False):
            raise ControlPlaneError("EVIDENCE_BUSY", "An RGB-D verification is already running")
        try:
            if planes is not None:
                import hashlib

                from rosclaw.evidence.rgbd import MAX_PNG_BYTES

                if not callable(self._check_binding) or not self._binding_current():
                    raise ControlPlaneError("RGBD_NOT_BOUND", "Camera binding has changed")
                expected = dict(receipt["observations"][0]["artifact_hashes"])
                report = verify(receipt, planes=planes)
                if (
                    set(planes) != {"color", "depth"}
                    or not all(
                        type(data) is bytes and 0 < len(data) <= MAX_PNG_BYTES
                        for data in planes.values()
                    )
                    or expected
                    != {
                        name: "sha256:" + hashlib.sha256(data).hexdigest()
                        for name, data in planes.items()
                    }
                ):
                    raise ValueError("File bytes differ from original observation")
                return report
            return verify(receipt)
        except (
            ValueError,
            OSError,
            TypeError,
            OverflowError,
            RecursionError,
            LookupError,
            AttributeError,
        ) as exc:
            raise ControlPlaneError(
                "RGBD_EVIDENCE_INVALID", "The capture evidence could not be verified"
            ) from exc
        finally:
            self._rgbd_reader.release()

    def cancel_action(
        self,
        action_id: str,
        peer: PeerCredentials | None = None,
        *,
        expected_action_ref: str | None = None,
    ) -> dict[str, Any]:
        """Cancel queued work or request a scoped cancellation from an active executor."""

        with self._locked_job(action_id) as job:
            if job is None:
                raise ControlPlaneError(
                    "ACTION_NOT_FOUND",
                    f"No rosclawd action exists with id {action_id!r}",
                )
            self._require_job_owner(job, peer)
            # The owner and submission must still match at the point of mutation.
            job.check_ref(expected_action_ref)
            queued = job.state == "QUEUED"
            if queued:
                if not job.committing and job.terminal_override is None:
                    job.terminal_override = (
                        ActionState.CANCELLED,
                        "ACTION_CANCELLED_BEFORE_DISPATCH",
                        "Action was cancelled before dispatch.",
                    )
                # Only the worker that owns STARTED can record its outcome.
                # Concurrent cancellations must observe that same commit.
                if job.starting or job.committing:
                    self._transition.wait_for(lambda: job.receipt is not None)
                else:
                    assert job.future is not None
                    job.future.cancel()
                    job.committing = True
            if job.receipt is not None:
                if queued:
                    return self._queued_cancel_result(job)
                return {
                    "action_id": action_id,
                    "cancelled": job.state == "CANCELLED",
                    "state": job.state,
                    "message": "Action is already terminal.",
                }
            attempt = job.cancellation
            leader = (
                attempt is None
                and job.state == "RUNNING"
                and job.terminal_override is None
                and not job.cancel_requested
                and not job.finishing
            )
            if leader:
                # The reservation fences new dispatch and first publication
                # immediately. Only an accepted request goes into the ledger.
                attempt = job.cancellation = _Cancellation()
                signal = job.executor_dispatch_started
        if queued:
            assert job.terminal_override is not None
            self._reject(job, *job.terminal_override)
            return self._queued_cancel_result(job)
        if attempt is not None:
            if leader:
                try:
                    self._cancel_running(job, attempt, signal)
                finally:
                    attempt.done.set()
            else:
                attempt.done.wait()
            if attempt.write_failed:
                raise ControlPlaneError(
                    "LEDGER_UNAVAILABLE",
                    "rosclawd could not record the active cancellation request.",
                )
            if attempt.requested:
                return {
                    "action_id": action_id,
                    "cancel_requested": True,
                    "cancelled": False,
                    "state": "RUNNING",
                    "physical_stop_observed": False,
                    "message": "Cancellation requested. Read the terminal receipt for evidence.",
                }
        return {
            "action_id": action_id,
            "cancelled": False,
            "state": "RUNNING",
            "code": "ACTIVE_ACTION_REQUIRES_EMERGENCY_STOP",
            "message": "Cancellation unconfirmed. Use emergency_stop if motion may be active.",
        }

    def _signal_cancel(self, job: _ActionJob) -> bool | None:
        """Return False only for a definite refusal. Silence is an unknown outcome."""
        if not self._cancel_slots.acquire(blocking=False):
            return None
        result: Future[bool | None] = Future()
        deadline = time.monotonic() + 0.25

        def signal() -> None:
            reply = None
            try:
                if time.monotonic() < deadline:
                    reply = self.runtime.action_gateway.cancel_admitted(
                        job.action.action_id, job.envelope_digest
                    )
            except Exception:
                logger.exception("Executor cancellation failed for %s", job.action.action_id)
            finally:
                self._cancel_slots.release()
                result.set_result(reply if time.monotonic() < deadline else None)

        try:
            threading.Thread(target=signal, name="rosclawd-cancel", daemon=True).start()
        except RuntimeError:
            self._cancel_slots.release()
            return None
        try:
            return result.result(timeout=max(0.0, deadline - time.monotonic()))
        except TimeoutError:
            return None

    def _cancel_running(self, job: _ActionJob, attempt: _Cancellation, signal: bool) -> None:
        """Signal without the scheduler lock. Reserve a durable record only on acceptance."""
        accepted = self._signal_cancel(job) if signal else True
        with self._lock:
            if accepted is None:
                if job.terminal_override is None:
                    job.terminal_override = (
                        ActionState.FAILED,
                        "ACTION_CANCEL_UNCONFIRMED",
                        "The executor did not confirm the cancellation request.",
                    )
            elif accepted or (
                job.action.capability_id in self._publication_capabilities
                and job.action.execution_mode is ExecutionMode.REAL
                and not job.publication_sent
            ):
                job.cancel_requested = attempt.requested = True
                checkpoint = job.lease_checkpoint()
            else:
                # An executor may support cancellation only after goal handoff.
                job.cancellation = None
                return
        if accepted is None:
            self._stop_overridden_action(job, "cancellation could not be confirmed")
            return
        try:
            if self.ledger is not None:
                self.ledger.append(
                    "ACTION_CANCEL_REQUESTED",
                    entity_kind="ACTION",
                    entity_id=job.action.action_id,
                    payload={"lease_checkpoint": checkpoint},
                )
        except Exception as exc:  # noqa: BLE001
            attempt.write_failed = True
            self._fail_action_write(job, exc, "Action cancellation could not be persisted.")

    @staticmethod
    def _queued_cancel_result(job: _ActionJob) -> dict[str, Any]:
        if job.to_dict()["error_code"] in {
            _LEDGER_FAILURE[1],
            "DAEMON_LEDGER_TERMINAL_WRITE_FAILED",
        }:
            raise ControlPlaneError(
                "LEDGER_UNAVAILABLE", "The queued action could not be durably cancelled."
            )
        return {
            "action_id": job.action.action_id,
            "cancelled": job.state == "CANCELLED",
            "state": job.state,
            "receipt": deepcopy(job.receipt),
        }

    def emergency_stop(
        self,
        reason: str,
        *,
        source: str,
        timeout_sec: float,
        peer: PeerCredentials,
    ) -> dict[str, Any]:
        """Call the Runtime stop path directly, independent of the action queue."""

        authenticated_source = f"rosclawd.peer.uid{peer.uid}.pid{peer.pid}/{source[:128]}"
        receipt = self._stop_now(reason, source=authenticated_source, timeout_sec=timeout_sec)
        if isinstance(receipt, dict):
            payload = dict(receipt)
        elif hasattr(receipt, "to_dict"):
            payload = receipt.to_dict()
        else:
            raise ControlPlaneError(
                "INVALID_ESTOP_RECEIPT",
                "Runtime returned an invalid emergency-stop receipt",
            )
        payload["authenticated_peer"] = peer.to_dict()
        payload["requested_source"] = source[:128]
        payload["daemon_instance_id"] = self._instance_id
        payload["robot_id"] = str(getattr(getattr(self.runtime, "config", None), "robot_id", ""))
        return payload

    def _review_id_locked(self, generation: str | None = None) -> str:
        """Bind a review to the exact pending set in this daemon generation."""
        return fact_digest(
            {
                "daemon_instance_id": generation or self._instance_id,
                "action_ids": self._recovery_action_ids,
                "real_action_ids": self._recovery_real_action_ids,
            }
        )

    def acknowledge_recovery(
        self,
        reason: str,
        peer: PeerCredentials,
        *,
        review_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist daemon-UID review of interrupted REAL action evidence."""

        if peer.uid != os.geteuid():
            raise ControlPlaneError(
                "PERMISSION_DENIED",
                "Only the rosclawd service UID may acknowledge restart recovery",
            )
        if not isinstance(reason, str):
            raise ControlPlaneError(
                "INVALID_ARGUMENT",
                "recovery acknowledgement reason must be a string",
            )
        normalized_reason = reason.strip()
        if not normalized_reason or len(normalized_reason) > 1024:
            raise ControlPlaneError(
                "INVALID_ARGUMENT",
                "recovery acknowledgement reason must contain 1 to 1024 characters",
            )
        with self._recovery_writer:
            with self._lock:
                if not self._recovery_required:
                    if review_id is not None:
                        raise ControlPlaneError(
                            "RECOVERY_REVIEW_CHANGED", "The reviewed incident is no longer pending"
                        )
                    return {
                        "acknowledged": False,
                        "recovery_required": False,
                        "message": "No restart recovery review is pending.",
                    }
                if self.ledger is None:
                    raise ControlPlaneError(
                        "RECOVERY_LEDGER_REQUIRED",
                        "Restart recovery cannot be acknowledged without a durable ledger",
                    )
                if self._ledger_write_failed:
                    raise ControlPlaneError(
                        "LEDGER_UNAVAILABLE", "Restore the durable ledger before reviewing recovery"
                    )
                if review_id != self._review_id_locked():
                    raise ControlPlaneError(
                        "RECOVERY_REVIEW_CHANGED",
                        "Review the complete pending list in daemon status before acknowledging",
                    )
                action_ids = list(self._recovery_action_ids)
                real_action_ids = list(self._recovery_real_action_ids)
                acknowledged_at = _iso(utc_now())
            try:
                self.ledger.append(
                    "RECOVERY_ACKNOWLEDGED",
                    entity_kind="RECOVERY",
                    entity_id="rosclawd",
                    payload={
                        "action_ids": action_ids,
                        "real_action_ids": real_action_ids,
                        "reason": normalized_reason,
                        "acknowledged_at": acknowledged_at,
                        "review_id": review_id,
                        "daemon_instance_id": self._instance_id,
                        "peer": peer.to_dict(),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._mark_ledger_failure_locked(exc)
                raise ControlPlaneError(
                    "LEDGER_UNAVAILABLE",
                    "rosclawd could not durably record the recovery acknowledgement",
                ) from exc
            with self._lock:
                # A different terminal write can fail while the acknowledgement
                # is on disk. Its unknown outcome must remain fenced.
                if self._ledger_write_failed:
                    raise ControlPlaneError(
                        "LEDGER_UNAVAILABLE", "Recovery changed during acknowledgement"
                    )
                self._recovery_required = False
                self._recovery_action_ids = []
                self._recovery_real_action_ids = []
            return {
                "acknowledged": True,
                "review_id": review_id,
                "recovery_required": False,
                "action_ids": action_ids,
                "real_action_ids": real_action_ids,
                "reason": normalized_reason,
                "acknowledged_at": acknowledged_at,
                "authenticated_peer": peer.to_dict(),
                "emergency_stop_latched": bool(
                    getattr(self.runtime, "emergency_stop_latched", False)
                ),
            }

    def inhibit_dispatch(self) -> None:
        """One-way gate. A signal handler may set it without acquiring any locks."""
        self._stopping = True

    def begin_shutdown(self) -> None:
        """Stop targets before waiting on clients, scheduler locks, or journal I/O."""
        self.inhibit_dispatch()
        with self._shutdown_lock:
            if self._stop_started or self.observe_only:
                return
            self._stop_started = True
            try:
                self._stop_now("rosclawd shutdown", source="rosclawd.shutdown", timeout_sec=1.0)
            except Exception:
                logger.exception("rosclawd shutdown stop could not be confirmed")

    def close(self) -> None:
        """Cancel queued jobs and close resources after the shutdown stop."""

        self.begin_shutdown()
        with self._admission_lock, self._recovery_writer, self._lock:
            if self._closed:
                return
            self._closed = True
            self._supervision_state = SupervisionState.STOPPING
            queued = [
                job
                for job in self._jobs.values()
                if job.state == "QUEUED" and job.future is not None
            ]
        self._watchdog.stop()
        self._expiry_writer.shutdown(wait=True)
        for job in queued:
            try:
                self.cancel_action(job.action.action_id)
            except Exception:  # noqa: BLE001
                logger.exception(
                    "rosclawd could not durably cancel queued action %s during shutdown",
                    job.action.action_id,
                )

        self.workers.close()
        self._executor.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            mirror = self._mirror_thread
        if mirror is not None and mirror is not threading.current_thread():
            mirror.join(timeout=1.0)
        with contextlib.suppress(Exception):
            self.runtime.stop()

    def _run_action(self, job: _ActionJob) -> dict[str, Any]:
        with self._transition:
            # A cancellation may have claimed this job after Future.set_running.
            if job.committing:
                self._transition.wait_for(lambda: job.receipt is not None)
            if job.receipt is not None:
                return job.receipt
            rejection = self._preflight_blocker_locked(job)
            if rejection is not None:
                job.committing = True
            else:
                job.starting = True
                started = utc_now()
                checkpoint = job.lease_checkpoint()
        if rejection is not None:
            return self._reject(job, *rejection)
        error = None
        try:
            if self.ledger is not None:
                self.ledger.append(
                    "ACTION_STARTED",
                    entity_kind="ACTION",
                    entity_id=job.action.action_id,
                    payload={"started_at": _iso(started), "lease_checkpoint": checkpoint},
                )
        except Exception as exc:  # noqa: BLE001
            error = exc
        with self._lock:
            job.starting = False
            if error is not None:
                self._mark_ledger_failure_locked(error)
                rejection = _LEDGER_FAILURE
            else:
                # The session or budget may have ended during the append.
                rejection = self._preflight_blocker_locked(job)
                job.started_at = started
            if rejection is not None:
                job.committing = True
            else:
                job.state = "RUNNING"
        if rejection is not None:
            return self._reject(job, *rejection)

        action = job.action
        gateway = self.runtime.action_gateway
        pending = PendingReceipt(self._gateway_owner, job.envelope_digest)
        try:
            if action.execution_mode is ExecutionMode.REAL or job.reviewed_shadow:
                try:
                    decision = self.permits.authorize(action, job.peer)
                except LedgerError as exc:
                    with self._lock:
                        self._mark_ledger_failure_locked(exc)
                    raise
                if not decision.allowed:
                    receipt = gateway.failure_receipt(
                        action,
                        code=decision.code,
                        message=decision.message,
                        state=ActionState.BLOCKED,
                    )
                else:
                    with self._lock:
                        allowed = self._permits_allowed_locked(reviewed_shadow=job.reviewed_shadow)
                    if not allowed:
                        receipt = gateway.failure_receipt(
                            action,
                            code="RUNTIME_DISARMED",
                            message=(
                                "rosclawd must be explicitly armed by its service UID "
                                "before REAL executor dispatch"
                            ),
                            state=ActionState.BLOCKED,
                        )
                    else:
                        job.permit_revoked = decision.revoked
                        payload = action.to_dict()
                        payload["authorization"] = decision.authorization.to_dict()
                        receipt = self.runtime.submit_action(
                            ActionEnvelope.from_dict(payload),
                            admit_dispatch=lambda: self._admit_executor_dispatch(job),
                            pending=pending,
                        )
            else:
                receipt = self.runtime.submit_action(
                    action,
                    admit_dispatch=lambda: self._admit_executor_dispatch(job),
                    pending=pending,
                )
            raw = receipt if isinstance(receipt, dict) else receipt.to_dict()
            # Freeze a JSON snapshot before publishing or journaling anything
            # supplied by a worker. Mutable telemetry must not change history.
            receipt_payload = _receipt_snapshot(raw)
            if (
                action.execution_mode is ExecutionMode.REAL
                and action.capability_id in self._publication_capabilities
                and not job.publication_sent
                and receipt_payload.get("dispatch_result", {}).get("accepted") is True
            ):
                raise ValueError("Executor claimed dispatch without a publication grant")
            _validate_terminal_receipt(job, receipt_payload, "FINISHED")
            if pending.receipt is not None:
                # Only use the gateway's detached copy. Even a well-formed
                # substitution at the runtime boundary is not this result.
                if fact_json(receipt_payload) != fact_json(pending.receipt.to_dict()):
                    raise ValueError("Gateway receipt changed in transit")
                receipt = pending.receipt
            elif not isinstance(receipt, ExecutionReceipt) or job.executor_dispatch_started:
                raise ValueError("Missing supervised execution result")
        except Exception:  # noqa: BLE001
            logger.exception(
                "rosclawd action %s failed before producing a receipt",
                action.action_id,
            )
            receipt = gateway.failure_receipt(
                action,
                code="DAEMON_ACTION_FAILED",
                message=(
                    "rosclawd failed before a valid execution receipt was produced; "
                    "no successful physical outcome is claimed."
                ),
                state=ActionState.FAILED,
            )
            receipt_payload = receipt.to_dict()
        with self._lock:
            job.finishing = True
            pending_cancel = job.cancellation
            if job.executor_dispatch_started and job.terminal_override is None:
                job.terminal_override = self._interruption(job, utc_now(), time.monotonic())
            overridden = job.terminal_override is not None
            # A completed socket write can outlive the worker and its journal.
            # Require operator review until a terminal goal has been verified.
            uncertain_executor = (
                job.executor_dispatch_started
                and action.execution_mode is ExecutionMode.REAL
                and (
                    receipt_payload["dispatch_result"].get("accepted") is None
                    or any(
                        error.get("code")
                        in (
                            "EXECUTOR_ERROR",
                            "INVALID_EXECUTOR_RESULT",
                            "GATEWAY_INTERNAL_ERROR",
                            "DAEMON_ACTION_FAILED",
                            "INVALID_EVIDENCE_LEVEL",
                            "INVALID_EVIDENCE_DOMAIN",
                            "EVIDENCE_DOMAIN_MISMATCH",
                        )
                        for error in receipt_payload["errors"]
                    )
                )
            )
            uncertain_publication = job.publication_sent and (
                receipt_payload.get("dispatch_result", {}).get("accepted") is not True
                or receipt_payload.get("final_state") not in {"COMPLETED", "CANCELLED"}
            )
            needs_review = uncertain_publication or uncertain_executor
            if needs_review:
                self._supervision_state = SupervisionState.ESTOPPED
            unverified_cancel = (
                (job.cancel_requested or pending_cancel is not None)
                and job.executor_dispatch_started
                and action.execution_mode is ExecutionMode.REAL
                and receipt_payload.get("final_state") not in {"COMPLETED", "CANCELLED"}
            )
        if overridden:
            self._stop_overridden_action(job)
        elif unverified_cancel or needs_review:
            reason = (
                "dispatch outcome is uncertain"
                if needs_review
                else "active cancellation could not be verified"
            )
            self._stop_overridden_action(job, reason)
            receipt.verification_result = {
                **(receipt_payload.get("verification_result") or {}),
                "emergency_stop": job.stop_receipt
                or {
                    "final_status": "UNKNOWN",
                    "physical_stop_observed": False,
                },
            }
        if pending_cancel is not None:
            pending_cancel.done.wait()
        with self._lock:
            if job.terminal_override is not None:
                self._apply_terminal_override(job, receipt)
            if job.publication_rejection:
                receipt.verification_result = {
                    **(receipt.verification_result or {}),
                    "publication_gate": {"granted": False, "code": job.publication_rejection},
                }
            receipt_payload = _receipt_snapshot(receipt.to_dict())
            # The executor has returned. Keep the live job pinned and the
            # provisional receipt private until its append has succeeded.
            job.committing = True
            result = replace(
                job,
                state="CANCELLED"
                if job.cancel_requested and receipt_payload.get("final_state") == "CANCELLED"
                else "FINISHED",
                finished_at=utc_now(),
                receipt=receipt_payload,
            )
        try:
            if needs_review:
                self._record_recovery([action.action_id])
            self._persist_terminal_job(result)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._mark_ledger_failure_locked(exc)
                if action.execution_mode is ExecutionMode.REAL:
                    self._supervision_state = SupervisionState.ESTOPPED
                    self._merge_recovery_requirement_locked([action.action_id], [action.action_id])
            if action.execution_mode is ExecutionMode.REAL:
                self._request_safety_stop("rosclawd could not persist a REAL terminal receipt")
            receipt = gateway.failure_receipt(
                action,
                code="DAEMON_LEDGER_TERMINAL_WRITE_FAILED",
                message=(
                    "The executor returned, but rosclawd could not durably record the "
                    "terminal receipt. The physical outcome is not trusted."
                ),
                state=ActionState.FAILED,
            )
            result.state = "FINISHED"
            receipt_payload = receipt.to_dict()
        with self._lock:
            job.state = result.state
            job.finished_at = result.finished_at
            job.receipt = receipt_payload
            job.committing = False
            if self._physical_owners.get(action.body_id) is job:
                del self._physical_owners[action.body_id]
            if (
                action.execution_mode is ExecutionMode.REAL
                and receipt_payload.get("dispatch_result", {}).get("accepted") is True
            ):
                self._hardware_actions_executed += 1
            self._commit_receipt_locked(job, pending, receipt)
        return receipt_payload

    def _admit_executor_dispatch(self, job: _ActionJob) -> tuple[ActionState, str, str] | None:
        current = self._binding_current()
        pack = getattr(self.runtime, "robot_pack_status", None)
        blocker = (
            pack_action_blocker(job.action, pack, self.runtime.robot_pack_capabilities)
            if pack
            else None
        )
        if current and not blocker and job.bound_real:
            blocker = self._bound_real_blocker(job.action, job.peer)
        with self._lock:
            rejection = self._dispatch_blocker_locked(job)
            if rejection is not None:
                return rejection
            if not current:
                return (ActionState.BLOCKED, *_BINDING_CHANGED)
            if blocker:
                return (ActionState.BLOCKED, *blocker)
            if job.preflight_window is not None and job.preflight_window.stale():
                return (ActionState.BLOCKED, *STALE_EVIDENCE)
            if job.action.execution_mode is ExecutionMode.REAL:
                self._physical_owners[job.action.body_id] = job
            job.executor_dispatch_started = True
            return None

    def _preflight_blocker_locked(
        self, job: _ActionJob, *, dispatch: bool = False
    ) -> tuple[ActionState, str, str] | None:
        if job.terminal_override is not None:
            return job.terminal_override
        if self._ledger_write_failed:
            return _LEDGER_FAILURE
        if self._stopping:
            return (
                ActionState.CANCELLED,
                "DAEMON_STOPPING",
                "rosclawd is stopping. No executor was dispatched.",
            )
        if job.cancellation is not None or job.cancel_requested:
            return (
                ActionState.CANCELLED,
                "ACTION_CANCELLED_BEFORE_DISPATCH",
                "Action was cancelled during preflight; no executor was dispatched.",
            )
        if not self._session_live(job):
            return (
                ActionState.ORPHANED,
                "AGENT_SESSION_LOST",
                "Owning Session ended during preflight; no executor was dispatched.",
            )
        if job.deadline_passed(utc_now(), time.monotonic()):
            return (
                ActionState.TIMED_OUT,
                "ACTION_DEADLINE_EXPIRED",
                "Action deadline expired during preflight; no executor was dispatched.",
            )
        if time.monotonic() >= job.lease_expires_monotonic:
            return (
                ActionState.TIMED_OUT,
                "ACTION_LEASE_EXPIRED",
                "Action lease expired during preflight; no executor was dispatched.",
            )
        if job.action.execution_mode is ExecutionMode.REAL:
            owner = self._physical_owners.get(job.action.body_id)
            if owner is not None and owner is not job and (dispatch or owner.finishing):
                return (
                    ActionState.BLOCKED,
                    "BODY_OUTCOME_PENDING",
                    "A prior physical action on this body still awaits its terminal receipt.",
                )
        return None

    def _dispatch_blocker_locked(self, job: _ActionJob) -> tuple[ActionState, str, str] | None:
        rejection = self._preflight_blocker_locked(job, dispatch=True)
        if rejection is not None:
            return rejection
        if job.action.execution_mode is ExecutionMode.REAL or job.reviewed_shadow:
            if job.permit_revoked is None or job.permit_revoked.is_set():
                return (
                    ActionState.BLOCKED,
                    "PERMIT_REVOKED",
                    "Consumed permit is no longer current; no executor was dispatched.",
                )
            if not self._permits_allowed_locked(reviewed_shadow=job.reviewed_shadow) or bool(
                getattr(self.runtime, "emergency_stop_latched", False)
            ):
                return (
                    ActionState.BLOCKED,
                    "RUNTIME_DISARMED",
                    "Runtime supervision changed; no reviewed executor was dispatched.",
                )
        return None

    def _session_live(self, job: _ActionJob) -> bool:
        """Read without taking ownership of the watchdog's expiry notification."""
        try:
            session = self.sessions.get_session(job.action.session_id, job.peer)
        except SessionError:
            return False
        return session.state is SessionState.ACTIVE and time.monotonic() < session.expires_monotonic

    def _publication_expiry_locked(self, job: _ActionJob, generation: str) -> float:
        action = job.action
        if (
            not self._running
            or self._recovery_required
            or generation != self._instance_id
            or self._jobs.get(action.action_id) is not job
            or job.state != "RUNNING"
            or not job.executor_dispatch_started
            or job.finishing
            or action.capability_id not in self._publication_capabilities
            or action.execution_mode is not ExecutionMode.REAL
            or job.session_lost
            or job.stop_requested
            or action.deadline_at is None
            or not hmac.compare_digest(action_intent_hash(action), job.intent_hash)
            or not self.runtime.action_gateway.holds_action_resource(action)
            or self._dispatch_blocker_locked(job) is not None
        ):
            return 0.0
        try:
            # Watchdog owns expiry propagation. Do not renew or expire on read.
            session = self.sessions.get_session(action.session_id, job.peer)
        except SessionError:
            return 0.0
        if session.state is not SessionState.ACTIVE:
            return 0.0
        # This is a one-shot start condition. It never shortens the execution
        # lease of a goal that has already been granted publication.
        window = job.preflight_window
        evidence_deadline = window.deadline() if window is not None else float("inf")
        now = time.monotonic()
        if evidence_deadline <= now:
            job.publication_rejection = STALE_EVIDENCE[0]
            return 0.0
        return min(
            evidence_deadline,
            now + 0.75,
            job.lease_expires_monotonic,
            job.execution_expires_monotonic,
            session.expires_monotonic,
            now + (action.deadline_at - utc_now()).total_seconds(),
        )

    def _admit_publication(
        self,
        capability: str,
        action_id: str,
        goal_id: str,
        generation: str,
        send: Callable[[float], bool],
    ) -> bool:
        """Reserve once, persist without the scheduler lock, then arbitrate with cancel."""
        ledger = self.ledger
        if ledger is None or not valid_goal_id(goal_id):
            return False
        with self._lock:
            job = self._jobs.get(action_id)
            if (
                job is None
                or job.action.capability_id != capability
                or job.publication_reserved
                or self._publication_expiry_locked(job, generation) <= time.monotonic()
            ):
                return False
            job.publication_reserved = True
        # A cancellation may be recorded first. This event records only the
        # attempted publication, never proof of a grant or of physical dispatch.
        attempt = {
            "ros_goal_id": goal_id,
            "daemon_generation": generation,
            "capability_id": capability,
        }
        try:
            ledger.append(
                "ACTION_PUBLISH_ADMISSION",
                entity_kind="ACTION",
                entity_id=action_id,
                payload=attempt,
            )
        except Exception as exc:  # noqa: BLE001 - even ambiguous writes consume the reservation
            with self._lock:
                self._mark_ledger_failure_locked(exc)
            return False
        blocker = None if self._binding_current() else _BINDING_CHANGED
        if not blocker and job.bound_real:
            blocker = self._bound_real_blocker(job.action, job.peer)
        with self._lock:
            job.publication_attempt = attempt
            if blocker:
                job.publication_rejection = blocker[0]
                return False
            expires = self._publication_expiry_locked(job, generation)
            # Only a single nonblocking socket write is allowed under this lock.
            job.publication_sent = expires > time.monotonic() and send(expires)
            return job.publication_sent

    def _interruption(
        self, job: _ActionJob, now: datetime, monotonic_now: float
    ) -> tuple[ActionState, str, str] | None:
        """Use identical limits at watchdog ticks and at executor completion."""
        if self._ledger_write_failed:
            return _LEDGER_FAILURE
        action = job.action
        if job.executor_dispatch_started and job.permit_revoked and job.permit_revoked.is_set():
            return ActionState.FAILED, "PERMIT_REVOKED", "Execution authority was revoked."
        if job.deadline_passed(now, monotonic_now):
            return ActionState.TIMED_OUT, "ACTION_DEADLINE_EXPIRED", "Action deadline passed."
        if job.executor_dispatch_started and action.execution_mode is ExecutionMode.REAL:
            if self._stopping:
                return ActionState.FAILED, "DAEMON_STOPPING", "Shutdown interrupted supervision."
            if self._supervision_state is not SupervisionState.ARMED or getattr(
                self.runtime, "emergency_stop_latched", False
            ):
                return (
                    ActionState.FAILED,
                    "EMERGENCY_STOP_LATCHED",
                    "REAL supervision was interrupted.",
                )
        if job.session_lost or not self._session_live(job):
            if (
                job.executor_dispatch_started
                and action.orphan_policy is OrphanPolicy.CONTINUE_UNTIL_DEADLINE
            ):
                return None
            return ActionState.ORPHANED, "AGENT_SESSION_LOST", "Owning Agent Session was lost."
        if monotonic_now >= job.lease_expires_monotonic:
            return ActionState.TIMED_OUT, "ACTION_LEASE_EXPIRED", "Action lease was not renewed."
        return None

    def _watchdog_tick(self) -> None:
        running: list[_ActionJob] = []
        queued: list[_ActionJob] = []
        with self._lock:
            if not self._running:
                return
            # Enforce deadlines directly even while a previous batch is writing.
            now_monotonic = time.monotonic()
            now = datetime.now(UTC)
            for job in self._jobs.values():
                if job.committing or job.state not in {"QUEUED", "RUNNING"}:
                    continue
                if job.terminal_override is None:
                    job.terminal_override = self._interruption(job, now, now_monotonic)
                    if job.terminal_override is not None and job.state == "RUNNING":
                        running.append(job)
                if job.terminal_override is not None and job.state == "QUEUED" and not job.starting:
                    queued.append(job)
        for job in running:
            self._stop_overridden_action(job)
        self._report_worker_supervision()
        with self._lock:
            if not self._running or (
                self._expiry_batch is not None and not self._expiry_batch.done()
            ):
                return
            expired = self.sessions.expire_sessions()
            if queued or expired:
                try:
                    self._expiry_batch = self._expiry_writer.submit(
                        self._write_expiry_batch, queued, expired
                    )
                except RuntimeError as exc:
                    self._mark_ledger_failure_locked(exc)

    def _write_expiry_batch(self, queued: list[_ActionJob], expired: list[AgentSession]) -> None:
        try:
            for job in queued:
                self._terminalize_queued_override(job)
            for session in expired:
                self._handle_lost_session(session)
        except Exception as exc:
            with self._lock:
                self._mark_ledger_failure_locked(exc)
            logger.exception("rosclawd failed to record expiry")

    def _report_worker_supervision(self) -> None:
        get_driver = getattr(self.runtime, "get_driver", None)
        if not callable(get_driver):
            return
        with self._lock:
            if (
                not self._running
                or self._ledger_write_failed
                or self._supervision_state is not SupervisionState.ARMED
                or bool(getattr(self.runtime, "emergency_stop_latched", False))
            ):
                return
            for job in self._jobs.values():
                action = job.action
                checked_at = time.monotonic()
                if (
                    action.execution_mode is not ExecutionMode.REAL
                    or job.state != "RUNNING"
                    or job.terminal_override is not None
                    or job.cancellation is not None
                    or job.cancel_requested
                    or job.finishing
                    or job.session_lost
                    or not job.executor_dispatch_started
                    or job.permit_revoked is None
                    or job.permit_revoked.is_set()
                    or not self._session_live(job)
                    or checked_at >= job.lease_expires_monotonic
                    or job.deadline_passed(utc_now(), checked_at)
                ):
                    continue
                report = getattr(
                    get_driver(action.capability_id), "report_action_supervision", None
                )
                if callable(report):
                    report(action.action_id, checked_at)

    def _handle_lost_session(self, session: AgentSession) -> None:
        queued: list[_ActionJob] = []
        running: list[_ActionJob] = []
        with self._lock:
            for job in self._jobs.values():
                if (
                    job.committing
                    or job.action.session_id != session.session_id
                    or job.state
                    not in {
                        "QUEUED",
                        "RUNNING",
                    }
                ):
                    continue
                job.session_lost = True
                if (
                    job.state == "RUNNING"
                    and job.action.orphan_policy is OrphanPolicy.CONTINUE_UNTIL_DEADLINE
                ):
                    continue
                if job.terminal_override is None:
                    job.terminal_override = (
                        ActionState.ORPHANED,
                        "AGENT_SESSION_LOST",
                        (
                            "Owning Agent Session was lost; orphan policy "
                            f"{job.action.orphan_policy.value} was applied."
                        ),
                    )
                (queued if job.state == "QUEUED" else running).append(job)
        for job in running:
            self._stop_overridden_action(job)
        for job in queued:
            self._terminalize_queued_override(job)
        try:
            revoked = self.permits.revoke_session(
                session.session_id,
                reason=f"session_{session.state.value.lower()}",
            )
        except Exception as exc:  # noqa: BLE001
            # Session safety is in-memory and must continue even if audit I/O fails.
            revoked = -1
            with self._lock:
                self._mark_ledger_failure_locked(exc)
        self._append_session_event(
            "SESSION_LOST" if session.state.value == "LOST" else "SESSION_CLOSED",
            session,
            extra={"revoked_permits": revoked},
        )

    def _terminalize_queued_override(self, job: _ActionJob) -> None:
        with self._lock:
            future = job.future
            if job.committing or job.state != "QUEUED" or future is None or not future.cancel():
                return
            job.committing = True
            assert job.terminal_override is not None
        self._reject(job, *job.terminal_override)

    def _reject(
        self,
        job: _ActionJob,
        state: ActionState,
        code: str,
        message: str,
        *,
        recovering: bool = False,
    ) -> dict[str, Any]:
        """Only the writer reserved under the scheduler lock may finish a rejected job."""
        assert recovering or job.committing
        gateway = self.runtime.action_gateway
        receipt = gateway.failure_receipt(job.action, state, code, message)
        result = replace(
            job,
            state="CANCELLED" if state == ActionState.CANCELLED else "FINISHED",
            finished_at=utc_now(),
            receipt=receipt.to_dict(),
        )
        try:
            self._persist_terminal_job(result)
        except Exception as exc:
            with self._lock:
                self._mark_ledger_failure_locked(exc)
            if recovering:
                raise
            receipt = gateway.failure_receipt(
                job.action,
                ActionState.FAILED,
                "DAEMON_LEDGER_TERMINAL_WRITE_FAILED",
                "The action did not dispatch and its outcome could not be persisted.",
            )
            result.state = "FINISHED"
            result.receipt = receipt.to_dict()
        with self._transition:
            job.state = result.state
            job.finished_at = result.finished_at
            job.receipt = result.receipt
            job.committing = False
            self._transition.notify_all()
            self._commit_receipt_locked(
                job, PendingReceipt(self._gateway_owner, job.envelope_digest), receipt
            )
            assert job.receipt is not None
            return job.receipt

    def _commit_receipt_locked(
        self, job: _ActionJob, pending: PendingReceipt, receipt: ExecutionReceipt
    ) -> None:
        """Publish the authoritative cache first. Subscribers and file copies are best effort."""
        self.runtime.action_gateway.commit_receipt(pending, job.action, receipt)
        if len(self._mirrors) >= self._max_retained_actions:
            self._mirror_dropped += 1
            job.mirror_done.set()
            return
        self._mirrors.append((pending, receipt, job.mirror_done))
        if self._mirror_thread is None:
            worker = threading.Thread(
                target=self._drain_mirrors, name="rosclawd-mirror", daemon=True
            )
            try:
                worker.start()
                self._mirror_thread = worker
            except RuntimeError:
                self._mirror_failed += 1
                self._mirrors.pop()[2].set()
                logger.exception("Could not start receipt mirror")

    def _drain_mirrors(self) -> None:
        while True:
            with self._lock:
                if not self._mirrors:
                    self._mirror_thread = None
                    return
                pending, receipt, done = self._mirrors.popleft()
            try:
                if self.runtime.action_gateway.publish_receipt(pending, receipt) is False:
                    with self._lock:
                        self._mirror_failed += 1
            except Exception:
                with self._lock:
                    self._mirror_failed += 1
                logger.exception("Could not mirror committed action receipt")
            finally:
                done.set()

    def _stop_overridden_action(
        self, job: _ActionJob, reason: str = "terminated by rosclawd watchdog"
    ) -> None:
        with self._lock:
            if job.stop_requested:
                leader = False
            else:
                job.stop_requested = True
                leader = True
        if not leader:
            job.stop_completed.wait(timeout=2.0)
            return
        try:
            if getattr(self.runtime, "emergency_stop_latched", False):
                # A stop may be in flight. Keep the action terminal, never
                # attribute another request's physical observations to it.
                receipt = {
                    "final_status": "UNKNOWN",
                    "physical_stop_observed": False,
                    "emergency_stop_latched": True,
                }
            else:
                receipt = self._request_safety_stop(f"action {job.action.action_id} {reason}")
            with self._lock:
                job.stop_receipt = receipt
        finally:
            job.stop_completed.set()

    def _stop_now(self, reason: str, *, source: str, timeout_sec: float) -> Any:
        # Fence REAL before fan-out even if Runtime blocks or fails before
        # latching. This path never waits on the action queue or journal.
        with self._stop_lock:
            self._emergency_stop_requests += 1
            self._emergency_stop_in_flight += 1
            self._supervision_state = SupervisionState.ESTOPPED
        try:
            return self.runtime.request_emergency_stop(
                reason, source=source, timeout_sec=timeout_sec
            )
        finally:
            with self._stop_lock:
                self._emergency_stop_in_flight -= 1

    def _request_safety_stop(self, reason: str) -> dict[str, Any]:
        try:
            receipt = self._stop_now(reason, source="rosclawd.watchdog", timeout_sec=1.0)
            return _receipt_snapshot(receipt if isinstance(receipt, dict) else receipt.to_dict())
        except Exception as exc:  # noqa: BLE001
            logger.exception("rosclawd watchdog safety stop failed")
            return {
                "final_status": "FAILED",
                "physical_stop_observed": False,
                "error": f"{type(exc).__name__}: {exc}"[:512].encode("utf8", "replace").decode(),
            }

    def _on_worker_generation_change(
        self,
        worker_id: str,
        old_connection_id: str | None,
        reason: str,
    ) -> None:
        if old_connection_id is None:
            return
        self._request_safety_stop(
            f"Adapter worker {worker_id} lost connection {old_connection_id} ({reason})"
        )
        try:
            self.permits.revoke_all(reason=f"worker_generation_changed:{worker_id}")
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._mark_ledger_failure_locked(exc)

    @staticmethod
    def _apply_terminal_override(job: _ActionJob, receipt: ExecutionReceipt) -> None:
        assert job.terminal_override is not None
        state, code, message = job.terminal_override
        receipt.final_state = state
        receipt.errors.append({"code": code, "message": message})
        receipt.transitions.append(StateTransition(state, reason=code))
        receipt.finished_at = utc_now()
        receipt.safety_stop = job.stop_receipt or {
            "final_status": "UNKNOWN",
            "error": "safety-stop request did not complete before receipt finalization",
        }

    def _append_session_event(
        self,
        event_type: str,
        session: AgentSession,
        *,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if self.ledger is None:
            return
        payload = {"session": session.to_dict(), **(extra or {})}
        try:
            self.ledger.append(
                event_type,
                entity_kind="SESSION",
                entity_id=session.session_id,
                payload=payload,
            )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._mark_ledger_failure_locked(exc)

    def _fail_action_write(self, job: _ActionJob, exc: Exception, message: str) -> None:
        """Fence failed cancellation writes before notifying a waiting caller."""
        with self._lock:
            self._mark_ledger_failure_locked(exc)
            state = job.state
            if state in {"QUEUED", "RUNNING"} and job.terminal_override is None:
                job.terminal_override = (ActionState.FAILED, "DAEMON_LEDGER_WRITE_FAILED", message)
        if state == "RUNNING":
            self._stop_overridden_action(job)
        elif state == "QUEUED":
            self._terminalize_queued_override(job)

    def _append_supervision_event(
        self,
        event_type: str,
        reason: str,
        peer: PeerCredentials,
    ) -> None:
        if self.ledger is None:
            return
        try:
            self.ledger.append(
                event_type,
                entity_kind="SUPERVISION",
                entity_id=self._instance_id,
                payload={"reason": reason, "peer": peer.to_dict(), "at": _iso(utc_now())},
            )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._mark_ledger_failure_locked(exc)

    def require_control(self) -> None:
        if self.observe_only:
            raise ControlPlaneError(
                "OBSERVATION_ONLY",
                "This diagnostic socket has no action or stop targets. Use the control daemon.",
            )

    def _require_running(self) -> None:
        with self._lock:
            if not self._running:
                raise ControlPlaneError("DAEMON_STOPPING", "rosclawd is not accepting work")

    @staticmethod
    def _require_daemon_uid(peer: PeerCredentials, operation: str) -> None:
        if peer.uid != os.geteuid():
            raise ControlPlaneError(
                "PERMISSION_DENIED",
                f"Only the rosclawd service UID may {operation}",
            )

    @staticmethod
    def _reason(value: str, field: str) -> str:
        if not isinstance(value, str) or not value.strip() or len(value) > 1024:
            raise ControlPlaneError(
                "INVALID_ARGUMENT",
                f"{field} must contain 1 to 1024 characters",
            )
        return value.strip()

    @staticmethod
    def _identifier(value: str, field: str) -> str:
        if (
            not isinstance(value, str)
            or not value.strip()
            or len(value) > 256
            or not value.isprintable()
        ):
            raise ControlPlaneError(
                "INVALID_ARGUMENT",
                f"{field} must contain 1 to 256 printable characters",
            )
        return value.strip()

    def _mark_ledger_failure_locked(self, error: Exception) -> None:
        self._ledger_write_failed = True
        self._ledger_failure = f"{type(error).__name__}: {error}"[:512]
        logger.error("rosclawd durable ledger failed: %s", self._ledger_failure)

    def _read_ledger_status(self) -> dict[str, Any] | None:
        if self.ledger is None:
            return None
        try:
            status = self.ledger.status()
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._mark_ledger_failure_locked(exc)
            status = {
                "schema_version": "rosclaw.daemon.ledger.v1",
                "path": str(self.ledger.path),
                "anchor_path": str(self.ledger.anchor_path),
                "key_path": str(self.ledger.key_path),
                "integrity_verified": False,
            }
        return status

    def _persist_terminal_job(self, job: _ActionJob) -> None:
        if self.ledger is None:
            return
        if job.receipt is None or job.finished_at is None:
            raise LedgerIntegrityError("terminal daemon action is missing receipt metadata")
        # Bind the decision to export a fault to this event. Re-exporting an
        # older ledger must not change its immutable fact when the list grows.
        fault = primary_fault(job.receipt.get("errors"))
        self.ledger.append(
            "ACTION_TERMINAL",
            entity_kind="ACTION",
            entity_id=job.action.action_id,
            payload={
                "scheduler_state": job.state,
                # Recovery cannot reconstruct heartbeats lost with the process.
                **(
                    {"lease_checkpoint": job.lease_checkpoint()}
                    if job.lease_history_complete
                    else {}
                ),
                "finished_at": _iso(job.finished_at),
                "receipt": job.receipt,
                **({"fault_code": fault} if fault else {}),
            },
        )

    def _restore_jobs_from_ledger(self) -> None:
        assert self.ledger is not None
        required = self._restore_recovery_from_ledger()
        pending = set(self._recovery_real_action_ids)
        # The entity index groups interleaved histories. Validate every transition,
        # including older jobs that will be reloaded on demand after startup.
        history = self.ledger.recovery_events("ACTION", group_by_id=True)
        recent: list[tuple[int, _ActionJob]] = []
        active: list[tuple[int, _ActionJob]] = []
        for action_id, group in groupby(history, key=lambda event: event.entity_id):
            events = iter(group)
            first = next(events)
            job = self._decode_persisted_job(chain((first,), events))
            if required.pop(action_id, False) and job.action.execution_mode is not ExecutionMode.REAL:
                raise LedgerIntegrityError("persisted recovery requirement is invalid")
            entry = (first.sequence, job)
            if job.receipt is None or action_id in pending:
                active.append(entry)
            elif len(recent) < self._max_retained_actions:
                heapq.heappush(recent, entry)
            else:
                heapq.heappushpop(recent, entry)
                self._evicted_actions += 1
        if required:
            raise LedgerIntegrityError("persisted recovery requirement is invalid")
        # Preserve submission order for cancellation, eviction and unknown outcomes.
        for _, job in sorted(active + recent):
            self._jobs[job.action.action_id] = job

    @contextlib.contextmanager
    def _locked_job(self, action_id: str) -> Iterator[_ActionJob | None]:
        """Keep owner/ref checks atomic without blocking the watchdog on a cache miss."""
        with self._lock:
            job = self._jobs.get(action_id)
            if job is None and action_id == self._submitting:
                raise ControlPlaneError(
                    "OUTCOME_UNKNOWN", "Admission pending. Recheck the original ID."
                )
            if job is not None or self.ledger is None:
                yield job
                return

        # Admission publishes to the journal before the in-memory queue. Never
        # mutate an incomplete snapshot if admission or eviction raced the read.
        history = self._load_persisted_job(action_id)
        with self._lock:
            live = self._jobs.get(action_id)
            if live is None and (
                action_id == self._submitting or (history is not None and history.receipt is None)
            ):
                raise ControlPlaneError(
                    "OUTCOME_UNKNOWN",
                    "No live owner for unfinished history. Recheck the original ID.",
                )
            yield live or history

    def _load_persisted_job(self, action_id: str) -> _ActionJob | None:
        if self.ledger is None:
            return None
        try:
            events = self.ledger.events(entity_kind="ACTION", entity_id=action_id)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._mark_ledger_failure_locked(exc)
            raise ControlPlaneError(
                "LEDGER_UNAVAILABLE",
                "rosclawd could not verify its durable action history",
            ) from exc
        return self._decode_persisted_job(events) if events else None

    @staticmethod
    def _decode_persisted_job(events: Iterable[LedgerEvent]) -> _ActionJob:
        job: _ActionJob | None = None
        for event in events:
            if job is not None and event.entity_id != job.action.action_id:
                raise LedgerIntegrityError("persisted action event scope is inconsistent")
            if event.event_type == "ACTION_SUBMITTED":
                if job is not None:
                    raise LedgerIntegrityError("persisted action has duplicate submission events")
                raw_action = event.payload.get("action")
                raw_peer = event.payload.get("peer")
                if "action_ref" in event.payload and not valid_action_ref(
                    event.payload["action_ref"]
                ):
                    raise LedgerIntegrityError("persisted action reference is invalid")
                if not isinstance(raw_action, dict) or not isinstance(raw_peer, dict):
                    raise LedgerIntegrityError("persisted action submission is invalid")
                try:
                    action = ActionEnvelope.from_dict(raw_action)
                    intent_hash = action_intent_hash(action)
                    peer = PeerCredentials(
                        pid=_persisted_int(raw_peer.get("pid"), "peer.pid"),
                        uid=_persisted_int(raw_peer.get("uid"), "peer.uid"),
                        gid=_persisted_int(raw_peer.get("gid"), "peer.gid"),
                    )
                    submitted_at = parse_record_time(
                        event.payload.get("submitted_at"),
                        "submitted_at",
                    )
                    raw_lease = event.payload.get("action_lease")
                    if raw_lease is None:
                        last_renewed_at = submitted_at
                        lease_expires_at = submitted_at + timedelta(
                            milliseconds=action.lease_ttl_ms
                        )
                    else:
                        if not isinstance(raw_lease, dict):
                            raise ValueError("action_lease must be an object")
                        if "activation" in raw_lease and (
                            action.execution_mode is not ExecutionMode.SHADOW
                            or raw_lease["activation"] != "after_commit"
                            or raw_lease.get("active") is not False
                        ):
                            raise ValueError("invalid deferred lease")
                        last_renewed_at = parse_record_time(
                            raw_lease.get("last_renewed_at"),
                            "action_lease.last_renewed_at",
                        )
                        lease_expires_at = parse_record_time(
                            raw_lease.get("expires_at"),
                            "action_lease.expires_at",
                        )
                        if (
                            raw_lease.get("ttl_ms") != action.lease_ttl_ms
                            or raw_lease.get("renew_interval_ms") != action.renew_interval_ms
                            or lease_expires_at <= last_renewed_at
                        ):
                            raise ValueError("action_lease does not match action contract")
                except (KeyError, TypeError, ValueError) as exc:
                    raise LedgerIntegrityError("persisted action submission is invalid") from exc
                if action.action_id != event.entity_id:
                    raise LedgerIntegrityError(
                        "persisted action id does not match its ledger entity"
                    )
                job = _ActionJob(
                    action=action,
                    peer=peer,
                    intent_hash=intent_hash,
                    envelope_digest=fact_digest(action.to_dict()),
                    submitted_at=submitted_at,
                    action_ref=event.payload.get("action_ref"),
                    last_lease_renewed_at=last_renewed_at,
                    lease_expires_at=lease_expires_at,
                    lease_history_complete=False,
                )
                continue
            if job is None:
                raise LedgerIntegrityError("persisted action transition precedes submission")
            if event.event_type == "ACTION_STARTED":
                if job.state != "QUEUED":
                    raise LedgerIntegrityError("persisted action has an invalid start transition")
                job.restore_checkpoint(event.payload)
                job.state = "RUNNING"
                job.started_at = parse_record_time(
                    event.payload.get("started_at"),
                    "started_at",
                )
                continue
            if event.event_type == "ACTION_PUBLISH_ADMISSION":
                if (
                    job.state != "RUNNING"
                    or job.publication_reserved
                    or event.entity_id != job.action.action_id
                    or not valid_publication_attempt(job.action, event.payload)
                ):
                    raise LedgerIntegrityError("persisted publication attempt is invalid")
                job.publication_reserved = True
                job.publication_attempt = dict(event.payload)
                continue
            if event.event_type == "ACTION_CANCEL_REQUESTED":
                if job.state != "RUNNING" or job.cancel_requested:
                    raise LedgerIntegrityError("persisted action has an invalid cancel request")
                job.restore_checkpoint(event.payload)
                job.cancel_requested = True
                continue
            if event.event_type == "ACTION_TERMINAL":
                scheduler_state = event.payload.get("scheduler_state")
                receipt = event.payload.get("receipt")
                if (
                    job.state not in {"QUEUED", "RUNNING"}
                    or scheduler_state not in {"FINISHED", "CANCELLED"}
                    or not isinstance(receipt, dict)
                ):
                    raise LedgerIntegrityError("persisted action terminal event is invalid")
                _validate_terminal_receipt(job, receipt, str(scheduler_state))
                job.restore_checkpoint(event.payload, terminal=True)
                job.state = str(scheduler_state)
                job.finished_at = parse_record_time(
                    event.payload.get("finished_at"),
                    "finished_at",
                )
                job.receipt = receipt
                continue
            raise LedgerIntegrityError(f"unsupported action ledger event: {event.event_type!r}")
        if job is None:
            raise LedgerIntegrityError("persisted action has no submission event")
        return job

    def _restore_recovery_from_ledger(self) -> dict[str, bool]:
        """Return every referenced action and whether it must be REAL, even after review."""
        assert self.ledger is not None
        required: dict[str, bool] = {}
        for event in self.ledger.recovery_events("RECOVERY", entity_id="rosclawd"):
            if event.event_type == "RECOVERY_REQUIRED":
                try:
                    action_ids = _persisted_string_list(
                        event.payload.get("action_ids"),
                        "action_ids",
                    )
                    real_action_ids = _persisted_string_list(
                        event.payload.get("real_action_ids"),
                        "real_action_ids",
                    )
                    parse_record_time(event.payload.get("required_at"), "required_at")
                except (TypeError, ValueError) as exc:
                    raise LedgerIntegrityError("persisted recovery requirement is invalid") from exc
                if (
                    event.payload.get("reason") != "interrupted_real_action_outcome_unknown"
                    or not set(real_action_ids).issubset(action_ids)
                ):
                    raise LedgerIntegrityError("persisted recovery requirement is invalid")
                for action_id in action_ids:
                    required.setdefault(action_id, False)
                required.update(dict.fromkeys(real_action_ids, True))
                if self._recovery_required and (
                    not set(self._recovery_action_ids).issubset(action_ids)
                    or not set(self._recovery_real_action_ids).issubset(real_action_ids)
                ):
                    raise LedgerIntegrityError(
                        "persisted recovery requirement discards pending review"
                    )
                self._merge_recovery_requirement_locked(action_ids, real_action_ids)
                continue
            if event.event_type == "RECOVERY_ACKNOWLEDGED":
                if not self._recovery_required:
                    raise LedgerIntegrityError(
                        "persisted recovery acknowledgement has no pending requirement"
                    )
                try:
                    acknowledged_action_ids = _persisted_string_list(
                        event.payload.get("action_ids"),
                        "action_ids",
                    )
                    acknowledged_real_action_ids = _persisted_string_list(
                        event.payload.get("real_action_ids"),
                        "real_action_ids",
                    )
                    parse_record_time(
                        event.payload.get("acknowledged_at"),
                        "acknowledged_at",
                    )
                    # Legacy entries predate generation-bound acknowledgement.
                    if "review_id" in event.payload or "daemon_instance_id" in event.payload:
                        generation = event.payload.get("daemon_instance_id")
                        if (
                            not isinstance(generation, str)
                            or not generation.strip()
                            or event.payload.get("review_id") != self._review_id_locked(generation)
                        ):
                            raise ValueError("recovery review does not match the pending set")
                    reason = event.payload.get("reason")
                    peer = event.payload.get("peer")
                    if not isinstance(peer, dict):
                        raise ValueError("peer must be an object")
                    persisted_peer = PeerCredentials(
                        pid=_persisted_int(peer.get("pid"), "peer.pid"),
                        uid=_persisted_int(peer.get("uid"), "peer.uid"),
                        gid=_persisted_int(peer.get("gid"), "peer.gid"),
                    )
                except (TypeError, ValueError) as exc:
                    raise LedgerIntegrityError(
                        "persisted recovery acknowledgement is invalid"
                    ) from exc
                if (
                    acknowledged_action_ids != self._recovery_action_ids
                    or acknowledged_real_action_ids != self._recovery_real_action_ids
                    or not isinstance(reason, str)
                    or not reason.strip()
                    or len(reason) > 1024
                    or persisted_peer.uid != os.geteuid()
                ):
                    raise LedgerIntegrityError("persisted recovery acknowledgement is invalid")
                self._recovery_required = False
                self._recovery_action_ids = []
                self._recovery_real_action_ids = []
                continue
            raise LedgerIntegrityError(f"unsupported recovery ledger event: {event.event_type!r}")
        return required

    def _record_recovery(self, newly_unknown: list[str]) -> None:
        with self._recovery_writer:
            with self._lock:
                if self._recovery_required and set(newly_unknown).issubset(
                    self._recovery_real_action_ids
                ):
                    return
                # Publish the fence first. No acknowledgement can pass the
                # writer until the requirement is durable or the ledger failed.
                self._merge_recovery_requirement_locked(newly_unknown, newly_unknown)
                action_ids = list(self._recovery_action_ids)
                real_action_ids = list(self._recovery_real_action_ids)
            if self.ledger is None:
                return
            try:
                self.ledger.append(
                    "RECOVERY_REQUIRED",
                    entity_kind="RECOVERY",
                    entity_id="rosclawd",
                    payload={
                        "action_ids": action_ids,
                        "real_action_ids": real_action_ids,
                        "required_at": _iso(utc_now()),
                        "reason": "interrupted_real_action_outcome_unknown",
                    },
                )
            except Exception as exc:
                with self._lock:
                    self._mark_ledger_failure_locked(exc)
                raise

    def _recover_incomplete_jobs_locked(self) -> None:
        if self.ledger is None:
            return
        incomplete = [job for job in self._jobs.values() if job.state in {"QUEUED", "RUNNING"}]
        unknown_real = [
            job
            for job in incomplete
            if job.state == "RUNNING" and job.action.execution_mode is ExecutionMode.REAL
        ]
        if unknown_real:
            self._record_recovery([job.action.action_id for job in unknown_real])
        if self._recovery_required:
            try:
                self._stop_now(
                    "rosclawd restart has pending interrupted REAL action recovery",
                    source="rosclawd.restart_recovery",
                    timeout_sec=1.0,
                )
            except Exception:  # noqa: BLE001
                logger.exception("rosclawd restart recovery E-Stop request failed")

        for job in incomplete:
            was_running = job.state == "RUNNING"
            if was_running and job.action.execution_mode is ExecutionMode.REAL:
                code = "DAEMON_RESTART_OUTCOME_UNKNOWN"
                message = (
                    "rosclawd restarted after REAL dispatch began. The physical outcome is "
                    "unknown; E-Stop was requested and operator review is required."
                )
                final_state = ActionState.FAILED
            elif was_running:
                code = "DAEMON_RESTART_INTERRUPTED"
                message = "rosclawd restarted before the action produced a terminal receipt."
                final_state = ActionState.FAILED
            else:
                code = "DAEMON_RESTART_CANCELLED_BEFORE_DISPATCH"
                message = (
                    "rosclawd restarted while the action was queued; no executor dispatch "
                    "is claimed."
                )
                final_state = ActionState.CANCELLED
            self._reject(job, final_state, code, message, recovering=True)

    def _merge_recovery_requirement_locked(
        self,
        action_ids: list[str],
        real_action_ids: list[str],
    ) -> None:
        self._recovery_required = True
        self._recovery_action_ids = sorted(set(self._recovery_action_ids).union(action_ids))
        self._recovery_real_action_ids = sorted(
            set(self._recovery_real_action_ids).union(real_action_ids)
        )

    def _evict_terminal_jobs_locked(self, *, reserve_slot: bool = True) -> None:
        """Bound memory while durable history retains action-ID replay protection."""

        target = max(0, self._max_retained_actions - (1 if reserve_slot else 0))
        if len(self._jobs) <= target:
            return
        for action_id, job in list(self._jobs.items()):
            if len(self._jobs) <= target:
                break
            if job.state not in {"FINISHED", "CANCELLED"}:
                continue
            if job.action.execution_mode is ExecutionMode.REAL and self.ledger is None:
                continue
            self._jobs.pop(action_id, None)
            discard = getattr(self.runtime.action_gateway, "discard_receipt", None)
            if callable(discard):
                discard(action_id)
            self._evicted_actions += 1

    @staticmethod
    def _require_job_owner(
        job: _ActionJob,
        peer: PeerCredentials | None,
    ) -> None:
        if peer is None or peer.uid in {job.peer.uid, os.geteuid()}:
            return
        raise ControlPlaneError(
            "ACTION_OWNERSHIP_MISMATCH",
            "The authenticated Unix peer does not own this action.",
        )


def _validated_action(action: ActionEnvelope) -> ActionEnvelope:
    """Detach and recheck mutable in-process requests before any durable state change."""
    try:
        return action.detached()
    except (TypeError, ValueError, AttributeError, KeyError, OverflowError, RecursionError) as exc:
        raise ControlPlaneError("INVALID_ACTION", "Invalid action envelope") from exc


def _iso(value: datetime | None) -> str | None:
    return value.isoformat().replace("+00:00", "Z") if value is not None else None


def _persisted_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"persisted {field} must be a non-negative integer")
    return value


def _persisted_string_list(value: Any, field: str) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and bool(item) for item in value)
        or value != sorted(set(value))
    ):
        raise ValueError(f"persisted {field} must be a sorted unique non-empty string list")
    return list(value)


def _receipt_snapshot(value: Any) -> dict[str, Any]:
    # Reject lossy conversions (e.g. integer keys) before JSON normalizes them.
    check_json_fields(value)
    snapshot = json.loads(fact_json(value))
    if not isinstance(snapshot, dict):
        raise ValueError("Receipt must be a JSON object")
    return snapshot


def _validate_terminal_receipt(
    job: _ActionJob,
    receipt: dict[str, Any],
    scheduler_state: str,
) -> None:
    try:
        validate_terminal_receipt(job.action, receipt, scheduler_state, job.publication_attempt)
    except (ValueError, TypeError, OverflowError, KeyError) as exc:
        raise LedgerIntegrityError(str(exc)) from exc


__all__ = ["ControlPlaneError", "DaemonControlPlane", "SupervisionState"]
