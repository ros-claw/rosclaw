"""Execute an App exclusively through rosclawd ActionEnvelope calls."""

from __future__ import annotations

import contextlib
import re
import uuid
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from rosclaw.app.expressions import resolve, validate_template, verify_rule
from rosclaw.app.schema import AppManifest, WorkflowStep
from rosclaw.daemon.client import DaemonClient, DaemonClientError, check_action_ticket, recheck_rgbd
from rosclaw.interaction.guarded import REVIEW_SECONDS
from rosclaw.interaction.inventory import ActionInventory
from rosclaw.interaction.results import public_action_result, safe_arguments
from rosclaw.kernel import (
    ActionEnvelope,
    EvidenceLevel,
    ExecutionMode,
    VerificationPolicy,
)
from rosclaw.kernel.contracts import PackContractError, pack_input_contract
from rosclaw.kernel.receipt import validate_terminal_receipt
from rosclaw.operator.store import proposal_id
from rosclaw.utils.files import check_json_fields

APP_RUN_SCHEMA_VERSION = "rosclaw.app.run.v1"


class AppClient(Protocol):
    def create_session(
        self,
        *,
        session_id: str,
        actor_id: str,
        agent_framework: str,
        body_scope: list[str],
        capability_scope: list[str],
        ttl_ms: int = 30_000,
    ) -> dict[str, Any]: ...
    def request_action(self, action: ActionEnvelope) -> dict[str, Any]: ...
    def wait_for_action(self, action_id: str, *, timeout_sec: float) -> dict[str, Any]: ...
    def close_session(self, session_id: str, *, reason: str) -> dict[str, Any]: ...


@dataclass
class AppRunResult:
    app: str
    status: str
    session_id: str
    execution_mode: ExecutionMode
    action_ids: list[str] = field(default_factory=list)
    receipts: list[dict[str, Any]] = field(default_factory=list)
    verification: list[dict[str, Any]] = field(default_factory=list)
    error: dict[str, str] | None = None
    schema_version: str = APP_RUN_SCHEMA_VERSION
    proposal_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "app": self.app,
            "status": self.status,
            "action_ids": list(self.action_ids),
            "proposal_ids": list(self.proposal_ids),
            "usable_for_real_execution": False,
            "execution_mode": self.execution_mode.value,
            "trust_level": _run_trust(self.execution_mode, self.receipts, self.status),
            "receipts": public_action_result(self.receipts),
            "verification": self.verification,
            "error": (
                {
                    "code": "APP_RUN_FAILED",
                    "message": "Check App parameters and daemon availability",
                }
                if self.error and self.error["code"] == "APP_RUN_FAILED"
                else self.error
            ),
        }


class AppRunner:
    def __init__(self, client: AppClient) -> None:
        self.client = client

    def run(
        self,
        manifest: AppManifest,
        *,
        body_id: str,
        body_snapshot_hash: str = "",
        execution_mode: ExecutionMode,
        principal_id: str = "",
        permits: dict[str, str] | None = None,
        inputs: dict[str, Any] | None = None,
        on_pending: Callable[[str, str], None] | None = None,
    ) -> AppRunResult:
        mode = ExecutionMode(execution_mode)
        inventory = getattr(self.client, "get_capability_inventory", None)
        physical = mode in {ExecutionMode.SHADOW, ExecutionMode.REAL}
        if physical and not body_snapshot_hash and not callable(inventory):
            raise ValueError("Shadow and REAL App runs require body_snapshot_hash")
        session_id = f"app_{manifest.metadata.name}_{uuid.uuid4().hex[:16]}"
        result = AppRunResult(
            app=manifest.metadata.name,
            status="running",
            session_id=session_id,
            execution_mode=mode,
        )
        if principal_id or permits:
            result.status = "failed"
            result.error = {
                "code": "APP_OPERATOR_CLAIMS_FORBIDDEN",
                "message": "Remove --principal and --permit. Only the operator can approve an exact step.",
            }
            return result
        daemon = self.client if isinstance(self.client, DaemonClient) else None
        if mode is ExecutionMode.REAL and (daemon is None or not callable(inventory)):
            result.status = "failed"
            result.error = {
                "code": "APP_GUARDED_CLIENT_REQUIRED",
                "message": "REAL steps require a guarded daemon connection.",
            }
            return result
        try:
            # Both the caller and a subsequent action may hold mutable objects.
            manifest = AppManifest.model_validate(deepcopy(manifest.model_dump(by_alias=True)))
            parameters = deepcopy(inputs) if inputs is not None else {}
            if not isinstance(parameters, dict):
                raise ValueError("Expected an object")
            check_json_fields(parameters)
            if not safe_arguments(parameters) or any(
                not safe_arguments(step.input) for step in manifest.workflow
            ):
                raise ValueError("Private parameters are forbidden")
            manifest.check_inputs(parameters)
        except (TypeError, ValueError, RecursionError):
            result.status = "failed"
            result.error = {
                "code": "APP_INPUT_INVALID",
                "message": "Check App workflow and input references",
            }
            return result
        if manifest.requires.modes and mode.value not in manifest.requires.modes:
            result.status = "failed"
            result.error = {
                "code": "APP_MODE_FORBIDDEN",
                "message": "Select a mode allowed by this App",
            }
            return result
        context: dict[str, Any] = {"input": parameters}
        binding = None
        levels: dict[str, EvidenceLevel] = {}
        if physical and callable(inventory):
            try:
                binding = ActionInventory.select(
                    inventory(),
                    body_id,
                    body_snapshot_hash,
                    require_configured=mode is ExecutionMode.REAL,
                )
                if binding is not None:
                    levels = _preflight(manifest, context, binding, mode)
                    body_snapshot_hash = binding.body["body_snapshot_hash"]
            except PackContractError as exc:
                return _pack_failure(result, exc)
            except (DaemonClientError, OSError, ValueError, TypeError, KeyError):
                result.status = "failed"
                result.error = {
                    "code": "APP_INVENTORY_UNAVAILABLE",
                    "message": "Check rosclawd and the configured Body",
                }
                return result
        guarded = mode is ExecutionMode.REAL
        try:
            with contextlib.ExitStack() as cleanup:
                if not guarded:
                    self._open_session(manifest, body_id, session_id, daemon, cleanup)
                return self._steps(
                    result,
                    manifest,
                    body_id,
                    body_snapshot_hash,
                    context,
                    binding,
                    levels,
                    daemon,
                    on_pending,
                )
        except PackContractError as exc:
            return _pack_failure(result, exc)
        except Exception as exc:  # noqa: BLE001 - retain diagnostics privately
            result.status = "failed"
            result.error = {
                "code": "APP_RUN_FAILED",
                "message": f"{type(exc).__name__}: {exc}"[:1024],
            }
            return result

    def _open_session(
        self,
        manifest: AppManifest,
        body_id: str,
        session_id: str,
        daemon: DaemonClient | None,
        cleanup: contextlib.ExitStack,
    ) -> None:
        """Install cleanup before the RPC. Only this attempt may close a daemon Session."""
        max_timeout = max(step.timeout_sec for step in manifest.workflow)
        creation_id = uuid.uuid4().hex

        def release() -> None:
            with contextlib.suppress(Exception):
                if daemon is not None:
                    daemon.close_owned_session(
                        session_id, creation_id=creation_id, reason="app_run_finished"
                    )
                else:
                    self.client.close_session(session_id, reason="app_run_finished")

        cleanup.callback(release)
        options: dict[str, Any] = {
            "session_id": session_id,
            "actor_id": f"rosclaw-app:{manifest.metadata.name}",
            "agent_framework": "rosclaw-app",
            "body_scope": [body_id],
            "capability_scope": manifest.requires.capabilities,
            "ttl_ms": min(3_600_000, max(10_000, int(max_timeout * 1000) + 1_000)),
        }
        if daemon is not None:
            response = daemon.create_session(**options, creation_id=creation_id)
            if response["session_created_by_request"] is not True:
                raise ValueError("Session belongs to a different invocation")
        else:
            self.client.create_session(**options)

    def _steps(
        self,
        result: AppRunResult,
        manifest: AppManifest,
        body_id: str,
        body_snapshot_hash: str,
        context: dict[str, Any],
        binding: ActionInventory | None,
        levels: dict[str, EvidenceLevel],
        daemon: DaemonClient | None,
        on_pending: Callable[[str, str], None] | None,
    ) -> AppRunResult:
        mode = result.execution_mode
        guarded = mode is ExecutionMode.REAL
        for index, step in enumerate(manifest.workflow):
            arguments = WorkflowStep.model_validate(
                {"call": step.call, "input": resolve(step.input, context)}
            ).input
            action = ActionEnvelope(
                actor_id=f"rosclaw-app:{manifest.metadata.name}",
                agent_framework="rosclaw-app",
                session_id=f"{result.session_id}_{index}" if guarded else result.session_id,
                body_id=body_id,
                body_snapshot_hash=body_snapshot_hash,
                capability_id=step.call,
                arguments=arguments,
                execution_mode=mode,
                risk_class="high" if guarded else "medium",
                deadline_at=datetime.now(UTC)
                + timedelta(seconds=step.timeout_sec + (REVIEW_SECONDS if guarded else 0)),
                lease_ttl_ms=max(1_000, min(10_000, int(step.timeout_sec * 1000))),
                renew_interval_ms=max(
                    100,
                    min(3_000, int(step.timeout_sec * 1000 / 3)),
                ),
                verification_policy=VerificationPolicy(
                    required_evidence=levels.get(
                        step.call,
                        EvidenceLevel.PHYSICALLY_OBSERVED
                        if mode is ExecutionMode.REAL
                        else EvidenceLevel.REQUESTED,
                    ),
                    timeout_sec=step.timeout_sec,
                ),
            )
            if binding is not None:
                action = binding.bind(action)
            result.action_ids.append(action.action_id)
            tracked_ref = None
            try:
                if guarded:
                    if binding is None or daemon is None:
                        raise ValueError("Guarded actions require the configured daemon")
                    result.proposal_ids.append(proposal_id(action.action_id))
                    status = daemon.request_guarded_action(
                        action.detached(),
                        expected_daemon_instance_id=binding.daemon_instance_id,
                        on_pending=on_pending,
                    )
                    check_action_ticket(status, action)
                else:
                    status = self.client.request_action(action.detached())
                    check_action_ticket(status, action, admission=True)
                    if not status["action_created_by_request"]:
                        raise ValueError("Unowned admission")
                    tracked_ref = status.get("action_ref")
                    if status["state"] in {"QUEUED", "RUNNING"}:
                        timeout = step.timeout_sec + 1.0
                        if daemon is not None:
                            status = daemon.wait_for_action(
                                action.action_id, timeout_sec=timeout, expected_action_ref=tracked_ref
                            )
                        else:
                            status = self.client.wait_for_action(action.action_id, timeout_sec=timeout)
                        check_action_ticket(status, action)
                receipt = deepcopy(status["receipt"])
                if not isinstance(receipt, dict):
                    raise ValueError("Missing terminal receipt")
                validate_terminal_receipt(
                    action, receipt, status["state"], status.get("publication_attempt")
                )
            except (
                DaemonClientError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                OverflowError,
            ) as exc:
                result.status = "failed"
                code = exc.code if guarded and isinstance(exc, DaemonClientError) else ""
                if code in {"PROPOSAL_DECLINED", "PROPOSAL_EXPIRED", "PROPOSAL_CANCELLED"}:
                    result.error = {
                        "code": code,
                        "message": "Review ended without granting permission.",
                    }
                elif code in {
                    "DAEMON_UPGRADE_REQUIRED",
                    "GUARDED_BOUNDARY_UNAVAILABLE",
                    "RUNTIME_DISARMED",
                    "PROPOSAL_DAEMON_GENERATION_MISMATCH",
                    "PROPOSAL_LEDGER_REQUIRED",
                    "CAPABILITY_NOT_READY",
                    "INVALID_PROPOSAL_DISPLAY",
                    "BODY_SNAPSHOT_REQUIRED",
                    "ROBOT_PACK_BODY_SNAPSHOT_MISMATCH",
                }:
                    result.error = {
                        "code": code,
                        "message": "Check daemon version, security boundary, Body and operator preflight.",
                    }
                else:
                    result.error = {
                        "code": code if code == "OPERATOR_DECISION_UNKNOWN" else "OUTCOME_UNKNOWN",
                        "message": "Check the original action ID before continuing. No step was retried.",
                    }
                return result
            finally:
                if daemon is not None and tracked_ref is not None:
                    daemon.stop_tracking_action_lease(action.action_id, expected_action_ref=tracked_ref)
            result.receipts.append(receipt)
            if receipt["errors"] or not _completed(mode, receipt):
                result.status = "failed"
                result.error = {
                    "code": "APP_STEP_FAILED",
                    "message": f"Capability {step.call!r} did not complete",
                }
                return result
            if guarded and action.capability_id == "camera.capture_rgbd" and daemon is not None:
                try:
                    recheck_rgbd(daemon, action.action_id, receipt)
                except (DaemonClientError, OSError, ValueError, TypeError, KeyError):
                    result.status = "failed"
                    result.error = {
                        "code": "APP_CAPTURE_UNVERIFIED",
                        "message": "Original RGB-D files could not be verified. Check this receipt before continuing.",
                    }
                    return result
            if step.save_as:
                context[step.save_as] = public_action_result(receipt)
                checks = [
                    verify_rule(rule, context)
                    for rule in manifest.verification.require
                    if rule.startswith(step.save_as + ".")
                ]
                result.verification.extend(checks)
                if any(not check["passed"] for check in checks):
                    result.status = "failed"
                    result.error = {
                        "code": "APP_VERIFICATION_FAILED",
                        "message": f"Receipt checks failed at step {index + 1} ({step.call})",
                    }
                    return result
        result.status = "success"
        return result


def _preflight(
    manifest: AppManifest, context: dict[str, Any], binding: ActionInventory, mode: ExecutionMode
) -> dict[str, EvidenceLevel]:
    levels = {}
    known = {"input"}
    for step in manifest.workflow:
        descriptor = binding.capabilities.get(step.call, {})
        level, validator = pack_input_contract(descriptor, mode.value)
        binding.check_executor(step.call, mode.value)
        if mode is ExecutionMode.REAL and not level.meets(EvidenceLevel.PHYSICALLY_OBSERVED):
            raise PackContractError(
                "ROBOT_PACK_EVIDENCE_MISMATCH", "Physical verification required"
            )
        if mode is ExecutionMode.REAL:
            binding.require_ready(step.call)
            if descriptor.get("preflight_verification"):
                raise PackContractError(
                    "APP_PREFLIGHT_REQUIRED", "This capability needs separate verification evidence"
                )
        levels[step.call] = level
        try:
            validate_template(validator, resolve(step.input, context, available=known), step.input)
        except (ValueError, TypeError, RecursionError, ArithmeticError) as exc:
            raise PackContractError(
                "ROBOT_PACK_ARGUMENTS_INVALID", "Invalid App arguments"
            ) from exc
        if step.save_as:
            known.add(step.save_as)
    return levels


def _pack_failure(result: AppRunResult, exc: PackContractError) -> AppRunResult:
    code = (
        exc.code
        if re.fullmatch(r"[A-Z][A-Z0-9_]{1,79}", exc.code)
        else "ROBOT_PACK_CONTRACT_INVALID"
    )
    result.status = "failed"
    result.error = {
        "code": code,
        "message": "Check the configured Body, supported modes, executor and capability input schema",
    }
    return result


def _completed(mode: ExecutionMode, receipt: dict[str, Any]) -> bool:
    if mode is ExecutionMode.FIXTURE:
        # A fixture can verify its declared slice while remaining degraded.
        verification = receipt.get("verification_result")
        return (
            receipt["final_state"] == "DEGRADED"
            and isinstance(verification, dict)
            and verification.get("passed") is True
            and verification.get("success", True) is True
        )
    return receipt["final_state"] == "COMPLETED"


def _run_trust(mode: ExecutionMode, receipts: list[dict[str, Any]], status: str) -> str:
    if not receipts:
        return "UNAVAILABLE"
    if (
        mode is ExecutionMode.REAL
        and status == "success"
        and all(
            receipt.get("trust_level") == "VERIFIED"
            and receipt.get("usable_for_real_execution") is True
            for receipt in receipts
        )
    ):
        return "VERIFIED"
    if mode is ExecutionMode.SIMULATION:
        return "SIMULATED"
    if mode is ExecutionMode.FIXTURE:
        return "SYNTHETIC"
    return "UNVERIFIED"


__all__ = ["APP_RUN_SCHEMA_VERSION", "AppClient", "AppRunResult", "AppRunner"]
