"""Asynchronous host API for state, admission, control, and receipts."""

from __future__ import annotations

from collections.abc import Awaitable
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from rosclaw.daemon.client import DEFAULT_DAEMON_TIMEOUT_SEC, DaemonClient
from rosclaw.harness.contracts import action_result
from rosclaw.harness.errors import HarnessError
from rosclaw.mcp.schemas.common import MCPError

if TYPE_CHECKING:
    from rosclaw.interaction import ActionDisplay
    from rosclaw.mcp.adapters.runtime_client import RuntimeClient


class HarnessClient:
    """Reuse the host supervisor and open a fresh authenticated socket for every RPC.

    Keep the client open while its actions may run. Leaving the async context
    releases sessions managed by this host so the daemon can apply its orphan
    policy. A fresh client can query the same daemon action IDs.
    """

    def __init__(
        self,
        *,
        socket_path: str | Path | None = None,
        expected_daemon_uid: int | None = None,
        rpc_timeout_sec: float = DEFAULT_DAEMON_TIMEOUT_SEC,
        project_root: Path | None = None,
        robot_id: str | None = None,
        runtime: RuntimeClient | None = None,
    ) -> None:
        if runtime is None:
            from rosclaw.mcp.adapters.runtime_client import RuntimeClient

            runtime = RuntimeClient(
                project_root=project_root or Path.cwd(),
                robot_id=robot_id,
                runtime_profile={},
                daemon_client=DaemonClient(
                    socket_path=socket_path,
                    timeout_sec=rpc_timeout_sec,
                    expected_daemon_uid=expected_daemon_uid,
                ),
                supervise_real=True,
            )
        self._runtime = runtime

    @property
    def robot_id(self) -> str:
        return self._runtime.robot_id

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Release this host's action supervision."""
        await self._runtime.aclose()

    @staticmethod
    async def _call(
        operation: str, call: Awaitable[dict[str, Any]], *, read_only: bool = False
    ) -> dict[str, Any]:
        try:
            return await call
        except (MCPError, TypeError, ValueError) as exc:
            raise HarnessError.from_error(exc, operation=operation, read_only=read_only) from exc

    async def get_robot_state(self) -> dict[str, Any]:
        """Read the daemon-owned observation and its provenance."""
        return await self._call("get_robot_state", self._runtime.get_robot_state(), read_only=True)

    async def capabilities(self, *, status: str = "all") -> dict[str, Any]:
        """Report configured body capabilities and daemon-reported executor registration."""
        try:
            body = await self._call(
                "capabilities", self._runtime.list_body_capabilities(status=status), read_only=True
            )
        except HarnessError as exc:
            body = {"capabilities": {}, "body_catalog_error": exc.code}
        try:
            runtime = await self._call(
                "capabilities", self._runtime.get_runtime_status(), read_only=True
            )
        except HarnessError as exc:
            return {
                **body,
                "registered_executors": [],
                "backend_status": "UNKNOWN",
                "backend_error": exc.code,
                "usable_for_real_execution": False,
            }
        executors = runtime.get("registered_executors")
        backend_status = "UNKNOWN"
        if isinstance(executors, list) and runtime.get("running") is True:
            backend_status = "REGISTERED" if executors else "BACKEND_UNAVAILABLE"
        return {
            **body,
            "mode": body.get("mode", "live"),
            "robot_id": runtime.get("robot_id"),
            "daemon_instance_id": runtime.get("daemon_instance_id"),
            "registered_executors": executors if isinstance(executors, list) else [],
            "backend_status": backend_status,
            "usable_for_real_execution": False,
        }

    async def submit(
        self,
        *,
        capability_id: str,
        arguments: dict[str, Any],
        body_snapshot_hash: str,
        execution_mode: str = "SHADOW",
        body_id: str | None = None,
        action_id: str | None = None,
        deadline_at: str | datetime | None = None,
        required_evidence: str = "TASK_VERIFIED",
        timeout_sec: float = 30.0,
        wait_timeout_sec: float = 2.0,
        display: ActionDisplay | None = None,
    ) -> dict[str, Any]:
        """Submit SHADOW or present an exact REAL action to the operator.

        Supply the same action ID, deadline, and immutable arguments for an
        exact SHADOW replay. Use status after an uncertain reply. REAL callers
        supply an ActionDisplay. Without negotiated host confirmation, REAL
        returns a pending proposal for a trusted Operator Broker.
        """
        mode = str(execution_mode).upper()
        intent: dict[str, Any] = {
            "capability_id": capability_id,
            "arguments": arguments,
            "body_snapshot_hash": body_snapshot_hash,
            "body_id": body_id,
            "action_id": action_id,
            "deadline_at": deadline_at,
            "required_evidence": required_evidence,
            "timeout_sec": timeout_sec,
        }
        if mode == "REAL":
            return await self._submit_guarded(
                intent, display=display, wait_timeout_sec=wait_timeout_sec
            )
        result = await self._call(
            "submit",
            self._runtime.request_action(
                **intent, execution_mode=mode, wait_timeout_sec=wait_timeout_sec
            ),
        )
        return action_result(result)

    async def _submit_guarded(
        self,
        intent: dict[str, Any],
        *,
        display: ActionDisplay | None,
        wait_timeout_sec: float,
        interaction_context: Any = None,
    ) -> dict[str, Any]:
        """Adapt the transport's negotiated interaction to the existing approval flow."""
        from rosclaw.interaction import ActionDisplay, InteractionClient, InteractionCoordinator

        if action_id := intent.get("action_id"):
            try:
                prior = await self.status(action_id)
            except HarnessError as exc:
                if exc.code != "ACTION_NOT_FOUND":
                    raise
            else:
                return action_result(
                    {
                        "ok": False,
                        "decision": "ACTION_ALREADY_ADMITTED",
                        "error_code": "ACTION_ALREADY_ADMITTED",
                        "message": "An action with this ID already exists. Read its status and receipt.",
                        "action_id": prior["action_id"],
                        "action": prior,
                        "execution_mode": prior.get("execution_mode"),
                        "usable_for_real_execution": False,
                    }
                )
        try:
            if not isinstance(display, ActionDisplay):
                raise MCPError(
                    "INTERACTION_REQUIRED",
                    "REAL requests require an exact operator display.",
                )
            card = display.model_dump(mode="json")
            card["body"] = {
                **card["body"],
                "body_id": intent.get("body_id") or self.robot_id,
                "capability_id": intent["capability_id"],
            }
            prepared = self._runtime.prepare_operator_action(**intent, display=card)
        except (MCPError, TypeError, ValueError) as exc:
            raise HarnessError.from_error(exc, operation="submit", read_only=False) from exc
        result = await self._call(
            "submit",
            InteractionCoordinator(InteractionClient(self._runtime)).complete_prepared(
                interaction_context,
                prepared_action=prepared,
                approval_request=prepared.approval_request,
                wait_timeout_sec=wait_timeout_sec,
            ),
        )
        return action_result(result)

    async def status(self, action_id: str) -> dict[str, Any]:
        """Read the daemon action and its current evidence."""
        return await self._read_action("status", self._runtime.get_action_status(action_id))

    async def cancel(self, action_id: str) -> dict[str, Any]:
        """Request scoped cancellation and return the daemon's acknowledgement."""
        result = await self._call("cancel", self._runtime.cancel_action(action_id))
        return self._public_action(result)

    async def stop(self, reason: str) -> dict[str, Any]:
        """Request an emergency stop and return the stop evidence."""
        return await self._call("stop", self._runtime.emergency_stop(reason))

    async def receipt(self, action_id: str) -> dict[str, Any]:
        """Read the daemon's historical execution receipt for this action ID."""
        return await self._read_action("receipt", self._runtime.get_execution_receipt(action_id))

    async def explain(self, action_id: str) -> dict[str, Any]:
        """Explain the action using its historical execution receipt."""
        from rosclaw.product.explain import explain_receipt

        result = await self.receipt(action_id)
        receipt = result["receipt"]
        return {**result, "explanation": explain_receipt(receipt)}

    async def approval_status(self, request_id: str) -> dict[str, Any]:
        """Read the broker proposal owned by this Unix peer."""
        return await self._read_action(
            "approval_status", self._runtime.get_approval_status(request_id)
        )

    async def cancel_approval(self, request_id: str) -> dict[str, Any]:
        """Withdraw a pending broker proposal."""
        result = await self._call("cancel_approval", self._runtime.cancel_approval(request_id))
        return self._public_action(result)

    async def _read_action(self, operation: str, call: Awaitable[dict[str, Any]]) -> dict[str, Any]:
        return self._public_action(await self._call(operation, call, read_only=True))

    @staticmethod
    def _public_action(result: dict[str, Any]) -> dict[str, Any]:
        from rosclaw.interaction.coordinator import public_action_result

        if result.get("execution_mode") == "REAL":
            public = public_action_result(result)
            if isinstance(result.get("proposal"), dict):
                for field in ("permit_exposed", "permit_injected"):
                    if isinstance(result.get(field), bool):
                        public[field] = result[field]
            result = public
        return action_result(result)
