"""Independent operator service for daemon-backed MCP decisions and stop."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rosclaw.contracts.operator.decision import (
    ACCEPT,
    DecisionChallengeV1,
    OperatorDecisionProofV1,
)
from rosclaw.operator.transport import MAX_REQUEST_BYTES, peer_credentials
from rosclaw.operatord.enrollment import OperatorIdentity, load_identity


def default_operatord_socket(home: Path | None = None) -> Path:
    base = home or Path(os.environ.get("ROSCLAW_HOME", Path.home() / ".rosclaw"))
    return base / "run" / "operatord.sock"


class OperatorDaemon:
    def __init__(
        self,
        *,
        identity: OperatorIdentity,
        socket_path: Path,
        daemon_client=None,
    ) -> None:
        self._identity = identity
        self._path = socket_path
        self._daemon = daemon_client
        self._server: _OperatordSocketServer | None = None

    async def start(self) -> None:
        self._server = _OperatordSocketServer(self, self._path)
        await self._server.start()

    async def stop(self) -> None:
        if self._server is not None:
            await self._server.stop()
            self._server = None

    # -- dispatch ----------------------------------------------------------------

    async def handle(
        self,
        principal: str,
        method: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        if method == "approvals.confirm_mcp_form":
            return await self._confirm_mcp_form(principal, params)
        if method == "estop":
            return await self._estop(principal, params)
        return {"ok": False, "error": f"unknown method {method!r}"}

    async def _confirm_mcp_form(
        self, principal: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        """Sign one exact decision already accepted through MCP form elicitation.

        This keeps the enrollment private key inside operatord.  The daemon-owned proposal
        and challenge bind the form decision to one immutable ActionEnvelope; rosclawd alone
        performs the resulting arm, Permit issuance, and submission.
        """

        from rosclaw.daemon.client import DaemonClientError, submission_outcome_unknown

        if self._daemon is None:
            return {"ok": False, "error": "rosclawd is not connected"}
        request_id = str(params.get("request_id", ""))
        expected_intent = str(params.get("action_intent_hash", ""))
        if not request_id or not expected_intent:
            return {"ok": False, "error": "request_id and action_intent_hash required"}
        if params.get("approve") is not True:
            return {"ok": False, "error": "MCP form confirmation was not accepted"}
        try:
            status = await asyncio.to_thread(self._daemon.get_operator_proposal, request_id)
            proposal = status.get("proposal")
            if not isinstance(proposal, dict):
                return {"ok": False, "error": "daemon returned no operator proposal"}
            if str(proposal.get("action_intent_hash", "")) != expected_intent:
                return {"ok": False, "error": "action_intent_hash_mismatch"}
            if str(proposal.get("execution_mode", "")) != "REAL":
                return {"ok": False, "error": "MCP form confirmation requires REAL mode"}
            challenge_raw = await asyncio.to_thread(
                self._daemon.get_operator_challenge, request_id
            )
            challenge = DecisionChallengeV1.from_dict(dict(challenge_raw["challenge"]))
        except (DaemonClientError, ValueError, KeyError) as exc:
            return {"ok": False, "error": f"daemon challenge unavailable: {exc}"}
        if challenge.proposal_id != request_id:
            return {"ok": False, "error": "proposal_id_mismatch"}
        if challenge.canonical_args_hash != expected_intent:
            return {"ok": False, "error": "canonical_args_hash_mismatch"}

        proof = OperatorDecisionProofV1(
            enrollment_id=self._identity.enrollment_id,
            challenge=challenge,
            decision=ACCEPT,
            decided_at=datetime.now(UTC).isoformat(),
            human_confirmation_method="mcp-form-elicitation",
        )
        proof = replace(proof, signature_b64=self._identity.sign(proof.signing_payload()))
        reason = str(params.get("reason") or "operator accepted exact MCP form")
        requested_principal = str(params.get("requested_principal") or principal)
        try:
            submission = await asyncio.to_thread(
                self._daemon.decide_operator_proposal,
                request_id,
                decision=ACCEPT,
                principal_id=requested_principal,
                channel="mcp_form_via_rosclaw_operatord",
                reason=reason,
                proof=proof.to_dict(),
            )
        except DaemonClientError as exc:
            if submission_outcome_unknown(exc):
                return {
                    "ok": False,
                    "error_code": "OPERATOR_DECISION_UNKNOWN",
                    "error": "Decision response was lost. Query the original proposal.",
                }
            return {"ok": False, "error": f"daemon decide failed: {exc.code}: {exc}"}
        receipt = submission.get("decision_receipt")
        if not isinstance(receipt, dict) or not receipt.get("signature_b64"):
            return {"ok": False, "error": "daemon returned no signed decision receipt"}
        action = submission.get("action")
        return {
            "ok": True,
            "approved": True,
            "principal": requested_principal,
            "daemon_decided": True,
            "receipt_id": receipt.get("proposal_id", ""),
            "submission": submission,
            "action": action if isinstance(action, dict) else None,
        }

    async def _estop(self, principal: str, params: dict[str, Any]) -> dict[str, Any]:
        if self._daemon is None:
            return {
                "ok": False,
                "error": "estop unavailable: rosclawd not connected; nothing was stopped (honest)",
            }
        result = await asyncio.to_thread(
            self._daemon.emergency_stop,
            str(params.get("reason", "operator estop")),
            source=f"operatord:{principal}",
        )
        return {"ok": True, "estop": result, "principal": principal}


class _OperatordSocketServer:
    """Authenticate Unix socket peers and dispatch requests to OperatorDaemon."""

    def __init__(self, daemon: OperatorDaemon, socket_path: Path) -> None:
        self._daemon = daemon
        self._path = socket_path
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self._path.parent, 0o700)
        self._path.unlink(missing_ok=True)
        self._server = await asyncio.start_unix_server(self._handle, path=str(self._path))
        os.chmod(self._path, 0o600)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        self._path.unlink(missing_ok=True)

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            principal, _peer_pid = peer_credentials(writer)
        except Exception as exc:  # noqa: BLE001
            writer.write(json.dumps({"ok": False, "error": str(exc)}).encode() + b"\n")
            await writer.drain()
            writer.close()
            return
        try:
            while not reader.at_eof():
                line = await reader.readline()
                if not line:
                    break
                if len(line) > MAX_REQUEST_BYTES:
                    writer.write(b'{"ok": false, "error": "request too large"}\n')
                    await writer.drain()
                    break
                try:
                    request = json.loads(line)
                    response = await self._daemon.handle(
                        principal,
                        str(request.get("method", "")),
                        request.get("params") or {},
                    )
                except Exception as exc:  # noqa: BLE001
                    response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                writer.write(json.dumps(response, ensure_ascii=False).encode() + b"\n")
                await writer.drain()
        finally:
            writer.close()


async def run_operatord(
    *,
    home: Path,
    socket_path: Path | None = None,
    daemon_socket: Path | None = None,
) -> OperatorDaemon:
    identity = load_identity(home / "operatord")
    daemon_client = None
    if daemon_socket is not None and daemon_socket.exists():
        from rosclaw.daemon.client import DaemonClient

        daemon_client = DaemonClient(socket_path=daemon_socket)
    daemon = OperatorDaemon(
        identity=identity,
        socket_path=socket_path or default_operatord_socket(home),
        daemon_client=daemon_client,
    )
    await daemon.start()
    return daemon
