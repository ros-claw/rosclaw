"""Independent operator service for daemon-backed MCP decisions and stop."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import stat
from pathlib import Path
from typing import Any

from rosclaw.contracts.operator.decision import (
    ACCEPT,
    DecisionChallengeV1,
    key_fingerprint,
    verify_decision,
)
from rosclaw.daemon.client import request_stop
from rosclaw.daemon.protocol import valid_action_ref, valid_daemon_instance_id
from rosclaw.operator.transport import MAX_REQUEST_BYTES, peer_credentials
from rosclaw.operatord.enrollment import OperatorIdentity, load_identity
from rosclaw.operatord.review import sign_decision
from rosclaw.utils.files import parse_json_object, private_directory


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
        if self._server is not None:
            raise RuntimeError("Operator service already running")
        server = _OperatordSocketServer(self, self._path)
        await server.start()
        self._server = server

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
        if method == "approvals.confirm_mcp_form_bound":
            return await self._confirm_mcp_form(principal, params)
        if method == "estop":
            return await self._estop(principal, params)
        return {"ok": False, "error": f"unknown method {method!r}"}

    async def _confirm_mcp_form(self, principal: str, params: dict[str, Any]) -> dict[str, Any]:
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
        generation = params.get("expected_daemon_instance_id")
        if not valid_daemon_instance_id(generation):
            return {"ok": False, "error": "original daemon_instance_id required"}
        if params.get("approve") is not True:
            return {"ok": False, "error": "MCP form confirmation was not accepted"}
        try:
            status = await asyncio.to_thread(self._daemon.get_operator_proposal, request_id)
            proposal = status.get("proposal")
            if not isinstance(proposal, dict):
                return {"ok": False, "error": "daemon returned no operator proposal"}
            if proposal.get("request_id") != request_id or proposal.get("daemon_instance_id") != generation:
                return {"ok": False, "error": "proposal_identity_mismatch"}
            if str(proposal.get("action_intent_hash", "")) != expected_intent:
                return {"ok": False, "error": "action_intent_hash_mismatch"}
            if str(proposal.get("execution_mode", "")) != "REAL":
                return {"ok": False, "error": "MCP form confirmation requires REAL mode"}
            challenge_raw = await asyncio.to_thread(self._daemon.get_operator_challenge, request_id)
            challenge = DecisionChallengeV1.from_dict(dict(challenge_raw["challenge"]))
        except (DaemonClientError, ValueError, KeyError) as exc:
            return {"ok": False, "error": f"daemon challenge unavailable: {exc}"}
        if challenge.daemon_instance_id != generation:
            return {"ok": False, "error": "daemon_instance_id_mismatch"}
        if challenge.proposal_id != request_id:
            return {"ok": False, "error": "proposal_id_mismatch"}
        if challenge.canonical_args_hash != expected_intent:
            return {"ok": False, "error": "canonical_args_hash_mismatch"}

        try:
            if (
                challenge.execution_mode != "REAL"
                or challenge.payload() != challenge_raw["challenge"]
                or getattr(self._daemon, "expected_daemon_uid", None) not in {None, os.geteuid()}
            ):
                raise ValueError("separate operator review required")
            daemon = await asyncio.to_thread(self._daemon.daemon_identity)
            public = daemon["public_key_pem"]
            if daemon["daemon_instance_id"] != challenge.daemon_instance_id or daemon[
                "daemon_key_id"
            ] != key_fingerprint(public):
                raise ValueError("daemon identity mismatch")
            proof = sign_decision(self._identity, challenge, ACCEPT, "mcp-form-elicitation")
        except (DaemonClientError, ValueError, TypeError, KeyError, AttributeError):
            return {"ok": False, "error": "daemon challenge cannot be verified"}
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
        try:
            receipt = verify_decision(
                submission["decision_receipt"], proof, requested_principal, public
            )
            action = submission["action"]
            if (
                not proposal.get("action_id")
                or action["action_id"] != proposal["action_id"]
                or not valid_action_ref(action.get("action_ref"))
                or action["action_intent_hash"] != expected_intent
                or action["execution_mode"] != "REAL"
                or action["capability_id"] != challenge.capability_id
            ):
                raise ValueError
        except (ValueError, TypeError, KeyError, AttributeError):
            return {
                "ok": False,
                "error_code": "OPERATOR_DECISION_UNKNOWN",
                "error": "Decision not verified. Query the original proposal.",
            }
        return {
            "ok": True,
            "approved": True,
            "principal": requested_principal,
            "daemon_decided": True,
            "receipt_id": receipt.receipt_id,
            "action": {
                "action_id": action["action_id"],
                "action_ref": action["action_ref"],
                "state": action.get("state"),
            },
        }

    async def _estop(self, principal: str, params: dict[str, Any]) -> dict[str, Any]:
        if self._daemon is None:
            return {
                "ok": False,
                "error": "estop unavailable: rosclawd not connected; nothing was stopped (honest)",
            }
        result = await asyncio.to_thread(
            request_stop,
            self._daemon,
            params.get("reason", "operator estop"),
            source=f"operatord:{principal}",
        )
        return {"ok": result["ok"] is True, "estop": result, "principal": principal}


class _OperatordSocketServer:
    """Authenticate Unix socket peers and dispatch requests to OperatorDaemon."""

    def __init__(self, daemon: OperatorDaemon, socket_path: Path) -> None:
        self._daemon = daemon
        self._path = socket_path
        self._server: asyncio.AbstractServer | None = None

        self._owned: os.stat_result | None = None
        self._clients: set[asyncio.StreamWriter] = set()

    async def start(self) -> None:
        # Passing a prebound socket prevents asyncio from automatically unlinking
        # a live service or replacing an existing object at a configured path.
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            with private_directory(self._path.parent, create=True):
                listener.bind(str(self._path))
                self._owned = self._path.lstat()
                os.chmod(self._path, 0o600)
            self._server = await asyncio.start_unix_server(
                self._handle, sock=listener, limit=MAX_REQUEST_BYTES
            )
        except BaseException:
            listener.close()
            self._unlink()
            raise

    def _unlink(self) -> None:
        if self._owned is None:
            return
        with contextlib.suppress(FileNotFoundError):
            current = self._path.lstat()
            if stat.S_ISSOCK(current.st_mode) and os.path.samestat(self._owned, current):
                self._path.unlink()
        self._owned = None

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            for client in tuple(self._clients):
                client.close()
            await self._server.wait_closed()
            self._server = None
        self._unlink()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._clients.add(writer)
        try:
            try:
                principal, _ = peer_credentials(writer)
                if principal != f"user:local:{os.geteuid()}":
                    raise PermissionError
                line = await asyncio.wait_for(reader.readline(), timeout=5)
                if not line.endswith(b"\n") or len(line) > MAX_REQUEST_BYTES:
                    raise ValueError
                request = parse_json_object(line)
                if (
                    set(request) != {"method", "params"}
                    or not isinstance(request["method"], str)
                    or not isinstance(request["params"], dict)
                ):
                    raise ValueError
            except Exception:
                reply = {"ok": False, "error": "Invalid operator request"}
            else:
                try:
                    reply = await self._daemon.handle(
                        principal, request["method"], request["params"]
                    )
                except Exception:
                    reply = {
                        "ok": False,
                        "error_code": "OPERATOR_DECISION_UNKNOWN",
                        "error": "Operator response unavailable",
                    }
            writer.write(json.dumps(reply, allow_nan=False).encode() + b"\n")
            await asyncio.wait_for(writer.drain(), timeout=2)
        except (ConnectionError, TimeoutError):
            pass
        finally:
            writer.close()
            self._clients.discard(writer)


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
