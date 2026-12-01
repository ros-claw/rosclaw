"""Agent 侧 operator 投影通道（PR-11 + 审计 P0-01 + 二次复核 R3）。

与模型可见的 Agent API 物理分离的 UDS——但**决定权不在此**：

* agentd 只提供 approvals.list（只读投影，owner 过滤）与
  approvals.apply_decision / approvals.apply_revoke（签名门控）；
* approvals.decide / grants.revoke / estop 已迁出 agentd，属
  rosclaw-operatord 专属——本 socket 一律拒绝并指明去处；
* peer identity 仅从 SO_PEERCRED 派生；display hash 仍强制匹配；
* REAL/daemon 卡（R3/P0-6）：只接受 daemon 签名的、字段与本地卡片
  精确相等、未过期、未重放的 ACCEPT DecisionReceiptV1——不再接受
  "proof 字符串存在 + proposal 已结束"的弱校验；
* SIM 卡（DEV_SIM_ONLY）：operatord Ed25519 签名 + TOFU 钉住公钥。
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rosclaw.contracts.common import ValidationError

if TYPE_CHECKING:
    from rosclaw.agentd.service import AgentService


def display_hash_for(request) -> str:
    """审批卡片的展示指纹（与 rosclawd 共用同一公式，R1 字段绑定）。

    P0-5C：V3 卡（带 exact_action_json）把 capability/mission/mode/
    context_revision/normalized parameters/intent hash 一并绑进 hash。
    """
    from rosclaw.contracts.operator.decision import compute_display_hash

    display = request.action_display
    # V3 绑定字段（exact_action 存在时）。
    v3: dict = {}
    exact_json = getattr(request, "exact_action_json", "") or ""
    if exact_json:
        import json as _json

        try:
            exact = _json.loads(exact_json)
            v3 = {
                "capability_id": str(exact.get("capability_id", "")),
                "mission_id": str(exact.get("mission_id", "")),
                "mode": str(exact.get("mode", "")),
                "context_revision": int(exact.get("context_revision", 0)),
                "context_hash": str(exact.get("context_hash", "")),
                "expected_effect": str(exact.get("expected_effect", "")),
                "action_intent_hash": str(exact.get("action_intent_hash", "")),
            }
        except Exception as exc:  # noqa: BLE001 - 损坏的 exact_action 不静默降级
            raise ValueError(
                f"approval {request.request_id}: exact_action_json is corrupt "
                "(fail closed — refusing to compute a weaker hash)"
            ) from exc
    return compute_display_hash(
        request_id=request.request_id,
        title=display.title,
        summary=display.summary,
        risk_tier=display.risk_tier,
        parameters=display.parameters,
        body_hash=request.effective_body_hash,
        expires_at=request.expires_at,
        **v3,
    )


def _peer_credentials(conn: asyncio.StreamWriter) -> tuple[str, int]:
    """SO_PEERCRED → (user:local:<uid>, pid)。取不到时 fail closed。"""
    sock = conn.get_extra_info("socket")
    if sock is None:
        raise ValidationError("peer identity unavailable")
    try:
        creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        pid, uid, _ = struct.unpack("3i", creds)
        return f"user:local:{uid}", pid
    except (AttributeError, OSError) as exc:
        raise ValidationError(f"peer identity unavailable: {exc}") from exc


def _peer_principal(conn: asyncio.StreamWriter) -> str:
    """SO_PEERCRED → user:local:<uid>。取不到时 fail closed（拒绝）。"""
    return _peer_credentials(conn)[0]


#: 单请求上限（防御性：无界 readline 是内存 DoS 面）。
MAX_REQUEST_BYTES = 256 * 1024


class OperatorSocketServer:
    """每连接 JSONL：{"method": ..., "params": {...}} → {"ok": bool, ...}"""

    def __init__(self, service: AgentService, socket_path: Path) -> None:
        self._service = service
        self._path = socket_path
        self._server: asyncio.AbstractServer | None = None
        self._connections: dict[asyncio.Task, asyncio.StreamWriter] = {}
        self._stopping = False
        self._stop_task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._server is not None:
            raise RuntimeError("Socket server already started")
        self._stopping = False
        self._stop_task = None
        self._path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self._path.parent, 0o700)
        self._path.unlink(missing_ok=True)
        self._server = await asyncio.start_unix_server(self._handle, path=str(self._path))
        os.chmod(self._path, 0o600)

    async def stop(self) -> None:
        # Closing a listener does not close accepted connections. Waiting for
        # those first can let a physical request run to natural completion.
        if self._stop_task is None:
            self._stop_task = asyncio.create_task(self._stop_owned_connections())
        await asyncio.shield(self._stop_task)

    async def _stop_owned_connections(self) -> None:
        self._stopping = True
        server = self._server
        if server is not None:
            server.close()
        connections = tuple(self._connections.items())
        for task, writer in connections:
            writer.close()
            task.cancel()
        if connections:
            await asyncio.gather(*(task for task, _ in connections), return_exceptions=True)
        if server is not None:
            await server.wait_closed()
            self._server = None
        self._path.unlink(missing_ok=True)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if self._stopping or task is None:
            writer.close()
            return
        self._connections[task] = writer
        try:
            await self._handle_connection(reader, writer)
        finally:
            writer.close()
            self._connections.pop(task, None)

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            principal = _peer_principal(writer)
        except ValidationError as exc:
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
                    response = await self._dispatch(principal, json.loads(line))
                except Exception as exc:  # noqa: BLE001 - 诚实错误，不伪造
                    response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                writer.write(json.dumps(response, ensure_ascii=False).encode() + b"\n")
                await writer.drain()
        finally:
            writer.close()

    async def _dispatch(self, principal: str, request: dict[str, Any]) -> dict[str, Any]:
        method = request.get("method")
        params = request.get("params") or {}
        service = self._service
        if method == "approvals.get":
            # P0-NA-14：按精确 request_id 取单张卡——不扫 list（并发下
            # list 的内容可能已变）。
            request_id = str(params.get("request_id", ""))
            if not request_id:
                return {"ok": False, "error": "request_id required"}
            pending = {r.request_id: r for r in service.pending_approvals(None)}
            card = pending.get(request_id)
            if card is None:
                return {"ok": False, "error": "no pending approval card", "code": "CARD_NOT_FOUND"}
            if service.principal_for_request(card.request_id) != principal:
                return {"ok": False, "error": "not your card", "code": "FORBIDDEN"}
            # 六审 §4.4.6：TUI 完整性校验需要一等合约字段——
            # exact_action_json 透出；capability_id 在 SIM 路径从
            # exact action 取（daemon_capability_id 只在 REAL 有）。
            exact_capability = ""
            if card.exact_action_json:
                import json as _json

                try:
                    exact_capability = str(
                        _json.loads(card.exact_action_json).get("capability_id") or ""
                    )
                except Exception:  # noqa: BLE001 - 展示兜底，完整性由 hash 保证
                    exact_capability = ""
            return {
                "ok": True,
                "approval": {
                    "request_id": card.request_id,
                    "mission_id": card.mission_id,
                    "title": card.action_display.title,
                    "summary": card.action_display.summary,
                    "risk_tier": card.action_display.risk_tier,
                    "parameters": card.action_display.parameters,
                    "expected_effect": card.action_display.expected_effect,
                    "failure_handling": card.action_display.failure_handling,
                    "capability_id": getattr(card, "daemon_capability_id", "") or exact_capability,
                    "body_id": card.body_id,
                    "expires_at": card.expires_at,
                    "display_hash": display_hash_for(card),
                    "mode": card.mode,
                    "daemon_proposal_id": getattr(card, "daemon_proposal_id", "") or "",
                    "exact_action_json": card.exact_action_json,
                },
            }
        if method == "approvals.list":
            mission_id = params.get("mission_id")
            pending = service.pending_approvals(mission_id)
            if not mission_id:
                # P1-8：省略 mission_id 不得扩大范围——只投影 peer 自己
                # 拥有的 mission 的卡片（socket 周界是同组 operator/agent，
                # 跨 UID operator 必须显式给 mission_id）。
                pending = [
                    r for r in pending if service.principal_for_request(r.request_id) == principal
                ]
            return {
                "ok": True,
                "principal": principal,
                "approvals": [
                    {
                        "request_id": r.request_id,
                        "mission_id": r.mission_id,
                        "title": r.action_display.title,
                        "summary": r.action_display.summary,
                        "risk_tier": r.action_display.risk_tier,
                        "parameters": r.action_display.parameters,
                        "expected_effect": r.action_display.expected_effect,
                        "failure_handling": r.action_display.failure_handling,
                        "capability_id": getattr(r, "daemon_capability_id", "") or "",
                        "body_id": r.body_id,
                        "expires_at": r.expires_at,
                        "display_hash": display_hash_for(r),
                        "mode": r.mode,
                        "daemon_proposal_id": getattr(r, "daemon_proposal_id", "") or "",
                    }
                    for r in pending
                ],
            }
        if method == "approvals.apply_decision":
            # 审计 P0-01：agentd 不再直接 decide——只应用 operatord 的
            # 已验证决定。proof 的权威校验在 daemon（REAL 卡必经
            # daemon proposal 决定路径）；纯 broker SIM 卡按
            # DEV_SIM_ONLY 语义应用并明确标记。
            return await self._apply_decision(principal, params)
        if method == "approvals.apply_revoke":
            grant_id = str(params.get("grant_id", ""))
            if not grant_id:
                return {"ok": False, "error": "missing grant_id"}
            # P1-9：revoke 也要验签（fail-safe 方向，但不接受任意非空
            # 字符串伪造"operator 已撤销"）。
            from rosclaw.contracts.operator.decision import canonical_json

            payload = {
                "action": "revoke",
                "grant_id": grant_id,
                "nonce": str(params.get("nonce", "")),
                "decided_at": str(params.get("decided_at", "")),
                "enrollment_id": str(params.get("operator_enrollment_id", "")),
            }
            ok, error = service.verify_operatord_signature(
                enrollment_id=payload["enrollment_id"],
                public_key_pem=str(params.get("operator_public_key_pem", "")),
                payload=canonical_json(payload),
                signature_b64=str(params.get("operator_signature", "")),
            )
            if not ok:
                return {"ok": False, "error": f"revoke signature check failed: {error}"}
            service.revoke_grant(grant_id, principal=principal)
            return {
                "ok": True,
                "revoked": grant_id,
                "principal": principal,
                "profile": service.authorization_profile(),
            }
        if method == "approvals.decide" or method == "grants.revoke" or method == "estop":
            # 审计 P0-01/B3：决定/撤销/急停迁出 agentd（operatord 专属）。
            return {
                "ok": False,
                "error": (
                    f"{method} is not served by agentd — decisions belong to "
                    "rosclaw-operatord (P0-01); use approvals.apply_decision "
                    "with an operatord proof, or the operatord socket"
                ),
            }
        return {"ok": False, "error": f"unknown method {method!r}"}

    async def _apply_decision(self, principal: str, params: dict[str, Any]) -> dict[str, Any]:
        service = self._service
        request_id = str(params.get("request_id", ""))
        provided_hash = str(params.get("display_hash", ""))
        approve = bool(params.get("approve"))
        card = service.approval_request(request_id)
        existing = card is not None and card.status.value != "PENDING"
        if card is None or (existing and not (approve and card.daemon_proposal_id)):
            return {"ok": False, "error": "unknown_or_decided request_id"}
        expected = display_hash_for(card)
        if not provided_hash or provided_hash != expected:
            return {"ok": False, "error": "display_hash_mismatch"}
        profile = service.authorization_profile()
        daemon_backed = bool(getattr(card, "daemon_proposal_id", "") or "")
        if daemon_backed:
            # R3/P0-6：daemon 卡只接受 daemon 签名的精确 DecisionReceiptV1
            # （签名校验 + ACCEPT + 全字段匹配 + 未过期 + 未重放）。
            receipt = params.get("decision_receipt")
            if not isinstance(receipt, dict):
                return {
                    "ok": False,
                    "error": (
                        "daemon-backed cards require a daemon-signed "
                        "decision_receipt (DecisionReceiptV1)"
                    ),
                }
            if existing:
                ok, error = False, "existing decision"
            else:
                ok, error = await service.verify_decision_receipt(
                    receipt, card, expected_decision="ACCEPT" if approve else "DECLINE"
                )
            if approve and (existing or error == "receipt expired"):
                action_id, error = await service.reconcile_admitted_decision(receipt, card)
                if action_id is not None:
                    return {
                        "ok": True,
                        "approved": True,
                        "grant_id": None,
                        "action_id": action_id,
                        "principal": principal,
                        "profile": profile,
                    }
            if not ok:
                return {"ok": False, "error": f"receipt rejected: {error}"}
            if not approve:
                # DECLINE receipt：只关闭请求，绝不生成 grant。
                await service.decide_approval(
                    request_id, principal=principal, approve=False, _from_operatord=True
                )
                return {
                    "ok": True,
                    "approved": False,
                    "grant_id": None,
                    "principal": principal,
                    "profile": profile,
                }
        else:
            # SIM broker 卡（DEV_SIM_ONLY）：operatord Ed25519 签名 +
            # TOFU 钉住公钥 + nonce 单调（nonce 由 operatord 侧一次性
            # 集合保证；agentd 侧验签即可）。
            from rosclaw.contracts.operator.decision import canonical_json

            payload = {
                "request_id": request_id,
                "display_hash": provided_hash,
                "approve": approve,
                "nonce": str(params.get("nonce", "")),
                "decided_at": str(params.get("decided_at", "")),
                "enrollment_id": str(params.get("enrollment_id", "")),
            }
            ok, error = service.verify_operatord_signature(
                enrollment_id=payload["enrollment_id"],
                public_key_pem=str(params.get("operator_public_key_pem", "")),
                payload=canonical_json(payload),
                signature_b64=str(params.get("operator_signature", "")),
            )
            if not ok:
                return {"ok": False, "error": f"operator signature check failed: {error}"}
        grant = await service.decide_approval(
            request_id,
            principal=principal,
            approve=approve,
            _from_operatord=True,
        )
        return {
            "ok": True,
            "approved": approve,
            "grant_id": grant.grant_id if grant else None,
            "principal": principal,
            "profile": profile,
        }


async def operator_call(socket_path: Path, method: str, params: dict | None = None) -> dict:
    """Client helper（TUI/CLI 共用）：一次 JSONL 请求。"""
    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    try:
        writer.write(
            json.dumps({"method": method, "params": params or {}}, ensure_ascii=False).encode()
            + b"\n"
        )
        await writer.drain()
        line = await reader.readline()
        return json.loads(line)  # type: ignore[no-any-return]
    finally:
        writer.close()
        await writer.wait_closed()
