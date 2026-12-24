from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from rosclaw.contracts.operator.decision import (
    DecisionChallengeV1,
    DecisionReceiptV1,
    OperatorDecisionProofV1,
    generate_ed25519_keypair,
    key_fingerprint,
)
from rosclaw.operatord.server import OperatorDaemon

GEN = "daemon_" + "a" * 32
OTHER = "daemon_" + "b" * 32


class _Identity:
    def __init__(self) -> None:
        self.private, self.public_key_pem = generate_ed25519_keypair()
        self.enrollment_id = "operator-mcp-form"

    def sign(self, payload: bytes) -> str:
        import base64

        return base64.b64encode(self.private.sign(payload)).decode()


class _Daemon:
    def __init__(self) -> None:
        self.decisions: list[dict[str, Any]] = []
        self.private, self.public = generate_ed25519_keypair()
        self.generation = GEN
        self.invalid_signature = False
        self.ref: str | None = "ref_" + "a" * 32

    def daemon_identity(self):
        return {
            "daemon_instance_id": self.generation,
            "daemon_key_id": key_fingerprint(self.public),
            "public_key_pem": self.public,
        }

    def get_operator_proposal(self, request_id: str) -> dict[str, Any]:
        return {
            "proposal": {
                "request_id": request_id,
                "action_id": "action-mcp-form",
                "daemon_instance_id": GEN,
                "action_intent_hash": "sha256:exact",
                "execution_mode": "REAL",
            }
        }

    def get_operator_challenge(self, request_id: str) -> dict[str, Any]:
        now = datetime.now(UTC)
        challenge = DecisionChallengeV1(
            proposal_id=request_id,
            challenge_nonce="nonce-mcp-form",
            display_hash="display-hash",
            execution_mode="REAL",
            capability_id="limo.navigate_to_pose",
            canonical_args_hash="sha256:exact",
            issued_at=now.isoformat(),
            expires_at=(now + timedelta(seconds=60)).isoformat(),
            daemon_instance_id=self.generation,
        )
        return {"challenge": challenge.payload()}

    def decide_operator_proposal(self, request_id: str, **kwargs: Any) -> dict[str, Any]:
        self.decisions.append({"request_id": request_id, **kwargs})
        proof = OperatorDecisionProofV1.from_dict(kwargs["proof"])
        receipt = (
            DecisionReceiptV1.for_proof(proof, kwargs["principal_id"], key_fingerprint(self.public))
            .sign(self.private)
            .to_dict()
        )
        if self.invalid_signature:
            receipt["signature_b64"] = "daemon-signature"
        return {
            "decision_receipt": receipt,
            "action": {
                "action_id": "action-mcp-form",
                "state": "QUEUED",
                "action_ref": self.ref,
                "execution_mode": "REAL",
                "action_intent_hash": "sha256:exact",
                "capability_id": "limo.navigate_to_pose",
            },
        }


async def test_mcp_form_confirmation_is_signed_by_operatord(tmp_path) -> None:
    daemon = _Daemon()
    broker = OperatorDaemon(
        identity=_Identity(),
        socket_path=tmp_path / "operatord.sock",
        daemon_client=daemon,
    )

    result = await broker.handle(
        "uid:1000",
        "approvals.confirm_mcp_form_bound",
        {
            "request_id": "proposal-mcp-form",
            "expected_daemon_instance_id": GEN,
            "action_intent_hash": "sha256:exact",
            "approve": True,
            "requested_principal": "mcp:test-client",
            "reason": "accepted exact MCP form",
        },
    )

    assert result["ok"] is True
    assert result["approved"] is True
    assert result["action"]["action_ref"] == "ref_" + "a" * 32
    decision = daemon.decisions[0]
    assert decision["decision"] == "ACCEPT"
    assert decision["channel"] == "mcp_form_via_rosclaw_operatord"
    assert decision["principal_id"] == "mcp:test-client"
    assert decision["proof"]["human_confirmation_method"] == "mcp-form-elicitation"


async def test_mcp_form_confirmation_rejects_intent_mismatch(tmp_path) -> None:
    daemon = _Daemon()
    broker = OperatorDaemon(
        identity=_Identity(),
        socket_path=tmp_path / "operatord.sock",
        daemon_client=daemon,
    )

    result = await broker.handle(
        "uid:1000",
        "approvals.confirm_mcp_form_bound",
        {
            "request_id": "proposal-mcp-form",
            "expected_daemon_instance_id": GEN,
            "action_intent_hash": "sha256:changed",
            "approve": True,
        },
    )

    assert result == {"ok": False, "error": "action_intent_hash_mismatch"}
    assert daemon.decisions == []


async def test_retired_projection_methods_cannot_route_to_native_socket(tmp_path):
    broker = OperatorDaemon(identity=_Identity(), socket_path=tmp_path / "operatord.sock")
    for method in ("approvals.get", "approvals.list", "approvals.decide", "grants.revoke"):
        result = await broker.handle("user:fixture", method, {})
        assert result == {"ok": False, "error": f"unknown method {method!r}"}


@pytest.mark.parametrize("fault", ["signature", "missing_ref", "invalid_ref"])
async def test_bad_daemon_receipt_can_never_be_reported_as_approval(tmp_path, fault):
    daemon = _Daemon()
    daemon.invalid_signature = fault == "signature"
    if fault != "signature":
        daemon.ref = None if fault == "missing_ref" else "other"
    broker = OperatorDaemon(
        identity=_Identity(), socket_path=tmp_path / "operatord.sock", daemon_client=daemon
    )
    result = await broker.handle(
        "uid:1000",
        "approvals.confirm_mcp_form_bound",
        {
            "request_id": "proposal-mcp-form",
            "expected_daemon_instance_id": GEN,
            "action_intent_hash": "sha256:exact",
            "approve": True,
            "requested_principal": "mcp:test-client",
        },
    )
    assert result["ok"] is False
    assert not result.get("approved")


@pytest.mark.parametrize("fault", ["legacy", "missing", "replaced", "between_reads"])
async def test_approval_cannot_follow_a_reused_proposal_to_a_new_daemon(
    tmp_path, fault, monkeypatch
):
    daemon = _Daemon()
    identity = _Identity()
    monkeypatch.setattr(identity, "sign", lambda *_: pytest.fail("signed for another daemon"))
    broker = OperatorDaemon(
        identity=identity, socket_path=tmp_path / "operatord.sock", daemon_client=daemon
    )
    params = {
        "request_id": "proposal-mcp-form",
        "action_intent_hash": "sha256:exact",
        "approve": True,
    }
    if fault != "missing":
        params["expected_daemon_instance_id"] = OTHER if fault == "replaced" else GEN
    if fault == "between_reads":
        # Both challenge and identity now agree with each other, but differ from the form.
        daemon.generation = OTHER
    method = (
        "approvals.confirm_mcp_form" if fault == "legacy" else "approvals.confirm_mcp_form_bound"
    )
    result = await broker.handle("uid:1000", method, params)
    assert result["ok"] is False
    assert daemon.decisions == []
