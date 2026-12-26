from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from rosclaw.contracts.common import fact_digest
from rosclaw.contracts.operator.decision import (
    DecisionReceiptV1,
    OperatorDecisionProofV1,
    generate_ed25519_keypair,
    key_fingerprint,
)
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.operator.protocol import proposal_challenge
from rosclaw.operator.store import OperatorProposalStore
from rosclaw.operatord.server import OperatorDaemon
from tests.daemon.test_operator_proposals import _action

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
        action = _action("action-mcp-form")
        action.session_id = action.action_id
        self.record = OperatorProposalStore().create(
            action,
            display={"title": "Fixture", "parameters": action.arguments},
            origin_peer=PeerCredentials(pid=1, uid=os.geteuid(), gid=os.getegid()),
            daemon_instance_id=GEN,
            ttl_sec=60,
        )
        self.invalid_signature = False
        self.ref: str | None = "ref_" + "a" * 32

    @property
    def review_digest(self):
        return fact_digest({"action": self.record.action.to_dict(), "display": self.record.display})

    def daemon_identity(self):
        return {
            "daemon_instance_id": self.generation,
            "daemon_key_id": key_fingerprint(self.public),
            "public_key_pem": self.public,
        }

    def get_operator_proposal(self, request_id: str) -> dict[str, Any]:
        assert request_id == self.record.request_id
        return {"proposal": self.record.public_dict(), "permit_exposed": False}

    def get_operator_challenge(self, request_id: str) -> dict[str, Any]:
        assert request_id == self.record.request_id
        proposal = self.record.public_dict()
        challenge = proposal_challenge(proposal, self.record.challenge_nonce)
        return {
            "proposal": proposal, "action": self.record.action.to_dict(),
            "challenge": {**challenge.payload(), "daemon_instance_id": self.generation},
        }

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
                "scheduler_state": "QUEUED",
                "session_id": self.record.action.session_id,
                "body_id": self.record.action.body_id,
                "orphan_policy": self.record.action.orphan_policy.value,
                "required_evidence": self.record.action.verification_policy.required_evidence.value,
                "deadline_at": self.record.action.to_dict()["deadline_at"],
                "action_lease": {
                    "ttl_ms": self.record.action.lease_ttl_ms,
                    "renew_interval_ms": self.record.action.renew_interval_ms,
                },
                "action_ref": self.ref,
                "execution_mode": "REAL",
                "action_intent_hash": self.record.action_intent_hash,
                "capability_id": self.record.action.capability_id,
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
            "request_id": daemon.record.request_id,
            "review_digest": daemon.review_digest,
            "expected_daemon_instance_id": GEN,
            "action_intent_hash": daemon.record.action_intent_hash,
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
            "request_id": daemon.record.request_id,
            "review_digest": daemon.review_digest,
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


@pytest.mark.parametrize("fault", [
    "signature", "missing_ref", "invalid_ref", "session_id", "body_id", "deadline_at",
    "required_evidence", "orphan_policy", "action_lease", "scheduler_state",
])
async def test_bad_daemon_receipt_can_never_be_reported_as_approval(tmp_path, monkeypatch, fault):
    daemon = _Daemon()
    daemon.invalid_signature = fault == "signature"
    if fault in {"missing_ref", "invalid_ref"}:
        daemon.ref = None if fault == "missing_ref" else "other"
    elif fault != "signature":
        decide = daemon.decide_operator_proposal

        def alter(*args, **kwargs):
            result = decide(*args, **kwargs)
            result["action"][fault] = "unrelated"
            return result

        monkeypatch.setattr(daemon, "decide_operator_proposal", alter)
    broker = OperatorDaemon(
        identity=_Identity(), socket_path=tmp_path / "operatord.sock", daemon_client=daemon
    )
    result = await broker.handle(
        "uid:1000",
        "approvals.confirm_mcp_form_bound",
        {
            "request_id": daemon.record.request_id,
            "review_digest": daemon.review_digest,
            "expected_daemon_instance_id": GEN,
            "action_intent_hash": daemon.record.action_intent_hash,
            "approve": True,
            "requested_principal": "mcp:test-client",
        },
    )
    assert result["ok"] is False
    assert not result.get("approved")
    assert len(daemon.decisions) == 1
    assert result["error_code"] == "OPERATOR_DECISION_UNKNOWN"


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
        "request_id": daemon.record.request_id,
        "review_digest": daemon.review_digest,
        "action_intent_hash": daemon.record.action_intent_hash,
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


@pytest.mark.parametrize(
    "fault",
    [
        "arguments", "session", "different_id", "substituted_display", "authority",
        "nonce", "missing", "different_requester", "bound", "terminal", "expired",
        "unparseable_key", "wrong_capability", "unknown_reference",
        "wrong_card", "missing_binding", "authority_replaced",
    ],
)
async def test_form_broker_rechecks_the_daemon_action_before_signing(tmp_path, monkeypatch, fault):
    daemon = _Daemon()
    record = daemon.record
    identity = _Identity()
    signed = []
    sign = identity.sign

    def signing(payload):
        signed.append(True)
        return sign(payload)

    monkeypatch.setattr(identity, "sign", signing)
    binding = daemon.review_digest
    if fault == "wrong_card":
        record.display["title"] = "different"
    elif fault == "authority_replaced":
        record.action.actor_id = "other"
    elif fault == "expired":
        record.created_at = datetime.now(UTC) - timedelta(minutes=2)
        record.expires_at = record.created_at + timedelta(minutes=1)
    elif fault == "unparseable_key":
        daemon.public = "not a public key"
    elif fault == "different_requester":
        record.origin_peer = PeerCredentials(pid=1, uid=os.geteuid() + 1, gid=os.getegid())
    elif fault == "bound":
        record.bound_review = True
    elif fault == "unknown_reference":
        record.client_reference = {"mission_id": "another-task"}
    original = daemon.get_operator_challenge

    def response(request_id):
        result = original(request_id)
        if fault == "arguments":
            result["action"]["arguments"]["delta_raw"] += 1
        elif fault == "session":
            result["action"]["session_id"] = "other"
        elif fault == "different_id":
            result["action"]["action_id"] = result["proposal"]["action_id"] = "other"
        elif fault == "substituted_display":
            result["proposal"]["display"]["title"] = "unrelated"
            result["challenge"] = proposal_challenge(
                result["proposal"], record.challenge_nonce
            ).payload()
        elif fault == "authority":
            result["action"]["authorization"]["approved"] = True
        elif fault == "nonce":
            result["challenge"]["challenge_nonce"] = ""
        elif fault == "missing":
            del result["action"]
        elif fault == "terminal":
            result["proposal"]["state"] = "TERMINAL"
        elif fault == "wrong_capability":
            result["challenge"]["capability_id"] = "something.else"
        return result

    monkeypatch.setattr(daemon, "get_operator_challenge", response)
    broker = OperatorDaemon(
        identity=identity, socket_path=tmp_path / "operatord.sock", daemon_client=daemon
    )
    result = await broker.handle(
        "uid:1000", "approvals.confirm_mcp_form_bound",
        {
            "request_id": record.request_id, "expected_daemon_instance_id": GEN,
            **({} if fault == "missing_binding" else {"review_digest": binding}),
            "action_intent_hash": record.action_intent_hash, "approve": True,
        },
    )
    assert not signed and not daemon.decisions
    assert result["ok"] is False
