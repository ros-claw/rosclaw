"""Independent operator and exact decision recovery. No devices or transport outside the fixture."""

import copy
import json
import os
from datetime import UTC, datetime, timedelta

import pytest

from rosclaw.daemon.client import DaemonResponseLostError
from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.daemon.service import ControlPlaneError, DaemonControlPlane
from rosclaw.kernel import ExecutionMode
from rosclaw.operatord import human
from rosclaw.operatord.cli import dispatch_operatord_argv
from rosclaw.operatord.enrollment import enroll
from tests.daemon.test_operator_proposals import _action, _executor, _runtime
from tests.operator_proof import build_proof


class PeerClient:
    def __init__(self, service, operator, daemon_uid):
        self.service = service
        self.peer = operator
        self.expected_daemon_uid = daemon_uid
        self.decisions = []
        self.after = "ok"

    def daemon_identity(self):
        return self.service.daemon_identity_dict()

    def get_operator_challenge(self, request_id):
        return copy.deepcopy(self.service.get_operator_challenge(request_id, self.peer))

    def decide_operator_proposal(self, request_id, **kwargs):
        self.decisions.append((request_id, kwargs))
        reply = self.service.decide_operator_proposal(request_id, peer=self.peer, **kwargs)
        if self.after == "ok":
            return copy.deepcopy(reply)
        if self.after == "bad_receipt":
            bad = copy.deepcopy(reply)
            bad["decision_receipt"]["signature_b64"] = "wrong"
            return bad
        raise DaemonResponseLostError("LOST", "reply missing")

    def get_operator_proposal(self, request_id):
        if self.after == "offline":
            raise DaemonResponseLostError("LOST", "offline")
        result = copy.deepcopy(self.service.get_operator_proposal(request_id, self.peer))
        if self.after == "bad_receipt":
            result["proposal"]["decision_receipt"]["signature_b64"] = "wrong"
        return result


@pytest.fixture
def pending(tmp_path, monkeypatch):
    admin_uid = os.geteuid()
    admin = PeerCredentials(pid=110, uid=admin_uid, gid=20)
    owner = PeerCredentials(pid=111, uid=admin_uid + 1, gid=20)
    operator = PeerCredentials(pid=112, uid=admin_uid + 2, gid=20)
    identity = enroll(tmp_path / "operatord", uid=operator.uid)
    runtime = _runtime()
    runtime.action_gateway.register_executor("rh56.finger.move", ExecutionMode.REAL, _executor)
    with DaemonLedger(tmp_path / "ledger") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        try:
            service.register_operator_enrollment(
                identity.enrollment_id,
                public_key_pem=identity.public_key_pem,
                operator_uid=operator.uid,
                peer=admin,
            )
            action = _action("review-id")
            action.arguments["label"] = "x\n\x1b[2J\u202etext"
            proposal = service.create_operator_proposal(
                action,
                peer=owner,
                display={"title": "INJECTED fake stop", "parameters": {"delta_raw": 0}},
                ttl_sec=45,
            )["proposal"]
            client = PeerClient(service, operator, admin_uid)
            monkeypatch.setattr("rosclaw.daemon.client.DaemonClient", lambda: client)
            monkeypatch.setattr("rosclaw.operatord.enrollment.load_identity", lambda _: identity)
            monkeypatch.setattr(human, "requester_is_foreground", lambda _: True)
            yield client, proposal, identity, owner, admin
        finally:
            service.close()


def command(proposal, *extra):
    return dispatch_operatord_argv(["operatord", "review", proposal["request_id"], *extra])


@pytest.mark.parametrize(
    "answer,after",
    [
        (True, "ok"),
        (False, "ok"),
        (True, "lost"),
        (False, "lost"),
        (True, "bad_receipt"),
        (True, "offline"),
    ],
)
def test_terminal_review_decision_and_reconciliation(pending, monkeypatch, capsys, answer, after):
    client, p, identity, owner, admin = pending
    client.after = after
    client.expected_daemon_uid = admin.uid
    cards = []

    def confirm(card, *, timeout_sec):
        cards.append(card)
        assert 0 < timeout_sec <= 45
        return human.HumanPromptResult(answer, "tty-yn", "test")

    monkeypatch.setattr(human, "confirm_on_tty", confirm)
    unknown = after in ("bad_receipt", "offline")
    assert command(p) == (2 if unknown else 0)
    captured = capsys.readouterr()
    assert len(client.decisions) == 1
    report = captured.err if unknown else captured.out
    assert p["action_id"] in report and p["request_id"] in report
    assert all(
        x not in report
        for x in (
            "signature_b64",
            "approval_id",
            "permit_id",
            "challenge_nonce",
            "dispatch_result",
            "COMPLETED",
        )
    )
    if unknown:
        assert "OPERATOR_DECISION_UNKNOWN" in report
    else:
        result = json.loads(report)
        assert result["decision"] == ("ACCEPT" if answer else "DECLINE")
        assert result["decision_receipt_verified"] is True
        assert result["reconciled"] is (after == "lost")
        assert result["action_submitted"] is answer
        assert result["execution_verified"] is False
    assert len(cards) == 1
    for expected in [
        "rh56.finger.move",
        "REAL",
        "sha256:body",
        "review-id",
        '"delta_raw": 20',
        "lease_ttl_ms",
        "deadline_at",
        "orphan_policy",
        "verification_policy",
        "\\u001b",
        "\\u202e",
        p["expires_at"],
        str(owner.uid),
    ]:
        assert expected in cards[0]
    assert all(
        x not in cards[0] for x in ("INJECTED", "forged-agent", "forged-permit", "\x1b", "\u202e")
    )
    assert command(p) == 2
    assert len(cards) == len(client.decisions) == 1
    assert (
        client.service.get_operator_proposal(p["request_id"], owner)["proposal"][
            "decision_receipt"
        ]["operator_enrollment_id"]
        == identity.enrollment_id
    )


@pytest.mark.parametrize(
    "case",
    [
        "expired",
        "identity",
        "action",
        "display",
        "origin",
        "mode",
        "proposal",
        "oversize",
        "generation",
        "changed",
        "background",
        "uid_unpinned",
        "same_user",
        "same_daemon",
        "no_reply",
        "flags",
        "nonce",
        "revoked",
        "unknown_authority",
        "swapped_action_id",
    ],
)
def test_review_fails_before_signing_any_unbound_or_stale_action(pending, case, monkeypatch):
    client, p, identity, owner, admin = pending
    challenge = client.get_operator_challenge
    calls = []

    def forged(request_id):
        payload = challenge(request_id)
        if case == "action":
            payload["action"]["arguments"]["delta_raw"] = 0
        elif case == "display":
            payload["proposal"]["display"]["title"] = "substitution"
        elif case == "origin":
            payload["proposal"]["origin"]["uid"] = True
        elif case == "expired":
            payload["challenge"]["expires_at"] = (
                datetime.now(UTC) - timedelta(minutes=1)
            ).isoformat()
        elif case == "mode":
            payload["challenge"]["execution_mode"] = "SHADOW"
        elif case == "proposal":
            payload["proposal"]["request_id"] = "other"
        elif case == "oversize":
            payload["action"]["actor_id"] = "A" * 40000
        elif case == "generation":
            payload["challenge"]["daemon_instance_id"] = "other"
        elif case == "changed" and calls:
            payload["challenge"]["challenge_nonce"] = "B" * 43
        elif case == "same_user":
            payload["proposal"]["origin"]["uid"] = identity.uid
        elif case == "swapped_action_id":
            payload["proposal"]["action_id"] = payload["action"]["action_id"] = "other"
        elif case == "unknown_authority":
            payload["action"]["authorization"]["approved"] = True
        elif case == "nonce":
            payload["challenge"]["challenge_nonce"] = ""
        return payload

    monkeypatch.setattr(client, "get_operator_challenge", forged)
    if case == "background":
        monkeypatch.setattr(human, "requester_is_foreground", lambda _: False)
    if case == "identity":
        monkeypatch.setattr(client, "daemon_identity", lambda: {"public_key_pem": "invalid"})
    if case == "uid_unpinned":
        client.expected_daemon_uid = None
    if case == "same_daemon":
        client.expected_daemon_uid = identity.uid

    def prompt(card, **kwargs):
        calls.append(card)
        if case == "revoked":
            client.service.revoke_operator_enrollment(identity.enrollment_id, peer=admin)
        return human.HumanPromptResult(None if case == "no_reply" else True, "tty-yn", "test")

    monkeypatch.setattr(human, "confirm_on_tty", prompt)
    args = ["--yes"] if case == "flags" else []
    assert command(p, *args) == 2
    assert len(calls) == int(case in ("changed", "revoked", "no_reply"))
    assert client.decisions == []


def test_operator_sees_exact_pending_action_without_withdrawal_rights(pending):
    client, p, _, agent, _ = pending
    request_id = p["request_id"]
    result = client.get_operator_challenge(request_id)
    assert result["action"]["arguments"]["delta_raw"] == 20
    assert result["proposal"] == p
    assert client.get_operator_proposal(request_id)["proposal"] == p
    with pytest.raises(ControlPlaneError):
        client.service.cancel_operator_proposal(
            request_id, client.peer, expected_daemon_instance_id=p["daemon_instance_id"]
        )
    with pytest.raises(ControlPlaneError):
        client.service.get_operator_challenge(request_id, agent)
    assert "challenge_nonce" not in p and "action" not in p


@pytest.mark.parametrize("decision", ["ACCEPT", "DECLINE"])
def test_decision_replay_requires_original_proof_identity_and_returns_same_receipt(
    pending, decision
):
    client, p, identity, _, _ = pending
    rid = p["request_id"]
    challenge = client.get_operator_challenge(rid)["challenge"]
    proof = build_proof(identity, challenge, decision, method="tty-yn")
    args = {
        "decision": decision,
        "principal_id": f"user:local:{identity.uid}",
        "channel": "tty",
        "reason": "test",
        "proof": proof,
    }
    reply = client.decide_operator_proposal(rid, **args)
    for change in [
        {"proof": build_proof(identity, {**challenge, "proposal_id": "different"}, decision)},
        {"proof": build_proof(identity, challenge, decision, method="other")},
        {"principal_id": "other"},
        {"channel": "other"},
    ]:
        with pytest.raises(ControlPlaneError):
            client.decide_operator_proposal(rid, **{**args, **change})
    assert (
        client.decide_operator_proposal(rid, **args)["decision_receipt"]
        == reply["decision_receipt"]
    )


def test_revocation_between_initial_check_and_admission_is_final(pending, monkeypatch):
    import rosclaw.daemon.service as service_module

    client, p, identity, _, admin = pending
    rid = p["request_id"]
    proof = build_proof(identity, client.get_operator_challenge(rid)["challenge"], "ACCEPT")
    verify = service_module.verify_b64

    def revoke(*args):
        checked = verify(*args)
        client.service.revoke_operator_enrollment(identity.enrollment_id, peer=admin)
        return checked

    monkeypatch.setattr(service_module, "verify_b64", revoke)
    with pytest.raises(ControlPlaneError, match="revoked"):
        client.decide_operator_proposal(
            rid, decision="ACCEPT", principal_id="peer", channel="test", reason="test", proof=proof
        )


@pytest.mark.parametrize(
    "failure",
    [
        "burn",
        "own_uid",
        "admin",
        "fake_principal",
        "wrong_method",
        "stale_challenge",
        "malformed_proof",
    ],
)
def test_separate_agent_cannot_authorize_through_compatibility_paths(pending, failure, monkeypatch):
    from rosclaw.daemon.operator_registry import RegistryError

    client, p, identity, owner, admin = pending
    rid = p["request_id"]
    peer = client.peer
    if failure in ("own_uid", "admin"):
        peer = owner if failure == "own_uid" else admin
        from dataclasses import replace

        identity = replace(identity, enrollment_id="external")
        client.service.register_operator_enrollment(
            identity.enrollment_id,
            public_key_pem=identity.public_key_pem,
            operator_uid=peer.uid,
            peer=admin,
        )
    if failure == "burn":

        def fail(_nonce):
            raise RegistryError("REGISTRY_UNAVAILABLE", "write failed")

        monkeypatch.setattr(client.service._operator_registry, "burn_nonce", fail)
    challenge = client.get_operator_challenge(rid)["challenge"]
    method = "mcp-form-elicitation" if failure == "wrong_method" else "tty-yn"
    proof = build_proof(identity, challenge, "ACCEPT", method=method)
    if failure == "stale_challenge":
        proof = build_proof(
            identity,
            challenge,
            "ACCEPT",
            method=method,
            decided_at=(datetime.now(UTC) - timedelta(seconds=20)).isoformat(),
        )
    if failure == "malformed_proof":
        proof["other"] = "extra"
    with pytest.raises(ControlPlaneError):
        client.service.decide_operator_proposal(
            rid,
            decision="ACCEPT",
            proof=proof,
            principal_id="false" if failure == "fake_principal" else f"user:local:{peer.uid}",
            channel="tty",
            reason="test",
            peer=peer,
        )
    assert not client.service.ledger.events(entity_kind="ACTION")
    assert not client.service.ledger.events(event_type="OPERATOR_PROPOSAL_PERMIT_ISSUED")
