"""Daemon and socket tests for trusted pending proposal decisions."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from rosclaw.agentd.operator_socket import operator_call
from rosclaw.contracts.operator.decision import compute_display_hash
from rosclaw.core.runtime import Runtime, RuntimeConfig
from rosclaw.daemon.client import DaemonClient, DaemonRequestError, DaemonResponseLostError
from rosclaw.daemon.ledger import DaemonLedger, LedgerError
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import ControlPlaneError, DaemonControlPlane
from rosclaw.kernel import (
    ActionEnvelope,
    ActionExecutionResult,
    ActionState,
    AuthorizationContext,
    EvidenceLevel,
    ExecutionMode,
    VerificationPolicy,
)
from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.mcp.schemas.common import MCPError
from rosclaw.operatord.server import OperatorDaemon
from tests.operator_proof import (
    build_proof,
    decide_via_proof,
    make_identity,
    register_identity,
)


def _runtime() -> Runtime:
    return Runtime(
        RuntimeConfig(
            robot_id="rh56-test",
            enable_firewall=False,
            enable_memory=False,
            enable_practice=False,
            enable_skill_manager=False,
            enable_knowledge=False,
            enable_how=False,
            enable_auto=False,
            enable_provider=False,
            enable_sense=False,
            enable_event_persistence=False,
            enable_tracing=False,
        )
    )


def _action(
    action_id: str,
    *,
    lease_ttl_ms: int = 10_000,
    renew_interval_ms: int = 3_000,
) -> ActionEnvelope:
    return ActionEnvelope(
        action_id=action_id,
        actor_id="codex-agent",
        agent_framework="codex",
        session_id=f"session-{action_id}",
        body_id="rh56-test",
        body_snapshot_hash="sha256:body",
        capability_id="rh56.finger.move",
        arguments={"finger": "index", "delta_raw": 20},
        execution_mode=ExecutionMode.REAL,
        deadline_at=datetime.now(UTC) + timedelta(minutes=2),
        authorization=AuthorizationContext(
            principal_id="forged-agent",
            approved=True,
            approval_id="forged-permit",
            scopes=["*"],
        ),
        verification_policy=VerificationPolicy(
            required_evidence=EvidenceLevel.DRIVER_CONFIRMED,
            timeout_sec=2.0,
        ),
        lease_ttl_ms=lease_ttl_ms,
        renew_interval_ms=renew_interval_ms,
    )


def _executor(action: ActionEnvelope) -> ActionExecutionResult:
    return ActionExecutionResult(
        final_state=ActionState.COMPLETED,
        evidence_level=EvidenceLevel.DRIVER_CONFIRMED,
        authorization_decision={"authorized": action.authorization.approved},
        dispatch_result={"accepted": True},
        driver_ack={"acknowledged": True},
    )


def test_broker_accepts_exact_proposal_without_exposing_challenge_or_permit(
    tmp_path: Path,
) -> None:
    runtime = _runtime()
    runtime.action_gateway.register_executor("rh56.finger.move", ExecutionMode.REAL, _executor)
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    with DaemonLedger(database, key_path=key) as ledger:
        daemon = RosclawDaemon(
            service=DaemonControlPlane(runtime=runtime, ledger=ledger),
            socket_path=tmp_path / "run" / "rosclawd.sock",
        )
        daemon.start()
        client = DaemonClient(socket_path=daemon.socket_path)
        try:
            proposed_action = _action("action-broker-accepted")
            created = client.create_operator_proposal(
                proposed_action,
                display={"title": "Move one finger", "risk_tier": "HIGH"},
                ttl_sec=60.0,
            )
            public = created["proposal"]
            assert "challenge_nonce" not in public
            assert "permit_id" not in str(created).lower()
            assert "authorized_action" not in created
            pending = client.list_pending_operator_proposals()["proposals"]
            assert pending[0]["challenge_nonce"]
            identity = make_identity(tmp_path / "operatord")
            register_identity(client, identity)
            challenge = client.get_operator_challenge(public["request_id"])["challenge"]
            proof = build_proof(identity, challenge, "ACCEPT")
            decision_args = {
                "decision": "ACCEPT",
                "principal_id": "operator-shift-a",
                "channel": "operator_cli",
                "reason": "Reviewed exact bounded action",
                "proof": proof,
            }
            decided = client.decide_operator_proposal(public["request_id"], **decision_args)
            terminal = client.wait_for_action(public["action_id"], timeout_sec=2.0)
            repeated = client.decide_operator_proposal(public["request_id"], **decision_args)
            assert repeated["decision_receipt"] == decided["decision_receipt"]
            assert repeated["action"]["action_id"] == public["action_id"]

            unrelated = client.create_operator_proposal(
                _action("action-unrelated"),
                display={"title": "Another proposal"},
                ttl_sec=60.0,
            )["proposal"]
            other_challenge = client.get_operator_challenge(unrelated["request_id"])["challenge"]
            other_proof = build_proof(identity, other_challenge, "ACCEPT")
            with pytest.raises(DaemonRequestError) as rejected:
                client.decide_operator_proposal(
                    public["request_id"], **{**decision_args, "proof": other_proof}
                )
            assert rejected.value.code == "OPERATOR_PROOF_CHALLENGE_MISMATCH"
            proposal_status = client.get_operator_proposal(public["request_id"])
            duplicate = client.create_operator_proposal(
                proposed_action,
                display={"title": "Move one finger", "risk_tier": "HIGH"},
                ttl_sec=60.0,
            )
            events = ledger.events(entity_kind="OPERATOR_PROPOSAL", entity_id=public["request_id"])
        finally:
            daemon.stop()

    assert decided["permit_exposed"] is False
    assert decided["command_dispatched"] is True
    assert terminal["receipt"]["final_state"] == "COMPLETED", terminal
    provenance = terminal["receipt"]["authorization_decision"]["provenance"]
    assert provenance["proposal_request_id"] == public["request_id"]
    assert provenance["operator_principal"] == "operator-shift-a"
    assert provenance["decision_channel"] == "operator_cli"
    assert proposal_status["proposal"]["state"] == "TERMINAL"
    assert duplicate["proposal"]["request_id"] == public["request_id"]
    assert duplicate["decision"] == "TERMINAL"
    assert [event.event_type for event in events] == [
        "OPERATOR_PROPOSAL_CREATED",
        "OPERATOR_PROPOSAL_PRESENTED",
        "OPERATOR_PROPOSAL_ACCEPTED",
        "OPERATOR_PROPOSAL_PERMIT_ISSUED",
        "OPERATOR_PROPOSAL_SUBMITTED",
        "OPERATOR_DECISION_RECEIPT_ISSUED",
        "OPERATOR_PROPOSAL_TERMINAL",
    ]
    receipt = decided["decision_receipt"]
    assert receipt["decision"] == "ACCEPT"
    assert receipt["proposal_id"] == public["request_id"]
    assert receipt["signature_b64"]


def test_daemon_challenge_hash_matches_agentd_projected_card_id(tmp_path: Path) -> None:
    runtime = _runtime()
    with DaemonLedger(
        tmp_path / "state" / "ledger.sqlite3",
        key_path=tmp_path / "state" / "ledger.key",
    ) as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        daemon_peer = PeerCredentials(pid=100, uid=os.geteuid(), gid=os.getegid())
        display = {
            "title": "Bounded turn",
            "summary": "Rotate left by a bounded angle",
            "risk_tier": "LOW",
            "parameters": {"yaw": 0.35},
        }
        proposal = service.create_operator_proposal(
            _action("action-agentd-projected-card"),
            display=display,
            ttl_sec=60.0,
            peer=daemon_peer,
            client_reference={
                "agent_request_id": "appr-agentd-projected-card",
                "mission_id": "mission-real",
            },
        )["proposal"]
        approval = service.get_operator_challenge(proposal["request_id"], daemon_peer)
        challenge = approval["challenge"]

    assert approval["action_timing"] == {
        "deadline_at": proposal["deadline_at"],
        "verification_timeout_sec": 2.0,
    }
    assert challenge["agent_request_id"] == "appr-agentd-projected-card"
    assert challenge["display_hash"] == compute_display_hash(
        request_id="appr-agentd-projected-card",
        title=display["title"],
        summary=display["summary"],
        risk_tier=display["risk_tier"],
        parameters=display["parameters"],
        body_hash="sha256:body",
        expires_at=challenge["expires_at"],
    )


def test_decline_and_wrong_challenge_never_issue_permit_or_dispatch(tmp_path: Path) -> None:
    runtime = _runtime()
    runtime.action_gateway.register_executor("rh56.finger.move", ExecutionMode.REAL, _executor)
    with DaemonLedger(
        tmp_path / "state" / "ledger.sqlite3",
        key_path=tmp_path / "state" / "ledger.key",
    ) as ledger:
        daemon = RosclawDaemon(
            service=DaemonControlPlane(runtime=runtime, ledger=ledger),
            socket_path=tmp_path / "run" / "rosclawd.sock",
        )
        daemon.start()
        client = DaemonClient(socket_path=daemon.socket_path)
        try:
            created = client.create_operator_proposal(
                _action("action-broker-declined"),
                display={"title": "Move one finger"},
                ttl_sec=60.0,
            )["proposal"]
            identity = make_identity(tmp_path / "operatord")
            register_identity(client, identity)
            challenge = client.get_operator_challenge(created["request_id"])["challenge"]
            tampered = dict(challenge, challenge_nonce="wrong-challenge")
            with pytest.raises(DaemonRequestError) as wrong:
                client.decide_operator_proposal(
                    created["request_id"],
                    decision="ACCEPT",
                    principal_id="operator-shift-a",
                    channel="operator_cli",
                    reason="Injected decision",
                    proof=build_proof(identity, tampered, "ACCEPT"),
                )
            declined = decide_via_proof(
                client,
                created["request_id"],
                identity,
                "DECLINE",
                principal_id="operator-shift-a",
                channel="operator_cli",
                reason="Workspace is not clear",
            )
            status = client.get_runtime_status()
        finally:
            daemon.stop()

    assert wrong.value.code == "OPERATOR_PROOF_CHALLENGE_MISMATCH"
    assert declined["proposal"]["state"] == "DECLINED"
    assert declined["decision_receipt"]["decision"] == "DECLINE"
    assert declined["command_dispatched"] is False
    assert status["permits"]["registered"] == 0
    assert status["queue"]["FINISHED"] == 0
    assert status["hardware_actions_executed"] == 0


def test_agent_uid_cannot_list_or_decide_operator_proposals(tmp_path: Path) -> None:
    with DaemonLedger(
        tmp_path / "state" / "ledger.sqlite3",
        key_path=tmp_path / "state" / "ledger.key",
    ) as ledger:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()
        agent = PeerCredentials(pid=111, uid=os.geteuid() + 1, gid=os.getegid())
        proposal = service.create_operator_proposal(
            _action("action-untrusted-decision"),
            display={"title": "Move one finger"},
            ttl_sec=60.0,
            peer=agent,
        )["proposal"]
        with pytest.raises(ControlPlaneError) as denied_list:
            service.list_pending_operator_proposals(agent)
        # agent 自签 proof（未登记的 identity）——PERMISSION_DENIED；
        # 顺带覆盖"空 proof"与"无 enrollment 抢注不可能"。
        intruder = make_identity(tmp_path / "intruder")
        daemon_peer = PeerCredentials(pid=100, uid=os.geteuid(), gid=os.getegid())
        challenge = service.get_operator_challenge(proposal["request_id"], daemon_peer)["challenge"]
        with pytest.raises(ControlPlaneError) as denied_decision:
            service.decide_operator_proposal(
                proposal["request_id"],
                decision="ACCEPT",
                principal_id="agent-self",
                channel="agent",
                reason="Agent attempted self-approval",
                peer=agent,
                proof=build_proof(intruder, challenge, "ACCEPT"),
            )
        with pytest.raises(ControlPlaneError) as empty_proof:
            service.decide_operator_proposal(
                proposal["request_id"],
                decision="ACCEPT",
                principal_id="agent-self",
                channel="agent",
                reason="Agent attempted self-approval",
                peer=agent,
                proof={},
            )
        service.close()

    assert denied_list.value.code == "PERMISSION_DENIED"
    assert denied_decision.value.code == "PERMISSION_DENIED"
    assert empty_proof.value.code == "INVALID_OPERATOR_PROOF"


def test_agent_can_cancel_only_its_own_pending_proposal(tmp_path: Path) -> None:
    with DaemonLedger(
        tmp_path / "state" / "ledger.sqlite3",
        key_path=tmp_path / "state" / "ledger.key",
    ) as ledger:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()
        owner = PeerCredentials(pid=111, uid=os.geteuid() + 1, gid=os.getegid())
        stranger = PeerCredentials(pid=222, uid=os.geteuid() + 2, gid=os.getegid())
        proposal = service.create_operator_proposal(
            _action("action-agent-cancelled"),
            display={"title": "Move one finger"},
            ttl_sec=60.0,
            peer=owner,
        )["proposal"]
        with pytest.raises(ControlPlaneError) as denied:
            service.cancel_operator_proposal(proposal["request_id"], stranger)
        cancelled = service.cancel_operator_proposal(proposal["request_id"], owner)
        repeated = service.cancel_operator_proposal(proposal["request_id"], owner)
        events = ledger.events(entity_kind="OPERATOR_PROPOSAL", entity_id=proposal["request_id"])
        service.close()

    assert denied.value.code == "PROPOSAL_OWNERSHIP_MISMATCH"
    assert cancelled["proposal"]["state"] == "CANCELLED"
    assert cancelled["command_dispatched"] is False
    assert repeated["proposal"]["state"] == "CANCELLED"
    assert [event.event_type for event in events] == [
        "OPERATOR_PROPOSAL_CREATED",
        "OPERATOR_PROPOSAL_CANCELLED",
    ]


def test_daemon_restart_durably_invalidates_pending_proposal(tmp_path: Path) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    request_id = ""
    with DaemonLedger(database, key_path=key) as ledger:
        first = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        first.start()
        request_id = first.create_operator_proposal(
            _action("action-pending-before-restart"),
            display={"title": "Move one finger"},
            ttl_sec=60.0,
            peer=PeerCredentials(pid=100, uid=os.geteuid(), gid=os.getegid()),
        )["proposal"]["request_id"]
        first.close()

    with DaemonLedger(database, key_path=key) as ledger:
        second = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        events = ledger.events(entity_kind="OPERATOR_PROPOSAL", entity_id=request_id)
        second.close()

    assert events[-1].event_type == "OPERATOR_PROPOSAL_INVALIDATED"
    assert events[-1].payload["failure_code"] == "PROPOSAL_DAEMON_RESTARTED"


def test_operator_broker_supervises_origin_owned_action_lease(tmp_path: Path) -> None:
    runtime = _runtime()
    finish = threading.Event()

    def slow_executor(action: ActionEnvelope) -> ActionExecutionResult:
        assert finish.wait(8), "test driver never received the recorded renewal"
        return _executor(action)

    runtime.action_gateway.register_executor("rh56.finger.move", ExecutionMode.REAL, slow_executor)
    with DaemonLedger(
        tmp_path / "state" / "ledger.sqlite3",
        key_path=tmp_path / "state" / "ledger.key",
    ) as ledger:
        daemon = RosclawDaemon(
            service=DaemonControlPlane(runtime=runtime, ledger=ledger),
            socket_path=tmp_path / "run" / "rosclawd.sock",
        )
        daemon.start()
        client = DaemonClient(socket_path=daemon.socket_path)
        try:
            public = client.create_operator_proposal(
                _action(
                    "action-broker-lease",
                    lease_ttl_ms=4_000,
                    renew_interval_ms=200,
                ),
                display={"title": "Slow bounded action"},
                ttl_sec=60.0,
            )["proposal"]
            identity = make_identity(tmp_path / "operatord")
            register_identity(client, identity)
            decide_via_proof(
                client,
                public["request_id"],
                identity,
                "ACCEPT",
                principal_id="operator-shift-a",
                channel="operator_cli",
                reason="Supervise until terminal receipt",
            )
            action_id = public["action_id"]
            # The origin's waiter must renew its broker-admitted action while
            # the fixture driver is still running. Observe the durable event
            # instead of racing a fixed sleep against runner scheduling.
            with ThreadPoolExecutor(max_workers=1) as waiter:
                waiting = waiter.submit(client.wait_for_action, action_id, timeout_sec=8.0)
                try:
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        events = ledger.events(entity_kind="ACTION_LEASE", entity_id=action_id)
                        if any(event.event_type == "ACTION_LEASE_RENEWED" for event in events):
                            break
                        if waiting.done():
                            pytest.fail(f"Action finished before renewal: {waiting.result()}")
                        time.sleep(0.02)
                    else:
                        pytest.fail("Origin waiter did not record an action lease renewal")
                finally:
                    finish.set()
                terminal = waiting.result()
        finally:
            finish.set()
            daemon.stop()

    assert terminal["receipt"]["final_state"] == "COMPLETED", terminal
    assert terminal["receipt"]["errors"] == []


def test_cancelling_proposal_preserves_preexisting_session(tmp_path: Path) -> None:
    peer = PeerCredentials(pid=101, uid=os.geteuid(), gid=os.getegid())
    action = _action("reuse-existing-session")
    with DaemonLedger(tmp_path / "ledger.sqlite3", key_path=tmp_path / "ledger.key") as ledger:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()
        try:
            service.create_session(
                session_id=action.session_id,
                actor_id=action.actor_id,
                agent_framework=action.agent_framework,
                body_scope=[action.body_id],
                capability_scope=[action.capability_id],
                ttl_ms=70_000,
                peer=peer,
                creation_id="original-session-owner",
            )
            created = service.create_operator_proposal(
                action,
                display={"title": "Shared session proposal"},
                ttl_sec=60,
                peer=peer,
                session_creation_id="different-creation",
            )
            assert created["session_created_by_request"] is False
            service.cancel_operator_proposal(created["proposal"]["request_id"], peer)
            assert service.get_session(action.session_id, peer)["session"]["state"] == "ACTIVE"
        finally:
            service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "confirmation_path", ["inline", "deferred", "lost_ack", "lost_broker_ack", "wait_cancelled"]
)
async def test_stdio_owner_renews_confirmed_action_without_model_polls_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirmation_path: str
) -> None:
    runtime = _runtime()
    started = threading.Event()
    release = threading.Event()
    decision_admitted = asyncio.Event()
    deliver_reply = asyncio.Event()

    def execute(action: ActionEnvelope) -> ActionExecutionResult:
        started.set()
        assert release.wait(timeout=5)
        return _executor(action)

    runtime.action_gateway.register_executor("rh56.finger.move", ExecutionMode.REAL, execute)
    with DaemonLedger(tmp_path / "ledger.sqlite3", key_path=tmp_path / "ledger.key") as ledger:
        daemon = RosclawDaemon(
            service=DaemonControlPlane(runtime=runtime, ledger=ledger),
            socket_path=tmp_path / "rosclawd.sock",
        )
        daemon.start()
        client = DaemonClient(socket_path=daemon.socket_path)
        identity = make_identity(tmp_path / "operator")
        register_identity(client, identity)
        broker_client = DaemonClient(socket_path=daemon.socket_path)
        operator_broker = None
        broker_socket = tmp_path / "broker.sock"
        if confirmation_path == "lost_broker_ack":
            call = broker_client.call

            def drop_decision_reply(method, params=None):
                result = call(method, params)
                if method == "operator.proposal.decide":
                    raise DaemonResponseLostError("DAEMON_UNAVAILABLE", "lost daemon decide reply")
                return result

            monkeypatch.setattr(broker_client, "call", drop_decision_reply)
            operator_broker = OperatorDaemon(
                identity=identity, socket_path=broker_socket, daemon_client=broker_client
            )
            await operator_broker.start()

        async def approve(params):
            if operator_broker is not None:
                return await operator_call(broker_socket, "approvals.confirm_mcp_form", params)
            result = await asyncio.to_thread(
                decide_via_proof,
                broker_client,
                params["request_id"],
                identity,
                principal_id=params.get("requested_principal", "operator-1"),
            )
            if confirmation_path == "wait_cancelled":
                decision_admitted.set()
                await deliver_reply.wait()
            if confirmation_path == "lost_ack":
                raise TimeoutError("broker response lost after the exact decision")
            return {"ok": True, "approved": True, "action": result["action"]}

        facade = RuntimeClient(
            project_root=tmp_path,
            robot_id="rh56-test",
            runtime_profile={},
            daemon_client=client,
            operator_confirm=approve,
            supervise_real=True,
        )
        original = facade._build_action

        def with_short_lease(**kwargs):
            action, mode = original(**kwargs)
            action.lease_ttl_ms = 750
            action.renew_interval_ms = 125
            return action, mode

        monkeypatch.setattr(facade, "_build_action", with_short_lease)
        prepared = facade.prepare_operator_action(
            capability_id="rh56.finger.move",
            arguments={"finger": "index"},
            body_snapshot_hash="sha256:body",
        )
        try:
            if confirmation_path == "deferred":
                proposal = await facade.defer_operator_action(prepared)
                await approve({"request_id": proposal["proposal"]["request_id"]})
                ticket = client.get_action_status(prepared.action.action_id)
            else:
                confirmation = facade.confirm_operator_action(
                    prepared,
                    principal_id="operator-1",
                    confirmation={
                        "accepted": True,
                        "action_intent_hash": prepared.approval_request["action_intent_hash"],
                    },
                    wait_timeout_sec=0.01,
                )
                if confirmation_path == "wait_cancelled":
                    waiter = asyncio.create_task(confirmation)
                    async with asyncio.timeout(2.0):
                        await decision_admitted.wait()
                    ticket = client.get_action_status(prepared.action.action_id)
                    waiter.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await waiter
                    deliver_reply.set()
                else:
                    ticket = await confirmation
            assert await asyncio.to_thread(started.wait, 2.0)
            await asyncio.sleep(1.0)
            progress = client.get_action_status(ticket["action_id"])
            assert progress["state"] == "RUNNING"
            assert (
                progress["action_lease"]["last_renewed_at"]
                > ticket["action_lease"]["last_renewed_at"]
            )
            await facade.aclose()
            assert client.get_session(prepared.action.session_id)["session"]["state"] == "CLOSED"
            release.set()
            terminal = client.wait_for_action(ticket["action_id"], timeout_sec=2.0)
            assert terminal["receipt"]["final_state"] == "ORPHANED"
        finally:
            release.set()
            await facade.aclose()
            if operator_broker is not None:
                await operator_broker.stop()
            daemon.stop()


def test_proposal_audit_failure_revokes_permit_and_prevents_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _runtime()
    runtime.action_gateway.register_executor("rh56.finger.move", ExecutionMode.REAL, _executor)
    with DaemonLedger(
        tmp_path / "state" / "ledger.sqlite3",
        key_path=tmp_path / "state" / "ledger.key",
    ) as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        daemon_peer = PeerCredentials(pid=100, uid=os.geteuid(), gid=os.getegid())
        created = service.create_operator_proposal(
            _action("action-proposal-ledger-failure"),
            display={"title": "Move one finger"},
            ttl_sec=60.0,
            peer=daemon_peer,
        )["proposal"]
        identity = make_identity(tmp_path / "operatord")
        service.register_operator_enrollment(
            identity.enrollment_id,
            public_key_pem=identity.public_key_pem,
            operator_uid=identity.uid,
            peer=daemon_peer,
        )
        challenge = service.get_operator_challenge(created["request_id"], daemon_peer)["challenge"]
        original_append = ledger.append

        def fail_permit_transition(event_type: str, **kwargs: Any):
            if event_type == "OPERATOR_PROPOSAL_PERMIT_ISSUED":
                raise LedgerError("injected proposal audit failure")
            return original_append(event_type, **kwargs)

        monkeypatch.setattr(ledger, "append", fail_permit_transition)
        with pytest.raises(ControlPlaneError) as failed:
            service.decide_operator_proposal(
                created["request_id"],
                decision="ACCEPT",
                principal_id="operator-shift-a",
                channel="operator_cli",
                reason="Reviewed exact action",
                peer=daemon_peer,
                proof=build_proof(identity, challenge, "ACCEPT"),
            )
        status = service.get_runtime_status(daemon_peer)
        service.close()

    assert failed.value.code == "LEDGER_UNAVAILABLE"
    assert status["permits"]["registered"] == 1
    assert status["permits"]["revoked"] == 1
    assert status["queue"]["FINISHED"] == 0
    assert status["hardware_actions_executed"] == 0
    assert status["ledger"]["write_failed"] is True
    assert status["supervision_state"] == "ESTOPPED"


def _prepare_exact_decision(
    service: DaemonControlPlane, tmp_path: Path, action: ActionEnvelope, peer: PeerCredentials
) -> tuple[dict[str, Any], dict[str, Any]]:
    proposal = service.create_operator_proposal(
        action, display={"title": "Move one finger"}, ttl_sec=60.0, peer=peer
    )["proposal"]
    identity = make_identity(tmp_path / "operatord", uid=peer.uid)
    service.register_operator_enrollment(
        identity.enrollment_id,
        public_key_pem=identity.public_key_pem,
        operator_uid=identity.uid,
        peer=PeerCredentials(pid=100, uid=os.geteuid(), gid=os.getegid()),
    )
    challenge = service.get_operator_challenge(proposal["request_id"], peer)["challenge"]
    return proposal, {
        "decision": "ACCEPT",
        "principal_id": "operator-shift-a",
        "channel": "operator_cli",
        "reason": "Reviewed exact action",
        "proof": build_proof(identity, challenge, "ACCEPT"),
    }


def test_receipt_write_failure_rolls_back_action_admission(tmp_path: Path) -> None:
    action = _action("action-failed-admission")
    runtime = _runtime()
    dispatches = []

    def execute(envelope: ActionEnvelope) -> ActionExecutionResult:
        dispatches.append(envelope.action_id)
        return _executor(envelope)

    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.REAL, execute)
    database = tmp_path / "state" / "ledger.sqlite3"
    peer = PeerCredentials(pid=100, uid=os.geteuid(), gid=os.getegid())
    with DaemonLedger(database) as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        try:
            proposal, decision = _prepare_exact_decision(service, tmp_path, action, peer)
            with sqlite3.connect(database) as connection:
                connection.executescript("""
                    CREATE TRIGGER fail_decision_receipt BEFORE INSERT ON ledger_events
                    WHEN NEW.event_type = 'OPERATOR_DECISION_RECEIPT_ISSUED'
                    BEGIN
                        SELECT RAISE(ABORT, 'injected decision receipt write failure');
                    END;
                    """)
            with pytest.raises(ControlPlaneError) as failure:
                service.decide_operator_proposal(proposal["request_id"], peer=peer, **decision)
            assert failure.value.code == "LEDGER_UNAVAILABLE"
            with pytest.raises(ControlPlaneError) as missing:
                service.get_action_status(action.action_id, peer)
            assert missing.value.code == "LEDGER_UNAVAILABLE"
        finally:
            service.close()

    assert dispatches == []
    with DaemonLedger(database) as reopened:
        assert reopened.events(entity_kind="ACTION", entity_id=action.action_id) == []
        assert all(event.event_type != "PERMIT_CONSUMED" for event in reopened.events())


@pytest.mark.parametrize(
    ("fault", "terminal_code", "expected_dispatches"),
    [
        ("enqueue", "DAEMON_RESTART_CANCELLED_BEFORE_DISPATCH", 0),
        ("ack", "DAEMON_RESTART_OUTCOME_UNKNOWN", 1),
        ("terminal_write", "DAEMON_RESTART_OUTCOME_UNKNOWN", 1),
    ],
)
def test_restart_reconciles_exact_admission_without_dispatching_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    terminal_code: str,
    expected_dispatches: int,
) -> None:
    class InterruptedProcess(BaseException):
        pass

    def interrupt(*args: Any, **kwargs: Any) -> None:
        raise InterruptedProcess()

    action = _action("action-crash-window")
    dispatches = []
    runtime = _runtime()

    def execute(envelope: ActionEnvelope) -> ActionExecutionResult:
        dispatches.append(envelope.action_id)
        if fault == "ack":
            interrupt()
        return _executor(envelope)

    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.REAL, execute)
    database = tmp_path / "state" / "ledger.sqlite3"
    owner = PeerCredentials(pid=100, uid=os.geteuid() + 2000, gid=os.getegid())
    unrelated = PeerCredentials(pid=101, uid=owner.uid + 1, gid=owner.gid)
    with DaemonLedger(database) as ledger:
        first = DaemonControlPlane(runtime=runtime, ledger=ledger)
        first.start()
        try:
            proposal, decision = _prepare_exact_decision(first, tmp_path, action, owner)
            request_id = proposal["request_id"]
            with monkeypatch.context() as patch:
                if fault == "enqueue":
                    patch.setattr(first._executor, "submit", interrupt)
                    with pytest.raises(InterruptedProcess):
                        first.decide_operator_proposal(request_id, peer=owner, **decision)
                else:
                    if fault == "terminal_write":
                        patch.setattr(first, "_persist_terminal_job", interrupt)
                    first.decide_operator_proposal(request_id, peer=owner, **decision)
                    first._executor.shutdown(wait=True)
        finally:
            first.close()

    second_runtime = _runtime()
    second_runtime.action_gateway.register_executor(
        action.capability_id, ExecutionMode.REAL, execute
    )
    with DaemonLedger(database) as ledger:
        second = DaemonControlPlane(runtime=second_runtime, ledger=ledger)
        second.start()
        try:
            history = second.get_operator_proposal(request_id, owner)["proposal"]
            assert history["state"] == "TERMINAL"
            assert history["daemon_instance_id"] == proposal["daemon_instance_id"]
            assert (
                history["daemon_instance_id"] != second.daemon_identity_dict()["daemon_instance_id"]
            )
            repeated = second.decide_operator_proposal(request_id, peer=owner, **decision)
            assert repeated["decision_receipt"] == history["decision_receipt"]
            assert repeated["action"]["action_id"] == action.action_id
            assert repeated["action"]["error_code"] == terminal_code
            same_request = second.create_operator_proposal(
                action, display={"title": "Move one finger"}, ttl_sec=60.0, peer=owner
            )
            assert same_request["proposal"]["request_id"] == request_id
            assert same_request["action"]["action_id"] == action.action_id
            for changed in (
                {"body_snapshot_hash": "sha256:other-body"},
                {"arguments": {"finger": "middle", "delta_raw": 5}},
                {"session_id": "another-session"},
            ):
                with pytest.raises(ControlPlaneError) as conflict:
                    second.create_operator_proposal(
                        ActionEnvelope.from_dict({**action.to_dict(), **changed}),
                        display={"title": "Move one finger"},
                        ttl_sec=60.0,
                        peer=owner,
                    )
                assert conflict.value.code == "PROPOSAL_ACTION_ID_CONFLICT"
            with pytest.raises(ControlPlaneError) as wrong_reader:
                second.get_operator_proposal(request_id, unrelated)
            assert wrong_reader.value.code == "PROPOSAL_OWNERSHIP_MISMATCH"
            with pytest.raises(ControlPlaneError) as wrong_uid:
                second.decide_operator_proposal(request_id, peer=unrelated, **decision)
            assert wrong_uid.value.code == "PERMISSION_DENIED"
            for changed in (
                {"principal_id": "another-shift"},
                {"channel": "another-channel"},
                {
                    "proof": {
                        **decision["proof"],
                        "signature_b64": "altered-signature",
                    }
                },
            ):
                with pytest.raises(ControlPlaneError):
                    second.decide_operator_proposal(
                        request_id, peer=owner, **{**decision, **changed}
                    )
            consumed = [event for event in ledger.events() if event.event_type == "PERMIT_CONSUMED"]
            assert len(consumed) == 1
        finally:
            second.close()
    assert dispatches == [action.action_id] * expected_dispatches


def test_first_submission_after_proposal_expiry_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    action = _action("action-unadmitted-expired")
    runtime = _runtime()
    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.REAL, _executor)
    peer = PeerCredentials(pid=100, uid=os.geteuid(), gid=os.getegid())
    with DaemonLedger(tmp_path / "state" / "ledger.sqlite3") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        try:
            proposal, decision = _prepare_exact_decision(service, tmp_path, action, peer)
            expired = datetime.fromisoformat(proposal["expires_at"]) + timedelta(seconds=1)
            monkeypatch.setattr("rosclaw.daemon.service.utc_now", lambda: expired)
            with pytest.raises(ControlPlaneError) as rejected:
                service.decide_operator_proposal(proposal["request_id"], peer=peer, **decision)
            assert rejected.value.code == "PROPOSAL_EXPIRED"
            assert ledger.events(entity_kind="PERMIT") == []
            assert ledger.events(entity_kind="ACTION") == []
        finally:
            service.close()


def test_admission_rolls_back_when_anchor_sync_crosses_proposal_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    action = _action("action-expired-during-admission")
    runtime = _runtime()
    dispatches = []

    def execute(envelope: ActionEnvelope) -> ActionExecutionResult:
        dispatches.append(envelope.action_id)
        return _executor(envelope)

    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.REAL, execute)
    peer = PeerCredentials(pid=100, uid=os.geteuid(), gid=os.getegid())
    database = tmp_path / "state" / "ledger.sqlite3"
    with DaemonLedger(database) as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        try:
            proposal, decision = _prepare_exact_decision(service, tmp_path, action, peer)
            expires_at = datetime.fromisoformat(proposal["expires_at"])
            now = expires_at - timedelta(milliseconds=250)

            class AdmissionClock(datetime):
                @classmethod
                def now(cls, tz=None):
                    return now.astimezone(tz) if tz is not None else now.replace(tzinfo=None)

            monkeypatch.setattr("rosclaw.daemon.service.utc_now", lambda: now)
            monkeypatch.setattr("rosclaw.daemon.ledger.datetime", AdmissionClock)
            monkeypatch.setattr("rosclaw.daemon.permits.datetime", AdmissionClock)
            write_anchor = ledger._write_anchor

            def sync_anchor(sequence, event_mac):
                nonlocal now
                write_anchor(sequence, event_mac)
                event = ledger._connection.execute(
                    "SELECT event_type FROM ledger_events WHERE sequence = ?", (sequence,)
                ).fetchone()
                if event["event_type"] == "PERMIT_CONSUMED":
                    now = expires_at + timedelta(milliseconds=250)

            monkeypatch.setattr(ledger, "_write_anchor", sync_anchor)
            with pytest.raises(ControlPlaneError) as rejected:
                service.decide_operator_proposal(proposal["request_id"], peer=peer, **decision)
            assert rejected.value.code == "PROPOSAL_EXPIRED"
        finally:
            service.close()

    assert dispatches == []
    with DaemonLedger(database) as reopened:
        assert reopened.events(entity_kind="ACTION", entity_id=action.action_id) == []
        permit_events = reopened.events(entity_kind="PERMIT")
        assert all(event.event_type != "PERMIT_CONSUMED" for event in permit_events)
        permit = next(
            event.payload["permit"]
            for event in permit_events
            if event.event_type == "PERMIT_REGISTERED"
        )
        assert datetime.fromisoformat(permit["expires_at"]) == expires_at
        assert reopened.status()["integrity_verified"] is True


async def test_mcp_confirmation_retries_audited_action_after_daemon_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _runtime()
    dispatches = []

    def execute(envelope: ActionEnvelope) -> ActionExecutionResult:
        dispatches.append(envelope.action_id)
        return _executor(envelope)

    runtime.action_gateway.register_executor("rh56.finger.move", ExecutionMode.REAL, execute)
    with DaemonLedger(tmp_path / "state" / "ledger.sqlite3") as ledger:
        socket_path = tmp_path / "daemon.sock"
        daemon = RosclawDaemon(
            service=DaemonControlPlane(runtime=runtime, ledger=ledger), socket_path=socket_path
        )
        daemon.start()
        client = DaemonClient(socket_path=socket_path)
        identity = make_identity(tmp_path / "operatord")
        register_identity(client, identity)
        operator_calls = []

        async def approve(params: dict[str, Any]) -> dict[str, Any]:
            operator_calls.append(params["request_id"])
            result = await asyncio.to_thread(
                decide_via_proof,
                client,
                params["request_id"],
                identity,
                "ACCEPT",
                principal_id=params["requested_principal"],
            )
            return {"ok": True, "approved": True, "action": result["action"]}

        facade = RuntimeClient(
            project_root=tmp_path,
            robot_id="rh56-test",
            runtime_profile={},
            daemon_client=client,
            operator_confirm=approve,
        )
        prepared = facade.prepare_operator_action(
            capability_id="rh56.finger.move",
            arguments={"finger": "index"},
            body_snapshot_hash="sha256:body",
            required_evidence="DRIVER_CONFIRMED",
        )
        confirmation = {
            "accepted": True,
            "action_intent_hash": prepared.approval_request["action_intent_hash"],
        }
        try:
            initial = await facade.confirm_operator_action(
                prepared, principal_id="operator-1", confirmation=confirmation
            )
            assert initial["receipt"]["final_state"] == "COMPLETED"
            daemon.stop()
            daemon = RosclawDaemon(
                service=DaemonControlPlane(runtime=_runtime(), ledger=ledger),
                socket_path=socket_path,
            )
            daemon.start()

            def unexpected_lease(*args: Any, **kwargs: Any) -> None:
                pytest.fail("historical retry attempted to adopt an action lease")

            monkeypatch.setattr(client, "track_action_lease", unexpected_lease)
            recovered = await facade.confirm_operator_action(
                prepared, principal_id="operator-1", confirmation=confirmation
            )
            assert recovered["receipt"] == initial["receipt"]
            with pytest.raises(MCPError) as mismatch:
                await facade.confirm_operator_action(
                    prepared, principal_id="another-operator", confirmation=confirmation
                )
            assert mismatch.value.code == "OPERATOR_DECISION_UNKNOWN"
            assert len(operator_calls) == 1
        finally:
            await facade.aclose()
            daemon.stop()
    assert dispatches == [prepared.action.action_id]


@pytest.mark.parametrize("restart", [False, True])
async def test_late_signed_decision_reconciles_existing_action_without_new_grant(
    tmp_path: Path, monkeypatch, restart: bool
) -> None:
    from rosclaw.agentd.config import load_agent_config
    from rosclaw.agentd.consent_channel import DaemonConsentChannel
    from rosclaw.agentd.operator_socket import OperatorSocketServer, display_hash_for, operator_call
    from rosclaw.agentd.service import AgentService
    from rosclaw.contracts.operator.approval import ActionDisplayV1, ApprovalRequestV2

    action = _action("late-decision")
    runtime = _runtime()
    dispatches = []

    def execute(envelope: ActionEnvelope) -> ActionExecutionResult:
        dispatches.append(envelope.action_id)
        return _executor(envelope)

    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.REAL, execute)
    with DaemonLedger(
        tmp_path / "state" / "ledger.sqlite3", key_path=tmp_path / "state" / "ledger.key"
    ) as ledger:
        daemon = RosclawDaemon(
            service=DaemonControlPlane(runtime=runtime, ledger=ledger),
            socket_path=tmp_path / "daemon.sock",
        )
        daemon.start()
        client = DaemonClient(socket_path=daemon.socket_path)
        service = AgentService(load_agent_config(tmp_path / "config.yaml"), tmp_path / "agent")
        service._daemon_client = client
        service._consent_channel = DaemonConsentChannel(
            client,
            actor_id=action.actor_id,
            body_id=action.body_id,
            body_hash=action.body_snapshot_hash,
        )
        socket_path = tmp_path / "operator.sock"
        operator = OperatorSocketServer(service, socket_path)
        await operator.start()
        try:
            mission = service.create_mission("Check late decision admission")
            request_id = "req-late-decision"
            display = ActionDisplayV1(title="Move one finger", summary="Bounded fixture")
            proposal = client.create_operator_proposal(
                action,
                display=display.model_dump(mode="json"),
                ttl_sec=60.0,
                client_reference={"mission_id": mission.mission_id, "agent_request_id": request_id},
            )["proposal"]
            card = service._broker.create_request(
                ApprovalRequestV2(
                    request_id=request_id,
                    mission_id=mission.mission_id,
                    principal="operator-shift-a",
                    body_id=action.body_id,
                    effective_body_hash=action.body_snapshot_hash,
                    mode="REAL",
                    action_display=display,
                    context_id="ctx-test",
                    context_revision=1,
                    created_at=proposal["created_at"],
                    expires_at=proposal["expires_at"],
                    daemon_proposal_id=proposal["request_id"],
                    daemon_action_id=action.action_id,
                    daemon_capability_id=action.capability_id,
                    daemon_action_intent_hash=proposal["action_intent_hash"],
                )
            )
            identity = make_identity(tmp_path / "operatord")
            register_identity(client, identity)
            accepted = decide_via_proof(
                client,
                proposal["request_id"],
                identity,
                "ACCEPT",
                principal_id="operator-shift-a",
                channel="operator_cli",
                reason="Reviewed exact bounded action",
            )
            final = client.wait_for_action(action.action_id, timeout_sec=2)
            assert final["receipt"]["final_state"] == "COMPLETED"
            if restart:
                daemon.stop()
                daemon = RosclawDaemon(
                    service=DaemonControlPlane(runtime=_runtime(), ledger=ledger),
                    socket_path=daemon.socket_path,
                )
                daemon.start()

            after_expiry = datetime.fromisoformat(proposal["expires_at"]) + timedelta(seconds=1)
            monkeypatch.setattr("rosclaw.kernel.contracts.utc_now", lambda: after_expiry)
            params = {
                "request_id": request_id,
                "display_hash": display_hash_for(card),
                "approve": True,
                "decision_receipt": accepted["decision_receipt"],
            }
            applied = await operator_call(socket_path, "approvals.apply_decision", params)
            assert applied["ok"] is True, applied
            assert applied["action_id"] == action.action_id
            assert applied["grant_id"] is None
            assert service.pending_approvals(mission.mission_id) == []

            replay = await operator_call(socket_path, "approvals.apply_decision", params)
            assert replay["ok"] is True, replay
            assert replay["action_id"] == action.action_id
            altered = {**params["decision_receipt"], "operator_principal": "someone-else"}
            rejected = await operator_call(
                socket_path, "approvals.apply_decision", {**params, "decision_receipt": altered}
            )
            assert rejected["ok"] is False
            assert service.list_grants() == []
            assert dispatches == [action.action_id]
        finally:
            await operator.stop()
            await service.close()
            daemon.stop()
