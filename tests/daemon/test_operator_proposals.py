"""Daemon and socket tests for trusted pending proposal decisions."""

from __future__ import annotations

import asyncio
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from rosclaw.contracts.operator.decision import compute_display_hash
from rosclaw.core.runtime import Runtime, RuntimeConfig
from rosclaw.daemon.client import DaemonClient, DaemonRequestError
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
from rosclaw.operator.transport import operator_call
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
            decided = decide_via_proof(
                client,
                public["request_id"],
                identity,
                "ACCEPT",
                principal_id="operator-shift-a",
                channel="operator_cli",
                reason="Reviewed exact bounded action",
            )
            terminal = client.wait_for_action(public["action_id"], timeout_sec=2.0)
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
        challenge = service.get_operator_challenge(proposal["request_id"], daemon_peer)[
            "challenge"
        ]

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
        challenge = service.get_operator_challenge(proposal["request_id"], daemon_peer)[
            "challenge"
        ]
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
            service.cancel_operator_proposal(
                proposal["request_id"], stranger, expected_daemon_instance_id=proposal["daemon_instance_id"]
            )
        cancelled = service.cancel_operator_proposal(
            proposal["request_id"], owner, expected_daemon_instance_id=proposal["daemon_instance_id"]
        )
        repeated = service.cancel_operator_proposal(
            proposal["request_id"], owner, expected_daemon_instance_id=proposal["daemon_instance_id"]
        )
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


@pytest.mark.parametrize("owner_id", ["owner-attempt", "proposal-attempt", None])
def test_cancel_proposal_releases_only_the_session_created_for_it(tmp_path, owner_id):
    borrowed = owner_id is not None
    owner = PeerCredentials(pid=111, uid=os.geteuid(), gid=os.getegid())
    action = _action("proposal-in-shared-session")
    with DaemonLedger(tmp_path / "ledger", key_path=tmp_path / "key") as ledger:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()
        try:
            if borrowed:
                service.create_session(
                    session_id=action.session_id,
                    actor_id=action.actor_id,
                    agent_framework=action.agent_framework,
                    body_scope=[action.body_id],
                    capability_scope=[action.capability_id],
                    ttl_ms=70_000,
                    peer=owner,
                    creation_id=owner_id,
                )
            result = service.create_operator_proposal(
                action,
                display={"title": "Shared session"},
                ttl_sec=60,
                peer=owner,
                session_creation_id="proposal-attempt",
            )
            request_id = result["proposal"]["request_id"]
            assert result["session_created_by_request"] is not borrowed
            assert "proposal-attempt" not in str(result["proposal"])
            for _ in range(2):
                assert (
                    service.cancel_operator_proposal(
                        request_id, owner, expected_daemon_instance_id=result["proposal"]["daemon_instance_id"]
                    )["proposal"]["state"]
                    == "CANCELLED"
                )
                session = service.get_session(action.session_id, owner)["session"]
                assert session["state"] == ("ACTIVE" if borrowed else "CLOSED")
            assert len(ledger.events(event_type="SESSION_CREATED")) == 1
            assert len(ledger.events(entity_kind="SESSION", event_type="SESSION_CLOSED")) == int(
                not borrowed
            )
        finally:
            service.close()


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
        assert finish.wait(8), "test driver never received the renewal"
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
            # the fixture driver is still running. Observe the live lease
            # instead of racing a fixed sleep against runner scheduling.
            with ThreadPoolExecutor(max_workers=1) as waiter:
                waiting = waiter.submit(client.wait_for_action, action_id, timeout_sec=8.0)
                try:
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        if client.get_action_status(action_id)["action_lease"]["renewal_count"]:
                            break
                        if waiting.done():
                            pytest.fail(f"Action finished before renewal: {waiting.result()}")
                        time.sleep(0.02)
                    else:
                        pytest.fail("Origin waiter did not renew the action lease")
                finally:
                    finish.set()
                terminal = waiting.result()
        finally:
            finish.set()
            daemon.stop()

    assert terminal["receipt"]["final_state"] == "COMPLETED", terminal
    assert terminal["receipt"]["errors"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "confirmation_path",
    [
        "inline",
        "deferred",
        "late_ack",
        "shutdown_before_ack",
        "lost_ack",
        "lost_status",
        "lost_decision_frame",
        "terminal",
        "terminal_wrong_session",
        "terminal_inconsistent_budget",
    ],
)
async def test_stdio_owner_renews_confirmed_action_without_model_polls_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirmation_path: str
) -> None:
    shutting_down = confirmation_path == "shutdown_before_ack"
    runtime = _runtime()
    started = threading.Event()
    release = threading.Event()
    dispatches = []

    def execute(action: ActionEnvelope) -> ActionExecutionResult:
        dispatches.append(action.action_id)
        started.set()
        assert release.wait(timeout=12)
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
        broker_socket = tmp_path / "operator.sock"
        broker = OperatorDaemon(
            identity=identity, socket_path=broker_socket, daemon_client=broker_client
        )
        await broker.start()
        decide = broker_client.decide_operator_proposal

        def decide_and_drop_reply(*args, **kwargs):
            decide(*args, **kwargs)
            raise DaemonRequestError("TRUNCATED_FRAME", "lost daemon decision response")

        if confirmation_path == "lost_status":
            from rosclaw.daemon.client import DaemonResponseLostError

            read = client.get_action_status

            lost = False

            def lose_first_status(action_id, *, expected_action_ref=None):
                nonlocal lost
                if lost:
                    return read(action_id, expected_action_ref=expected_action_ref)
                lost = True
                raise DaemonResponseLostError("TRUNCATED_FRAME", "lost status after approval")

            monkeypatch.setattr(client, "get_action_status", lose_first_status)

        if confirmation_path == "lost_ack":
            monkeypatch.setattr(broker_client, "decide_operator_proposal", decide_and_drop_reply)

        async def approve(params):
            if confirmation_path in {"lost_ack", "terminal_inconsistent_budget"}:
                return await operator_call(broker_socket, "approvals.confirm_mcp_form_bound", params)
            result = await asyncio.to_thread(
                decide_via_proof,
                broker_client,
                params["request_id"],
                identity,
                principal_id="operator-1",
            )
            if shutting_down:
                assert await asyncio.to_thread(started.wait, 3)
                await facade.aclose()
                assert closes == [prepared.action.session_id]
                status = client.get_action_status

                def finalizing(key, **kwargs):
                    ticket = status(key, **kwargs)
                    release.set()
                    return ticket

                monkeypatch.setattr(client, "get_action_status", finalizing)
            if confirmation_path == "lost_decision_frame":
                raise DaemonRequestError("TRUNCATED_FRAME", "lost approval response")
            if confirmation_path == "late_ack":
                await asyncio.sleep(5.1)
                # Model the broker connection dropping after the confirmation window.
                raise TimeoutError("broker response lost after the exact decision")
            return {"ok": True, "approved": True, "action": result["action"]}

        facade = RuntimeClient(
            project_root=tmp_path,
            robot_id="rh56-test",
            runtime_profile={},
            daemon_client=client,
            operator_confirm=approve,
        )
        closes = []
        terminal_reply = confirmation_path.startswith("terminal")
        if terminal_reply or shutting_down:
            call = client.call

            def record_close(method, params=None, **options):
                result = call(method, params, **options)
                if method == "session.close_owned":
                    closes.append(params["session_id"])
                    if confirmation_path == "terminal_wrong_session":
                        result["session"]["session_id"] = "unrelated"
                return result

            monkeypatch.setattr(client, "call", record_close)
            if terminal_reply:
                release.set()
        original = facade._build_action

        def with_short_lease(**kwargs):
            action, mode = original(**kwargs)
            # Leave headroom for the approval and fsync round trips on loaded CI.
            # The progress assertion below still requires a background renewal.
            action.lease_ttl_ms = 2_500
            action.renew_interval_ms = 250
            return action, mode

        monkeypatch.setattr(facade, "_build_action", with_short_lease)
        prepared = facade.prepare_operator_action(
            capability_id="rh56.finger.move",
            arguments={"finger": "index"},
            body_snapshot_hash="sha256:body",
            deadline_at=datetime.now(UTC) + timedelta(seconds=45),
        )
        try:
            if confirmation_path == "terminal_inconsistent_budget":
                from rosclaw.mcp.schemas.common import MCPError

                wait = client.wait_for_action
                refs = []

                def inconsistent(*args, **kwargs):
                    result = wait(*args, **kwargs)
                    refs.append(result["action_ref"])
                    result["action_lease"]["ttl_ms"] += 1
                    return result

                monkeypatch.setattr(client, "wait_for_action", inconsistent)
                with pytest.raises(MCPError) as error:
                    await facade.confirm_operator_action(
                        prepared, principal_id="operator-1",
                        confirmation={"accepted": True, **prepared.approval_request},
                    )
                assert error.value.code == "OUTCOME_UNKNOWN"
                assert error.value.details["action_id"] == prepared.action.action_id
                assert error.value.details["daemon_instance_id"] == prepared.form_generation
                assert [error.value.details["action_ref"]] == refs
                actual = client.get_action_status(prepared.action.action_id, expected_action_ref=refs[0])
                assert actual["state"] == "FINISHED"
                assert dispatches == [prepared.action.action_id]
                assert len(ledger.events(event_type="ACTION_SUBMITTED")) == 1
                return
            if confirmation_path == "deferred":
                proposal = await facade.defer_operator_action(prepared)
                await approve({"request_id": proposal["proposal"]["request_id"]})
                ticket = client.get_action_status(prepared.action.action_id)
            else:
                ticket = await facade.confirm_operator_action(
                    prepared,
                    principal_id="operator-1",
                    confirmation={
                        "accepted": True,
                        "action_intent_hash": prepared.approval_request["action_intent_hash"],
                    },
                    wait_timeout_sec=0 if shutting_down else (2 if terminal_reply else 0.01),
                    permit_ttl_sec=5.0 if confirmation_path == "late_ack" else 60.0,
                )
            assert await asyncio.to_thread(started.wait, 3.0)
            if shutting_down:
                assert ticket["receipt"]["final_state"] == "ORPHANED"
                assert ticket["operator_confirmation"]["session_closed"] is True
                assert dispatches == [prepared.action.action_id]
                assert closes == [prepared.action.session_id]
                assert not client._action_leases and not facade._action_supervisors
                return
            if terminal_reply:
                await facade.aclose()
                confirmation = ticket["operator_confirmation"]
                valid = confirmation_path == "terminal"
                assert confirmation["session_closed"] is valid
                assert confirmation["session_cleanup_error"] == (None if valid else "INVALID_RESPONSE")
                # The stub only reports driver confirmation, below TASK_VERIFIED.
                assert ticket["receipt"]["final_state"] == "FAILED"
                assert dispatches == [ticket["action_id"]]
                assert closes == [prepared.action.session_id]
                return
            # No status calls occur during a full lease period.
            await asyncio.sleep(2.75)
            progress = client.get_action_status(ticket["action_id"])
            assert progress["state"] == "RUNNING"
            assert progress["action_ref"] == ticket["action_ref"]
            assert (
                progress["action_lease"]["last_renewed_at"]
                > ticket["action_lease"]["last_renewed_at"]
            )
            await facade.aclose()
            assert client.get_session(prepared.action.session_id)["session"]["state"] == "CLOSED"
            release.set()
            terminal = client.wait_for_action(ticket["action_id"], timeout_sec=2.0)
            assert terminal["receipt"]["final_state"] == "ORPHANED"
            assert dispatches == [ticket["action_id"]]
        finally:
            release.set()
            await facade.aclose()
            await broker.stop()
            daemon.stop()


def test_expiry_during_operator_admission_prevents_dispatch(tmp_path, monkeypatch):
    from rosclaw.daemon import service as service_module

    runtime = _runtime()
    dispatched = []

    def execute(action):
        dispatched.append(action.action_id)
        return _executor(action)

    runtime.action_gateway.register_executor("rh56.finger.move", ExecutionMode.REAL, execute)
    with DaemonLedger(tmp_path / "ledger.sqlite3", key_path=tmp_path / "ledger.key") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        daemon = RosclawDaemon(service=service, socket_path=tmp_path / "d.sock")
        daemon.start()
        client = DaemonClient(socket_path=daemon.socket_path)
        try:
            identity = make_identity(tmp_path / "operator")
            register_identity(client, identity)
            action = _action("expired-during-operator-admission")
            proposal = client.create_operator_proposal(action, display={}, ttl_sec=5)["proposal"]
            expire_at = datetime.fromisoformat(proposal["expires_at"])
            issue = service._issue_permit_after_operator_decision

            def expire_before_issuing(*args, **kwargs):
                monkeypatch.setattr(service_module, "utc_now", lambda: expire_at + timedelta(seconds=1))
                return issue(*args, **kwargs)

            monkeypatch.setattr(service, "_issue_permit_after_operator_decision", expire_before_issuing)
            with pytest.raises(DaemonRequestError) as error:
                decide_via_proof(client, proposal["request_id"], identity)
            assert error.value.code == "PROPOSAL_EXPIRED"
            with pytest.raises(DaemonRequestError) as missing:
                client.get_action_status(action.action_id)
            assert missing.value.code == "ACTION_NOT_FOUND"
            assert dispatched == []
        finally:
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
        challenge = service.get_operator_challenge(created["request_id"], daemon_peer)[
            "challenge"
        ]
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


def test_owned_proposal_checks_pack_before_creating_session_and_preserves_replay(tmp_path):
    runtime = _runtime()
    action = _action("pack-bound")
    pack = {"instance_id": action.body_id, "body_snapshot_hash": action.body_snapshot_hash}
    runtime.robot_pack_status = pack
    modes = {"REAL": {"code": "MODE_UNAVAILABLE", "message": "Only shadow is qualified"}}
    runtime.robot_pack_capabilities = {action.capability_id: {"unavailable_modes": modes}}
    with DaemonLedger(
        tmp_path / "state" / "ledger.sqlite3", key_path=tmp_path / "state" / "ledger.key"
    ) as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        daemon = RosclawDaemon(service=service, socket_path=tmp_path / "run" / "rosclawd.sock")
        daemon.start()
        client = DaemonClient(socket_path=daemon.socket_path)
        try:
            display = {"title": "Bound proposal"}

            def create(attempt):
                return client.create_operator_proposal(
                    action, display=display, session_creation_id=attempt
                )

            with pytest.raises(DaemonRequestError, match="session_creation_id"):
                client.call(
                    "operator.proposal.create_owned",
                    {
                        "action": action.to_dict(),
                        "display": display,
                        "ttl_sec": 60,
                    },
                )
            for field, expected in [
                ("instance_id", "ROBOT_PACK_BODY_MISMATCH"),
                ("body_snapshot_hash", "ROBOT_PACK_BODY_SNAPSHOT_MISMATCH"),
                (None, "MODE_UNAVAILABLE"),
            ]:
                if field:
                    pack[field] = "wrong"
                with pytest.raises(DaemonRequestError) as error:
                    create("blocked")
                assert error.value.code == expected
                if field:
                    pack[field] = getattr(action, "body_id" if field == "instance_id" else field)
            assert service.operator_proposals.all() == []
            with pytest.raises(DaemonRequestError) as absent:
                client.get_session(action.session_id)
            assert absent.value.code == "SESSION_NOT_FOUND"
            runtime.robot_pack_capabilities[action.capability_id] = {
                "supported_modes": ["REAL"],
                "input_schema": {
                    "type": "object",
                    "properties": {"finger": {"type": "string"}, "delta_raw": {"type": "integer"}},
                    "additionalProperties": False,
                },
                "required_evidence": "DRIVER_CONFIRMED",
            }
            with pytest.raises(DaemonRequestError) as missing:
                create("missing-executor")
            assert missing.value.code == "REAL_EXECUTOR_UNAVAILABLE"
            runtime.action_gateway.register_executor(
                action.capability_id, ExecutionMode.REAL, _executor
            )
            created = create("first")
            assert created["session_created_by_request"] is True
            pack["body_snapshot_hash"] = "changed"
            replay = create("second")
            assert replay["session_created_by_request"] is False
            assert replay["proposal"]["request_id"] == created["proposal"]["request_id"]
            assert client.get_session(action.session_id)["session"]["state"] == "ACTIVE"
            identity = make_identity(tmp_path / "operatord")
            register_identity(client, identity)
            with pytest.raises(DaemonRequestError) as stale:
                decide_via_proof(
                    client,
                    created["proposal"]["request_id"],
                    identity,
                    "ACCEPT",
                    principal_id="operator",
                    channel="operator_cli",
                    reason="Fixture",
                )
            assert stale.value.code == "ROBOT_PACK_BODY_SNAPSHOT_MISMATCH"
            status = client.get_runtime_status()
            assert status["supervision_state"] == "DISARMED"
            assert status["permits"]["registered"] == status["hardware_actions_executed"] == 0
        finally:
            daemon.stop()


@pytest.mark.parametrize("failure", [None, "SESSION_CREATED", "OPERATOR_PROPOSAL_CREATED"])
def test_proposal_is_invisible_until_both_writes_commit(tmp_path, monkeypatch, failure):
    with DaemonLedger(
        tmp_path / "state" / "ledger.sqlite3", key_path=tmp_path / "state" / "ledger.key"
    ) as ledger:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        service.start()
        peer = PeerCredentials(pid=100, uid=os.geteuid(), gid=os.getegid())
        action = _action("pending-write")
        entered, release = threading.Event(), threading.Event()
        append = ledger.append

        def delayed(event_type, **kwargs):
            if event_type == (failure or "OPERATOR_PROPOSAL_CREATED"):
                entered.set()
                assert release.wait(5)
                if failure:
                    raise LedgerError("write failed")
            return append(event_type, **kwargs)

        def create(attempt):
            return service.create_operator_proposal(
                action,
                display={"title": "Fixture"},
                ttl_sec=60,
                peer=peer,
                session_creation_id=attempt,
            )

        monkeypatch.setattr(ledger, "append", delayed)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(create, "first")
                try:
                    assert entered.wait(3)
                    pending = pool.submit(service.list_pending_operator_proposals, peer)
                    assert pending.result(timeout=1)["count"] == 0
                    with pytest.raises(ControlPlaneError) as busy:
                        pool.submit(create, "second").result(timeout=1)
                    assert busy.value.code == "PROPOSAL_CREATION_PENDING"
                finally:
                    release.set()
                if failure:
                    with pytest.raises(ControlPlaneError) as error:
                        first.result()
                    assert error.value.code == "LEDGER_UNAVAILABLE"
                    assert service.operator_proposals.all() == []
                    assert (
                        service.get_session(action.session_id, peer)["session"]["state"] == "CLOSED"
                    )
                else:
                    result = first.result()
                    repeated = create("second")
                    assert result["proposal"]["request_id"] == repeated["proposal"]["request_id"]
                    assert service.list_pending_operator_proposals(peer)["count"] == 1
                    assert result["session_created_by_request"]
                    assert not repeated["session_created_by_request"]
        finally:
            service.close()


@pytest.mark.parametrize("via", ["proposal", "request", "shadow"])
@pytest.mark.parametrize(
    "invalid,reason",
    [
        ("high", "ROBOT_PACK_ARGUMENTS_INVALID"),
        ("wrong_type", "ROBOT_PACK_ARGUMENTS_INVALID"),
        ("hidden", "ROBOT_PACK_ARGUMENTS_INVALID"),
        ("insufficient", "ROBOT_PACK_EVIDENCE_MISMATCH"),
        ("too_strong", "ROBOT_PACK_EVIDENCE_MISMATCH"),
        ("degrade", "ROBOT_PACK_EVIDENCE_MISMATCH"),
        ("absent", "ROBOT_PACK_CONTRACT_INVALID"),
    ],
)
def test_signed_pack_admission_rejects_before_session_and_queue(tmp_path, via, invalid, reason):
    runtime = _runtime()
    action = _action("invalid-args")
    if via == "shadow":
        action.execution_mode = ExecutionMode.SHADOW
    runtime.robot_pack_status = {
        "instance_id": action.body_id,
        "body_snapshot_hash": action.body_snapshot_hash,
    }
    contract = {
        "supported_modes": ["REAL", "SHADOW"],
        "required_evidence": "DRIVER_CONFIRMED",
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "finger": {"const": "index"},
                "delta_raw": {"type": "integer", "maximum": 20},
            },
            "required": ["finger", "delta_raw"],
        },
    }
    runtime.robot_pack_capabilities = {action.capability_id: contract}
    runtime.action_gateway.register_executor(action.capability_id, action.execution_mode, _executor)
    if invalid == "high":
        action.arguments["delta_raw"] = 21
    if invalid == "wrong_type":
        action.arguments["delta_raw"] = 20.0
    if invalid == "hidden":
        action.arguments["unexpected"] = "private-value"
    if invalid == "insufficient":
        action.verification_policy.required_evidence = EvidenceLevel.REQUESTED
    if invalid == "too_strong":
        action.verification_policy.required_evidence = EvidenceLevel.TASK_VERIFIED
    if invalid == "degrade":
        action.verification_policy.fail_closed = False
    if invalid == "absent":
        del contract["input_schema"]

    with DaemonLedger(tmp_path / "ledger", key_path=tmp_path / "key") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        daemon = RosclawDaemon(service=service, socket_path=tmp_path / "run/d.sock")
        daemon.start()
        try:
            client = DaemonClient(socket_path=daemon.socket_path)
            with pytest.raises(DaemonRequestError) as rejected:
                if via == "proposal":
                    client.create_operator_proposal(
                        action, display={"title": "Fixture"}, session_creation_id="t"
                    )
                else:
                    client.request_action(action)
            assert rejected.value.code == reason
            assert "private-value" not in rejected.value.message
            assert not service.operator_proposals.all()
            with pytest.raises(DaemonRequestError) as absent:
                client.get_session(action.session_id)
            assert absent.value.code == "SESSION_NOT_FOUND"
            assert not ledger.events(entity_kind="ACTION", entity_id=action.action_id)
        finally:
            daemon.stop()
