"""Exercise the installed daemon across a Linux bundle switch, without hardware."""

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from rosclaw.daemon.client import DaemonClient, DaemonUnavailableError
from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.daemon.permits import ExecutionPermit, PermitAuthority, action_intent_hash
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.kernel import ActionEnvelope, AuthorizationContext, ExecutionMode

PEER = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())


def seed(work: Path, ledger: DaemonLedger, generation: str) -> None:
    """Model interrupted ownership in a private test ledger, with no executor."""
    authority = PermitAuthority(ledger=ledger)
    actions = []
    for kind in ("unused", "consumed"):
        name = f"bundle-{generation}-{kind}"
        action = ActionEnvelope(
            action_id=name,
            actor_id="bundle-probe",
            agent_framework="test",
            session_id=name,
            body_id="sim_ur5e",
            body_snapshot_hash="sha256:fixture",
            capability_id="fixture.unavailable",
            arguments={},
            execution_mode=ExecutionMode.SHADOW,
            authorization=AuthorizationContext(principal_id="probe", approval_id=name),
        )
        authority.register(
            ExecutionPermit(
                permit_id=name,
                principal_id="probe",
                peer_uid=PEER.uid,
                body_id=action.body_id,
                body_snapshot_hash=action.body_snapshot_hash,
                capabilities=(action.capability_id,),
                action_intent_hash=action_intent_hash(action),
                expires_at=datetime.now(UTC) + timedelta(minutes=30),
            )
        )
        if kind == "consumed":
            assert authority.authorize(action, PEER).allowed
            assert authority.consumed_action_is_current(action)
        actions.append(action.to_dict())
    assert authority.status()["active"] == 1
    (work / f"{generation}.json").write_text(json.dumps(actions))


def verify_history(work: Path, ledger: DaemonLedger, generations: list[str]) -> None:
    # Read-only inspection first. A writable authority would revoke old permits
    # on construction and could hide a missing revocation in the tested daemon.
    actions = [
        ActionEnvelope.from_dict(row)
        for name in generations
        for row in json.loads((work / f"{name}.json").read_text())
    ]
    for action in actions:
        events = ledger.events(entity_kind="PERMIT", entity_id=action.action_id)
        expected = ["PERMIT_REGISTERED"]
        if action.action_id.endswith("-consumed"):
            expected.append("PERMIT_CONSUMED")
        assert [e.event_type for e in events] == [*expected, "PERMIT_REVOKED"]
        assert events[-1].payload["reason"] == "daemon_restart_generation_changed"
        permit = ExecutionPermit.from_dict(events[0].payload["permit"])
        assert permit.expires_at > datetime.now(UTC)
        assert permit.action_intent_hash == action_intent_hash(action)
    restored = PermitAuthority(ledger=ledger)
    for action in actions:
        decision = restored.authorize(action, PEER)
        assert not decision.allowed and decision.code == "PERMIT_REVOKED"
        assert not restored.consumed_action_is_current(action)
    submissions = ledger.events(event_type="ACTION_SUBMITTED")
    assert [s.entity_id for s in submissions] == ["offline-bundle-probe"]
    print(f"Verified {len(actions)} unexpired revoked permits and one SHADOW submission")


def probe(work: Path, phase: str) -> None:
    prefix = Path(os.environ["ROSCLAW_PREFIX"])
    active = (prefix / "current").resolve(strict=True)

    home = work / "isolated"
    home.mkdir(mode=0o700, exist_ok=True)
    db = home / "state/ledger"
    key = home / "state/key"
    if phase == "seed":
        assert not db.exists()
        with DaemonLedger(db, key_path=key) as ledger:
            seed(work, ledger, "upgrade")
        return
    previous = (prefix / "previous").resolve(strict=True)
    generations = ["upgrade"] if phase == "before" else ["upgrade", "rollback"]
    socket = home / "run/daemon.sock"
    client = DaemonClient(socket_path=socket)
    saved = work / "receipt.json"
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "ROSCLAW_HOME": str(home)}
    # The trusted release scripts need their external key and target prefix.
    env.update(ROSCLAW_RELEASE_KEY=os.environ["ROSCLAW_RELEASE_KEY"], ROSCLAW_PREFIX=str(prefix))
    args = [
        "--socket",
        str(socket),
        "--robot-id",
        "sim_ur5e",
        "--ledger",
        str(db),
        "--ledger-key",
        str(key),
    ]

    def reject(command, message):
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=15)
        assert result.returncode != 0 and message in result.stderr, result.stderr
        assert (prefix / "current").resolve() == active
        assert (prefix / "previous").resolve() == previous

    if phase == "before":
        reject([previous / ".venv/bin/rosclawd", *args], "Inactive ROSClaw bundle")
        assert not socket.exists()
    daemon = subprocess.Popen([prefix / "bin/rosclawd", *args], env=env)
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                status = client.get_runtime_status()
                break
            except DaemonUnavailableError:
                if daemon.poll() is not None or time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        assert status["daemon_pid"] == daemon.pid
        assert status["supervision_state"] == "DISARMED"
        assert status["ledger"]["integrity_verified"] is True
        assert status["permits"] == {
            "registered": 2 * len(generations),
            "consumed_actions": len(generations),
            "active": 0,
            "revoked": 2 * len(generations),
        }
        assert status["queue"]["RUNNING"] == status["queue"]["QUEUED"] == 0
        aid = "offline-bundle-probe"
        if phase == "before":
            for script in (work / "unpacked/install.sh", active / "rollback.sh"):
                reject([script], "Release prefix busy")
            # An unsupported SHADOW request provides a durable negative fact.
            action = ActionEnvelope(
                action_id=aid,
                actor_id="bundle-probe",
                agent_framework="test",
                session_id="bundle-session",
                body_id="sim_ur5e",
                body_snapshot_hash="sha256:fixture",
                capability_id="fixture.unavailable",
                arguments={},
                execution_mode=ExecutionMode.SHADOW,
            )
            client.request_action(action)
            receipt = client.wait_for_action(aid, timeout_sec=5)["receipt"]
            assert receipt["final_state"] in {"BLOCKED", "FAILED"}, receipt
            assert receipt["action_id"] == aid
            assert receipt["evidence_domain"] == "SHADOW"
            saved.write_text(json.dumps(receipt))
        else:
            assert client.get_execution_receipt(aid)["receipt"] == json.loads(saved.read_text())
            assert client.get_action_status(aid)["state"] == "FINISHED"
        assert client.get_runtime_status()["hardware_actions_executed"] == 0
        assert client.shutdown()["shutdown_requested"]
        assert daemon.wait(timeout=15) == 0
    finally:
        if daemon.poll() is None:
            daemon.terminate()
            daemon.wait(timeout=15)

    with DaemonLedger(db, key_path=key, read_only=True) as ledger:
        verify_history(work, ledger, generations)
    if phase == "before":
        with DaemonLedger(db, key_path=key) as ledger:
            seed(work, ledger, "rollback")


if __name__ == "__main__":
    probe(Path(sys.argv[1]), sys.argv[2])
