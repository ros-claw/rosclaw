"""Exercise the installed daemon across a Linux bundle switch, without hardware."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from rosclaw.daemon.client import DaemonClient, DaemonUnavailableError
from rosclaw.kernel import ActionEnvelope, ExecutionMode


def probe(work: Path, phase: str) -> None:
    prefix = Path(os.environ["ROSCLAW_PREFIX"])
    active = (prefix / "current").resolve(strict=True)
    previous = (prefix / "previous").resolve(strict=True)
    home = work / "isolated"
    home.mkdir(mode=0o700, exist_ok=True)
    socket = home / "run/daemon.sock"
    client = DaemonClient(socket_path=socket)
    saved = work / "receipt.json"
    env = {**os.environ, "HOME": str(home), "ROSCLAW_HOME": str(home)}
    args = ["--socket", str(socket), "--robot-id", "sim_ur5e"]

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
        assert not status["permits"]["registered"]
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


if __name__ == "__main__":
    probe(Path(sys.argv[1]), sys.argv[2])
