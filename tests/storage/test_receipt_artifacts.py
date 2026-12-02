"""Optional receipt copies must never delay an audited terminal outcome."""

from __future__ import annotations

import errno
import json
import os
import threading
import time
from pathlib import Path

import pytest

from rosclaw.core.runtime import Runtime
from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.kernel import (
    ActionEnvelope,
    ActionExecutionResult,
    ActionState,
    EvidenceLevel,
    ExecutionMode,
)


@pytest.mark.parametrize("fail_write", [False, True])
def test_sidecar_write_is_independent_of_action_and_stop_receipts(
    tmp_path, monkeypatch, fail_write
):
    directory = tmp_path / "artifacts"
    directory.mkdir()
    proven_evidence = directory / "observed.json"
    proven_evidence.write_text("{}", encoding="utf-8")
    copy = directory / "receipt.json"
    write_started = threading.Event()
    release_write = threading.Event()
    write_text = Path.write_text

    def intercept_write(path, data, *args, **kwargs):
        if path.parent == directory and "receipt.json" in path.name and path.suffix == ".tmp":
            write_started.set()
            assert release_write.wait(5)
            if fail_write:
                write_text(path, data[:8], *args, **kwargs)
                raise OSError(errno.ENOSPC, "fixture disk full")
        return write_text(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", intercept_write)
    runtime = Runtime()
    stop_called = threading.Event()

    class FixtureDriver:
        def emergency_stop(self):
            stop_called.set()
            return {"acknowledged": True, "physical_stop_observed": False}

    runtime.register_driver("fixture", FixtureDriver())
    action = ActionEnvelope(
        action_id="sidecar",
        actor_id="fixture",
        agent_framework="pytest",
        session_id="fixture",
        body_id="fixture",
        body_snapshot_hash="sha256:fixture",
        capability_id="fixture.read_only_capture",
        arguments={},
        execution_mode=ExecutionMode.SHADOW,
    )

    def execute(_action):
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED,
            evidence_level=EvidenceLevel.TASK_VERIFIED,
            artifacts=[proven_evidence.as_uri()],
            artifact_directory=str(directory),
        )

    runtime.action_gateway.register_executor(action.capability_id, action.execution_mode, execute)
    peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
    with DaemonLedger(tmp_path / "state" / "ledger.sqlite3") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        try:
            service.request_action(action, peer)
            assert write_started.wait(2)
            status = service.get_action_status(action.action_id, peer)
            assert status["state"] == "FINISHED", "optional sidecar blocked action completion"
            receipt = status["receipt"]
            assert receipt["final_state"] == "COMPLETED"
            assert receipt["artifacts"] == [proven_evidence.as_uri()]
            assert receipt["receipt_artifact_export"] == {
                "state_at_commit": "PENDING",
                "destination": str(copy),
            }
            assert not copy.exists()
            assert service.get_runtime_status(peer)["receipt_artifact_exports"]["pending"] == 1
            terminal = ledger.events(entity_kind="ACTION", entity_id=action.action_id)[-1]
            assert terminal.payload["receipt"] == receipt

            stop = service.emergency_stop("fixture", source="pytest", timeout_sec=0.1, peer=peer)
            assert stop_called.is_set()
            assert stop["driver_acknowledged"] and stop["ledger_recorded"]

            release_write.set()
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                exports = service.get_runtime_status(peer)["receipt_artifact_exports"]
                if exports["pending"] == 0:
                    break
                time.sleep(0.01)
            else:
                pytest.fail("optional exporter did not settle")
            if fail_write:
                assert exports["last_failure"] == {"job_id": action.action_id, "reason": "OSError"}
                assert not copy.exists()
            else:
                assert exports["completed"] == 1
                assert json.loads(copy.read_text(encoding="utf-8")) == receipt
            assert not list(directory.glob("*.tmp"))
        finally:
            release_write.set()
            service.close()
