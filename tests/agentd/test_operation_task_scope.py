"""An Operation ID is not authority over another mission or harness task."""

import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta

import pytest

from rosclaw.agentd.pi_bridge.tool_dispatch import PiToolDispatcher
from rosclaw.task_kernel.process_identity import ProcessIdentity
from tests.agentd.test_pi_tool_bridge import _request, _setup


async def start_owned_process(service, mission, session):
    kernel = service._task_kernel
    kernel.persist_input(
        mission_id=mission.mission_id,
        session_ref=session,
        message_id="scope_" + session,
        text="Run a finite fixture process",
    )
    bound = kernel.ensure_task_for_effect(
        mission_id=mission.mission_id,
        session_ref=session,
        backend_native_id=session,
        cwd="",
        mode="SIMULATION",
        body_id=mission.body_binding.body_id,
    )
    operation = await service._operation_manager.start(
        task_id=bound["task_id"],
        attempt_id="main",
        kind="process",
        argv=[
            sys.executable,
            "-u",
            "-c",
            "import time; print('FOREIGN_TASK_OUTPUT', flush=True); time.sleep(20)",
        ],
    )
    for _ in range(100):
        events = service._operation_manager.events_since(bound["task_id"], 0)
        if any(e["event_type"] == "operation.output" for e in events):
            break
        await asyncio.sleep(0.01)
    else:
        raise AssertionError("Fixture process produced no actual stdout")
    return operation


@pytest.mark.parametrize(
    "tool",
    [
        "rosclaw_process_status",
        "rosclaw_process_output",
        "rosclaw_process_stop",
        "rosclaw_stop_operation",
    ],
)
@pytest.mark.parametrize("scope", ["other_mission", "other_session"])
async def test_foreign_operation_is_not_read_or_cancel_authority(tmp_path, tool, scope):
    service, mission = await _setup(tmp_path)
    try:
        foreign = (
            service.create_mission("Foreign process owner") if scope == "other_mission" else mission
        )
        operation = await start_owned_process(service, foreign, "pi_foreign")
        result = await PiToolDispatcher(service).execute(
            _request(
                tool,
                mission=mission.mission_id,
                arguments={"operation_id": operation["operation_id"]},
            )
        )
        assert result.ok is False
        assert result.error_code == "NOT_FOUND"
        assert "FOREIGN_TASK_OUTPUT" not in result.summary
        assert service._operation_manager.get(operation["operation_id"])["state"] == "RUNNING"
    finally:
        await service.close()


@pytest.mark.parametrize(
    "tool",
    [
        "rosclaw_process_status",
        "rosclaw_process_output",
        "rosclaw_process_stop",
        "rosclaw_stop_operation",
    ],
)
@pytest.mark.parametrize("historical_binding", [False, True])
async def test_exact_owner_keeps_query_and_cleanup_after_active_task_changes(
    tmp_path, tool, historical_binding
):
    service, mission = await _setup(tmp_path)
    try:
        operation = await start_owned_process(service, mission, "pi_1")
        if historical_binding:
            service._store.connection.execute(
                "UPDATE task_session_bindings SET active=0 WHERE task_id=?",
                (operation["task_id"],),
            )
        result = await PiToolDispatcher(service).execute(
            _request(
                tool,
                mission=mission.mission_id,
                arguments={"operation_id": operation["operation_id"]},
            )
        )
        assert result.ok
        if tool in ["rosclaw_process_stop", "rosclaw_stop_operation"]:
            assert result.status == "CANCELLED"
            assert service._operation_manager.get(operation["operation_id"])["state"] == "CANCELLED"
        else:
            assert result.status == "RUNNING"
            if tool == "rosclaw_process_output":
                assert "FOREIGN_TASK_OUTPUT" in result.summary
        binding = service._store.connection.execute(
            "SELECT active FROM task_session_bindings WHERE task_id=?",
            (operation["task_id"],),
        ).fetchone()
        assert bool(binding["active"]) is not historical_binding
    finally:
        await service.close()


@pytest.mark.parametrize("terminal", [False, True])
async def test_process_status_keeps_ledger_and_observation_independent(tmp_path, terminal):
    service, mission = await _setup(tmp_path)
    try:
        operation = await start_owned_process(service, mission, "pi_1")
        operation_id = operation["operation_id"]
        manager = service._operation_manager
        if terminal:
            await manager.cancel(operation_id, reason="fixture cleanup")
        recorded_heartbeat = (datetime.now(UTC) - timedelta(seconds=30)).isoformat()
        service._store.connection.execute(
            "UPDATE operations SET heartbeat_at=? WHERE operation_id=?",
            (recorded_heartbeat, operation_id),
        )
        if not terminal:
            service._store.connection.execute(
                "UPDATE operations SET state='DEGRADED', failure_code='exit_unverifiable' "
                "WHERE operation_id=?",
                (operation_id,),
            )

        before = manager.get(operation_id)
        events = manager.events_since(operation["task_id"], 0)
        result = await PiToolDispatcher(service).execute(
            _request(
                "rosclaw_process_status",
                mission=mission.mission_id,
                arguments={"operation_id": operation_id},
            )
        )
        assert result.ok
        assert result.status == ("CANCELLED" if terminal else "DEGRADED")
        observed = result.model_dump()["operation"]
        assert observed["operation_id"] == operation_id
        assert observed["failure_code"] == before["failure_code"]
        freshness = observed["observation"]["producer_freshness"]
        assert freshness["heartbeat_at"] == recorded_heartbeat
        assert 30 <= freshness["age_s"] <= 35
        identity = observed["observation"]["process_identity"]
        assert identity["status"] == ("UNKNOWN" if terminal else "OBSERVED_IDENTITY_PRESENT")
        assert identity["status"] in result.summary
        assert "checkpoint_json" not in observed
        assert manager.get(operation_id) == before
        assert manager.events_since(operation["task_id"], 0) == events
    finally:
        await service.close()


async def test_process_status_never_probes_foreign_uid_checkpoint(tmp_path, monkeypatch):
    service, mission = await _setup(tmp_path)
    try:
        operation = await start_owned_process(service, mission, "pi_1")
        operation_id = operation["operation_id"]
        row = service._operation_manager.get(operation_id)
        checkpoint = json.loads(row["checkpoint_json"])
        checkpoint["process_identity"]["uid"] += 1000000
        service._store.connection.execute(
            "UPDATE operations SET checkpoint_json=?, heartbeat_at='unknown' WHERE operation_id=?",
            (json.dumps(checkpoint), operation_id),
        )

        def unexpected_capture(_pid):
            pytest.fail("Status probed a process outside the local UID boundary")

        with monkeypatch.context() as patch:
            patch.setattr(ProcessIdentity, "capture", unexpected_capture)
            result = await PiToolDispatcher(service).execute(
                _request(
                    "rosclaw_process_status",
                    mission=mission.mission_id,
                    arguments={"operation_id": operation_id},
                )
            )
        assert result.ok
        observation = result.model_dump()["operation"]["observation"]
        assert observation["process_identity"] == {
            "status": "UNKNOWN",
            "reason": "STORED_IDENTITY_OUTSIDE_LOCAL_UID_BOUNDARY",
        }
        assert observation["producer_freshness"]["heartbeat_at"] is None
        assert observation["producer_freshness"]["age_s"] is None
    finally:
        await service.close()
