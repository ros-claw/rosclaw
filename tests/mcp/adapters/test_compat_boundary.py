"""Compatibility operations share the daemon boundary and never start another Runtime."""

import asyncio
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.mcp.schemas.common import MCPError


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    return RuntimeClient(project_root=tmp_path, robot_id="sim_ur5e", runtime_profile={})


def test_mcp_imports_without_daemon_or_runtime_implementation(tmp_path):
    src = Path(__file__).resolve().parents[3] / "src"
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
class RefuseServer:
    def find_spec(self, name, *args):
        if name in ("rosclaw.core.runtime", "rosclaw.daemon.service", "rosclaw.daemon.server"):
            raise AssertionError(name)
sys.meta_path.insert(0, RefuseServer())
import rosclaw.mcp.tools
""",
        ],
        cwd=tmp_path,
        check=True,
        env={**os.environ, "PYTHONPATH": str(src)},
        timeout=15,
    )


async def test_compat_readers_use_only_existing_data(client, tmp_path, monkeypatch):
    monkeypatch.setattr("rosclaw.core.runtime.Runtime.__init__", Mock(side_effect=AssertionError))
    skills = tmp_path / "skills"
    directory = skills / "test-skill" / "1"
    directory.mkdir(parents=True)
    (skills / "installed.lock.json").write_text('{"test-skill":{"version":"1"}}')
    (directory / "skill.yaml").write_text("metadata: {description: inspect}")
    episode = tmp_path / "artifacts" / "episodes" / "ep1"
    episode.mkdir(parents=True)
    (episode / "metadata.json").write_text(json.dumps({"episode_id": "ep1"}))
    assert (await client.list_skills())["skills"][0]["name"] == "test-skill"
    assert (await client.practice_query(episode_id="ep1"))["episodes"] == [{"episode_id": "ep1"}]
    empty = await client.query_memory("inspect")
    assert empty["status"] == "ARCHIVE_ABSENT" and empty["count"] == 0
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "events").exists()
    assert not (tmp_path / "traces").exists()
    await client.aclose()


async def test_compat_memory_archive_is_read_only_and_robot_filtered(client, tmp_path):
    from tests.legacy_archive import seed_archive

    path = tmp_path / "data/memory/knowledge.sqlite"
    seed_archive(path, "experience_graph", [
{
                "event_type": "task",
                "timestamp": 1,
                "robot_id": robot,
                "instruction": "inspect camera",
                "outcome": "success",
            } for robot in ("sim_ur5e", "other")
    ])
    before = path.read_bytes()
    data = await client.query_memory("inspect camera", outcome_filter="success")
    assert [row["robot_id"] for row in data["experiences"]] == ["sim_ur5e"]
    assert data["historical"] is True and data["usable_for_real_execution"] is False
    assert path.read_bytes() == before
    assert (await client.query_memory("inspect camera", outcome_filter="failure"))["count"] == 0


@pytest.mark.parametrize("status", ["active", "superseded"])
async def test_current_archive_never_expands_to_retired_events(client, tmp_path, status):
    from tests.legacy_archive import seed_archive

    path = tmp_path / "data/memory/knowledge.sqlite"
    seed_archive(path, "experience_graph", [{
        "id": "retired", "event_type": "task", "timestamp": 1,
        "robot_id": "sim_ur5e", "instruction": "inspect camera", "outcome": "success",
    }])
    seed_archive(path, "memory_items", [{
        "id": "current", "robot_id": "sim_ur5e", "memory_type": "episodic",
        "title": "inspect camera", "document": "inspect camera", "status": status,
        "outcome": "success",
    }])
    before = path.read_bytes()
    response = await client.query_memory("inspect camera", outcome_filter="success")
    expected = ["current"] if status == "active" else []
    assert [row["id"] for row in response["experiences"]] == expected
    if expected:
        assert response["experiences"][0]["source"] == "memory_v2_source"
    assert response["historical"] and not response["usable_for_real_execution"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("operation", ["sim_rollout", "sandbox_run"])
async def test_blocked_simulation_allows_stop_before_completion(client, operation):
    entered, release = threading.Event(), threading.Event()
    daemon = Mock()
    daemon.emergency_stop.return_value = {"physical_stop_observed": False}
    client._daemon_client = daemon

    def slow(*args, **kwargs):
        entered.set()
        if not release.wait(3):
            raise AssertionError("Simulation blocked the MCP event loop")
        return {"has_physics": True, "result": "complete"}

    if operation == "sim_rollout":
        client._sim_runtime = Mock(rollout=slow)
        task = asyncio.create_task(client.sim_rollout("model", {}))
    else:
        # Supply the slow backend before plugin discovery. The real adapter
        # and executor still run even when Core is installed without MuJoCo.
        client._sandbox = Mock(has_physics=True, simulate_step=slow)
        task = asyncio.create_task(client.sandbox_run([0.0] * 6))
    try:
        assert await asyncio.to_thread(entered.wait, 8)
        result = await client.emergency_stop("fixture")
        assert result["physical_stop_observed"] is False
        daemon.emergency_stop.assert_called_once()
        assert not task.done()
    finally:
        release.set()
        await client.aclose()
        await task


async def test_missing_physics_fails_explicitly(client, monkeypatch):
    from rosclaw.sandbox.backends.registry import SandboxPluginError

    def missing():
        raise SandboxPluginError("PLUGIN_MISSING", "no plugin")

    monkeypatch.setattr("rosclaw.sandbox.sandbox_api.load_mujoco_plugin", missing)
    with pytest.raises(MCPError) as err:
        await client.validate_trajectory([[0.0] * 6])
    assert err.value.code == "PHYSICS_UNAVAILABLE"
    assert err.value.details["usable_for_real_execution"] is False
    with pytest.raises(MCPError) as step:
        await client.sandbox_run([0.0] * 6)
    assert step.value.code == "PHYSICS_UNAVAILABLE"
    assert step.value.details["usable_for_real_execution"] is False
    await client.aclose()


async def test_cancelled_simulation_retains_slot_while_supervision_renews(client):
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    entered, release, renewed = threading.Event(), threading.Event(), threading.Event()

    def rollout(*args, **kwargs):
        entered.set()
        assert release.wait(5)

    action = SimpleNamespace(
        session_id="session",
        action_id="action",
        renew_interval_ms=50,
        deadline_at=datetime.now(UTC) + timedelta(seconds=10),
    )
    client._sim_runtime = Mock(rollout=rollout)
    client._daemon_client = Mock()
    client._daemon_client.renew_action_lease.side_effect = lambda *_, **kw: renewed.set()
    task = asyncio.create_task(client.sim_rollout("model", {}))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        with pytest.raises(MCPError) as err:
            await client.sim_snapshot("model")
        assert err.value.code == "SIM_BUSY"
        ref = "ref_" + "1" * 32
        supervision = asyncio.create_task(
            client._supervise_action(action, None, None, ticket={"action_ref": ref})
        )
        try:
            assert await asyncio.to_thread(renewed.wait, 2)
            client._daemon_client.renew_action_lease.assert_called_with(
                "action", "session", expected_action_ref=ref
            )
            client._sim_runtime.snapshot.assert_not_called()
        finally:
            supervision.cancel()
            await asyncio.gather(supervision, return_exceptions=True)
    finally:
        release.set()
        await client.aclose()


async def test_fixture_never_claims_successful_compilation_or_audit(client):
    client.fixture_mode = True
    assert (await client.sim_load_model("fixture"))["compiled"] is False
    assert (await client.sim_audit("fixture"))["status"] == "UNSUPPORTED"


async def test_status_reports_missing_daemon_prerequisites_without_claiming_authority(tmp_path):
    daemon = Mock()
    client = RuntimeClient(
        project_root=tmp_path,
        robot_id="sim_ur5e",
        runtime_profile={},
        daemon_client=daemon,
        tool_profile="harness",
    )
    status = {
        "southbound_owner": "rosclawd",
        "daemon_instance_id": "daemon1",
        "running": True,
        "privilege_separated": True,
        "process_separated": True,
        "supervision_state": "ARMED",
        "emergency_stop_latched": False,
        "ledger": {"integrity_verified": True, "write_failed": False},
        "recovery": {"required": False},
    }
    daemon.get_runtime_status.return_value = status
    result = await client.get_runtime_status()
    assert result["daemon_blockers"] == []
    assert result["usable_for_real_execution"] is False
    status.update(
        ledger=None,
        recovery={},
        running=1,
        privilege_separated=False,
        supervision_state="DISARMED",
        emergency_stop_latched=True,
    )
    blocked = await client.get_runtime_status()
    assert set(blocked["daemon_blockers"]) == {
        "running",
        "privilege_separated",
        "supervision_state",
        "ledger.integrity_verified",
        "ledger.write_failed",
        "recovery.required",
        "emergency_stop_latched",
    }


def test_status_pairs_each_blocker_with_safe_observed_value():
    from rosclaw.daemon.client import project_daemon_status

    raw = {
        "southbound_owner": "rosclawd",
        "daemon_instance_id": "  ",
        "supervision_state": "DISARMED",
        "privilege_separated": False,
        "process_separated": True,
        "emergency_stop_latched": True,
        "ledger": {"integrity_verified": 1, "write_failed": True},
        "recovery": {"required": {"private": "not a boolean"}},
        "running": True,
        "robot_id": {"private": "not an identifier"},
        "hardware_actions_executed": True,
        "daemon_blocker_values": {"forged": True},
        "lease_renewals": 32,
        "lease_writes": {
            "commits": 17, "write_failures": False, "late_commits": -3,
            "max_commit_us": 2314, "other": "private",
        },
    }
    result = project_daemon_status(raw)
    assert result["daemon_blocker_values"] == {
        "daemon_instance_id": None,
        "supervision_state": "DISARMED",
        "privilege_separated": False,
        "emergency_stop_latched": True,
        "ledger.integrity_verified": None,
        "ledger.write_failed": True,
        "recovery.required": None,
    }
    assert list(result["daemon_blocker_values"]) == result["daemon_blockers"]
    assert result["hardware_actions_executed"] is None
    assert result["lease_renewals"] == 32
    for invalid in (True, -1, "private"):
        assert "lease_renewals" not in project_daemon_status({**raw, "lease_renewals": invalid})
    assert result["lease_writes"] == {
        "commits": 17, "write_failures": None, "late_commits": None, "max_commit_us": 2314
    }
    assert "private" not in str(result)
    assert result["usable_for_real_execution"] is False


async def test_compat_archive_does_not_create_or_ignore_journals(client, tmp_path):
    import sqlite3
    from contextlib import closing

    from tests.legacy_archive import seed_archive

    path = tmp_path / "data/memory/knowledge.sqlite"
    seed_archive(path, "experience_graph", [])
    with closing(sqlite3.connect(path)) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute(
            "INSERT INTO experience_graph(id, robot_id, event_type, timestamp) "
            "VALUES ('item','other','test',1)"
        )
        writer.commit()
        with pytest.raises(MCPError) as exc:
            await client.query_memory("inspect")
        assert exc.value.code == "MEMORY_QUERY_FAILED"
        assert exc.value.details["usable_for_real_execution"] is False
    assert (await client.query_memory("inspect"))["count"] == 0
    assert list(path.parent.iterdir()) == [path]
