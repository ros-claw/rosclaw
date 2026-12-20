"""Exercise daemon-owned Runtime and standalone compatibility adapters."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest

from rosclaw.core.runtime import Runtime, RuntimeConfig
from rosclaw.daemon.client import DaemonClient
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.mcp.schemas.common import MCPError


@pytest.fixture
def received():
    return [], threading.Event()


@pytest.fixture
async def live_runtime_client(tmp_path: Path, monkeypatch, received):
    """Build a RuntimeClient backed by a fully initialized Runtime."""
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    config = RuntimeConfig(
        robot_id="sim_ur5e",
        enable_firewall=False,
        enable_memory=True,
        enable_practice=True,
        enable_knowledge=False,
        enable_how=False,
        enable_provider=False,
        enable_auto=False,
        seekdb_backend="memory",
        sense_collector="mock",
        sense_update_hz=1.0,
        timeline_output_dir=str(tmp_path / "practice_data"),
    )
    rt = Runtime(config)
    rt.initialize()
    events, notified = received

    def observe(event):
        events.append(event)
        notified.set()

    rt.event_bus.subscribe("robot.emergency_stop", observe)
    socket_path = tmp_path / "run" / "rosclawd.sock"
    daemon = RosclawDaemon(
        service=DaemonControlPlane(runtime=rt),
        socket_path=socket_path,
    )
    daemon.start()

    client = RuntimeClient(
        project_root=tmp_path,
        robot_id="sim_ur5e",
        runtime_profile={},
        daemon_client=DaemonClient(socket_path=socket_path),
    )
    try:
        yield client
    finally:
        await client.aclose()
        daemon.stop()


async def test_mock_sense_is_rejected_without_explicit_fixture_mode(
    live_runtime_client: RuntimeClient,
) -> None:
    with pytest.raises(MCPError) as error:
        await live_runtime_client.get_robot_state()

    assert error.value.code == "SYNTHETIC_SOURCE_NOT_ALLOWED"
    assert error.value.details["trust_level"] == "UNAVAILABLE"


async def test_list_skills_live(live_runtime_client: RuntimeClient) -> None:
    response = await live_runtime_client.list_skills(skill_type=None, full_ids=False)
    assert response["mode"] == "live"
    assert isinstance(response["skills"], list)
    assert response["count"] == len(response["skills"])


async def test_query_memory_archive(live_runtime_client: RuntimeClient, tmp_path) -> None:
    from tests.legacy_archive import seed_archive

    seed_archive(tmp_path / "data/memory/knowledge.sqlite", "experience_graph", [
{
            "event_type": "task",
            "timestamp": 1,
            "robot_id": "sim_ur5e",
            "instruction": "pick an object",
            "outcome": "success",
        }
    ])
    response = await live_runtime_client.query_memory(
        "pick an object",
        limit=3,
        outcome_filter=None,
    )
    assert response["mode"] == "archive"
    assert response["experiences"][0]["instruction"] == "pick an object"
    assert response["count"] == len(response["experiences"])


async def test_practice_query_live(live_runtime_client: RuntimeClient) -> None:
    response = await live_runtime_client.practice_query(limit=5)
    assert response["mode"] == "live"
    assert isinstance(response["episodes"], list)
    assert response["count"] == len(response["episodes"])


async def test_validate_trajectory_live(live_runtime_client: RuntimeClient) -> None:
    trajectory = [[0.0] * 6, [0.05] * 6, [0.1] * 6]
    response = await live_runtime_client.validate_trajectory(
        trajectory,
        safety_level="MODERATE",
    )
    assert "is_safe" in response
    assert "risk_score" in response
    assert "violations" in response
    assert "replay_id" in response
    assert isinstance(response["is_safe"], bool)


async def test_sandbox_run_live(live_runtime_client: RuntimeClient) -> None:
    response = await live_runtime_client.sandbox_run([0.0] * 6)
    assert response["mode"] == "simulation"
    assert isinstance(response["physics_state"], dict)
    assert response["has_physics"] is True


async def test_emergency_stop_live(live_runtime_client: RuntimeClient, received) -> None:

    response = await live_runtime_client.emergency_stop("integration test halt")
    assert response["stopped"] is False
    assert response["mode"] == "unknown"
    assert response["execution_mode"] == "UNKNOWN"
    assert response["final_status"] == "FAILED"
    assert response["reason"] == "integration test halt"
    events, notified = received
    assert await asyncio.to_thread(notified.wait, 1)
    assert len(events) == 1
    assert events[0].topic == "robot.emergency_stop"
    assert events[0].priority.name == "CRITICAL"
