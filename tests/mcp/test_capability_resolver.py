"""The compatibility catalog may resolve a skill without installing it."""

from __future__ import annotations

import asyncio
import json

import pytest

# Reuse the hermetic official-registry fixture (local file:// registry);
# rosclaw_home comes from the root tests/conftest.py.
from tests.skill.conftest import official_registry  # noqa: F401


@pytest.fixture(autouse=True)
def fixture_host_context(monkeypatch):
    from rosclaw.skill import resolver

    monkeypatch.setattr(
        resolver,
        "detect_host_context",
        lambda: {"os": "ubuntu", "os_version": "24.04", "arch": "amd64"},
    )


def _call(tool, **kwargs) -> dict:
    """Invoke an envelope-wrapped MCP tool and return the data payload."""
    envelope = json.loads(asyncio.run(tool(**kwargs)))
    assert envelope["ok"] is True, json.dumps(envelope, ensure_ascii=False)
    return envelope["data"]


class TestMcpCapabilityTools:
    def test_resolve_capability_zh_intent(self, official_registry, rosclaw_home):  # noqa: F811
        """doc §27: the agent never learns the name `ros_install`."""
        from rosclaw.mcp.tools import resolve_capability

        data = _call(resolve_capability, intent="帮我安装 ROS2")
        assert data["capability"] == "environment.install.ros"
        assert data["selected_skill"] == "ros-claw/ros_install"
        assert data["source"] == "official"
        assert data["compatible"] is True
        assert not (rosclaw_home / "skills/installed.lock.json").exists()
        assert not (rosclaw_home / "skills/jobs").exists()

    def test_no_privileged_host_jobs_in_any_mcp_toolset(self):
        from rosclaw.agent.tool_catalog import (
            HARNESS_TOOL_NAMES,
            MCP_TOOL_SAFETY_LEVELS,
            P0_AGENT_MCP_TOOLS,
            PUBLIC_TOOL_NAMES,
        )
        from rosclaw.mcp import tools

        retired = {"invoke_capability", "get_skill_job", "cancel_skill_job"}
        for surface in (
            HARNESS_TOOL_NAMES,
            P0_AGENT_MCP_TOOLS,
            PUBLIC_TOOL_NAMES,
            MCP_TOOL_SAFETY_LEVELS,
        ):
            assert retired.isdisjoint(surface)
        assert "resolve_capability" in P0_AGENT_MCP_TOOLS
        for name in retired:
            assert not hasattr(tools, name)
