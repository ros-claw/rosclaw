"""Exercise canonical and migrated MCP launchers over the real stdio transport."""

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_SRC = Path(__file__).resolve().parents[1] / "src"
CORE_TOOLS = {
    "get_robot_state",
    "list_body_capabilities",
    "request_action",
    "request_guarded_action",
    "get_action_status",
    "cancel_action",
    "emergency_stop",
    "get_execution_receipt",
    "explain_execution",
    "get_approval_status",
    "cancel_approval",
}


async def test_mcp_launchers_serve_the_same_robot_tools(tmp_path):
    observed = []
    for command in (
        ["-m", "rosclaw.entrypoint", "mcp", "serve"],
        ["-m", "rosclaw.mcp.minimal_server"],
    ):
        params = StdioServerParameters(
            command=sys.executable,
            args=[*command, "--tool-profile", "harness", "--fixture"],
            env={
                **os.environ,
                "PYTHONPATH": str(PROJECT_SRC),
                "ROSCLAW_HOME": str(tmp_path / "home"),
                "ROSCLAW_DAEMON_SOCKET": str(tmp_path / "unused.sock"),
                "ROSCLAW_ROS_EXPERT": "0",
            },
            cwd=tmp_path,
        )
        async with (
            asyncio.timeout(15),
            stdio_client(params) as (read, write),
            ClientSession(read, write) as session,
        ):
            init = await session.initialize()
            assert init.server_info.name == "rosclaw"
            tools = await session.list_tools()
            assert {tool.name for tool in tools.tools} >= CORE_TOOLS
            assert all(not tool.name.startswith("system.") for tool in tools.tools)
            observed.append(tools)

            result = await session.call_tool("get_robot_state", {})
            assert not result.is_error
            payload = json.loads(result.content[0].text)
            assert payload["ok"] is True
            assert payload["execution_mode"] == "FIXTURE"
            assert payload["usable_for_real_execution"] is False

    assert observed[0] == observed[1]


async def test_minimal_python_run_is_a_canonical_stdio_alias(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, Mock

    from rosclaw.agent.tool_catalog import HARNESS_TOOL_NAMES
    from rosclaw.mcp.minimal_server import ROSClawMinimalMCPServer

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setattr(
        "rosclaw.mcp.legacy_hub.MCPHub.initialize", Mock(side_effect=AssertionError)
    )
    legacy = ROSClawMinimalMCPServer()
    assert tuple(tool.name for tool in await legacy.server.list_tools()) == HARNESS_TOOL_NAMES
    run = AsyncMock()
    monkeypatch.setattr(legacy.server, "run_stdio_async", run)
    await legacy.run()
    run.assert_awaited_once()
