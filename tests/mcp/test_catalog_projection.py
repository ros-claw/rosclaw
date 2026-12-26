"""Inspect the host projection independently of MCPServer's internal validation model."""

import json

import pytest
from mcp.server.mcpserver import MCPServer

from rosclaw.mcp.server import build_server


def _compare(original, actual, path=()):
    """Check every removal, including inside nested schema maps and lists."""
    if isinstance(original, dict):
        assert isinstance(actual, dict) and actual.keys() <= original.keys()
        for key, value in original.items():
            if key in actual:
                _compare(value, actual[key], (*path, key))
            else:
                assert key == "title" and isinstance(value, str)
                assert path[-1] == "inputSchema" or path[-2] in ("properties", "$defs")
                name = path[-2] if path[-1] == "inputSchema" else path[-1]
                assert value in (name, name.replace("_", " ").title(), name + "Arguments")
    elif isinstance(original, list):
        for left, right in zip(original, actual, strict=True):
            _compare(left, right, (*path, "[]"))
    else:
        assert type(original) is type(actual) and original == actual


@pytest.mark.parametrize("profile", ["harness", "observe", "compat"])
async def test_discovery_preserves_every_constraint_and_actual_title_field(tmp_path, profile):
    server = build_server(
        transport="stdio",
        host="localhost",
        port=0,
        robot_id="fixture",
        profile=None,
        project_root=str(tmp_path),
        log_level="ERROR",
        fixture_mode=True,
        tool_profile=profile,
    )

    def dump(tools):
        return {t.name: t.model_dump(mode="json", by_alias=True, exclude_none=True) for t in tools}

    baseline = dump(await MCPServer.list_tools(server))
    projected = dump(await server.list_tools())
    assert baseline == dump(await MCPServer.list_tools(server))
    assert projected == dump(await server.list_tools())
    if profile == "compat":
        assert baseline == projected
        return
    _compare(baseline, projected)
    assert projected != baseline
    if profile == "harness":
        assert len(json.dumps(projected)) < len(json.dumps(baseline)) - 2000
        inputs = projected["request_guarded_action"]["inputSchema"]["properties"]
        assert inputs["title"]["type"] == "string"
        assert (
            projected["query_memory"]["inputSchema"]["properties"]["query"]["title"]
            == "PhysicalMemoryQuery"
        )
