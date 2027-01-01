"""Inspect the host projection independently of MCPServer's internal validation model."""

import json

import pytest
from mcp.server.mcpserver import MCPServer

from rosclaw.mcp.server import build_server

_SCHEMA_GROUPS = {
    "inputSchema",
    "properties",
    "$defs",
    "anyOf",
    "oneOf",
    "allOf",
    "prefixItems",
    "items",
    "additionalProperties",
    "not",
}


def _schema_name(path: tuple[object, ...]) -> str:
    for part in reversed(path):
        if part != "[]" and part not in _SCHEMA_GROUPS:
            return str(part)
    return str(path[-1]) if path else ""


def _compare(original, actual, path=()):
    """Check every removal, including inside nested schema maps and lists."""
    if isinstance(original, dict):
        assert isinstance(actual, dict) and actual.keys() <= original.keys()
        for key, value in original.items():
            if key in actual:
                _compare(value, actual[key], (*path, key))
            else:
                assert key == "title" and isinstance(value, str)
                name = _schema_name(path)
                assert value in (name, name.replace("_", " ").title(), name + "Arguments")
    elif isinstance(original, list):
        for left, right in zip(original, actual, strict=True):
            _compare(left, right, (*path, "[]"))
    else:
        assert type(original) is type(actual) and original == actual


def _generated_defs_titles(tools: dict) -> list[tuple[str, str, str]]:
    found: list[tuple[str, str, str]] = []
    for tool_name, tool in tools.items():
        defs = tool.get("inputSchema", {}).get("$defs", {})
        for def_name, schema in defs.items():
            title = schema.get("title")
            if isinstance(title, str):
                found.append((tool_name, def_name, title))
    return found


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
    generated = [
        (tool, name, title)
        for tool, name, title in _generated_defs_titles(baseline)
        if title in (name, name.replace("_", " ").title(), name + "Arguments")
    ]
    assert generated
    remaining = {
        (tool, name, title)
        for tool, name, title in _generated_defs_titles(projected)
        if title in (name, name.replace("_", " ").title(), name + "Arguments")
    }
    assert not remaining
    if profile == "harness":
        # MCP SDK 2.4 emits titles mainly on $defs. The earlier 2000-byte
        # budget assumed per-property labels that the current catalog no longer
        # repeats, so require a real reduction and the remaining custom titles.
        assert len(json.dumps(projected)) < len(json.dumps(baseline))
        inputs = projected["request_guarded_action"]["inputSchema"]["properties"]
        assert inputs["title"]["type"] == "string"
        assert (
            projected["query_memory"]["inputSchema"]["properties"]["query"]["title"]
            == "PhysicalMemoryQuery"
        )
