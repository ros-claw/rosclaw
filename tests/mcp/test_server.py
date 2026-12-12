"""Tests for the P0 MCP server wiring and audit helpers."""

from __future__ import annotations

import inspect
import json
import stat
from pathlib import Path

import pytest

from rosclaw.agent.tool_catalog import P0_AGENT_MCP_TOOLS
from rosclaw.mcp.server import _tool_hints
from rosclaw.mcp.tools import P0_TOOLS, _audit, _redact_for_audit, request_action


async def test_p0_tools_contains_expected_set() -> None:
    """P0_TOOLS contains core, body-context, and product workflow tools."""
    names = tuple(tool.__name__ for tool in P0_TOOLS)
    assert names == P0_AGENT_MCP_TOOLS


async def test_guarded_tool_catalog_hides_credentials_and_has_physical_hints() -> None:
    parameters = inspect.signature(request_action).parameters
    assert "principal_id" not in parameters
    assert "approval_id" not in parameters
    guarded, meta = _tool_hints("request_guarded_action")
    observation, observation_meta = _tool_hints("get_robot_state")
    assert guarded.destructiveHint is True
    assert meta["physicalExecution"] is True
    assert observation.readOnlyHint is True
    assert observation_meta["physicalExecution"] is False


async def test_redact_for_audit_masks_secrets() -> None:
    arguments = {
        "api_key": "super-secret",
        "instruction": "pick cup",
        "password": "hunter2",
        "approval_id": "permit-live-1",
        "arguments": {
            "vendor_token": "nested-token",
            "targets": [{"private_key": "nested-key", "joint": 1}],
        },
    }
    safe = _redact_for_audit(arguments)
    assert safe["api_key"] == "<REDACTED>"
    assert safe["password"] == "<REDACTED>"
    assert safe["approval_id"] == "<REDACTED>"
    assert safe["arguments"]["vendor_token"] == "<REDACTED>"
    assert safe["arguments"]["targets"][0]["private_key"] == "<REDACTED>"
    assert safe["arguments"]["targets"][0]["joint"] == 1
    assert safe["instruction"] == "pick cup"


async def test_audit_log_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_dir = tmp_path / ".rosclaw/logs/mcp"
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / ".rosclaw"))
    response = {"ok": True, "data": {"robot_id": "test"}}
    _audit("trace-123", "get_robot_state", {}, response, 12.3)
    audit_file = log_dir / "audit.jsonl"
    assert audit_file.exists()
    lines = audit_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["trace_id"] == "trace-123"
    assert entry["tool"] == "get_robot_state"
    assert entry["ok"] is True
    assert stat.S_IMODE(log_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(audit_file.stat().st_mode) == 0o600


async def test_stdio_lifespan_isolates_clients_and_audit_context(tmp_path, monkeypatch):
    import asyncio

    from rosclaw.mcp.server import build_server

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    barrier = asyncio.Barrier(2)

    async def probe(robot):
        server = build_server(
            transport="stdio",
            host="localhost",
            port=0,
            robot_id=robot,
            profile=None,
            project_root=str(tmp_path / robot),
            log_level="ERROR",
            fixture_mode=True,
        )
        low = server._mcp_server
        async with low.lifespan(low):
            await barrier.wait()
            result = await server.call_tool("get_robot_state", {})
            assert result.structuredContent["data"]["robot_id"] == robot
            return result.structuredContent["trace_id"], str(tmp_path / robot)

    expected = dict(await asyncio.gather(probe("sim_ur5e"), probe("limo")))
    audit = tmp_path / "logs/mcp/audit.jsonl"
    actual = [json.loads(line) for line in audit.read_text().splitlines()]
    assert {entry["trace_id"]: entry["project_root"] for entry in actual} == expected


def test_console_and_legacy_cli_use_the_same_serve_contract(monkeypatch, tmp_path):
    import sys

    from rosclaw import cli, entrypoint

    calls = []
    monkeypatch.setattr("rosclaw.mcp.server.serve", lambda **opts: calls.append(opts))
    monkeypatch.setenv("ROSCLAW_MCP_HOST", "localhost")
    argv = [
        "rosclaw",
        "mcp",
        "serve",
        "--project",
        str(tmp_path),
        "--fixture",
        "--tool-profile",
        "compat",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert entrypoint.main() == 0
    assert cli.main() == 0
    assert len(calls) == 2 and calls[0] == calls[1]
    assert calls[0]["host"] == "localhost"
    assert calls[0]["fixture_mode"] and calls[0]["tool_profile"] == "compat"
    assert calls[0]["project_root"] == str(tmp_path)
