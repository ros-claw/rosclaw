"""Tests for the P0 MCP server wiring and audit helpers."""

from __future__ import annotations

import inspect
import json
import stat
from pathlib import Path

import pytest
from mcp import Client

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
    assert guarded.destructive_hint is True
    assert meta["physicalExecution"] is True
    assert observation.read_only_hint is True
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
        async with Client(server) as client:
            await barrier.wait()
            result = await client.call_tool("get_robot_state", {})
            assert result.structured_content["data"]["robot_id"] == robot
            return result.structured_content["trace_id"], str(tmp_path / robot)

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


async def test_history_resource_resolves_only_scoped_verified_hits(tmp_path, monkeypatch):
    from rosclaw.daemon.client import DaemonClient, DaemonRequestError
    from rosclaw.mcp.server import build_server
    from rosclaw.memory import physical_cli

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    queries, reads = [], []
    digest = "e" * 64
    hit = {
        "value": {"action_id": "original"},
        "get_execution_receipt": {"run_reference": "original", "expected_fact_sha256": digest},
    }
    history = {
        "status": "ABSTAIN",
        "hits": [],
        "omissions": {"task-episodic": "CANDIDATE_WINDOW_LIMIT"},
    }

    def query(request):
        queries.append(request)
        return history

    def fetch(self, action_id, *, expected_fact_sha256):
        reads.append((action_id, expected_fact_sha256))
        if expected_fact_sha256 == "1" * 64:
            raise DaemonRequestError("ACTION_OWNERSHIP_MISMATCH", "private local details")
        if expected_fact_sha256 != digest:
            raise DaemonRequestError("RECEIPT_FACT_MISMATCH", "Different fact")
        return {
            "receipt": {"action_id": action_id, "errors": [{"code": "EXECUTOR_UNAVAILABLE"}]},
            "receipt_fact_sha256": digest,
        }

    monkeypatch.setattr(physical_cli, "query_configured_physical_memory", query)
    monkeypatch.setattr(DaemonClient, "get_execution_receipt", fetch)
    server = build_server(
        transport="stdio",
        host="localhost",
        port=0,
        robot_id=None,
        profile=None,
        project_root=str(tmp_path),
        log_level="ERROR",
    )

    async def read(state="FAILED", domain="SHADOW", body="limo-a"):
        uri = f"rosclaw://history/{body}/{domain}/{state}"
        return json.loads((await client.read_resource(uri)).contents[0].text)

    async with Client(server) as client:
        invalid = await read("invalid")
        assert invalid["error"]["code"] == "PHYSICAL_MEMORY_QUERY_INVALID"
        assert not queries
        lower = await read("failed", "shadow", "My-Rover")
        assert lower["error"]["code"] == "RECEIPT_FACT_UNAVAILABLE"
        assert queries[-1].body_id == "My-Rover" and queries[-1].allowed_domains == ["SHADOW"]
        assert queries[-1].episode_search.final_state == "FAILED"
        queries.clear()
        empty = await read()
        assert not empty["ok"] and not reads
        assert empty["error"]["code"] == "RECEIPT_FACT_UNAVAILABLE"
        assert empty["error"]["details"]["status"] == "ABSTAIN"
        assert empty["error"]["details"]["omissions"] == history["omissions"]
        assert empty["usable_for_real_execution"] is False and "data" not in empty
        assert "FAILED" not in str(empty["error"])
        assert queries[0].body_id == "limo-a" and queries[0].allowed_domains == ["SHADOW"]
        assert queries[0].episode_search.final_state == "FAILED" and queries[0].top_k == 1
        history.update(status="PARTIAL", hits=[hit])
        result = await read()
        assert reads == [("original", digest)]
        assert result["usable_for_real_execution"] is False
        assert result["data"]["status"] == "PARTIAL"
        assert result["data"]["current_readiness"] == "UNKNOWN"
        assert result["data"]["current_authorization"] == "UNKNOWN"
        assert "current_readiness" not in result["data"]["receipt"]
        assert result["data"]["omissions"] == history["omissions"]
        assert result["data"]["receipt"]["errors"][0]["code"] == "EXECUTOR_UNAVAILABLE"
        hit["get_execution_receipt"]["expected_fact_sha256"] = "0" * 64
        rejected = await read()
        assert rejected["error"]["code"] == "RECEIPT_FACT_MISMATCH"
        assert "data" not in rejected and rejected["usable_for_real_execution"] is False
        hit["get_execution_receipt"]["expected_fact_sha256"] = "1" * 64
        denied = await read()
        assert denied["error"]["code"] == "ACTION_OWNERSHIP_MISMATCH"
        assert "private local details" not in str(denied) and "data" not in denied
        hit["get_execution_receipt"]["expected_fact_sha256"] = None
        missing = await read()
        assert missing["error"]["code"] == "RECEIPT_FACT_UNAVAILABLE"
        assert len(reads) == 3 and "data" not in missing

    audit = (tmp_path / "logs/mcp/audit.jsonl").read_text().splitlines()
    assert [json.loads(line)["tool"] for line in audit] == [
        "query_memory",
        "query_memory",  # Lowercase URI still runs the audited physical query.
        "query_memory",
        "query_memory",
        "get_execution_receipt",
        "query_memory",
        "get_execution_receipt",
        "query_memory",
        "get_execution_receipt",
        "query_memory",
    ]


@pytest.mark.parametrize("transport", ["stdio", "http"])
async def test_observation_profile_has_no_action_or_history_tools(tmp_path, monkeypatch, transport):
    from rosclaw.mcp.server import build_server

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setenv("ROSCLAW_ROS_EXPERT", "1")
    server = build_server(
        transport=transport,
        host="localhost",
        port=0,
        robot_id="limo",
        profile=None,
        project_root=str(tmp_path),
        log_level="ERROR",
        tool_profile="observe",
    )
    tools = await server.list_tools()
    if transport == "stdio":
        assert {t.name for t in tools} == {
            "get_robot_state",
            "get_runtime_status",
            "list_body_capabilities",
            "describe_capability",
        }
        assert all(t.annotations.read_only_hint for t in tools)
        assert all(t.name in server.instructions for t in tools)
        assert 'request_guarded_action' not in server.instructions
        assert not await server.list_resource_templates()
    else:
        assert {t.name for t in tools} == {"get_product_status", "list_product_demos"}


@pytest.mark.parametrize("selector", [
    {"episode_search": {"action_id": "private-id"}, "include_powercontext": True},
    {"episode_search": {}, "action_id": "private-id", "include_powercontext": True},
    {"include_powercontext": True},
])
async def test_invalid_powercontext_lookup_explains_top_level_id_without_echoing_the_query(selector):
    from rosclaw.mcp.schemas.common import MCPError
    from rosclaw.mcp.tools import _query_physical_memory

    with pytest.raises(MCPError) as captured:
        await _query_physical_memory({"body_id": "lab", "allowed_domains": ["SHADOW"], **selector})
    assert captured.value.code == "PHYSICAL_MEMORY_QUERY_INVALID"
    assert "query.action_id" in str(captured.value)
    assert "episode_search" in str(captured.value)
    assert "private-id" not in str(captured.value.to_envelope())


@pytest.mark.parametrize(("selection", "window_updates", "hint"), [
    ({"modality": "spatial"}, {}, ("near_xyz_m", "radius_m", "map_revision")),
    ({"modality": "spatial", "near_xyz_m": [0, 0, 0]}, {}, ("near_xyz_m", "radius_m")),
    ({"modality": "spatial", "near_xyz_m": [0, 0, 0], "radius_m": -1}, {}, ("radius_m", "positive")),
    ({"modality": "spatial", "near_xyz_m": [0, 0, 0], "radius_m": 2}, {"map_revision": None}, ("map_revision",)),
    ({"modality": "visual", "pixels_uv": [[7, 5]]}, {}, ("pixels_uv", "event_id", "recent_recordings", "recording_id")),
    ({"modality": "visual", "event_id": "private-event"}, {}, ("event_id", "recording_id", "recent_recordings")),
    ({"modality": "motion-contact", "near_xyz_m": [1, 0, 0]}, {}, ("motion-contact", "near_xyz_m", "radius_m")),
    ({"modality": "visual"}, {"start_ns": "1.2e18"}, ("start_ns", "decimal")),
])
async def test_invalid_observation_search_reports_only_the_selector_contract(selection, window_updates, hint):
    from rosclaw.mcp.schemas.common import MCPError
    from rosclaw.mcp.tools import _query_physical_memory

    window = {
        "start_ns": "1790992921999999000", "end_ns": "1790992922000001000",
        "stream_id": "private-stream", "frame_id": "private-world", "clock_id": "clock",
        "clock_epoch": 2, "tf_revision": "tf1", "map_revision": "private-map",
        "calibration_revision": "c1", **window_updates,
    }
    with pytest.raises(MCPError) as result:
        await _query_physical_memory({
            "body_id": "private-body", "allowed_domains": ["UNKNOWN"],
            "recent_recordings": True, "recording_window": window, "recording_search": selection,
        })
    error = result.value
    assert error.code == "PHYSICAL_MEMORY_QUERY_INVALID"
    assert all(field in str(error) for field in hint)
    assert "private-" not in str(error.to_envelope())
    assert "179099292" not in str(error.to_envelope())


@pytest.mark.parametrize("modality", ["motion-contact", "spatial", "visual"])
async def test_window_and_discovery_are_mutually_exclusive(modality):
    from rosclaw.mcp.schemas.common import MCPError
    from rosclaw.mcp.tools import _query_physical_memory

    selection = {"modality": modality}
    if modality == "spatial":
        selection.update(near_xyz_m=[0, 0, 0], radius_m=3)
    with pytest.raises(MCPError) as captured:
        await _query_physical_memory({
            "body_id": "private-body", "allowed_domains": ["UNKNOWN"], "recent_recordings": True,
            "recording_streams": {}, "recording_search": selection,
            "recording_window": {
                "start_ns": "1790992921999999000", "end_ns": "1790992922000001000",
                "stream_id": "private-stream", "frame_id": "private-world", "clock_id": "clock",
                "clock_epoch": 2, "tf_revision": "tf1", "map_revision": "private-map",
                "calibration_revision": "c1",
            },
        })
    assert captured.value.code == "PHYSICAL_MEMORY_QUERY_INVALID"
    message = str(captured.value)
    assert "Omit recording_streams" in message
    assert "Keep recording_window and recording_search" in message
    assert "private-" not in str(captured.value.to_envelope())


async def test_valid_query_does_not_blame_selector_for_storage_failure(monkeypatch):
    from rosclaw.mcp.schemas.common import MCPError
    from rosclaw.mcp.tools import _query_physical_memory

    def unavailable(request):
        raise ValueError("private-source-data")

    monkeypatch.setattr("rosclaw.memory.physical_cli.query_configured_physical_memory", unavailable)
    with pytest.raises(MCPError) as result:
        await _query_physical_memory({
            "body_id": "private-body", "allowed_domains": ["UNKNOWN"], "recent_recordings": True,
        })
    assert result.value.code == "PHYSICAL_MEMORY_UNAVAILABLE"
    assert "private-" not in str(result.value.to_envelope())


async def test_missing_selector_explains_document_boundary_without_search(monkeypatch):
    from rosclaw.mcp.schemas.common import MCPError
    from rosclaw.mcp.tools import _query_physical_memory

    monkeypatch.setattr(
        "rosclaw.memory.physical_cli.query_configured_physical_memory",
        lambda _: pytest.fail("invalid selector reached the physical store"),
    )
    with pytest.raises(MCPError) as captured:
        await _query_physical_memory({
            "body_id": "private-body", "allowed_domains": ["SHADOW"], "purpose": "HISTORY",
        })
    assert captured.value.code == "PHYSICAL_MEMORY_QUERY_INVALID"
    assert "cannot search documents" in str(captured.value)
    assert "private-body" not in str(captured.value.to_envelope())


@pytest.mark.parametrize(
    ("transport", "profile"),
    [("stdio", "harness"), ("stdio", "observe"), ("stdio", "compat"), ("http", "harness")],
)
async def test_static_catalog_advertises_pull_only_discovery(tmp_path, transport, profile):
    """Snapshot resources and startup registrations have no change event publisher."""
    from rosclaw.mcp.server import build_server

    server = build_server(
        transport=transport, host="localhost", port=0, robot_id="fixture", profile=None,
        project_root=str(tmp_path), log_level="ERROR", fixture_mode=True, tool_profile=profile,
    )
    async with Client(server) as client:
        caps = client.server_capabilities
        assert caps.tools and not caps.tools.list_changed
        assert not caps.prompts or not caps.prompts.list_changed
        assert not caps.resources or not (caps.resources.subscribe or caps.resources.list_changed)
        tools = {tool.name for tool in (await client.list_tools()).tools}
        assert tools
        if transport == "stdio" and profile == "harness":
            assert {"request_guarded_action", "emergency_stop", "get_action_status"} <= tools
            resources = (await client.list_resources()).resources
            assert any(str(r.uri) == "rosclaw://daemon/status" for r in resources)
