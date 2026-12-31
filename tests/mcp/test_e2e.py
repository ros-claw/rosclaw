"""End-to-end smoke tests for the P0 MCP server over stdio and HTTP transports.

These tests start the real ``rosclaw-mcp-serve`` subprocess, connect with the
official MCP SDK clients, discover the P0 tools, and verify success and
fail-closed error envelopes over both transports.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from mcp import ClientSession
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

import rosclaw
from rosclaw.agent.tool_catalog import P0_AGENT_MCP_TOOLS
from rosclaw.body.service import BodyInstanceService
from rosclaw.daemon.client import DaemonClient, DaemonUnavailableError
from rosclaw.daemon.permits import action_intent_hash
from rosclaw.kernel import ActionEnvelope, EvidenceLevel

# The subprocess must exercise the same code as this test, including wheel runs.
_PROJECT_SRC = str(Path(rosclaw.__file__).resolve().parents[1])


def _server_env(rosclaw_home: Path) -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = _PROJECT_SRC if not existing else f"{_PROJECT_SRC}{os.pathsep}{existing}"
    env["ROSCLAW_HOME"] = str(rosclaw_home)
    return env


async def _wait_for_port(host: str, port: int, timeout: float = 60.0) -> None:
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            await asyncio.sleep(0.1)
    raise TimeoutError(f"Server did not bind to {host}:{port} within {timeout}s")


async def _start_server(*args: str, rosclaw_home: Path) -> asyncio.subprocess.Process:
    cmd = [sys.executable, "-m", "rosclaw.mcp.server", *args]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        env=_server_env(rosclaw_home),
    )
    return proc


@pytest.mark.asyncio
@pytest.mark.parametrize("handshake", ["discover", "initialize"])
async def test_harness_profile_advertises_only_robot_tools(tmp_path: Path, handshake: str) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "rosclaw.entrypoint", "mcp", "serve", "--fixture"],
        env={**_server_env(tmp_path), "ROSCLAW_ROS_EXPERT": "1"},
    )
    async with (
        asyncio.timeout(15),
        stdio_client(params) as (read, write),
        ClientSession(read, write) as session,
    ):
        if handshake == "discover":
            hello = await session.discover()
            assert session.protocol_version in hello.supported_versions
            assert session.initialize_result is None
        else:
            await session.initialize()
        assert session.server_info.name == "rosclaw"
        assert session.server_info.version == rosclaw.__version__
        instructions = session.instructions
        assert instructions and "read_mcp_resource" in instructions
        resources = await session.list_resources()
        templates = await session.list_resource_templates()
        from rosclaw.agent.plugins import PLUGIN_SOURCE

        skill_uri = "rosclaw://skills/rosclaw-robot/SKILL.md"
        assert [str(item.uri) for item in resources.resources] == ["rosclaw://daemon/status", skill_uri]
        skill = await session.read_resource(resources.resources[1].uri)
        assert skill.contents[0].mime_type == "text/markdown"
        assert skill.contents[0].text == (
            PLUGIN_SOURCE / "skills/rosclaw-robot/SKILL.md"
        ).read_text(encoding="utf-8")
        assert skill_uri in instructions
        status_hint = resources.resources[0].description
        assert status_hint and "daemon_instance_id" in status_hint and "daemon_blocker_values" in status_hint
        history_hint = templates.resource_templates[0].description
        assert history_hint and "receipt.action_id" in history_hint and "error.code" in history_hint
        for uri in (str(resources.resources[0].uri), templates.resource_templates[0].uri_template):
            example = json.dumps({"server": "rosclaw", "uri": uri}, separators=(",", ":"))
            assert example in instructions
        assert "daemon_blocker_values" in instructions and "error.code" in instructions
        assert "request_guarded_action" in instructions
        assert [t.uri_template for t in templates.resource_templates] == [
            "rosclaw://history/{body_id}/{domain}/{final_state}"
        ]
        readback = await session.read_resource("rosclaw://history/demo/UNKNOWN/FAILED")
        denied_history = json.loads(readback.contents[0].text)
        assert denied_history["error"]["code"] == "PHYSICAL_MEMORY_QUERY_INVALID"
        assert denied_history["usable_for_real_execution"] is False
        listed = await session.list_tools()
        assert all("title" not in tool.input_schema for tool in listed.tools)
        guarded = next(t for t in listed.tools if t.name == "request_guarded_action")
        assert guarded.input_schema["properties"]["title"]["type"] == "string"
        assert {tool.name for tool in listed.tools} == {
            "get_runtime_status",
            "get_robot_state",
            "list_body_capabilities",
            "describe_capability",
            "query_memory",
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
        assert len(listed.tools) == len({tool.name for tool in listed.tools})
        tools = {t.name: t for t in listed.tools}
        state = tools["get_robot_state"]
        assert state.annotations.read_only_hint is True
        assert "replay_offset" in state.input_schema["properties"]
        shadow = tools["request_action"]
        assert "replay_offset" in shadow.input_schema["properties"]
        assert "replay_offset" not in shadow.input_schema["required"]
        assert "replay_offset" not in tools["request_guarded_action"].input_schema["properties"]
        for guide in (shadow.description, state.description, instructions, skill.contents[0].text):
            assert "replay_offset" in guide and "target_m" in guide
            assert "origin" in guide and "recorded_position" in guide
        for tool in (state, shadow):
            projection = tool.input_schema["$defs"]["ReplayOffset"]
            assert "reference" in projection["required"]
            assert set(projection["properties"]["reference"]["enum"]) == {"origin", "recorded_position"}
        assert "body_state.raw" in state.description and "body_state.source" in state.description
        assert "replay_offset" in instructions and "replay_offset" in skill.contents[0].text
        for guide in (state.description, instructions, skill.contents[0].text):
            assert "origin" in guide.lower() and "absolute" in guide.lower()
            assert "1000" in guide
        response = await session.call_tool(
            "get_robot_state",
            {"replay_offset": {"field": "x_m", "reference": "origin", "offset_mm": -10}},
        )
        assert json.loads(response.content[0].text)["error"]["code"] == "REPLAY_OFFSET_UNAVAILABLE"
        response = await session.call_tool(
            "request_action",
            {
                "capability_id": "test.translate",
                "arguments": {"target_m": 0.012},
                "replay_offset": {"field": "x_m", "reference": "origin", "offset_mm": -10},
            },
        )
        assert json.loads(response.content[0].text)["error"]["code"] == "REPLAY_OFFSET_UNAVAILABLE"
        status = tools["get_action_status"]
        assert status.annotations.read_only_hint is True
        assert set(status.input_schema["properties"]) == {"action_id", "active_for_body", "expected_action_ref"}
        assert "active_for_body" in skill.contents[0].text
        assert tools["cancel_approval"].annotations.read_only_hint is False
        assert tools["cancel_approval"].annotations.idempotent_hint is False
        assert tools["get_runtime_status"].annotations.read_only_hint is True
        # Tool-only hosts may not expose resources or server instructions.
        tool_hint = tools["get_runtime_status"].description
        for field in ("daemon_instance_id", "supervision_state", "daemon_blocker_values", "error.code"):
            assert tool_hint and field in tool_hint
        memory_hint = tools["query_memory"].description
        # Bound repeated instructions independently of schema completeness.
        assert len(instructions.encode()) < 2800
        assert memory_hint and len(memory_hint.encode()) < 1600
        assert "missing sources" in memory_hint
        assert 'include_powercontext="required"' in memory_hint
        assert memory_hint and "episode_search.final_state" in memory_hint and "ABSTAIN" in memory_hint
        for guide in (memory_hint, instructions, skill.contents[0].text):
            assert "hits[0]" in guide and "top_k" in guide and "evidence_id" in guide
            assert "ABSTAIN" in guide
            assert "omit recording_streams" in guide.replace("`", "").lower()
            assert all(field in guide for field in (
                "near_xyz_m", "radius_m", "map_revision", "pixels_uv", "motion-contact"
            ))
        assert "only" in tools["get_execution_receipt"].description.lower()
        recheck = tools["get_execution_receipt"].input_schema["properties"]["verify_rgbd"]
        assert recheck["type"] == "boolean" and recheck["default"] is False
        assert "PHYSICALLY_OBSERVED" in tools["request_guarded_action"].description
        assert "camera.capture_rgbd" in instructions and "verify_rgbd=true" in instructions
        status_filter = tools["list_body_capabilities"].input_schema["properties"]["status"]
        assert status_filter["default"] == "all"
        assert status_filter["enum"] == ["all", "enabled", "degraded", "disabled", "forbidden"]
        action_hint = tools["request_action"].description
        assert action_hint and "SHADOW" in action_hint and "get_execution_receipt" in action_hint
        assert "TASK_VERIFIED" in action_hint and "FINISHED" in action_hint and "CANCELLED" in action_hint
        for name in ("request_action", "request_guarded_action"):
            inputs = tools[name].input_schema["properties"]
            payload = inputs["arguments"]
            assert payload["type"] == "object" and payload["additionalProperties"] is True
            assert "body_id" in payload["description"] and "{}" in payload["description"]
            assert inputs["required_evidence"]["enum"] == [level.value for level in EvidenceLevel]
            assert inputs["required_evidence"]["default"] == "TASK_VERIFIED"
            assert inputs["timeout_sec"]["exclusiveMinimum"] == 0
            assert inputs["timeout_sec"]["maximum"] == 3600
            assert inputs["wait_timeout_sec"]["minimum"] == 0
            assert "receipt" in inputs["wait_timeout_sec"]["description"]
        schema = tools["query_memory"].input_schema
        query = schema["properties"]["query"]
        if "$ref" in query:
            query = schema["$defs"][query["$ref"].split("/")[-1]]
        assert set(query["required"]) == {"allowed_domains", "body_id"}
        assert query["additionalProperties"] is False
        selectors = query["properties"]
        assert "scope_id" not in selectors
        assert "newest" in selectors["top_k"]["description"].lower()
        assert {"action_id", "episode_search", "recording_window", "recording_streams", "procedure"} <= selectors.keys()
        modes = selectors["include_powercontext"]
        assert modes["default"] is False
        assert any(option.get("const") == "required" for option in modes["anyOf"])
        assert any(option.get("type") == "boolean" for option in modes["anyOf"])
        assert "recording_streams" in memory_hint
        assert "recording_window" in selectors["recording_streams"]["description"]
        assert "omit recording_streams" in selectors["recording_window"]["description"].lower()
        assert "practice_id" in memory_hint and "practice_id" in selectors
        pin = "expected_recording_fact_sha256"
        assert pin in memory_hint
        for fields in (selectors, schema["$defs"]["VisualReference"]["properties"]):
            assert "evidence.digest_sha256" in fields[pin]["description"]
        assert "SHADOW" in selectors["allowed_domains"]["items"]["enum"]
        assert schema["$defs"]["EpisodeSearch"]["properties"]["candidate_limit"]["maximum"] == 100
        filters = schema["$defs"]["EpisodeSearch"]["properties"]
        assert "only when" in filters["final_state"]["description"].lower()
        assert "independent" in filters["fault_code"]["description"].lower()
        assert "omit episode_search.final_state" in memory_hint.lower()
        search = schema["$defs"]["RecordingSearch"]["properties"]
        assert "spatial" in search["near_xyz_m"]["description"]
        assert "spatial" in search["radius_m"]["description"]
        assert "recent_recordings" in search["pixels_uv"]["description"]
        invalid = await session.call_tool(
            "query_memory",
            {
                "query": {
                    "body_id": "demo",
                    "allowed_domains": ["SHADOW"],
                    "action_id": "id",
                    "scope_id": "outside",
                }
            },
        )
        assert invalid.is_error
        assert invalid.structured_content["error"]["code"] == "PHYSICAL_MEMORY_QUERY_INVALID"
        assert invalid.structured_content == json.loads(invalid.content[0].text)
        # Refuse both valid and malformed double-encoded inputs without
        # disclosing the submitted value.
        encoded = json.dumps({"body_id": "private-body-identity"})
        for value in (encoded, encoded + "}"):
            quoted = await session.call_tool("query_memory", {"query": value})
            assert quoted.is_error
            error = quoted.structured_content["error"]
            assert error["code"] == "PHYSICAL_MEMORY_QUERY_INVALID"
            assert "object" in error["message"] and "string" in error["message"]
            assert "private-body-identity" not in str(quoted.structured_content)
            assert error["details"]["usable_for_real_execution"] is False
        state = await session.call_tool("get_runtime_status", {})
        assert state.structured_content["trust_level"] == "SYNTHETIC"
        assert state.structured_content["usable_for_real_execution"] is False
        stop = await session.call_tool("emergency_stop", {"reason": "stop test"})
        assert stop.is_error and stop.structured_content == json.loads(stop.content[0].text)
        assert stop.structured_content["error"]["code"] == "STOP_UNVERIFIED"
        assert stop.structured_content["data"]["stopped"] is False
        assert stop.structured_content["data"]["request_dispatched"] is False
        guarded = next(tool for tool in listed.tools if tool.name == "request_guarded_action")
        evidence_schema = guarded.input_schema["properties"]["verification_evidence"]
        assert evidence_schema["anyOf"][0]["maxItems"] == 8
        assert "verification_evidence" not in guarded.input_schema["required"]
        denied = await session.call_tool(
            "request_action",
            {"capability_id": "move", "arguments": {}, "execution_mode": "REAL"},
        )
        assert denied.is_error is True
        assert denied.structured_content == json.loads(denied.content[0].text)
        assert json.loads(denied.content[0].text)["error"]["code"] == "INTERACTION_REQUIRED"


@pytest.fixture
def daemon_socket():
    # An isolated wheel test may run under a TMPDIR longer than sockaddr_un.
    with TemporaryDirectory(prefix="rc-e2e-", dir="/tmp") as root:
        yield Path(root) / "rosclawd.sock"


async def _start_daemon(rosclaw_home: Path, socket_path: Path) -> asyncio.subprocess.Process:
    feed = rosclaw_home / "feed"
    feed.mkdir(mode=0o750, exist_ok=True)
    feed.chmod(0o750)
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "rosclaw.daemon.cli",
        "--receipt-feed-dir", str(feed),
        "--receipt-feed-scope", "test-site",
        "--socket",
        str(socket_path),
        "--robot-id",
        "sim_ur5e",
        "--log-level",
        "ERROR",
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        env=_server_env(rosclaw_home),
    )
    client = DaemonClient(socket_path=socket_path, timeout_sec=1.0)
    deadline = asyncio.get_running_loop().time() + 30.0
    while asyncio.get_running_loop().time() < deadline:
        if proc.returncode is not None:
            raise RuntimeError(f"rosclawd exited early with status {proc.returncode}")
        if socket_path.exists():
            try:
                await asyncio.to_thread(client.get_runtime_status)
                return proc
            except DaemonUnavailableError:
                pass
        await asyncio.sleep(0.05)
    await _terminate_process(proc)
    raise TimeoutError("rosclawd did not become ready")


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=10.0)
    except TimeoutError:
        proc.kill()
        await proc.wait()


async def test_harness_reads_original_daemon_receipt_after_restart(tmp_path, daemon_socket):
    daemon = await _start_daemon(tmp_path, daemon_socket)
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "rosclaw.entrypoint", "mcp", "serve", "--tool-profile", "harness"],
        env={**_server_env(tmp_path), "ROSCLAW_DAEMON_SOCKET": str(daemon_socket)},
    )
    action_id = "harness-restart-receipt-fixture"
    async with (
        asyncio.timeout(25),
        stdio_client(params) as (read, write),
        ClientSession(read, write) as session,
    ):
        try:
            await session.initialize()
            resources = await session.list_resources()
            assert str(resources.resources[0].uri) == "rosclaw://daemon/status"
            status = await session.call_tool("get_runtime_status", {})
            assert status.is_error is False
            reported = status.structured_content["data"]
            assert reported["running"] is True and reported["supervision_state"] == "DISARMED"
            assert reported["privilege_separated"] is False
            assert reported["ledger"]["integrity_verified"] is True
            assert reported["hardware_actions_executed"] == 0
            assert reported["usable_for_real_execution"] is False
            assert "key_path" not in str(reported)
            read = await session.read_resource(resources.resources[0].uri)
            assert json.loads(read.contents[0].text)["data"] == reported
            result = await session.call_tool(
                "request_action",
                {
                    "body_id": "sim_ur5e",
                    "body_snapshot_hash": "fixture-body-digest",
                    "capability_id": "fixture.missing_executor",
                    "arguments": {},
                    "action_id": action_id,
                    "wait_timeout_sec": 5.0,
                },
            )
            receipt = _envelope(
                result.content[0].text, tool_name="request_action", expected_ok=True
            )["data"]["receipt"]
            assert receipt["final_state"] == "FAILED"
            action_ref = result.structured_content["data"]["action_ref"]
            await _terminate_process(daemon)
            daemon = await _start_daemon(tmp_path, daemon_socket)

            after = await session.read_resource(resources.resources[0].uri)
            assert json.loads(after.contents[0].text)["data"]["daemon_instance_id"] != reported["daemon_instance_id"]
            result = await session.call_tool("get_execution_receipt", {"run_reference": action_id})
            retrieved = _envelope(
                result.content[0].text, tool_name="get_execution_receipt", expected_ok=True
            )["data"]
            assert retrieved["receipt"] == receipt
            assert retrieved["action_ref"] == action_ref
            for tool in ("get_execution_receipt", "explain_execution", "get_action_status"):
                key = "action_id" if tool == "get_action_status" else "run_reference"
                mismatch = await session.call_tool(
                    tool, {key: action_id, "expected_action_ref": "ref_" + "0" * 32}
                )
                assert mismatch.is_error
                assert mismatch.structured_content["error"]["code"] == "ACTION_REF_MISMATCH"
                assert mismatch.structured_content["error"]["details"]["retryable"] is False
                assert "EXECUTOR_UNAVAILABLE" not in mismatch.content[0].text
                assert action_ref not in mismatch.content[0].text
            assert retrieved["receipt_owner"] == "rosclawd"
            assert retrieved["dispatch_acceptance"] == "UNKNOWN"
            digest = retrieved["receipt_fact_sha256"]
            assert len(digest) == 64
            for tool in ("get_execution_receipt", "explain_execution"):
                for expected in (digest, "0" * 64):
                    checked = await session.call_tool(
                        tool,
                        {
                            "run_reference": action_id,
                            "expected_fact_sha256": expected,
                            "expected_action_ref": action_ref,
                        },
                    )
                    if expected == digest:
                        assert not checked.is_error
                        assert checked.structured_content["data"]["receipt_fact_sha256"] == digest
                    else:
                        assert checked.is_error
                        assert checked.structured_content["error"]["code"] == "RECEIPT_FACT_MISMATCH"
                        assert "EXECUTOR_UNAVAILABLE" not in checked.content[0].text
            result = await session.call_tool("explain_execution", {"run_reference": action_id})
            explanation = _envelope(
                result.content[0].text, tool_name="explain_execution", expected_ok=True
            )["data"]["explanation"]
            assert explanation["run_id"] == action_id
            assert explanation["execution"]["final_state"] == "FAILED"
            assert explanation["verification"]["task_verified"] is False
            assert explanation["errors"][0]["code"] == "EXECUTOR_UNAVAILABLE"
            missing = await session.call_tool(
                "get_execution_receipt", {"run_reference": "missing-action"}
            )
            assert json.loads(missing.content[0].text)["error"]["code"] == "ACTION_NOT_FOUND"
            history = await session.call_tool(
                "get_execution_receipt",
                {"run_reference": "missing-action", "expected_fact_sha256": digest},
            )
            error = json.loads(history.content[0].text)["error"]
            assert error["code"] == "ACTION_NOT_FOUND"
            assert error["details"]["retryable"] is False
            assert "query_memory" in error["message"] and "get_action_status" in error["message"]
            assert "EXECUTOR_UNAVAILABLE" not in history.content[0].text
        finally:
            await _terminate_process(daemon)


def _envelope(text: str, *, tool_name: str, expected_ok: bool) -> dict[str, Any]:
    payload = json.loads(text)
    assert payload["ok"] is expected_ok, {"tool": tool_name, "payload": payload}
    assert payload["schema_version"] == "rosclaw.mcp.v1"
    assert "trace_id" in payload
    assert "timestamp" in payload
    if expected_ok:
        assert "data" in payload
    elif tool_name == "emergency_stop":
        assert payload["error"]["code"] == "STOP_UNVERIFIED"
        assert payload["data"]["physical_stop_observed"] is False
        assert payload["data"]["stopped"] is False
        assert payload["usable_for_real_execution"] is False
    else:
        assert payload["trust_level"] == "UNAVAILABLE"
        assert payload["usable_for_real_execution"] is False
        assert "error" in payload
    return payload


P0_TOOL_CALLS: list[tuple[str, dict[str, Any]]] = [
    ("get_robot_state", {}),
    ("list_skills", {"skill_type": None}),
    ("query_memory", {"instruction": "pick cup", "limit": 3}),
    ("practice_query", {"limit": 5}),
    (
        "validate_trajectory",
        {"trajectory": [[0.0] * 6, [0.1] * 6], "safety_level": "MODERATE"},
    ),
    ("sandbox_run", {"joint_positions": [0.1] * 6}),
    ("emergency_stop", {"reason": "e2e test halt"}),
    ("get_body_profile", {}),
    ("get_body_state", {"include_runtime": True}),
    ("list_body_capabilities", {"status": "all"}),
    ("query_body", {"question": "What robot body is this?"}),
    ("validate_body_action", {"action": "walk forward", "capability_id": "walk", "risk": "medium"}),
    ("get_calibration_status", {"component": "head_rgb_camera"}),
    ("get_product_status", {}),
    ("list_product_demos", {}),
    ("resolve_capability", {"intent": "install ROS2"}),
    # MuJoCo Simulation Harness（PR-MH6）：capabilities/load 在 e2e
    # 工作区真实成功；其余引用不存在的 ref，fail closed 出诚实错误信封。
    ("sim_get_capabilities", {}),
    ("sim_load_model", {"asset_ref": "arm.xml"}),
    ("sim_inspect_model", {"model_ref": "simmdl_0000000000000000"}),
    (
        "sim_patch_model",
        {
            "model_ref": "simmdl_0000000000000000",
            "patches": [
                {
                    "op": "set",
                    "target": {"type": "joint", "name": "j1"},
                    "field": "damping",
                    "value": 1.0,
                }
            ],
        },
    ),
    ("sim_snapshot", {"model_ref": "simmdl_0000000000000000"}),
    (
        "sim_observe",
        {
            "model_ref": "simmdl_0000000000000000",
            "state_ref": "simsta_0000000000000000",
            "channels": ["joint_positions"],
        },
    ),
    (
        "sim_rollout",
        {"model_ref": "simmdl_0000000000000000", "controller": {"hold": True}, "steps": 10},
    ),
    ("sim_audit", {"model_ref": "simmdl_0000000000000000"}),
    ("sim_compare", {"receipt_refs": ["simexp_0000000000000000", "simexp_1111111111111111"]}),
    ("sim_render", {"trace_ref": "simtrc_0000000000000000", "width": 160, "height": 120}),
    (
        "sim_branch_experiment",
        {
            "model_ref": "simmdl_0000000000000000",
            "branches": [{"name": "b0", "patches": []}],
            "controller": {"hold": True},
            "steps": 10,
        },
    ),
    (
        "sim_compile_world",
        # 非法 worldspec → fail closed（空 worldspec 仅 schema_version 合法，
        # 不能用作反例——实测空世界可编译）。
        {"worldspec": {"schema_version": "rosclaw.sim.worldspec.v0"}, "name": "e2e"},
    ),
    (
        "sim_interact",
        {
            "model_ref": "simmdl_0000000000000000",
            "state_ref": "simsta_0000000000000000",
            "interaction": {"executor": "joint_target", "target": {"type": "joint", "name": "j1"}},
            "payload": {"target": 0.1},
        },
    ),
]

EXPECTED_TOOLS = set(P0_AGENT_MCP_TOOLS)
EXPECTED_ERROR_TOOLS = {
    "emergency_stop",
    "get_robot_state",
    "sim_inspect_model",
    "sim_patch_model",
    "sim_snapshot",
    "sim_observe",
    "sim_rollout",
    "sim_audit",
    "sim_compare",
    "sim_render",
    "sim_branch_experiment",
    "sim_compile_world",
    "sim_interact",
}


def _prepare_server_workspace(tmp_path: Path) -> tuple[Path, Path]:
    """Create deterministic project and body state for the subprocess server."""
    project_root = tmp_path / "project"
    rosclaw_home = tmp_path / "rosclaw-home"
    project_root.mkdir()
    BodyInstanceService(workspace=rosclaw_home).create_or_init(
        robot="ur5e",
        name="sim_ur5e",
        mode="single",
    )
    # PR-MH6：SimulationRuntime 默认任务根在 $ROSCLAW_HOME/sim_tasks/agent，
    # 放一个最小 MJCF 供 sim_load_model 在 e2e 中真实加载。
    sim_task_root = rosclaw_home / "sim_tasks" / "agent"
    sim_task_root.mkdir(parents=True)
    (sim_task_root / "arm.xml").write_text(
        """<mujoco model="tiny">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom name="g" type="capsule" size="0.05 0.2" mass="1.0"/>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    return project_root, rosclaw_home


async def _exercise_p0_tools(session: ClientSession, daemon_socket: Path) -> None:
    """Call every advertised P0 tool, including the receipt-dependent workflow."""
    called: set[str] = set()
    for tool_name, arguments in P0_TOOL_CALLS:
        result = await session.call_tool(tool_name, arguments=arguments)
        assert len(result.content) == 1
        _envelope(
            result.content[0].text,
            tool_name=tool_name,
            expected_ok=tool_name not in EXPECTED_ERROR_TOOLS,
        )
        called.add(tool_name)

    runtime_result = await session.call_tool("get_runtime_status", arguments={})
    runtime_payload = _envelope(
        runtime_result.content[0].text,
        tool_name="get_runtime_status",
        expected_ok=True,
    )
    assert runtime_payload["data"]["southbound_owner"] == "rosclawd"
    called.add("get_runtime_status")

    action_result = await session.call_tool(
        "request_action",
        arguments={
            "capability_id": "robot.move_joints",
            "arguments": {"joint_positions": [0.0] * 6},
            "execution_mode": "REAL",
            "body_snapshot_hash": "sha256:e2e-body",
            "body_id": "sim_ur5e",
            "action_id": "action-mcp-e2e-forged",
            "required_evidence": "DRIVER_CONFIRMED",
            "wait_timeout_sec": 5.0,
        },
    )
    action_payload = _envelope(
        action_result.content[0].text,
        tool_name="request_action",
        expected_ok=False,
    )
    assert action_payload["error"]["code"] == "INTERACTION_REQUIRED"

    claim = {
        "schema_version": "rosclaw.preflight-verification.v1",
        "property_id": "kinematics.reach",
        "evidence_kind": "PHYSICS_ROLLOUT",
        "backend_id": "independent-checker",
        "backend_version": "1.0",
        "toolchain_digest": "1" * 64,
        "assumption_digest": "2" * 64,
        "world_digest": "3" * 64,
        "subject_digest": "4" * 64,
        "request_digest": "5" * 64,
        "result_digest": "6" * 64,
        "issued_at": 1,
        "expires_at": 2,
        "verdict": "PASS",
    }
    attachment = {"claim": claim, "signature": "7" * 128}
    guarded_result = await session.call_tool(
        "request_guarded_action",
        arguments={
            "capability_id": "robot.move_joints",
            "arguments": {"joint_positions": [0.0] * 6},
            "body_snapshot_hash": "sha256:e2e-body",
            "body_id": "sim_ur5e",
            "action_id": "action-mcp-e2e-guarded",
            "deadline_at": "2030-01-02T03:04:05Z",
            "title": "Move simulated robot",
            "summary": "Request one exact joint target.",
            "physical_effects": ["The configured body may move."],
            "wait_timeout_sec": 0.0,
            "verification_evidence": [attachment],
        },
    )
    guarded_payload = _envelope(
        guarded_result.content[0].text,
        tool_name="request_guarded_action",
        expected_ok=True,
    )
    assert guarded_payload["data"]["decision"] == "APPROVAL_PENDING"
    assert "permit" not in str(guarded_payload).lower()
    called.add("request_guarded_action")

    proposal = guarded_payload["data"]["proposal"]
    expected = ActionEnvelope.from_dict(
        {
            "action_id": "action-mcp-e2e-guarded",
            "actor_id": "expected",
            "agent_framework": "expected",
            "session_id": "expected",
            "body_id": "sim_ur5e",
            "body_snapshot_hash": "sha256:e2e-body",
            "capability_id": "robot.move_joints",
            "arguments": {"joint_positions": [0.0] * 6},
            "execution_mode": "REAL",
            "deadline_at": "2030-01-02T03:04:05Z",
            "verification_evidence": [attachment],
        }
    )
    request_id = proposal["request_id"]
    daemon = DaemonClient(socket_path=daemon_socket)
    stored = await asyncio.to_thread(daemon.get_operator_proposal, request_id)
    assert stored["proposal"]["action_intent_hash"] == action_intent_hash(expected)
    approval_key = {
        "request_id": request_id,
        "expected_daemon_instance_id": proposal["daemon_instance_id"],
    }
    for tool_name in ("get_approval_status", "cancel_approval"):
        conflict = await session.call_tool(
            tool_name, arguments={**approval_key, "expected_daemon_instance_id": "daemon_" + "0" * 32}
        )
        assert conflict.is_error
        assert conflict.structured_content["error"]["code"] == "PROPOSAL_DAEMON_GENERATION_MISMATCH"
        assert proposal["daemon_instance_id"] not in str(conflict.content)
    status_result = await session.call_tool("get_approval_status", arguments=approval_key)
    status_payload = _envelope(
        status_result.content[0].text,
        tool_name="get_approval_status",
        expected_ok=True,
    )
    assert status_payload["data"]["proposal"]["state"] == "CREATED"
    assert "challenge_nonce" not in str(status_payload)
    called.add("get_approval_status")

    cancel_result = await session.call_tool(
        "cancel_approval",
        arguments=approval_key,
    )
    cancel_payload = _envelope(
        cancel_result.content[0].text,
        tool_name="cancel_approval",
        expected_ok=True,
    )
    assert cancel_payload["data"]["proposal"]["state"] == "CANCELLED"
    assert cancel_payload["data"]["command_dispatched"] is False
    called.add("cancel_approval")

    shadow_result = await session.call_tool(
        "request_action",
        arguments={
            "capability_id": "robot.move_joints",
            "arguments": {"joint_positions": [0.0] * 6},
            "execution_mode": "SHADOW",
            "body_snapshot_hash": "sha256:e2e-body",
            "body_id": "sim_ur5e",
            "action_id": "action-mcp-e2e-shadow",
            "required_evidence": "DRIVER_CONFIRMED",
            "wait_timeout_sec": 5.0,
        },
    )
    shadow_payload = _envelope(
        shadow_result.content[0].text,
        tool_name="request_action",
        expected_ok=True,
    )
    action_data = shadow_payload["data"]
    assert action_data["receipt"]["execution_mode"] == "SHADOW"
    action_id = action_data["action_id"]
    called.add("request_action")

    for tool_name in ("get_action_status", "cancel_action"):
        result = await session.call_tool(
            tool_name, arguments={"action_id": action_id, "expected_action_ref": action_data["action_ref"]}
        )
        payload = _envelope(
            result.content[0].text,
            tool_name=tool_name,
            expected_ok=True,
        )
        assert payload["data"]["state"] == "FINISHED"
        called.add(tool_name)

    demo_result = await session.call_tool(
        "run_product_demo",
        arguments={"demo_id": "ur5e-reach"},
    )
    demo_payload = _envelope(
        demo_result.content[0].text,
        tool_name="run_product_demo",
        expected_ok=True,
    )
    run_id = demo_payload["data"]["receipt"]["action_id"]
    called.add("run_product_demo")

    for tool_name in ("get_execution_receipt", "explain_execution"):
        result = await session.call_tool(
            tool_name,
            arguments={"run_reference": run_id},
        )
        _envelope(result.content[0].text, tool_name=tool_name, expected_ok=True)
        called.add(tool_name)

    assert called == EXPECTED_TOOLS


@pytest.mark.asyncio
async def test_stdio_smoke(tmp_path: Path, daemon_socket: Path) -> None:
    """Discover and exercise every P0 tool through the stdio transport."""
    project_root, rosclaw_home = _prepare_server_workspace(tmp_path)
    daemon_proc = await _start_daemon(rosclaw_home, daemon_socket)
    try:
        params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "rosclaw.mcp.server",
                "--transport",
                "stdio",
                "--tool-profile",
                "compat",
                "--log-level",
                "WARNING",
                "--project-root",
                str(project_root),
                "--robot-id",
                "sim_ur5e",
            ],
            env={**_server_env(rosclaw_home), "ROSCLAW_DAEMON_SOCKET": str(daemon_socket)},
        )

        async with (
            stdio_client(params) as (read, write),
            ClientSession(read, write) as session,
        ):
            hello = await session.initialize()
            assert hello.server_info.version == rosclaw.__version__
            instructions = hello.instructions
            assert instructions and "rosclaw://" not in instructions
            tools = await session.list_tools()
            discovered = {t.name for t in tools.tools}
            assert discovered == EXPECTED_TOOLS
            assert (await session.list_resource_templates()).resource_templates == []

            await _exercise_p0_tools(session, daemon_socket)
    finally:
        await _terminate_process(daemon_proc)


@pytest.mark.parametrize("transport", ["http", "sse"])
async def test_network_transports_expose_only_public_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transport: str
) -> None:
    """HTTP/SSE cannot assume the daemon identity of the server process."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost,::1")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost,::1")
    monkeypatch.setenv("ROSCLAW_ROS_EXPERT", "1")
    host = "127.0.0.1"
    port = _find_free_port(host)
    proc = await _start_server(
        "--transport", transport, "--host", host, "--port", str(port),
        "--tool-profile", "compat", "--project-root", str(tmp_path),
        rosclaw_home=tmp_path,
    )
    try:
        await _wait_for_port(host, port)
        url = f"http://{host}:{port}"
        connection = (
            streamable_http_client(f"{url}/mcp")
            if transport == "http" else sse_client(f"{url}/sse")
        )
        async with connection as streams, ClientSession(streams[0], streams[1]) as session:
            hello = await session.initialize()
            assert hello.server_info.version == rosclaw.__version__
            instructions = hello.instructions
            assert instructions and "rosclaw://" not in instructions
            assert "request_guarded_action" not in instructions
            discovered = await session.list_tools()
            assert {tool.name for tool in discovered.tools} == {"get_product_status", "list_product_demos"}
            assert (await session.list_resources()).resources == []
            assert (await session.list_resource_templates()).resource_templates == []
            release = await session.call_tool("get_product_status", {})
            assert release.is_error is False
            assert release.structured_content == json.loads(release.content[0].text)
            for name, arguments in (
                ("get_runtime_status", {}),
                ("request_action", {"capability_id": "move", "arguments": {}}),
                ("request_guarded_action", {"capability_id": "move", "arguments": {}}),
                ("emergency_stop", {"reason": "network fixture"}),
                ("get_execution_receipt", {"run_reference": "latest"}),
                ("get_approval_status", {"request_id": "approval-network-fixture"}),
                ("query_memory", {"query": {"body_id": "other-body"}}),
            ):
                result = await session.call_tool(name, arguments)
                assert result.is_error is True
    finally:
        await _terminate_process(proc)


def _find_free_port(host: str = "127.0.0.1") -> int:
    """Ask the kernel for an ephemeral TCP port on ``host``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


@pytest.mark.parametrize("reason", ["DAEMON_UNAVAILABLE", "SOCKET_PATH_TOO_LONG"])
async def test_unavailable_daemon_returns_same_public_reason_via_resource_and_tool(tmp_path, reason):
    # Control the length independently of pytest's configurable base directory.
    with TemporaryDirectory(dir="/tmp") as parent:
        name = "daemon.sock" if reason == "DAEMON_UNAVAILABLE" else "x" * 104
        await _assert_daemon_failure(tmp_path, Path(parent) / "private-workspace" / name, reason)


async def _assert_daemon_failure(tmp_path, socket_path, reason):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "rosclaw.entrypoint", "mcp", "serve"],
        env={**_server_env(tmp_path), "ROSCLAW_DAEMON_SOCKET": str(socket_path)},
    )
    async with (
        asyncio.timeout(20),
        stdio_client(params) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        tool = await session.call_tool("get_runtime_status", {})
        status = await session.read_resource((await session.list_resources()).resources[0].uri)
        assert tool.is_error and tool.structured_content == json.loads(tool.content[0].text)
        resource = json.loads(status.contents[0].text)
        assert resource["error"] == tool.structured_content["error"]
        assert resource["error"]["code"] == reason
        assert resource["usable_for_real_execution"] is False
        assert "private-workspace" not in json.dumps(resource)
        assert "data" not in resource
