"""ROSClaw harness over local stdio, with public metadata over HTTP and SSE."""

from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from anyio import CancelScope
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, InputRequiredResult, TextContent, Tool, ToolAnnotations

from rosclaw import __version__
from rosclaw.agent.tool_catalog import (
    MCP_TOOL_SAFETY_LEVELS,
    OBSERVATION_TOOL_NAMES,
    READINESS_GUIDE,
    ROBOT_SKILL_URI,
)
from rosclaw.mcp.schemas.common import SCHEMA_VERSION, make_error

logger = logging.getLogger("rosclaw.mcp.server")


def _discovery_schema(schema: dict[str, Any], name: str) -> dict[str, Any]:
    """Omit generated labels in named schemas. Keep all input fields, including title."""
    result = schema.copy()
    if schema.get("title") in (name + "Arguments", name, name.replace("_", " ").title()):
        result.pop("title")
    for group in ("properties", "$defs"):
        if group in schema:
            result[group] = {
                key: _discovery_schema(value, key) if isinstance(value, dict) else value
                for key, value in schema[group].items()
            }
    for group in ("anyOf", "oneOf", "allOf", "prefixItems"):
        items = schema.get(group)
        if isinstance(items, list):
            result[group] = [
                _discovery_schema(item, name) if isinstance(item, dict) else item for item in items
            ]
    for group in ("items", "additionalProperties", "not"):
        value = schema.get(group)
        if isinstance(value, dict):
            result[group] = _discovery_schema(value, name)
    return result


class _RosclawMCP(MCPServer):
    compact_discovery = False

    async def run_stdio_async(self) -> None:
        from rosclaw.mcp.stdio import serve_host

        await serve_host(self._lowlevel_server, super().run_stdio_async)

    async def list_tools(self) -> list[Tool]:
        tools = await super().list_tools()
        if self.compact_discovery:
            for tool in tools:
                tool.input_schema = _discovery_schema(tool.input_schema, tool.name)
        return tools

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context[Any, Any] | None = None
    ) -> CallToolResult | InputRequiredResult:
        result = await super().call_tool(name, arguments, context)
        # Keep SDK errors and multi-round input requests intact. Older clients
        # read the text envelope, newer clients can consume structuredContent.
        if not isinstance(result, CallToolResult) or result.is_error or len(result.content) != 1:
            return result
        text = result.content[0]
        if isinstance(text, TextContent):
            try:
                envelope = json.loads(text.text)
            except ValueError:
                return result
            if isinstance(envelope, dict) and envelope.get("schema_version") == SCHEMA_VERSION:
                result.structured_content = envelope
                result.is_error = envelope.get("ok") is False
        return result


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )


def _profile_name(profile: Any) -> str:
    """Derive a short runtime profile name for the response envelope."""
    if profile.profile_path is not None:
        return profile.profile_path.stem
    return "default"


def _tool_hints(tool_name: str) -> tuple[ToolAnnotations, dict[str, Any]]:
    level = MCP_TOOL_SAFETY_LEVELS.get(tool_name, "UNKNOWN")
    read_only = level == "S0_READ_ONLY"
    physical_execution = tool_name in {"request_guarded_action", "emergency_stop"}
    return (
        ToolAnnotations(
            read_only_hint=read_only,
            destructive_hint=physical_execution,
            idempotent_hint=read_only or tool_name == "emergency_stop",
            open_world_hint=False,
        ),
        {
            "physicalExecution": physical_execution,
            "operatorConfirmation": "internal" if tool_name == "request_guarded_action" else None,
        },
    )


def build_server(
    *,
    transport: str,
    host: str,
    port: int,
    robot_id: str | None,
    profile: str | None,
    project_root: str | None,
    log_level: str,
    fixture_mode: bool = False,
    tool_profile: str = "harness",
) -> _RosclawMCP:
    """Build one transport with its own supervision and audit context."""
    _setup_logging(log_level)
    if tool_profile not in {"compat", "harness", "observe"}:
        raise ValueError(f"Unknown MCP tool profile {tool_profile!r}")
    if transport not in {"stdio", "http", "sse"}:
        raise ValueError(f"Unknown MCP transport {transport!r}")

    from rosclaw.mcp.tools import HARNESS_TOOLS, P0_TOOLS, PUBLIC_TOOLS, ToolSession, tool_session

    client = None
    session = ToolSession(agent_client="public")
    tools = PUBLIC_TOOLS
    instructions = "Public ROSClaw release and demo metadata. Robot access uses local stdio."
    if transport == "stdio":
        from rosclaw.agent.detectors import build_project_profile
        from rosclaw.mcp.adapters.runtime_client import RuntimeClient

        if tool_profile == "observe":
            tools = tuple(tool for tool in HARNESS_TOOLS if tool.__name__ in OBSERVATION_TOOL_NAMES)
            instructions = (
                "Read-only telemetry. Report the daemon mode, source, source time and age. "
                "For a diagnostic scan report measured returns only. Pose, clearance, motion "
                "readiness and physical stop are unknown. No action or stop channel is connected. "
                "For a scan or distance question use get_robot_state once. "
                "For a single capability use describe_capability. For discovery use list_body_capabilities. "
                "For daemon health use get_runtime_status. Do not add unrelated checks."
            )
        else:
            tools = HARNESS_TOOLS if tool_profile == "harness" else tuple(P0_TOOLS)
            guidance = (
                f"{READINESS_GUIDE}\nFor action requests, check"
                if tool_profile == "harness"
                else "Check"
            )
            instructions = (
                f"{guidance} get_runtime_status for daemon readiness, then get_robot_state and "
                "list_body_capabilities for the robot. Use request_guarded_action "
                "for REAL requests. Keep the original action or approval ID and read its outcome."
            )
        root = Path(project_root) if project_root else Path.cwd()
        project_profile = build_project_profile(project_root=root, profile=profile, robot=robot_id)
        client = RuntimeClient(
            project_root=root,
            robot_id=robot_id or project_profile.robot_id,
            runtime_profile=project_profile.runtime_profile,
            fixture_mode=fixture_mode,
            supervise_actions=tool_profile != "observe",
            tool_profile="harness" if tool_profile == "observe" else tool_profile,
        )
        session = ToolSession(
            client=client,
            project_root=str(root),
            runtime_profile=_profile_name(project_profile),
            agent_client=os.environ.get("ROSCLAW_AGENT_CLIENT", "claude-code"),
        )

    @asynccontextmanager
    async def lifespan(_server: MCPServer):
        try:
            yield session
        finally:
            if client is not None:
                with CancelScope(shield=True):
                    await client.aclose()

    async def bind_session(ctx: ServerRequestContext[Any], call_next: CallNext) -> HandlerResult:
        # The SDK may dispatch in a different task from lifespan. Bind both
        # tools and resources to this transport, including public-only sessions.
        token = tool_session.set(ctx.lifespan_context)
        try:
            return await call_next(ctx)
        finally:
            tool_session.reset(token)

    mcp = _RosclawMCP(
        "rosclaw",
        instructions=instructions,
        lifespan=lifespan,
        middleware=[bind_session],
        # This catalog is fixed at startup and resources are read on demand.
        # Advertising a change stream would leave hosts listening for events
        # ROSClaw never publishes and a pending request at stdio shutdown.
        subscriptions=False,
        version=__version__,
        log_level=log_level.upper(),  # type: ignore[arg-type]
    )
    mcp.compact_discovery = client is not None and tool_profile != "compat"

    if client is not None and tool_profile == "harness":
        local = {tool.__name__: tool for tool in tools}

        @mcp.resource("rosclaw://daemon/status", mime_type="application/json")
        async def daemon_status() -> str:
            """Read once for daemon readiness.

            Report daemon_instance_id, supervision_state
            and every daemon_blocker_values key and value verbatim. On error report
            error.code and unknown state. This read grants no action authority.
            """
            return await local["get_runtime_status"]()

        @mcp.resource(ROBOT_SKILL_URI, mime_type="text/markdown")
        def robot_skill() -> str:
            """Read the installed ROSClaw robot skill without shell or filesystem access."""
            from rosclaw.agent.plugins import PLUGIN_SOURCE

            return (PLUGIN_SOURCE / "skills/rosclaw-robot/SKILL.md").read_text(encoding="utf-8")

        @mcp.resource(
            "rosclaw://history/{body_id}/{domain}/{final_state}", mime_type="application/json"
        )
        async def history(body_id: str, domain: str, final_state: str) -> str:
            """Newest indexed match with digest-verified historical receipt only.

            Report receipt.action_id, final_state and errors[].code
            or quote error.code on failure. Present readiness and permissions are unknown.
            """
            # Only ASCII enum spellings are case-insensitive at the URI boundary.
            # Body identity and typed tool inputs retain their exact semantics.
            if domain.isascii() and final_state.isascii():
                domain, final_state = domain.upper(), final_state.upper()
            # Use both audited harness tools. Never fall back to an unbound or latest receipt.
            discovery = await local["query_memory"](
                query={
                    "body_id": body_id,
                    "allowed_domains": [domain],
                    "episode_search": {"final_state": final_state},
                    "top_k": 1,
                }
            )
            memory = json.loads(discovery)
            if not memory["ok"]:
                return discovery
            data = memory["data"]
            hits = data.get("hits")
            ref = hits[0].get("get_execution_receipt", {}) if hits else {}
            if not ref.get("expected_fact_sha256") or not ref.get("run_reference"):
                return json.dumps(
                    make_error(
                        "RECEIPT_FACT_UNAVAILABLE",
                        "No receipt was retrieved. The action ID, outcome and cause are unknown. "
                        "This search provides no evidence about current readiness.",
                        trace_id=memory["trace_id"],
                        runtime_profile=memory["runtime_profile"],
                        details={
                            "status": data.get("status"),
                            "omissions": data.get("omissions", {}),
                            "usable_for_real_execution": False,
                        },
                    )
                )
            receipt = await local["get_execution_receipt"](
                run_reference=ref["run_reference"], expected_fact_sha256=ref["expected_fact_sha256"]
            )
            verified = json.loads(receipt)
            if not verified["ok"]:
                return receipt
            data.update(
                receipt=verified["data"]["receipt"],
                receipt_fact_sha256=verified["data"]["receipt_fact_sha256"],
                receipt_trace_id=verified["trace_id"],
                current_readiness="UNKNOWN",
                current_authorization="UNKNOWN",
            )
            return json.dumps(memory, ensure_ascii=False)

    for tool_func in tools:
        annotations, meta = _tool_hints(tool_func.__name__)
        mcp.add_tool(tool_func, annotations=annotations, meta=meta, structured_output=False)

    ros_expert = os.environ.get("ROSCLAW_ROS_EXPERT", "").lower() in {"1", "true", "yes", "on"}
    if client is not None and tool_profile == "compat" and ros_expert:
        from rosclaw.connectors.ros.mcp.tools import register_ros_expert_tools

        register_ros_expert_tools(mcp)

    return mcp


def serve(
    *,
    transport: str,
    host: str,
    port: int,
    robot_id: str | None,
    profile: str | None,
    project_root: str | None,
    log_level: str,
    fixture_mode: bool = False,
    tool_profile: str = "harness",
) -> None:
    mcp = build_server(
        transport=transport,
        host=host,
        port=port,
        robot_id=robot_id,
        profile=profile,
        project_root=project_root,
        log_level=log_level,
        fixture_mode=fixture_mode,
        tool_profile=tool_profile,
    )
    logger.info("Starting ROSClaw MCP server (%s:%s via %s)", host, port, transport)
    if transport == "stdio":
        mcp.run()
    elif transport == "sse":
        mcp.run(transport="sse", host=host, port=port)
    else:
        mcp.run(transport="streamable-http", host=host, port=port)


def main(argv: list[str] | None = None) -> int:
    from rosclaw.mcp.cli import serve_main

    return serve_main(argv)


if __name__ == "__main__":
    sys.exit(main())
