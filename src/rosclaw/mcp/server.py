"""P0 ROSClaw MCP server.

Exposes the P0 safety-gated tool surface:
  S0 read-only/body-context: robot state, skills, memory, practice, body context
  S1 simulation-only       : sandbox_run, official product demos
  S2 validated-plan        : validate_trajectory
  S3 guarded action        : rosclawd request, status, and cancellation
  S4 emergency             : emergency_stop

Supports stdio and streamable-http transports.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from rosclaw.agent.detectors import build_project_profile
from rosclaw.agent.tool_catalog import (
    HARNESS_ACTION_TOOLS,
    HARNESS_APPROVAL_TOOLS,
    MCP_TOOL_SAFETY_LEVELS,
)
from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.mcp.tools import P0_TOOLS, set_client, set_context

logger = logging.getLogger("rosclaw.mcp.server")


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
    read_only = level.startswith("S0_")
    physical_execution = tool_name in {"request_guarded_action", "emergency_stop"}
    return (
        ToolAnnotations(
            readOnlyHint=read_only,
            destructiveHint=physical_execution,
            idempotentHint=read_only or tool_name == "emergency_stop",
            openWorldHint=False,
        ),
        {
            "physicalExecution": physical_execution,
            "operatorConfirmation": "internal" if tool_name == "request_guarded_action" else None,
        },
    )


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
    tool_profile: str = "compat",
) -> None:
    """Start the P0 MCP server."""
    _setup_logging(log_level)
    if tool_profile not in {"compat", "harness"}:
        raise ValueError(f"Unknown ROSClaw MCP tool profile {tool_profile!r}")

    root = Path(project_root) if project_root else Path.cwd()
    project_profile = build_project_profile(
        project_root=project_root or None, profile=profile, robot=robot_id
    )

    client = RuntimeClient(
        project_root=root,
        robot_id=robot_id or project_profile.robot_id,
        runtime_profile=project_profile.runtime_profile,
        fixture_mode=fixture_mode,
        supervise_shadow=transport == "stdio",
        supervise_real=transport == "stdio",
        require_sync_real=transport != "stdio",
    )
    set_client(client)
    set_context(
        project_root=str(root),
        runtime_profile=_profile_name(project_profile),
        agent_client=os.environ.get("ROSCLAW_AGENT_CLIENT", "claude-code"),
    )

    instructions = (
        "ROSClaw physical-AI control plane. Discover canonical status, run official "
        "simulation demos, inspect receipts, and use bounded rosclawd action tools. "
        "REAL requests use in-context operator confirmation; permits, sessions, and "
        "daemon arming remain internal. No raw ROS, serial, or vendor operation is exposed."
    )
    if tool_profile == "harness":
        instructions = (
            "ROSClaw robot harness. Read robot state and list capabilities before requesting "
            "an action. Use request_guarded_action for exact REAL requests. For a pending "
            "approval, use get_approval_status or cancel_approval. Read the terminal execution "
            "receipt for results and stop evidence."
        )

    @asynccontextmanager
    async def lifespan(_server: FastMCP):
        try:
            yield {}
        finally:
            from anyio import CancelScope

            with CancelScope(shield=True):
                await client.aclose()

    mcp = FastMCP(
        "rosclaw",
        instructions=instructions,
        lifespan=lifespan if transport == "stdio" else None,
        host=host,
        port=port,
        log_level=log_level.upper(),  # type: ignore[arg-type]
    )

    harness_tools = frozenset(HARNESS_ACTION_TOOLS + HARNESS_APPROVAL_TOOLS)
    for tool_func in P0_TOOLS:
        if tool_profile == "harness" and tool_func.__name__ not in harness_tools:
            continue
        annotations, meta = _tool_hints(tool_func.__name__)
        mcp.add_tool(tool_func, annotations=annotations, meta=meta)

    if tool_profile == "compat" and os.environ.get("ROSCLAW_ROS_EXPERT", "").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        from rosclaw.connectors.ros.mcp.tools import register_ros_expert_tools

        register_ros_expert_tools(mcp)

    logger.info("Starting ROSClaw P0 MCP server (%s:%s via %s)", host, port, transport)
    # FastMCP.run accepts "stdio", "sse", or "streamable-http"; map the CLI
    # convenience name "http" to the official streamable HTTP transport.
    mcp_transport = {"http": "streamable-http"}.get(transport, transport)
    mcp.run(transport=mcp_transport)  # type: ignore[arg-type]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rosclaw-mcp-serve",
        description="ROSClaw P0 MCP server",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "http", "sse"],
        default=os.environ.get("ROSCLAW_MCP_TRANSPORT", "stdio"),
        help="MCP transport",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("ROSCLAW_MCP_HOST", "127.0.0.1"),
        help="HTTP/SSE host",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("ROSCLAW_MCP_PORT", "9090")),
        help="HTTP/SSE port",
    )
    parser.add_argument(
        "--robot-id",
        default=os.environ.get("ROSCLAW_ROBOT_ID"),
        help="Robot identifier",
    )
    parser.add_argument(
        "--profile",
        default=os.environ.get("ROSCLAW_PROFILE", "default"),
        help="ROSClaw runtime profile name",
    )
    parser.add_argument(
        "--tool-profile",
        choices=["compat", "harness"],
        default=os.environ.get("ROSCLAW_MCP_TOOL_PROFILE", "compat"),
        help="MCP tool catalog",
    )
    parser.add_argument(
        "--project-root",
        default=os.environ.get("ROSCLAW_PROJECT_ROOT"),
        help="Project root path",
    )
    parser.add_argument(
        "--project",
        default=None,
        dest="project_root",
        help="Alias for --project-root",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default=os.environ.get("ROSCLAW_LOG_LEVEL", "INFO"),
        help="Logging level",
    )
    parser.add_argument(
        "--fixture",
        action="store_true",
        default=os.environ.get("ROSCLAW_MCP_FIXTURE", "").lower() in {"1", "true", "yes", "on"},
        help="Explicitly enable synthetic fixture responses; never valid for real execution",
    )
    args = parser.parse_args(argv)

    try:
        serve(
            transport=args.transport,
            host=args.host,
            port=args.port,
            robot_id=args.robot_id,
            profile=args.profile,
            project_root=args.project_root,
            log_level=args.log_level,
            fixture_mode=args.fixture,
            tool_profile=args.tool_profile,
        )
    except KeyboardInterrupt:
        logger.info("Shutting down on interrupt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
