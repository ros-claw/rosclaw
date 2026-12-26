"""Shared CLI for the MCP harness and hardware setup. Load the MCP SDK only when serving."""

from __future__ import annotations

import argparse
import os


def configure_mcp_parser(parser: argparse.ArgumentParser) -> None:
    from rosclaw.mcp.onboarding.cli import add_mcp_subparser

    commands = parser.add_subparsers(dest="mcp_command")
    configure_serve_parser(commands.add_parser("serve", help="Start the MCP server"))
    add_mcp_subparser(commands)


def dispatch_mcp_argv(argv: list[str]) -> int:
    if argv[1:2] == ["serve"]:
        return serve_main(argv[2:])
    from rosclaw.mcp.onboarding.cli import dispatch_mcp_command

    parser = argparse.ArgumentParser(prog="rosclaw mcp")
    configure_mcp_parser(parser)
    args = parser.parse_args(argv[1:])
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return dispatch_mcp_command(args)


def serve_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rosclaw mcp serve",
        description="ROSClaw robot harness over stdio. HTTP and SSE expose public metadata.",
    )
    configure_serve_parser(parser)
    return _run_serve(parser.parse_args(argv))


def configure_serve_parser(parser: argparse.ArgumentParser) -> None:
    parser.set_defaults(func=_run_serve)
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
        default=os.environ.get("ROSCLAW_MCP_PORT", "9090"),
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
        "--project-root",
        default=os.environ.get("ROSCLAW_PROJECT_ROOT", "."),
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
    parser.add_argument(
        "--tool-profile", choices=("compat", "harness", "observe"), default="harness"
    )


def _run_serve(args: argparse.Namespace) -> int:
    from rosclaw.mcp.server import serve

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
        return 130
    return 0
