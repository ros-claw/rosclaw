"""Command handler for `rosclaw agent doctor`."""

from __future__ import annotations

import argparse
import os
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rosclaw.agent.detectors import build_project_profile
from rosclaw.agent.harness_readiness import inspect_codex_project_trust
from rosclaw.agent.install import AGENT_TARGETS
from rosclaw.agent.validate import agent_target_paths, validate_project


def _check_server_reachable(profile: dict[str, Any]) -> tuple[bool | None, str]:
    """Check HTTP health only. Never execute a project command in doctor."""
    if profile["type"] == "stdio":
        return None, "stdio requires a client handshake"

    url = profile["url"]
    if url.startswith("${ROSCLAW_MCP_URL:-") and url.endswith("}"):
        url = os.environ.get("ROSCLAW_MCP_URL") or url[len("${ROSCLAW_MCP_URL:-") : -1]
    try:
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
        ):
            return False, "invalid MCP URL"
        connection = HTTPSConnection if parsed.scheme == "https" else HTTPConnection
        client = connection(parsed.hostname, parsed.port, timeout=2.0)
        try:
            client.request("GET", "/health")
            status = client.getresponse().status
            return status == 200, f"HTTP {status} from /health"
        finally:
            client.close()
    except (OSError, ValueError, HTTPException) as exc:
        return False, f"health check failed ({type(exc).__name__})"


def cmd_agent_doctor_claude_code(args: argparse.Namespace) -> int:
    """Implementation of `rosclaw agent doctor`."""
    project_root = Path(args.project_root) if args.project_root else None
    profile = build_project_profile(project_root=project_root)
    target = getattr(args, "agent", "claude-code")

    generated_paths = agent_target_paths(profile.project_root, target)

    validation = validate_project(
        profile.project_root,
        generated_paths,
        target=target,
        skip_secrets=args.skip_secrets,
    )

    print(f"Agent target: {target}")
    print(f"Project root: {profile.project_root}")
    print(f"Robot ID: {profile.robot_id or '(none detected)'}")
    print()

    if validation.ok:
        print("Onboarding files: OK")
    else:
        print("Onboarding files: FAILED")
        for err in validation.errors:
            print(f"  - {err}")

    if validation.warnings:
        print("Warnings:")
        for warn in validation.warnings:
            print(f"  - {warn}")

    if validation.tools:
        print(f"Expected tools: {len(validation.tools)}")

    harness_ok = True
    if target == "codex":
        trust = inspect_codex_project_trust(profile.project_root)
        print(f"Codex project trust: {'yes' if trust.trusted else 'no'} ({trust.detail})")
        if not trust.trusted:
            print(
                "  - Reopen this exact repository in Codex and accept workspace "
                "trust; project MCP config is ignored until then."
            )
            harness_ok = False

    if not validation.ok or not harness_ok:
        print("MCP server reachable: not checked (resolve onboarding errors first)")
        return 1
    print(f"MCP transport: {validation.server['type']}")
    reachable, message = _check_server_reachable(validation.server)
    if reachable is None:
        print(f"MCP server reachable: not checked ({message})")
        print(
            f"  - To verify stdio, run rosclaw agent test {target} --quick --mcp-probe in this project."
        )
        return 0
    print(f"MCP HTTP health: {'OK' if reachable else 'FAILED'} ({message})")
    return 0 if reachable else 1


def add_doctor_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "doctor",
        help="Diagnose ROSClaw agent onboarding configuration.",
    )
    parser.add_argument("agent", choices=AGENT_TARGETS, help="Agent target.")
    parser.add_argument("--project-root", type=str, default=None, help="Project root path.")
    parser.add_argument(
        "--skip-secrets",
        action="store_true",
        help="Skip the heuristic secrets scan.",
    )
    parser.set_defaults(func=cmd_agent_doctor_claude_code)


__all__ = ["cmd_agent_doctor_claude_code", "add_doctor_parser"]
