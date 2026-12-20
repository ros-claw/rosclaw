"""Command handler for `rosclaw agent init claude-code`."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from rosclaw.agent.detectors import ProjectProfile, build_project_profile
from rosclaw.agent.merge import (
    AgentConfigConflictError,
    atomic_write_text,
    backup_file,
    json_merge_with_conflict_detection,
    managed_block_merge,
    project_text,
)
from rosclaw.agent.templates import (
    CODEX_MANAGED_BEGIN,
    CODEX_MANAGED_END,
    MANAGED_BEGIN,
    MANAGED_END,
    render_agents_md,
    render_claude_md,
    render_claude_settings_json,
    render_codex_config_toml,
    render_context_snapshot,
    render_mcp_json,
    render_rosclaw_md,
    render_rosclaw_skill_md,
)
from rosclaw.agent.validate import agent_target_paths, validate_project
from rosclaw.utils.files import parse_json_object


def _is_rosclaw_managed_mcp_config(data: dict[str, Any]) -> bool:
    metadata = data.get("rosclaw")
    if isinstance(metadata, dict):
        schema_version = str(metadata.get("schema_version", ""))
        if schema_version.startswith("rosclaw.agent.context."):
            return True

    servers = data.get("mcpServers")
    server = servers.get("rosclaw") if isinstance(servers, dict) else None
    if not isinstance(server, dict):
        return False
    command = str(server.get("command", ""))
    args = server.get("args")
    return (
        Path(command).name == "rosclaw" and isinstance(args, list) and args[:2] == ["mcp", "serve"]
    )


def _merge_config(path: Path, existing: str, content: str | dict[str, Any]) -> str:
    if isinstance(content, dict):
        data = parse_json_object(existing) if path.exists() else {}
        if not isinstance(data, dict):
            raise AgentConfigConflictError(f"{path} must be a JSON object")
        if path.name == ".mcp.json":
            servers = data.setdefault("mcpServers", {})
            if not isinstance(servers, dict):
                raise AgentConfigConflictError(f"{path} requires an mcpServers object")
            if "rosclaw" in servers and not _is_rosclaw_managed_mcp_config(data):
                raise AgentConfigConflictError(
                    f"{path} already defines an unmanaged server or has no ROSClaw command or URL"
                )
            servers["rosclaw"] = content["mcpServers"]["rosclaw"]
            data.update({k: v for k, v in content.items() if k != "mcpServers"})
        else:
            data, _ = json_merge_with_conflict_detection(data, content)
        return json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n"

    if path.name == "config.toml":
        if CODEX_MANAGED_BEGIN not in existing:
            servers = tomllib.loads(existing).get("mcp_servers", {})
            if isinstance(servers, dict) and "rosclaw" in servers:
                raise AgentConfigConflictError(
                    f"{path} already defines mcp_servers.rosclaw outside the managed block."
                )
        merged = managed_block_merge(existing, content, CODEX_MANAGED_BEGIN, CODEX_MANAGED_END)
        try:
            tomllib.loads(merged)
        except tomllib.TOMLDecodeError as exc:
            raise AgentConfigConflictError(
                f"Merging into {path} would produce invalid TOML: {exc}"
            ) from exc
        return merged
    if path.name == "SKILL.md":
        if existing and "# ROSClaw Agent Skill" not in existing:
            raise AgentConfigConflictError("Existing project skill has no ROSClaw header")
        return content
    return managed_block_merge(existing, content, MANAGED_BEGIN, MANAGED_END)


def _generate_files(
    project_root: Path,
    profile: ProjectProfile,
    *,
    check_mode: bool = False,
    dry_run: bool = False,
    include_universal: bool = False,
) -> dict[str, Path]:
    """Generate or update all onboarding files. Returns a mapping of logical
    names to written paths.
    """
    agent_client = (
        "${ROSCLAW_AGENT_CLIENT:-universal-agent}" if include_universal else "claude-code"
    )
    target = "universal" if include_universal else "claude-code"
    paths = agent_target_paths(project_root, target)
    if dry_run:
        return paths

    files: dict[str, str | dict[str, Any]] = {
        ".mcp.json": render_mcp_json(profile, check=check_mode, agent_client=agent_client),
        "CLAUDE.md": render_claude_md(profile),
        "ROSCLAW.md": render_rosclaw_md(profile),
        ".claude/settings.json": render_claude_settings_json(profile),
    }
    if include_universal:
        files["AGENTS.md"] = render_agents_md(profile)
        files[".agents/skills/rosclaw/SKILL.md"] = render_rosclaw_skill_md(profile)
        files[".codex/config.toml"] = render_codex_config_toml(profile)

    # Check the complete proposed configuration before changing any project file.
    changes = {}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        staged = agent_target_paths(root, target)
        for name, path in paths.items():
            try:
                original = project_text(path)
                if name == "context.snapshot.json":
                    merged = (
                        json.dumps(
                            render_context_snapshot(profile),
                            indent=2,
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                        + "\n"
                    )
                else:
                    merged = _merge_config(path, original, files[name])
            except (ValueError, AgentConfigConflictError) as exc:
                raise AgentConfigConflictError(f"{path}: {exc}") from exc
            atomic_write_text(staged[name], merged)
            if merged != original:
                changes[path] = merged
        result = validate_project(root, staged, skip_secrets=True)
        if not result.ok:
            raise AgentConfigConflictError(
                "\n".join(result.errors).replace(str(root), str(project_root))
            )
    for path, merged in changes.items():
        if path.exists() and path != paths["context.snapshot.json"]:
            backup_file(path)
        atomic_write_text(path, merged)
    return paths


def cmd_agent_init_claude_code(args: argparse.Namespace) -> int:
    """Implementation of `rosclaw agent init claude-code`."""
    project_root = Path(args.project_root) if args.project_root else None
    profile = build_project_profile(
        project_root=project_root,
        profile=args.profile,
        robot=args.robot,
        transport=args.transport,
        host=args.host,
        port=args.port,
    )

    try:
        generated = _generate_files(
            profile.project_root,
            profile,
            check_mode=args.check,
            dry_run=args.dry_run,
        )
    except (OSError, AgentConfigConflictError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print("Would generate the following files:")
        for key, path in generated.items():
            print(f"  {key}: {path}")
        return 0

    validation = validate_project(
        profile.project_root,
        generated,
        skip_secrets=args.skip_secrets,
    )

    if not validation.ok:
        print("ERROR: generated files failed validation:", file=sys.stderr)
        for err in validation.errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("ROSClaw Claude Code onboarding initialized.")
    print(f"Project root: {profile.project_root}")
    if profile.robot_id:
        print(f"Robot ID: {profile.robot_id}")
    print(f"MCP transport: {profile.default_transport}")
    print("Generated files:")
    for key in generated:
        print(f"  - {key}")

    if validation.warnings:
        print("Warnings:")
        for warn in validation.warnings:
            print(f"  - {warn}")

    return 0


def add_init_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "init",
        help="Initialize agent onboarding files for Claude Code.",
    )
    parser.add_argument("agent", choices=["claude-code"], help="Agent target.")
    parser.add_argument("--project-root", type=str, default=None, help="Project root path.")
    parser.add_argument("--profile", type=str, default=None, help="Runtime profile YAML path.")
    parser.add_argument("--robot", type=str, default=None, help="Explicit robot ID.")
    parser.add_argument(
        "--transport", choices=["stdio", "http", "sse"], default=None, help="MCP transport."
    )
    parser.add_argument("--host", type=str, default=None, help="MCP HTTP/SSE host.")
    parser.add_argument("--port", type=int, default=None, help="MCP HTTP/SSE port.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Mark generated MCP metadata as check/audit mode.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print files that would be generated without writing them.",
    )
    parser.add_argument(
        "--skip-secrets",
        action="store_true",
        help="Skip the heuristic secrets scan.",
    )
    parser.set_defaults(func=cmd_agent_init_claude_code)


__all__ = ["cmd_agent_init_claude_code", "add_init_parser"]
