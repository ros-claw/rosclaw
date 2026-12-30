"""Build Codex and Claude Code plugin packages from the shared ROSClaw skill."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from rosclaw import __version__

# Resolve operator configuration in the launching host, never the package builder.
CODEX_STDIO_ENV_VARS = (
    "ROSCLAW_DAEMON_SOCKET",
    "ROSCLAW_DAEMON_UID",
    "ROSCLAW_HOME",
    "ROSCLAW_MEMORY_SCOPE",
    "ROSCLAW_MEMORY_SEEKDB_URL",
    "ROSCLAW_PRACTICE_DATA_ROOT",
    "ROSCLAW_PC_SOCKET",
    "ROSCLAW_PC_SCOPE",
    "ROSCLAW_PC_READ_TOKEN",
)

_CORE = Path(__file__).resolve().parents[1]
PLUGIN_SOURCE = _CORE / "harness_data"
_LICENSE = PLUGIN_SOURCE / "LICENSE"
if not PLUGIN_SOURCE.is_dir() and _CORE.parent.name == "src":
    PLUGIN_SOURCE = _CORE.parents[1] / "plugins" / "rosclaw-harness"
    _LICENSE = _CORE.parents[1] / "LICENSE"


def _write_json(root: Path, relative_path: str, data: dict[str, Any]) -> None:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def build_harness_plugins(
    output_dir: Path,
    executable: str,
    version: str,
    *,
    module: bool = False,
    require_codex_mcp: bool = False,
    daemon_socket: Path | None = None,
    workspace: Path | None = None,
) -> tuple[Path, Path]:
    """Generate both hosts' packages without overwriting an existing package."""
    codex = output_dir / "codex" / "rosclaw-harness"
    claude = output_dir / "claude" / "rosclaw-harness"
    marketplace = codex.parent / ".agents/plugins/marketplace.json"
    for directory in (
        output_dir,
        codex.parent,
        claude.parent,
        marketplace.parent.parent,
        marketplace.parent,
    ):
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise FileExistsError(f"Expected a plugin directory at {directory}")
    for target in (codex, claude, marketplace):
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Plugin output already exists: {target}")

    identity = {
        "name": "rosclaw-harness",
        "version": version,
        "description": "Request and verify robot tasks through the ROSClaw daemon.",
        "author": {"name": "ROSClaw Team"},
        "repository": "https://github.com/ros-claw/rosclaw",
    }
    args = ["-m", "rosclaw.entrypoint"] if module else []
    args.extend(["mcp", "serve", "--tool-profile", "harness"])
    for plugin, client in ((codex, "codex"), (claude, "claude-code")):
        shutil.copytree(PLUGIN_SOURCE / "skills", plugin / "skills")
        shutil.copyfile(PLUGIN_SOURCE / "README.md", plugin / "README.md")
        shutil.copyfile(_LICENSE, plugin / "LICENSE")
        env = {"ROSCLAW_AGENT_CLIENT": client}
        if daemon_socket is not None:
            env["ROSCLAW_DAEMON_SOCKET"] = str(daemon_socket.expanduser().absolute())
        if workspace is not None:
            env["ROSCLAW_HOME"] = str(workspace.expanduser().absolute())
        server: dict[str, object] = {
            "type": "stdio",
            "command": executable,
            "args": args,
            "env": env,
        }
        if client == "codex":
            # An explicit workspace or socket stays pinned even on a different host.
            server["env_vars"] = [name for name in CODEX_STDIO_ENV_VARS if name not in env]
            if require_codex_mcp:
                server["required"] = True
        configuration = {"mcpServers": {"rosclaw": server}}
        _write_json(plugin, ".mcp.json", configuration)
        if client == "codex":
            _write_json(
                codex,
                ".codex-plugin/plugin.json",
                {**identity, "skills": "./skills/", "mcpServers": "./.mcp.json"},
            )
        else:
            _write_json(claude, ".claude-plugin/plugin.json", identity)
    _write_json(
        codex.parent,
        ".agents/plugins/marketplace.json",
        {
            "name": "rosclaw-local",
            "plugins": [
                {
                    "name": identity["name"],
                    "source": {"source": "local", "path": f"./{codex.name}"},
                    "policy": {"installation": "AVAILABLE", "authentication": "ON_INSTALL"},
                    "category": "Productivity",
                }
            ],
        },
    )
    return codex, claude


def configure_plugins_parser(parser: argparse.ArgumentParser, *, checkout: bool = False) -> None:
    parser.add_argument("output_dir", type=Path)
    if checkout:
        parser.add_argument("--executable", default="rosclaw")
        parser.add_argument("--module", action="store_true")
    else:
        parser.set_defaults(executable=sys.executable, module=True)
    parser.add_argument(
        "--require-codex-mcp",
        action="store_true",
        help="Make Codex wait for ROSClaw tools and fail startup if MCP cannot initialize",
    )
    parser.add_argument(
        "--project-root", type=Path, help="Add ROSClaw task instructions to this project's AGENTS.md"
    )
    parser.add_argument(
        "--daemon-socket", type=Path, help="Use a non-default local rosclawd socket"
    )
    parser.add_argument("--workspace", type=Path, help="Use a non-default ROSCLAW_HOME")
    parser.set_defaults(func=run_plugins)


def run_plugins(args: argparse.Namespace) -> int:
    from rosclaw.agent.merge import (
        AgentConfigConflictError,
        atomic_write_text,
        managed_block_merge,
        project_text,
    )

    try:
        guide = args.project_root / "AGENTS.md" if args.project_root else None
        if guide:
            from rosclaw.agent.tool_catalog import PROJECT_GUIDE

            if not guide.parent.is_dir():
                raise NotADirectoryError(guide.parent)
            original = project_text(guide)
            begin, end = "<!-- ROSCLAW-STATUS-BEGIN -->", "<!-- ROSCLAW-STATUS-END -->"
            block = f"{begin}\n{PROJECT_GUIDE}\n{end}\n"
            updated = managed_block_merge(original, block, begin, end)
        plugins = build_harness_plugins(
            args.output_dir,
            args.executable,
            __version__,
            module=args.module,
            require_codex_mcp=args.require_codex_mcp,
            daemon_socket=args.daemon_socket,
            workspace=args.workspace,
        )
        if guide and updated != original:
            atomic_write_text(guide, updated)
    except (OSError, AgentConfigConflictError, ValueError) as exc:
        print(f"Plugin generation failed: {exc}", file=sys.stderr)
        return 1
    for plugin in plugins:
        print(plugin)
    return 0
