"""Build Codex and Claude Code plugin packages from the shared ROSClaw skill."""

from __future__ import annotations

import argparse
import json
import shutil
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_SOURCE = ROOT / "plugins" / "rosclaw-harness"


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
    daemon_socket: Path | None = None,
    workspace: Path | None = None,
) -> tuple[Path, Path]:
    """Generate both hosts' packages without overwriting an existing package."""
    codex = output_dir / "codex" / "rosclaw-harness"
    claude = output_dir / "claude" / "rosclaw-harness"
    marketplace = codex.parent / ".agents/plugins/marketplace.json"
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
        shutil.copyfile(ROOT / "LICENSE", plugin / "LICENSE")
        env = {"ROSCLAW_AGENT_CLIENT": client}
        if daemon_socket is not None:
            env["ROSCLAW_DAEMON_SOCKET"] = str(daemon_socket.expanduser().absolute())
        if workspace is not None:
            env["ROSCLAW_HOME"] = str(workspace.expanduser().absolute())
        server = {
            "type": "stdio",
            "command": executable,
            "args": args,
            "env": env,
        }
        configuration = {"mcpServers": {"rosclaw": server}}
        _write_json(plugin, ".mcp.json", configuration)
        if client == "codex":
            # Codex CLI's portable loader does not register this local stdio
            # server. Emit only the Codex-specific manifest in this package.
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--executable", default="rosclaw", help="ROSClaw console script or installed Python"
    )
    parser.add_argument("--module", action="store_true", help="Invoke the selected Python with -m")
    parser.add_argument(
        "--daemon-socket", type=Path, help="Use a non-default local rosclawd socket"
    )
    parser.add_argument("--workspace", type=Path, help="Use a non-default ROSCLAW_HOME")
    args = parser.parse_args()
    with (ROOT / "pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]
    for plugin in build_harness_plugins(
        args.output_dir,
        args.executable,
        version,
        module=args.module,
        daemon_socket=args.daemon_socket,
        workspace=args.workspace,
    ):
        print(plugin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
