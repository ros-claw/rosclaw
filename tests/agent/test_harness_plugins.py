"""Packaging checks for both hosts and the common MCP entrypoint."""

import json
import sys
from pathlib import Path

from scripts.build_harness_plugins import build_harness_plugins


def test_packages_share_one_skill_and_preserve_host_mcp_formats(tmp_path: Path) -> None:
    codex, claude = build_harness_plugins(tmp_path, sys.executable, "1.3.0", module=True)
    skill = Path("skills/rosclaw-robot/SKILL.md")
    assert (codex / skill).read_bytes() == (claude / skill).read_bytes()

    portable = json.loads((codex / "mcp.json").read_text())
    legacy = json.loads((codex / ".mcp.json").read_text())
    claude_mcp = json.loads((claude / ".mcp.json").read_text())
    assert portable["$schema"].endswith("/mcp.schema.json")
    for manifest, host in [(portable, "codex"), (legacy, "codex"), (claude_mcp, "claude-code")]:
        server = manifest["mcpServers"]["rosclaw"]
        assert server["type"] == "stdio"
        assert server["command"] == sys.executable
        assert server["args"] == [
            "-m",
            "rosclaw.entrypoint",
            "mcp",
            "serve",
            "--tool-profile",
            "harness",
        ]
        assert server["env"] == {"ROSCLAW_AGENT_CLIENT": host}
    assert (codex / "plugin.json").is_file()
    assert (codex / ".codex-plugin/plugin.json").is_file()
    assert (claude / ".claude-plugin/plugin.json").is_file()
