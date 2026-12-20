"""Generate a workspace sample without taking ownership of host configuration."""

from __future__ import annotations

import json
from pathlib import Path

from rosclaw.utils.files import atomic_write_bytes

from .workspace import SetupError, backup_file, read_json_mapping

MCP_COMMAND = "rosclaw"


def harness_registration(home: Path) -> dict:
    return {
        "command": MCP_COMMAND,
        "args": ["mcp", "serve", "--transport", "stdio", "--tool-profile", "harness"],
        "env": {
            "ROSCLAW_HOME": str(home),
            "ROSCLAW_CONFIG": str(home / "config" / "rosclaw.yaml"),
        },
    }


def read_mcp_config(home: Path) -> dict:
    path = home / "config" / "mcp.json"
    if path.is_symlink():
        raise SetupError("config/mcp.json", "Review linked mcp.json.")
    data = read_json_mapping(home, "config/mcp.json")
    if not isinstance(data.setdefault("mcpServers", {}), dict):
        raise SetupError("config/mcp.json", "Expected an mcpServers mapping.")
    return data


def generate_mcp_config(home: Path) -> Path:
    """Add a missing registration and leave existing registrations untouched."""
    path = home / "config" / "mcp.json"
    config = read_mcp_config(home)
    servers = config["mcpServers"]
    if "rosclaw" not in servers:
        servers["rosclaw"] = harness_registration(home)
        backup_file(path)
        atomic_write_bytes(path, json.dumps(config, indent=2, ensure_ascii=False).encode())
    return path
