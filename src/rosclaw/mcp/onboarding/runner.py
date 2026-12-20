"""Publish the installed adapter configuration for the internal stdio client."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import yaml

from rosclaw.adapter_registry import check_server_name
from rosclaw.mcp.onboarding.schema import McpManifest
from rosclaw.utils.files import publish_private, read_regular_file


def launch_digests(runtime: Path, wrapper: Path | None = None) -> dict[str, str]:
    """Bind the registry entry to files published in the install transaction."""
    return {
        key: hashlib.sha256(read_regular_file(path, max_bytes=1 << 20)).hexdigest()
        for key, path in (("runtime_sha256", runtime), ("wrapper_sha256", wrapper))
        if path is not None
    }


def generate_runtime_config(manifest: McpManifest) -> dict[str, Any]:
    """Build the runtime config dict for a manifest."""
    if manifest.mcp is None:
        raise ValueError(f"Manifest {manifest.id} has no MCP configuration")
    transport = manifest.mcp.transport.to_dict()
    if manifest.artifact and manifest.artifact.type in ("python", "pypi", "pip"):
        transport.update(command=sys.executable, args=["-I", *transport["args"]])
    return {
        "id": manifest.id,
        "name": manifest.name,
        "version": manifest.version,
        "server_name": manifest.server_name,
        "transport": transport,
        "capabilities": manifest.mcp.capabilities.to_dict(),
        "startup": manifest.mcp.startup.to_dict(),
    }


def write_runtime_config(
    manifest: McpManifest,
    runtime_dir: Path,
) -> Path:
    """Write ``<server_name>.yaml`` to the runtime directory."""
    path = runtime_dir / f"{check_server_name(manifest.server_name)}.yaml"
    config = generate_runtime_config(manifest)
    publish_private(path, yaml.safe_dump(config, sort_keys=False, allow_unicode=True).encode())
    return path
