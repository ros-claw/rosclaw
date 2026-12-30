"""Post-init validation and secrets scanning for agent onboarding files."""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rosclaw.agent.merge import MergeConflictError, json_merge_with_conflict_detection
from rosclaw.agent.templates import MANAGED_BEGIN, MANAGED_END
from rosclaw.agent.tool_catalog import default_tool_names
from rosclaw.utils.files import read_json_object


@dataclass
class ValidationResult:
    """Result of validating an initialized project."""

    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    secrets: list[tuple[Path, int, str]] = field(default_factory=list)
    # Probe only the configuration we actually validated. Do not log its environment.
    server: dict[str, Any] = field(default_factory=dict, repr=False)
    tools: list[str] = field(default_factory=list)


# Simple heuristic patterns for secrets. These are intentionally conservative:
# they flag common key formats but may need tuning for specific projects.
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "aws-access-key",
        re.compile(r"AKIA[0-9A-Z]{16}"),
    ),
    (
        "generic-api-key",
        re.compile(r"(?i)(api[_-]?key|apikey)\s*[:=]\s*['\"]?[a-z0-9_\-]{16,}['\"]?"),
    ),
    (
        "private-key-block",
        re.compile(r"-----BEGIN (RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"),
    ),
    (
        "github-token",
        re.compile(r"gh[pousr]_[A-Za-z0-9_]{36,}"),
    ),
    (
        "password-assignment",
        re.compile(r"(?i)(password|passwd|pwd)\s*[:=]\s*['\"][^'\"]{8,}['\"]"),
    ),
]


def scan_for_secrets(root: Path, paths: list[Path]) -> list[tuple[Path, int, str]]:
    """Scan generated files for likely leaked secrets.

    Returns a list of (path, line_number, pattern_name) tuples.
    """
    findings: list[tuple[Path, int, str]] = []
    for file_path in paths:
        if not file_path.exists() or not file_path.is_file():
            continue
        try:
            text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        lines = text.splitlines()
        rel = file_path.relative_to(root) if file_path.is_relative_to(root) else file_path
        for line_no, line in enumerate(lines, start=1):
            for name, pattern in _SECRET_PATTERNS:
                if pattern.search(line):
                    findings.append((rel, line_no, name))
    return findings


def _has_managed_block(content: str) -> bool:
    return MANAGED_BEGIN in content and MANAGED_END in content


def _has_rosclaw_stdio_command(server: dict[str, Any]) -> bool:
    command = server.get("command")
    args = server.get("args", [])
    if not isinstance(command, str) or not command or not isinstance(args, list):
        return False
    if Path(command).name == "rosclaw":
        return (
            args[:2] == ["mcp", "serve"] and "-m" not in args and "rosclaw.entrypoint" not in args
        )
    return (
        len(args) >= 4
        and args[:4] == ["-m", "rosclaw.entrypoint", "mcp", "serve"]
        and args.count("-m") == 1
        and Path(command).name.lower().startswith("python")
    )


def _check_alternate_servers(path: Path, servers: dict[str, Any]) -> list[str]:
    """Flag old ROSClaw integrations without modifying unrelated project servers."""
    errors = []
    for name, item in servers.items():
        if not isinstance(item, dict):
            continue
        command = Path(str(item.get("command", ""))).name
        if (
            command == "rosclaw-mcp-run"
            or "x-rosclaw.managed" in item
            or (name != "rosclaw" and _has_rosclaw_stdio_command(item))
        ):
            errors.append(
                f"{path} contains an additional or retired ROSClaw server {name!r}. "
                "Back up the file and remove that entry before installing the harness."
            )
    return errors


def _read_server(
    path: Path, errors: list[str], *, codex: bool = False, require_stdio: bool = False
) -> dict[str, Any]:
    key = "mcp_servers" if codex else "mcpServers"
    try:
        if codex:
            with path.open("rb") as file:
                data = tomllib.load(file)
        else:
            data = read_json_object(path)
    except FileNotFoundError:
        errors.append(f"Missing {path}")
        return {}
    except (OSError, ValueError, RecursionError) as exc:
        kind = "TOML" if codex else "JSON"
        errors.append(f"Invalid {kind} in {path}: {exc}")
        return {}

    servers = data.get(key)
    if not isinstance(servers, dict) or not servers:
        errors.append(f"{path} has no {key} configured")
        return {}
    errors.extend(_check_alternate_servers(path, servers))
    server = servers.get("rosclaw")
    if not isinstance(server, dict):
        errors.append(f"{path} is missing a valid {key}.rosclaw table")
        return {}
    if server.get("enabled", True) is not True or server.get("disabled", False) is not False:
        errors.append(f"{path} disables the rosclaw server")

    transport = "http" if "url" in server else "stdio"
    if require_stdio and (transport != "stdio" or not _has_rosclaw_stdio_command(server)):
        errors.append(f"{path} requires a ROSClaw stdio harness")
    if server.get("type", transport) != transport:
        errors.append(f"{path} has inconsistent MCP transport settings")
    if transport == "http":
        url = server["url"]
        if not isinstance(url, str) or not url.strip() or "command" in server:
            errors.append(f"{path} requires a URL without a stdio command")
    elif not _has_rosclaw_stdio_command(server):
        errors.append(f"{path} has no ROSClaw command or URL")
    else:
        env = server.get("env", {})
        if not isinstance(env, dict) or not all(isinstance(v, str) for v in env.values()):
            errors.append(f"{path} has invalid MCP environment variables")
        if not all(isinstance(v, str) for v in server["args"]):
            errors.append(f"{path} has invalid MCP command arguments")
    if codex and (
        server.get("enabled_tools") != list(default_tool_names(transport))
        or server.get("disabled_tools")
    ):
        errors.append(f"{path} does not enforce the canonical tool allowlist")
    return {**server, "type": transport}


def validate_mcp_json(path: Path, *, require_stdio: bool = False) -> list[str]:
    """Validate the ROSClaw project registration without starting a server."""
    errors: list[str] = []
    _read_server(path, errors, require_stdio=require_stdio)
    return errors


def validate_codex_config(path: Path) -> list[str]:
    """Validate the project-scoped Codex ROSClaw MCP table."""
    errors: list[str] = []
    _read_server(path, errors, codex=True)
    return errors


def validate_claude_settings(path: Path) -> list[str]:
    """Validate the Claude Code safety settings generated by ROSClaw."""
    if not path.exists():
        return [f"Missing {path}"]
    data = _load_json(path)
    if not isinstance(data, dict) or not data:
        return [f"{path} must be a valid JSON object"]
    permissions = data.get("permissions")
    deny = permissions.get("deny") if isinstance(permissions, dict) else None
    if not isinstance(deny, list) or not deny:
        return [f"{path} has no ROSClaw command deny rules"]
    return []


def validate_markdown(path: Path, label: str) -> list[str]:
    """Validate a managed markdown file."""
    errors: list[str] = []
    if not path.exists():
        errors.append(f"Missing {path}")
        return errors
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as e:
        errors.append(f"Could not read {path}: {e}")
        return errors
    if not _has_managed_block(content):
        errors.append(f"{label} ({path}) is missing the managed block markers")
    return errors


def validate_skill(path: Path) -> list[str]:
    """Validate the repo-local ROSClaw skill entry point."""
    if not path.exists():
        return [f"Missing {path}"]
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return [f"Could not read {path}: {exc}"]
    if not content.startswith("---\n") or "\nname: rosclaw\n" not in content:
        return [f"{path} is missing the ROSClaw skill frontmatter"]
    return []


def validate_context_snapshot(path: Path) -> list[str]:
    """Validate the context.snapshot.json file."""
    errors: list[str] = []
    _snapshot_tools(path, errors)
    return errors


def _snapshot_tools(path: Path, errors: list[str]) -> list[str]:
    if not path.exists():
        errors.append(f"Missing {path}")
        return []
    data = _load_json(path)
    if not isinstance(data, dict):
        errors.append(f"{path} must be a JSON object")
        return []
    if data.get("schema_version") != "rosclaw.agent.context.v2":
        errors.append(f"{path} has unexpected schema_version")
    tool_section = data.get("tools")
    tools = tool_section.get("available", []) if isinstance(tool_section, dict) else []
    runtime = data.get("runtime")
    transport = runtime.get("transport", "stdio") if isinstance(runtime, dict) else "stdio"
    if transport not in ("stdio", "http", "sse") or tools != list(default_tool_names(transport)):
        errors.append(f"{path} has an outdated MCP tool catalog. Run rosclaw agent install again.")
        return []
    return tools


def _load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError, RecursionError):
        return {}


def agent_target_paths(project_root: Path, target: str) -> dict[str, Path]:
    """Return files that a specific Agent target needs for a usable integration."""
    paths = {
        ".mcp.json": project_root / ".mcp.json",
        "ROSCLAW.md": project_root / "ROSCLAW.md",
        "context.snapshot.json": project_root / ".rosclaw" / "agent" / "context.snapshot.json",
    }
    if target in {"universal", "all", "claude-code"}:
        paths["CLAUDE.md"] = project_root / "CLAUDE.md"
        paths[".claude/settings.json"] = project_root / ".claude" / "settings.json"
    if target in {"universal", "all", "codex", "openclaw"}:
        paths["AGENTS.md"] = project_root / "AGENTS.md"
        paths[".agents/skills/rosclaw/SKILL.md"] = (
            project_root / ".agents" / "skills" / "rosclaw" / "SKILL.md"
        )
    if target in {"universal", "all", "codex"}:
        paths[".codex/config.toml"] = project_root / ".codex" / "config.toml"
    return paths


def validate_project(
    project_root: Path,
    generated_paths: dict[str, Path],
    skip_secrets: bool = False,
    *,
    target: str = "universal",
) -> ValidationResult:
    """Run all post-init validation checks and return a structured result."""
    errors: list[str] = []
    warnings: list[str] = []

    for key, path in generated_paths.items():
        if not path.exists():
            errors.append(f"Required file {key} is missing: {path}")

    server: dict[str, Any] = {}
    if ".mcp.json" in generated_paths:
        server = _read_server(generated_paths[".mcp.json"], errors)
    if ".codex/config.toml" in generated_paths:
        codex = _read_server(generated_paths[".codex/config.toml"], errors, codex=True)
        if codex and server and codex["type"] != server["type"]:
            errors.append("Codex and .mcp.json disagree on MCP transport")
        if target == "codex":
            server = codex
    if ".claude/settings.json" in generated_paths:
        errors.extend(validate_claude_settings(generated_paths[".claude/settings.json"]))
    if "AGENTS.md" in generated_paths:
        errors.extend(validate_markdown(generated_paths["AGENTS.md"], "AGENTS.md"))
    if "CLAUDE.md" in generated_paths:
        errors.extend(validate_markdown(generated_paths["CLAUDE.md"], "CLAUDE.md"))
    if "ROSCLAW.md" in generated_paths:
        errors.extend(validate_markdown(generated_paths["ROSCLAW.md"], "ROSCLAW.md"))
    if ".agents/skills/rosclaw/SKILL.md" in generated_paths:
        errors.extend(validate_skill(generated_paths[".agents/skills/rosclaw/SKILL.md"]))
    tools: list[str] = []
    if "context.snapshot.json" in generated_paths:
        tools = _snapshot_tools(generated_paths["context.snapshot.json"], errors)
        if server and tools and tools != list(default_tool_names(server["type"])):
            errors.append("MCP transport disagrees with the tool catalog in context.snapshot.json")

    secrets: list[tuple[Path, int, str]] = []
    if not skip_secrets:
        secrets = scan_for_secrets(project_root, list(generated_paths.values()))
        if secrets:
            warnings.append(
                f"Potential secrets detected in {len(secrets)} location(s); "
                "review before committing."
            )

    ok = len(errors) == 0
    return ValidationResult(
        ok=ok,
        errors=errors,
        warnings=warnings,
        secrets=secrets,
        server=server if ok else {},
        tools=tools,
    )


def check_merge_conflicts(
    base: dict[str, Any],
    override: dict[str, Any],
) -> list[str]:
    """Check whether merging override into base would create conflicts."""
    _, conflicts = json_merge_with_conflict_detection(base, override)
    return conflicts


__all__ = [
    "ValidationResult",
    "agent_target_paths",
    "scan_for_secrets",
    "validate_claude_settings",
    "validate_mcp_json",
    "validate_codex_config",
    "validate_markdown",
    "validate_skill",
    "validate_context_snapshot",
    "validate_project",
    "check_merge_conflicts",
    "MergeConflictError",
]
