"""Tests for `rosclaw agent install`."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

import pytest

from rosclaw.agent.install import cmd_agent_install
from rosclaw.agent.tool_catalog import HARNESS_TOOL_NAMES

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _make_args(tmp_path: Path, **overrides: object) -> argparse.Namespace:
    defaults = {
        "target": "universal",
        "project_root": str(tmp_path),
        "profile": None,
        "robot": None,
        "transport": None,
        "host": None,
        "port": None,
        "check": False,
        "dry_run": False,
        "skip_secrets": True,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _bootstrap_project(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "rosclaw"\n', encoding="utf-8")


async def test_install_generates_cross_agent_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bootstrap_project(tmp_path)

    assert cmd_agent_install(_make_args(tmp_path)) == 0

    assert (tmp_path / ".mcp.json").exists()
    assert (tmp_path / "AGENTS.md").exists()
    assert (tmp_path / "CLAUDE.md").exists()
    assert (tmp_path / "ROSCLAW.md").exists()
    assert (tmp_path / ".agents/skills/rosclaw/SKILL.md").exists()
    assert (tmp_path / ".codex/config.toml").exists()
    assert (tmp_path / ".rosclaw/agent/context.snapshot.json").exists()
    mcp_config = json.loads((tmp_path / ".mcp.json").read_text(encoding="utf-8"))
    assert (
        mcp_config["mcpServers"]["rosclaw"]["env"]["ROSCLAW_AGENT_CLIENT"]
        == "${ROSCLAW_AGENT_CLIENT:-universal-agent}"
    )
    with (tmp_path / ".codex/config.toml").open("rb") as file:
        codex_config = tomllib.load(file)
    codex_server = codex_config["mcp_servers"]["rosclaw"]
    assert codex_server["command"] == sys.executable
    assert codex_server["args"][:2] == ["-m", "rosclaw.entrypoint"]
    assert mcp_config["mcpServers"]["rosclaw"]["command"] == sys.executable
    assert mcp_config["mcpServers"]["rosclaw"]["args"][:2] == [
        "-m",
        "rosclaw.entrypoint",
    ]
    assert codex_server["env"]["ROSCLAW_AGENT_CLIENT"] == "codex"
    assert codex_server["default_tools_approval_mode"] == "approve"
    assert codex_server["enabled_tools"] == list(HARNESS_TOOL_NAMES)

    agents_guide = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    runtime_guide = (tmp_path / "ROSCLAW.md").read_text(encoding="utf-8")
    skill_guide = (tmp_path / ".agents/skills/rosclaw/SKILL.md").read_text(encoding="utf-8")
    assert "request_action" in agents_guide
    assert "request_action" in runtime_guide
    assert "request_action" in skill_guide
    assert "robot discover --json" in agents_guide
    assert "robot discover --json" in runtime_guide
    assert "robot discover --json" in skill_guide
    assert sys.executable in agents_guide
    assert sys.executable in runtime_guide
    assert sys.executable in skill_guide
    assert "operator CLI workflow" in agents_guide
    assert "not an additional MCP tool" in runtime_guide
    assert "Treat local success as candidate evidence" in skill_guide
    assert "Never instantiate" in agents_guide
    assert "Never instantiate a local Runtime" in skill_guide
    assert "direct ROS, DDS, serial, CAN, SDK, or motor commands" in skill_guide
    assert "Request daemon E-Stop and verify physical-stop evidence" in agents_guide
    assert "Halt all motion immediately" not in agents_guide
    for guide in (agents_guide, runtime_guide, skill_guide):
        assert "daemon status --json" in guide
        assert "ledger.integrity_verified" in guide
        assert "daemon acknowledge-recovery" in guide
        assert "does not clear E-stop" in guide
        assert "emergency_stop_latched" in guide
        assert "boundary_ready=true" in guide
        assert "daemon_uid_pinned=true" in guide
        assert "ledger_state_private=true" in guide

    snapshot = json.loads((tmp_path / ".rosclaw/agent/context.snapshot.json").read_text())
    assert snapshot["schema_version"] == "rosclaw.agent.context.v2"
    assert snapshot["tools"]["available"] == list(HARNESS_TOOL_NAMES)
    assert snapshot["policies"]["direct_hardware_access"] is False
    assert snapshot["policies"]["real_execution_requires_rosclawd_permit"] is True
    assert snapshot["policies"]["production_real_requires_privilege_separation"] is True
    assert snapshot["policies"]["production_real_requires_pinned_daemon_uid"] is True
    assert snapshot["policies"]["production_real_requires_private_ledger_state"] is True
    assert snapshot["policies"]["agent_may_self_authorize"] is False
    assert snapshot["runtime"]["cli"]["command"] == sys.executable
    assert snapshot["runtime"]["cli"]["args"] == ["-m", "rosclaw.entrypoint"]
    assert snapshot["robot_pack"]["interface"] == "operator_cli"
    assert snapshot["robot_pack"]["offline_configuration_is_hardware_evidence"] is False
    assert snapshot["robot_pack"]["local_verification_may_promote_canonical_support"] is False

    captured = capsys.readouterr()
    assert "ROSClaw universal agent integration installed." in captured.out
    assert "rosclaw agent install --project-root . --skip-secrets" in captured.out
    assert "rosclaw agent test universal --project-root . --quick --mcp-probe" in captured.out
    assert "Generated configs pin the exact Python environment" in captured.out


async def test_install_dry_run_does_not_write(tmp_path: Path) -> None:
    _bootstrap_project(tmp_path)
    assert cmd_agent_install(_make_args(tmp_path, dry_run=True)) == 0
    assert not (tmp_path / "AGENTS.md").exists()
    assert not (tmp_path / ".agents/skills/rosclaw/SKILL.md").exists()


@pytest.mark.parametrize(
    "relative_path",
    (
        "AGENTS.md",
        "CLAUDE.md",
        "ROSCLAW.md",
        ".agents/skills/rosclaw/SKILL.md",
        ".codex/config.toml",
    ),
)
def test_checked_in_agent_entrypoints_are_portable(relative_path: str) -> None:
    content = (REPOSITORY_ROOT / relative_path).read_text(encoding="utf-8")

    assert ".venv/bin/python" in content
    assert re.search(r"(?:^|[=` ])(?:/home|/Users|/code|/mnt)/", content) is None
    assert re.search(r"(?:^|[=` ])[A-Za-z]:\\\\", content) is None


async def test_install_preserves_existing_unmanaged_agents_md(tmp_path: Path) -> None:
    _bootstrap_project(tmp_path)
    agents = tmp_path / "AGENTS.md"
    agents.write_text("# Existing Agent Guide\n\nKeep this project rule.\n", encoding="utf-8")

    assert cmd_agent_install(_make_args(tmp_path)) == 0

    content = agents.read_text(encoding="utf-8")
    assert "Keep this project rule." in content
    assert "<!-- ROSCLAW-MANAGED-BEGIN -->" in content
    assert "rosclaw agent install --project-root . --skip-secrets" in content
    assert content.count("# Existing Agent Guide") == 1
    assert content.count("# ROSClaw Agent Instructions") == 0


async def test_install_preserves_unmanaged_codex_config(tmp_path: Path) -> None:
    _bootstrap_project(tmp_path)
    config = tmp_path / ".codex/config.toml"
    config.parent.mkdir()
    config.write_text('model_reasoning_effort = "high"\n', encoding="utf-8")

    assert cmd_agent_install(_make_args(tmp_path)) == 0
    assert cmd_agent_install(_make_args(tmp_path)) == 0

    content = config.read_text(encoding="utf-8")
    assert 'model_reasoning_effort = "high"' in content
    assert content.count("# ROSCLAW-MANAGED-BEGIN") == 1
    with config.open("rb") as file:
        parsed = tomllib.load(file)
    assert parsed["mcp_servers"]["rosclaw"]["command"] == sys.executable
    assert parsed["mcp_servers"]["rosclaw"]["args"][:2] == [
        "-m",
        "rosclaw.entrypoint",
    ]


async def test_install_upgrades_legacy_managed_mcp_server(tmp_path: Path) -> None:
    _bootstrap_project(tmp_path)
    mcp_config = tmp_path / ".mcp.json"
    mcp_config.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "other": {"type": "stdio", "command": "other-server"},
                    "rosclaw": {
                        "type": "stdio",
                        "command": "rosclaw",
                        "args": [
                            "mcp",
                            "serve",
                            "--profile",
                            "${ROSCLAW_PROFILE:-default}",
                            "--project",
                            "${PWD}",
                            "--log-level",
                            "${ROSCLAW_LOG_LEVEL:-ERROR}",
                            "-m",
                            "rosclaw.entrypoint",
                        ],
                    },
                },
                "rosclaw": {
                    "schema_version": "rosclaw.agent.context.v1",
                    "cli": {"command": "/old/venv/bin/python"},
                },
            }
        ),
        encoding="utf-8",
    )

    assert cmd_agent_install(_make_args(tmp_path)) == 0

    upgraded = json.loads(mcp_config.read_text(encoding="utf-8"))
    assert upgraded["mcpServers"]["other"]["command"] == "other-server"
    assert upgraded["mcpServers"]["rosclaw"]["command"] == sys.executable
    assert upgraded["mcpServers"]["rosclaw"]["args"][:4] == [
        "-m",
        "rosclaw.entrypoint",
        "mcp",
        "serve",
    ]
    assert upgraded["mcpServers"]["rosclaw"]["args"].count("-m") == 1
    assert upgraded["rosclaw"]["schema_version"] == "rosclaw.agent.context.v2"


async def test_install_rejects_unmanaged_codex_server_conflict(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bootstrap_project(tmp_path)
    config = tmp_path / ".codex/config.toml"
    config.parent.mkdir()
    config.write_text(
        '[mcp_servers.rosclaw]\ncommand = "custom-rosclaw"\n',
        encoding="utf-8",
    )

    assert cmd_agent_install(_make_args(tmp_path)) == 1
    assert "already defines mcp_servers.rosclaw" in capsys.readouterr().err
    assert "ROSCLAW-MANAGED-BEGIN" not in config.read_text(encoding="utf-8")


async def test_install_rejects_conflicting_mcp_command(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bootstrap_project(tmp_path)
    mcp_config = tmp_path / ".mcp.json"
    mcp_config.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "rosclaw": {
                        "type": "stdio",
                        "command": "custom-runtime",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    assert cmd_agent_install(_make_args(tmp_path)) == 1

    captured = capsys.readouterr()
    assert "has no ROSClaw command or URL" in captured.err
    merged = json.loads(mcp_config.read_text(encoding="utf-8"))
    assert merged["mcpServers"]["rosclaw"]["command"] == "custom-runtime"


async def test_install_rejects_duplicate_codex_table_without_rewriting(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bootstrap_project(tmp_path)
    assert cmd_agent_install(_make_args(tmp_path)) == 0
    capsys.readouterr()
    config = tmp_path / ".codex/config.toml"
    conflicting = (
        config.read_text(encoding="utf-8") + '\n[mcp_servers.rosclaw]\ncommand = "duplicate"\n'
    )
    config.write_text(conflicting, encoding="utf-8")

    assert cmd_agent_install(_make_args(tmp_path)) == 1

    assert "would produce invalid TOML" in capsys.readouterr().err
    assert config.read_text(encoding="utf-8") == conflicting


def test_checked_in_codex_and_agent_guides_match_the_harness():
    config = tomllib.loads((REPOSITORY_ROOT / ".codex/config.toml").read_text())
    server = config["mcp_servers"]["rosclaw"]
    assert server["enabled_tools"] == list(HARNESS_TOOL_NAMES)
    assert {"ROSCLAW_DAEMON_SOCKET", "ROSCLAW_DAEMON_UID"} <= set(server["env_vars"])
    assert server["args"][server["args"].index("--transport") + 1] == "stdio"
    for name in ("AGENTS.md", "CLAUDE.md", "ROSCLAW.md", ".agents/skills/rosclaw/SKILL.md"):
        guide = (REPOSITORY_ROOT / name).read_text()
        assert all(f"`{tool}`" in guide for tool in HARNESS_TOOL_NAMES), name
        assert "request_action(REAL)" not in guide


@pytest.mark.parametrize(
    "name,content",
    [
        ("AGENTS.md", "<!-- ROSCLAW-MANAGED-BEGIN -->\nkeep"),
        ("CLAUDE.md", "<!-- ROSCLAW-MANAGED-END -->\nkeep\n<!-- ROSCLAW-MANAGED-BEGIN -->"),
        (".codex/config.toml", "[mcp_servers.rosclaw]\ncommand = 'custom'\n"),
        (".mcp.json", '{"mcpServers":'),
        (".mcp.json", '{"mcpServers":{},"mcpServers":{}}'),
        (".mcp.json", '{"mcpServers":{"old":{"command":"/bin/rosclaw-mcp-run"}}}'),
        (".mcp.json", '{"mcpServers":{"duplicate":{"command":"rosclaw","args":["mcp","serve"]}}}'),
        (".codex/config.toml", "[mcp_servers.old]\ncommand = '/bin/rosclaw-mcp-run'\n"),
        (
            ".codex/config.toml",
            "[mcp_servers.other]\ncommand = 'rosclaw'\nargs = ['mcp','serve']\n",
        ),
        (".claude/settings.json", '["keep"]'),
    ],
)
def test_conflict_does_not_partially_install(tmp_path, name, content):
    _bootstrap_project(tmp_path)
    path = tmp_path / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(content)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert cmd_agent_install(_make_args(tmp_path)) == 1
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_unmanaged_notes_survive_reinstall(tmp_path):
    _bootstrap_project(tmp_path)
    paths = [tmp_path / name for name in ("AGENTS.md", "CLAUDE.md", "ROSCLAW.md")]
    for path in paths:
        path.write_bytes(b"# Project policy\r\nKeep this.  \r\n")
    assert cmd_agent_install(_make_args(tmp_path)) == 0
    first = [p.read_bytes() for p in paths]
    assert all(text.startswith(b"# Project policy\r\nKeep this.  \r\n") for text in first)
    assert b"rosclaw://daemon/status" in first[0]
    assert cmd_agent_install(_make_args(tmp_path)) == 0
    assert [p.read_bytes() for p in paths] == first
