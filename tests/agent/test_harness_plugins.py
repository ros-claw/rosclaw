"""Packaging checks for both hosts and the common MCP entrypoint."""

import json
import sys
from pathlib import Path

from rosclaw import __version__
from scripts.build_harness_plugins import build_harness_plugins


def test_packages_share_one_skill_and_use_host_mcp_formats(tmp_path: Path) -> None:
    codex, claude = build_harness_plugins(tmp_path, sys.executable, "1.3.0", module=True)
    skill = Path("skills/rosclaw-robot/SKILL.md")
    assert (codex / skill).read_bytes() == (claude / skill).read_bytes()
    for term in ("expected_recording_fact_sha256", "FACT_DIGEST_MISMATCH", "matches_truncated"):
        assert term in (codex / skill).read_text()

    codex_manifest = json.loads((codex / ".codex-plugin/plugin.json").read_text())
    codex_mcp = json.loads((codex / codex_manifest["mcpServers"]).read_text())
    claude_mcp = json.loads((claude / ".mcp.json").read_text())
    # Codex 0.174 loads the skill but drops stdio MCP when the portable
    # manifest is present alongside the Codex-specific manifest.
    assert not (codex / "plugin.json").exists()
    assert not (codex / "mcp.json").exists()
    for manifest, host in [(codex_mcp, "codex"), (claude_mcp, "claude-code")]:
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
    assert (claude / ".claude-plugin/plugin.json").is_file()


def test_codex_marketplace_references_generated_plugin(tmp_path: Path) -> None:
    codex, _ = build_harness_plugins(tmp_path, sys.executable, "1.3.0")
    marketplace = json.loads((codex.parent / ".agents/plugins/marketplace.json").read_text())
    assert marketplace["name"] == "rosclaw-local"
    (plugin,) = marketplace["plugins"]
    assert plugin["name"] == "rosclaw-harness"
    assert plugin["source"]["source"] == "local"
    assert (codex.parent / plugin["source"]["path"]).resolve() == codex


def test_packages_use_the_configured_workspace_and_daemon_socket(tmp_path: Path) -> None:
    socket = tmp_path / "run" / "rosclawd.sock"
    workspace = tmp_path / "workspace"
    plugins = build_harness_plugins(
        tmp_path, sys.executable, "1.3.0", daemon_socket=socket, workspace=workspace
    )
    for plugin in plugins:
        config = json.loads((plugin / ".mcp.json").read_text())
        env = config["mcpServers"]["rosclaw"]["env"]
        assert env["ROSCLAW_DAEMON_SOCKET"] == str(socket)
        assert env["ROSCLAW_HOME"] == str(workspace)
        if plugin == plugins[0]:
            forwarded = config["mcpServers"]["rosclaw"]["env_vars"]
            assert "ROSCLAW_DAEMON_UID" in forwarded
            assert set(env).isdisjoint(forwarded)


def test_installed_command_pins_environment_and_only_writes_requested_guide(tmp_path):
    from rosclaw import __version__, entrypoint

    project = tmp_path / "project"
    project.mkdir()
    notes = project / "AGENTS.md"
    notes.write_text("Keep this.\n")
    for name in ("first", "second"):
        output = tmp_path / name
        assert (
            entrypoint._dispatch(["agent", "plugins", str(output), "--project-root", str(project)])
            == 0
        )
        plugin = output / "codex/rosclaw-harness"
        manifest = json.loads((plugin / ".codex-plugin/plugin.json").read_text())
        assert manifest["version"] == __version__
        assert (plugin / "LICENSE").read_text() == (
            Path(__file__).parents[2] / "LICENSE"
        ).read_text()
        server = json.loads((plugin / ".mcp.json").read_text())["mcpServers"]["rosclaw"]
        assert server["command"] == sys.executable
        assert server["args"][:2] == ["-m", "rosclaw.entrypoint"]
        assert list(project.iterdir()) == [notes]
        assert notes.read_text().startswith("Keep this.\n")
        # This block is loaded even for projects doing unrelated work.
        assert len(notes.read_bytes()) < 1024
        assert "recording_search" not in notes.read_text()
        for field in ("request_action", "TASK_VERIFIED", "get_action_status", "request_guarded_action"):
            assert field in notes.read_text()
        assert notes.read_text().count("rosclaw://daemon/status") == 1
        assert notes.read_text().count("rosclaw://history/{body_id}/{domain}/{final_state}") == 1
        for uri in ("daemon/status", "history/{body_id}/{domain}/{final_state}"):
            arguments = json.dumps({"server": "rosclaw", "uri": f"rosclaw://{uri}"}, separators=(",", ":"))
            assert arguments in notes.read_text()
        for field in ("daemon_instance_id", "supervision_state", "daemon_blockers", "error.code"):
            assert field in notes.read_text()


def test_plugin_conflicts_preserve_project_and_other_hosts(tmp_path):
    from rosclaw import entrypoint

    path = tmp_path / "AGENTS.md"
    path.write_text("Original\n")
    output = tmp_path / "plugins"
    args = ["agent", "plugins", str(output), "--project-root", str(tmp_path)]
    (output / "claude").mkdir(parents=True)
    (output / "claude/rosclaw-harness").symlink_to(tmp_path / "missing")
    assert entrypoint._dispatch(args) == 1
    assert not (output / "codex").exists()
    assert path.read_text() == "Original\n"
    path.unlink()
    path.symlink_to(tmp_path / "missing")
    assert entrypoint._dispatch(["agent", "plugins", str(tmp_path / "new"), *args[-2:]]) == 1
    assert not (tmp_path / "new").exists()
    assert path.is_symlink()


def test_published_memory_example_matches_physical_contract(tmp_path):
    from rosclaw.contracts.physical_memory import PhysicalMemoryQuery

    codex, _ = build_harness_plugins(tmp_path, sys.executable, __version__, module=True)
    skill = (codex / "skills/rosclaw-robot/SKILL.md").read_text()
    example = skill.split("```json\n", 1)[1].split("\n```", 1)[0]
    query = PhysicalMemoryQuery.model_validate(json.loads(example)["query"])
    assert query.episode_search is not None
    assert query.allowed_domains == ["SHADOW"]
    fault_example = skill.split("```json\n", 2)[2].split("\n```", 1)[0]
    arguments = json.loads(fault_example)["query"]
    fault = PhysicalMemoryQuery.model_validate(arguments)
    assert fault.episode_search.fault_code is not None
    assert fault.episode_search.final_state is None
    assert "final_state" not in arguments["episode_search"]


def test_codex_forwards_daemon_and_memory_configuration_by_name_only(tmp_path, monkeypatch):
    import tomllib

    from rosclaw.agent.detectors import build_project_profile
    from rosclaw.agent.templates import render_codex_config_toml

    names = {
        "ROSCLAW_DAEMON_UID", "ROSCLAW_DAEMON_SOCKET", "ROSCLAW_HOME",
        "ROSCLAW_MEMORY_SCOPE", "ROSCLAW_MEMORY_SEEKDB_URL", "ROSCLAW_PRACTICE_DATA_ROOT",
        "ROSCLAW_PC_SOCKET", "ROSCLAW_PC_SCOPE", "ROSCLAW_PC_READ_TOKEN",
    }
    for name in names:
        monkeypatch.setenv(name, "fixture-do-not-persist")
    codex, claude = build_harness_plugins(tmp_path, sys.executable, __version__, module=True)
    profile = build_project_profile(project_root=tmp_path, transport="stdio")
    config = render_codex_config_toml(profile)
    project = tomllib.loads(config)["mcp_servers"]["rosclaw"]
    plugin = json.loads((codex / ".mcp.json").read_text())["mcpServers"]["rosclaw"]
    assert names <= set(project["env_vars"])
    assert set(plugin["env_vars"]) == names
    assert "env_vars" not in json.loads((claude / ".mcp.json").read_text())["mcpServers"]["rosclaw"]
    assert "fixture-do-not-persist" not in config
    for path in tmp_path.rglob("*.json"):
        assert "fixture-do-not-persist" not in path.read_text()


def test_codex_startup_barrier_is_explicit_and_codex_only(tmp_path):
    from rosclaw import entrypoint

    for required in (False, True):
        output = tmp_path / str(required)
        args = ["agent", "plugins", str(output)]
        if required:
            args.append("--require-codex-mcp")
        assert entrypoint._dispatch(args) == 0
        for host in ("codex", "claude"):
            path = output / host / "rosclaw-harness" / ".mcp.json"
            server = json.loads(path.read_text())["mcpServers"]["rosclaw"]
            if required and host == "codex":
                assert server["required"] is True
            else:
                assert "required" not in server
