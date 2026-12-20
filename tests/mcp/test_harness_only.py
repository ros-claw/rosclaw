"""Hardware installation never registers an alternate control path with an Agent."""

import argparse
import importlib.util
import json

import pytest

from rosclaw.mcp.onboarding import cli
from rosclaw.mcp.onboarding.health import HealthRunner
from rosclaw.mcp.onboarding.installer import InstallEngine
from rosclaw.mcp.onboarding.schema import HealthCheck
from rosclaw.mcp.onboarding.source_installer import install_from_local_path


def test_no_raw_adapter_call_or_runner_module(capsys):
    parser = argparse.ArgumentParser()
    cli.add_mcp_subparser(parser.add_subparsers())
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["call", "sensor", "start"])
    assert exc.value.code == 2
    assert not hasattr(cli, "dispatch_mcp_call")
    assert importlib.util.find_spec("rosclaw.mcp.onboarding.claude_merge") is None


@pytest.mark.parametrize(
    "existing",
    [
        None,
        b"not json",
        b'{"mcpServers":{"another":{}}}',
        b'{"mcpServers":{"rosclaw-unitree-g1":{"command":"mine"}}}',
    ],
)
def test_install_never_rewrites_agent_config(
    tmp_path, fake_home, monkeypatch_registry, monkeypatch, existing
):
    monkeypatch_registry.install("unitree-g1")
    monkeypatch.chdir(tmp_path)
    project = tmp_path / ".mcp.json"
    if existing is not None:
        project.write_bytes(existing)
    from rosclaw.mcp.onboarding.installer import PythonPackageInstaller

    monkeypatch.setattr(
        PythonPackageInstaller, "install", lambda *a, **kw: {"server_dir": str(tmp_path)}
    )
    result = InstallEngine(home=fake_home).install("unitree-g1", skip_body=True)
    assert result.success
    assert (project.read_bytes() if project.exists() else None) == existing
    assert not list(tmp_path.glob(".mcp.json.*"))
    assert not (fake_home / "mcp/bin/rosclaw-mcp-run").exists()
    assert "claude_result" not in result.to_dict() and "runner_script_path" not in result.to_dict()


def test_source_install_retires_shared_runner(tmp_path, fake_home):
    source = tmp_path / "sensor"
    source.mkdir()
    (source / "mcp_server.py").write_text("pass")
    assert install_from_local_path(source, home=fake_home, no_install_deps=True).success
    assert not (fake_home / "mcp/bin/rosclaw-mcp-run").exists()


@pytest.mark.parametrize("extra", [None, "managed", "raw", "runner", "canonical", "other"])
def test_agent_check_requires_single_harness_binding(
    tmp_path, fake_home, monkeypatch, unitree_manifest, extra
):
    monkeypatch.chdir(tmp_path)
    unitree_manifest.health.checks = [HealthCheck("managed", "agent")]
    runner = HealthRunner(home=fake_home)
    harness = {
        "command": "rosclaw",
        "args": ["mcp", "serve", "--transport", "stdio", "--tool-profile", "harness"],
    }
    raw = {"command": "rosclaw-mcp-run", "args": ["unitree-g1"], "x-rosclaw.managed": {}}
    servers = {"rosclaw": harness}
    if extra == "managed":
        servers["rosclaw-unitree-g1"] = raw
    if extra == "raw":
        servers.pop("rosclaw")
        servers["rosclaw-unitree-g1"] = raw
    if extra == "runner":
        servers["custom"] = {"command": "/older/bin/rosclaw-mcp-run"}
    if extra == "canonical":
        servers["another"] = harness
    if extra == "other":
        servers["files"] = {"command": "unrelated"}
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": servers}))
    result = runner.check(unitree_manifest.server_name, manifest=unitree_manifest)
    assert result.checks[0].passed == (extra in (None, "other"))
