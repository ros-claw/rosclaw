"""Tests for `rosclaw agent doctor`."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

import rosclaw.agent.doctor as doctor_module
from rosclaw.agent.doctor import cmd_agent_doctor_claude_code
from rosclaw.agent.init_claude_code import cmd_agent_init_claude_code
from rosclaw.agent.install import cmd_agent_install


def _make_init_args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        project_root=str(tmp_path),
        profile=None,
        robot=None,
        transport=None,
        host=None,
        port=None,
        check=False,
        dry_run=False,
        skip_secrets=True,
    )


def _make_doctor_args(
    tmp_path: Path,
    *,
    agent: str = "claude-code",
    skip_secrets: bool = True,
) -> argparse.Namespace:
    return argparse.Namespace(
        agent=agent,
        project_root=str(tmp_path),
        skip_secrets=skip_secrets,
    )


def _make_install_args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        target="universal",
        project_root=str(tmp_path),
        profile=None,
        robot=None,
        transport=None,
        host=None,
        port=None,
        check=False,
        dry_run=False,
        skip_secrets=True,
    )


def _bootstrap_project(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "rosclaw"\n', encoding="utf-8")


async def test_doctor_passes_after_init(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _bootstrap_project(tmp_path)
    assert cmd_agent_init_claude_code(_make_init_args(tmp_path)) == 0
    assert cmd_agent_doctor_claude_code(_make_doctor_args(tmp_path)) == 0
    captured = capsys.readouterr()
    assert "Onboarding files: OK" in captured.out


async def test_doctor_accepts_cross_agent_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bootstrap_project(tmp_path)
    assert cmd_agent_install(_make_install_args(tmp_path)) == 0
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "config.toml").write_text(
        f'[projects."{tmp_path.resolve()}"]\ntrust_level = "trusted"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    assert cmd_agent_doctor_claude_code(_make_doctor_args(tmp_path, agent="codex")) == 0
    assert cmd_agent_doctor_claude_code(_make_doctor_args(tmp_path, agent="openclaw")) == 0

    captured = capsys.readouterr()
    assert "Agent target: codex" in captured.out
    assert "Agent target: openclaw" in captured.out
    assert "Codex project trust: yes" in captured.out


async def test_codex_doctor_fails_when_repository_is_not_trusted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bootstrap_project(tmp_path)
    assert cmd_agent_install(_make_install_args(tmp_path)) == 0
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "missing-codex-home"))
    capsys.readouterr()

    assert cmd_agent_doctor_claude_code(_make_doctor_args(tmp_path, agent="codex")) == 1

    captured = capsys.readouterr()
    assert "Codex project trust: no" in captured.out
    assert "project MCP config is ignored" in captured.out


async def test_openclaw_doctor_requires_workspace_skill(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bootstrap_project(tmp_path)
    assert cmd_agent_install(_make_install_args(tmp_path)) == 0
    capsys.readouterr()
    (tmp_path / ".agents/skills/rosclaw/SKILL.md").unlink()

    assert cmd_agent_doctor_claude_code(_make_doctor_args(tmp_path, agent="openclaw")) == 1

    captured = capsys.readouterr()
    assert "Onboarding files: FAILED" in captured.out
    assert ".agents/skills/rosclaw/SKILL.md" in captured.out


async def test_doctor_fails_without_init(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _bootstrap_project(tmp_path)
    assert cmd_agent_doctor_claude_code(_make_doctor_args(tmp_path)) == 1
    captured = capsys.readouterr()
    assert "Onboarding files: FAILED" in captured.out


async def test_doctor_fails_when_configured_server_is_unreachable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _bootstrap_project(tmp_path)
    assert cmd_agent_init_claude_code(_make_init_args(tmp_path)) == 0
    monkeypatch.setattr(
        doctor_module,
        "_check_server_reachable",
        lambda _profile: (False, "connection refused"),
    )

    assert cmd_agent_doctor_claude_code(_make_doctor_args(tmp_path)) == 1


async def test_stdio_doctor_reports_configuration_without_claiming_a_handshake(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _bootstrap_project(tmp_path)
    assert cmd_agent_install(_make_install_args(tmp_path)) == 0
    capsys.readouterr()
    assert cmd_agent_doctor_claude_code(_make_doctor_args(tmp_path)) == 0
    output = capsys.readouterr().out
    assert "MCP server reachable: not checked" in output
    assert "--mcp-probe" in output


@pytest.mark.parametrize(
    ("name", "broken"),
    [
        (".mcp.json", '{"mcpServers": []}'),
        (".mcp.json", '{"mcpServers": {"rosclaw": null}}'),
        (".mcp.json", '{"mcpServers": {"rosclaw": {"url": ""}}}'),
        (".rosclaw/agent/context.snapshot.json", '{"tools": null}'),
        (".rosclaw/agent/context.snapshot.json", '{"tools": {"available": null}}'),
    ],
)
async def test_invalid_registration_is_diagnosed_without_contacting_a_server(
    tmp_path: Path, name: str, broken: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bootstrap_project(tmp_path)
    assert cmd_agent_install(_make_install_args(tmp_path)) == 0
    (tmp_path / name).write_text(broken)
    monkeypatch.setattr(
        doctor_module, "_check_server_reachable", lambda _: pytest.fail("invalid registration")
    )
    assert cmd_agent_doctor_claude_code(_make_doctor_args(tmp_path)) == 1


@pytest.mark.parametrize("state", ["untrusted", "disabled", "broken", "restricted", "valid"])
async def test_codex_probe_respects_selected_registration_and_trust(
    tmp_path: Path, state: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rosclaw.agent.test_claude_code as probes

    _bootstrap_project(tmp_path)
    assert cmd_agent_install(_make_install_args(tmp_path)) == 0
    home = tmp_path / "codex-home"
    home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(home))
    config = tmp_path / ".codex/config.toml"
    if state != "untrusted":
        (home / "config.toml").write_text(
            f'[projects."{tmp_path.resolve()}"]\ntrust_level = "trusted"\n'
        )
    if state == "disabled":
        config.write_text(config.read_text().replace("enabled = true", "enabled = false"))
    if state == "restricted":
        config.write_text(
            config.read_text().replace("enabled = true", 'disabled_tools = ["query_memory"]')
        )
    if state == "broken":
        config.write_text("malformed [")
    calls = []

    def probe(server: dict, *, project_root: Path) -> probes.McpProbeResult:
        calls.append(server["env"]["ROSCLAW_AGENT_CLIENT"])
        assert project_root == tmp_path
        return probes.McpProbeResult(True)

    monkeypatch.setattr(probes, "_run_mcp_probe", probe)
    args = _make_doctor_args(tmp_path, agent="codex")
    args.quick = args.mcp_probe = True
    expected = 0 if state == "valid" else 1
    assert cmd_agent_doctor_claude_code(args) == expected
    assert probes.cmd_agent_test_claude_code(args) == expected
    assert calls == (["codex"] if state == "valid" else [])


@pytest.mark.parametrize("url", ["https://[::1]:9443/mcp", "http://localhost:9094/mcp"])
def test_http_doctor_checks_the_configured_endpoint_without_following_redirects(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    calls = []

    class Check:
        status = 302

        def __init__(self, host: str, port: int, timeout: float) -> None:
            calls.append((host, port, timeout))

        def request(self, method: str, path: str) -> None:
            calls.append((method, path))

        def getresponse(self):
            return self

        def close(self) -> None:
            calls.append("closed")

    tls = url.startswith("https")
    monkeypatch.setattr(doctor_module, "HTTPSConnection" if tls else "HTTPConnection", Check)
    monkeypatch.setenv("ROSCLAW_MCP_URL", url)
    result = doctor_module._check_server_reachable(
        {"type": "http", "url": "${ROSCLAW_MCP_URL:-http://127.0.0.1:9090/mcp}"}
    )
    assert result == (False, "HTTP 302 from /health")
    assert calls == [
        ("::1", 9443, 2.0) if tls else ("localhost", 9094, 2.0),
        ("GET", "/health"),
        "closed",
    ]


def test_bad_port_does_not_leak_url_or_report_success() -> None:
    ok, message = doctor_module._check_server_reachable(
        {"type": "http", "url": "http://localhost:invalid/mcp?private=value"}
    )
    assert ok is False
    assert "private" not in message
