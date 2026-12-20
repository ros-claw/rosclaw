"""Tests for MCP health protocol checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from rosclaw.mcp.onboarding.claude_merge import ClaudeMcpMerge
from rosclaw.mcp.onboarding.health import HealthRunner, _run_handshake_stdio
from rosclaw.mcp.onboarding.schema import HealthCheck, McpManifest

FIXTURES_DIR = Path(__file__).parent / "fixtures"
ECHO_SERVER = FIXTURES_DIR / "echo_mcp_server.py"


@pytest.fixture
def health_runner(
    fake_home: Path,
    project_root: Path,
    monkeypatch_registry: Any,
) -> HealthRunner:
    monkeypatch_registry.install("unitree-g1")
    return HealthRunner(
        home=fake_home,
        claude_merge=ClaudeMcpMerge(project_root=project_root),
    )


@pytest.fixture
def managed_mcp_json(
    project_root: Path,
    unitree_manifest: McpManifest,
) -> Path:
    merger = ClaudeMcpMerge(project_root=project_root)
    merger.merge(
        server_name=unitree_manifest.server_name,
        manifest_id=unitree_manifest.id,
        version=unitree_manifest.version,
        mcp_json_fragment=unitree_manifest.claude.mcp_json,
        dry_run=False,
    )
    return merger.mcp_json_path


def test_check_not_installed_server_returns_failed(
    fake_home: Path,
    project_root: Path,
) -> None:
    runner = HealthRunner(home=fake_home, claude_merge=ClaudeMcpMerge(project_root=project_root))
    report = runner.check("unitree-g1")
    assert report.overall == "failed"
    assert any(c.check_id == "installed" and not c.passed for c in report.checks)


def test_check_all_empty_registry_returns_empty(
    fake_home: Path,
    project_root: Path,
) -> None:
    runner = HealthRunner(home=fake_home, claude_merge=ClaudeMcpMerge(project_root=project_root))
    assert runner.check_all() == []


def test_protocol_check_resolvable_without_full(
    installed_unitree: None,
    health_runner: HealthRunner,
    unitree_manifest: McpManifest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "rosclaw.mcp.onboarding.health._command_resolvable",
        lambda cmd, env=None: (True, "/fake/python"),
    )
    report = health_runner.check(unitree_manifest.server_name, full=False)
    proto = next(c for c in report.checks if c.category == "protocol")
    assert proto.passed
    assert "resolvable" in proto.message


def test_protocol_full_handshake_success_mocked(
    installed_unitree: None,
    health_runner: HealthRunner,
    unitree_manifest: McpManifest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "rosclaw.mcp.onboarding.health._command_resolvable",
        lambda cmd, env=None: (True, "/fake/python"),
    )
    monkeypatch.setattr(
        "rosclaw.mcp.onboarding.health._run_handshake_stdio",
        lambda command, args, env, timeout: (True, "initialize OK"),
    )
    report = health_runner.check(unitree_manifest.server_name, full=True)
    proto = next(c for c in report.checks if c.category == "protocol")
    assert proto.passed
    assert "initialize OK" in proto.message


def test_protocol_full_handshake_failure_mocked(
    installed_unitree: None,
    health_runner: HealthRunner,
    unitree_manifest: McpManifest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "rosclaw.mcp.onboarding.health._command_resolvable",
        lambda cmd, env=None: (True, "/fake/python"),
    )
    monkeypatch.setattr(
        "rosclaw.mcp.onboarding.health._run_handshake_stdio",
        lambda command, args, env, timeout: (False, "timeout"),
    )
    report = health_runner.check(unitree_manifest.server_name, full=True)
    proto = next(c for c in report.checks if c.category == "protocol")
    assert not proto.passed


def test_protocol_real_stdio_handshake_success() -> None:
    """Spawn a real stdio MCP server and verify the handshake path."""
    ok, message = _run_handshake_stdio(
        command=sys.executable,
        args=[str(ECHO_SERVER)],
        env={},
        timeout_ms=5000,
    )
    assert ok, message
    assert "initialize OK" in message


def test_install_integrity_check_passes(
    installed_unitree: None,
    health_runner: HealthRunner,
    unitree_manifest: McpManifest,
) -> None:
    report = health_runner.check(unitree_manifest.server_name)
    integrity = next(c for c in report.checks if c.check_id == "install_integrity")
    assert integrity.passed


def test_agent_check_passes_when_managed(
    installed_unitree: None,
    health_runner: HealthRunner,
    unitree_manifest: McpManifest,
    managed_mcp_json: Path,
) -> None:
    assert managed_mcp_json.exists()
    unitree_manifest.health.checks = [HealthCheck(id="managed", category="agent")]
    report = health_runner.check(unitree_manifest.server_name, manifest=unitree_manifest)
    assert report.checks[0].passed
    managed_mcp_json.unlink()
    report = health_runner.check(unitree_manifest.server_name, manifest=unitree_manifest)
    assert not report.checks[0].passed


@pytest.mark.parametrize("category", ["hardware", "safety"])
@pytest.mark.parametrize("required", [True, False])
def test_device_checks_never_report_success_without_a_probe(
    health_runner: HealthRunner, unitree_manifest: McpManifest, category: str, required: bool
) -> None:
    unitree_manifest.health.checks = [HealthCheck("device", category, required)]
    quick = health_runner.check(unitree_manifest.server_name, manifest=unitree_manifest)
    assert quick.skipped == ["device"] and not quick.checks
    assert quick.overall == "degraded"
    assert quick.summarize()["skipped"] == ["device"]

    full = health_runner.check(unitree_manifest.server_name, manifest=unitree_manifest, full=True)
    assert full.overall == ("failed" if required else "degraded")
    assert not full.skipped and not full.checks[0].passed
    assert "unsupported" in full.checks[0].message.lower()
    assert full.summarize()["passed"] == 0


@pytest.mark.parametrize("as_json", [True, False])
def test_full_health_cli_fails_unsupported_required_device_check(
    installed_unitree: None,
    health_runner: HealthRunner,
    unitree_manifest: McpManifest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    as_json: bool,
) -> None:
    from rosclaw.mcp.onboarding.cli import dispatch_mcp_health

    unitree_manifest.health.checks = [HealthCheck("proof", "safety")]
    monkeypatch.setattr(type(health_runner.hub), "fetch_manifest", lambda *_: unitree_manifest)
    args = argparse.Namespace(server_name=unitree_manifest.server_name, full=True, json=as_json)
    assert dispatch_mcp_health(args) == 1
    output = capsys.readouterr().out
    if as_json:
        (report,) = json.loads(output)
        assert report["overall"] == "failed"
        assert report["checks"][0]["passed"] is False
        assert report["checks"][0]["check_id"] == "proof"
    else:
        assert "[FAIL]" in output and "proof" in output and "[PASS]" not in output


def test_health_cli_reads_selected_project(
    installed_unitree: None,
    health_runner: HealthRunner,
    unitree_manifest: McpManifest,
    managed_mcp_json: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from rosclaw.mcp.onboarding.cli import dispatch_mcp_health

    unitree_manifest.health.checks = [HealthCheck("managed", "agent")]
    monkeypatch.setattr(type(health_runner.hub), "fetch_manifest", lambda *_: unitree_manifest)
    args = argparse.Namespace(
        server_name=unitree_manifest.server_name,
        full=False,
        json=True,
        project_root=managed_mcp_json.parent,
    )
    assert dispatch_mcp_health(args) == 0
    assert json.loads(capsys.readouterr().out)[0]["overall"] == "ok"
    args.project_root = managed_mcp_json.parent.parent
    assert dispatch_mcp_health(args) == 1


@pytest.mark.parametrize("source_type", ["git", "local_path"])
def test_source_health_reports_protocol_scope(
    installed_unitree: None,
    health_runner: HealthRunner,
    unitree_manifest: McpManifest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    source_type: str,
) -> None:
    from rosclaw.mcp.onboarding.cli import dispatch_mcp_health

    record = health_runner.registry.get(unitree_manifest.server_name)
    assert record is not None
    record.extra["source_type"] = source_type
    health_runner.registry.add(record)
    monkeypatch.setattr(
        "rosclaw.mcp.onboarding.stdio_client.list_server_tools", lambda *a, **kw: []
    )
    args = argparse.Namespace(server_name=record.server_name, full=True, json=True)
    assert dispatch_mcp_health(args) == 0
    (report,) = json.loads(capsys.readouterr().out)
    assert report["scope"] == "protocol" and report["healthy"] is True
    args.json = False
    assert dispatch_mcp_health(args) == 0
    assert "tool discovery only" in capsys.readouterr().out


def test_missing_checks_and_unknown_install_check_do_not_pass(
    health_runner: HealthRunner,
    unitree_manifest: McpManifest,
) -> None:
    for checks, expected in [([], "degraded"), ([HealthCheck("new_probe", "install")], "failed")]:
        unitree_manifest.health.checks = checks
        report = health_runner.check(unitree_manifest.server_name, manifest=unitree_manifest)
        assert report.overall == expected
        assert report.summarize()["passed"] == 0


def test_denied_required_permission_is_unhealthy(
    health_runner: HealthRunner,
    unitree_manifest: McpManifest,
) -> None:
    unitree_manifest.health.checks = [HealthCheck("permissions", "permissions")]
    server = unitree_manifest.server_name
    for permission in unitree_manifest.permissions.required:
        health_runner.permission_store.grant(server, permission.id)
    assert health_runner.check(server, manifest=unitree_manifest).overall == "ok"
    optional = unitree_manifest.permissions.optional[0]
    optional.level = "forbidden_by_default"
    health_runner.permission_store.grant(server, optional.id)
    assert health_runner.check(server, manifest=unitree_manifest).overall == "failed"
    health_runner.permission_store.deny(server, optional.id)
    assert health_runner.check(server, manifest=unitree_manifest).overall == "ok"
    health_runner.permission_store.deny(server, "mcp:prompts:read")
    report = health_runner.check(server, manifest=unitree_manifest)
    assert report.overall == "failed"
    assert "denied" in report.checks[0].message


def test_health_report_to_dict(unitree_manifest: McpManifest) -> None:
    from rosclaw.mcp.onboarding.health import HealthReport, HealthResult

    report = HealthReport(
        server_name=unitree_manifest.server_name,
        checks=[HealthResult(check_id="x", category="install", passed=True, required=True)],
    )
    data = report.to_dict()
    assert data["overall"] == "unknown"
    assert data["checks"][0]["check_id"] == "x"


def test_health_overall_calculation(unitree_manifest: McpManifest) -> None:
    from rosclaw.mcp.onboarding.health import HealthReport, HealthResult

    report = HealthReport(server_name=unitree_manifest.server_name)
    report.checks = [
        HealthResult(check_id="a", category="install", passed=True, required=True),
        HealthResult(check_id="b", category="install", passed=False, required=False),
    ]
    assert report._calculate_overall(report.checks) == "degraded"

    report.checks.append(
        HealthResult(check_id="c", category="install", passed=False, required=True),
    )
    assert report._calculate_overall(report.checks) == "failed"


def test_unknown_check_category_fails(
    unitree_manifest: McpManifest,
    fake_home: Path,
    project_root: Path,
) -> None:
    manifest = unitree_manifest
    manifest.health.checks = [HealthCheck(id="weird", category="unknown_category", required=True)]
    runner = HealthRunner(home=fake_home, claude_merge=ClaudeMcpMerge(project_root=project_root))
    report = runner.check(unitree_manifest.server_name, manifest=manifest)
    check = report.checks[0]
    assert not check.passed
    assert "Unknown check category" in check.message
