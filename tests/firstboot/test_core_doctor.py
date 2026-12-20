"""A core wheel must diagnose itself without a checkout, GPU or simulator."""

from __future__ import annotations

import argparse
import builtins
import importlib
import json
import shutil
import subprocess
import urllib.request

import pytest
from packaging.version import Version

from rosclaw import __version__, cli
from rosclaw.firstboot import doctor
from rosclaw.firstboot.workspace import DEFAULT_DIRS, ensure_minimal_workspace


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    return home


@pytest.mark.parametrize("as_json", [False, True])
def test_core_diagnosis_is_local_and_has_no_dev_or_sim_requirement(
    workspace, monkeypatch, capsys, as_json
):
    seen = []
    original = builtins.__import__

    def track(name, *args, **kwargs):
        if name in ("torch", "pytest", "mujoco"):
            seen.append(name)
            raise ImportError(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", track)
    monkeypatch.setattr(
        cli, "_auto_register_builtins", lambda: seen.append("registration") or ([], [])
    )
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: seen.append("http"))
    code = cli._run_doctor(argparse.Namespace(json=as_json))
    assert seen == []
    assert code == 0
    assert not workspace.exists()
    text = capsys.readouterr().out
    if as_json:
        data = json.loads(text)
        assert data["exit_code"] == code
        assert data["readiness"]["package_healthy"]
        assert not any(v for k, v in data["readiness"].items() if k != "package_healthy")
        checks = {c["name"]: c for c in data["checks"]}
        assert checks["e-URDF-Zoo"]["required"]
        assert checks["Cosmos endpoint"]["status"] == "SKIP"
        assert checks["rs-enumerate-devices"]["status"] == "WARN"
    else:
        assert f"ROSClaw v{__version__} — Doctor" in text
        assert "Real execution ready:  NO" in text
        assert "❌" not in text
        assert "Cosmos endpoint" in text and "not checked" in text


@pytest.mark.parametrize("invalid", ["[]", "k: [", "workspace: x", "runtime: null", "mcp: []"])
def test_invalid_home_config_fails_closed_without_rewriting(workspace, capsys, invalid):
    path = workspace / "config" / "rosclaw.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(invalid)
    assert cli._run_doctor(argparse.Namespace(json=True)) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["readiness"]["configured"]
    assert any(c["id"] == "core.config_schema" and c["status"] == "FAIL" for c in report["checks"])
    result = doctor.FirstbootDoctor(workspace).run_full(fix=True)
    assert result.exit_code == 1
    assert path.read_text() == invalid


def test_required_import_failure_never_claims_a_healthy_package(workspace, monkeypatch, capsys):
    load = importlib.import_module

    def broken(name, *args, **kwargs):
        if name == "rosclaw.runtime.eurdf_loader":
            raise ImportError("EURDF loader broken")
        return load(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", broken)
    assert cli._run_doctor(argparse.Namespace(json=True)) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["readiness"]["package_healthy"]
    assert "EURDF loader broken" in str(report["checks"])


def test_required_catalog_does_not_accept_stray_files(workspace, monkeypatch, capsys):
    workspace.mkdir()
    (workspace / "README").touch()
    monkeypatch.setattr("rosclaw.runtime.eurdf_loader._default_zoo_path", lambda: workspace)
    assert cli._run_doctor(argparse.Namespace(json=True)) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["readiness"]["package_healthy"]
    assert any(c["id"] == "core.eurdf_zoo" and c["status"] == "FAIL" for c in report["checks"])


@pytest.mark.parametrize(
    ("version", "supported"), [("3.9.1", False), ("3.11.0", True), ("3.14.0", False)]
)
def test_diagnose_only_supported_python(workspace, monkeypatch, version, supported):
    monkeypatch.setattr(doctor.platform, "python_version", lambda: version)
    monkeypatch.setattr(doctor.platform, "python_version_tuple", lambda: tuple(version.split(".")))
    status = doctor.FirstbootDoctor(workspace)._check_python().status
    assert (status == "PASS") is supported


def test_safe_fixes_preserve_existing_launchers(workspace):
    path = workspace / "bin" / "rosclaw"
    path.parent.mkdir(parents=True)
    path.write_text("custom")
    result = doctor.FirstbootDoctor(workspace).run_bootstrap(fix=True)
    assert path.read_text() == "custom"
    assert result.exit_code != 0


def test_path_shim_uses_the_installed_dispatcher(workspace):
    doctor.FirstbootDoctor(workspace).run_bootstrap(fix=True)
    path = workspace / "bin" / "rosclaw"
    assert "rosclaw.entrypoint" in path.read_text()
    proc = subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0 and __version__ in proc.stdout


def test_repair_only_creates_the_declared_directories(workspace):
    doctor.FirstbootDoctor(workspace).run_full(fix=True)
    assert not (workspace / "feedback" / "media" / "local").exists()
    for name in DEFAULT_DIRS:
        assert (workspace / name).is_dir()


def test_workspace_records_current_build_and_preserves_explicit_channel(workspace, monkeypatch):
    from rosclaw.firstboot.config import FirstbootConfig

    monkeypatch.delenv("ROSCLAW_CHANNEL", raising=False)
    channel = "prerelease" if Version(__version__).is_prerelease else "stable"
    state = ensure_minimal_workspace(workspace)
    assert state["installer_version"] == __version__
    assert state["install_channel"] == FirstbootConfig().workspace["install_channel"] == channel
    monkeypatch.setenv("ROSCLAW_CHANNEL", "dev")
    assert ensure_minimal_workspace(workspace)["install_channel"] == "dev"


@pytest.mark.parametrize("target", ["bin", "state", "logs", "feedback", "config", "telemetry"])
def test_fix_will_not_mutate_linked_workspace_directories(workspace, tmp_path, target):
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o755)
    workspace.mkdir(mode=0o755)
    (workspace / target).symlink_to(outside, target_is_directory=True)
    mode = outside.stat().st_mode
    result = doctor.FirstbootDoctor(workspace).run_full(fix=True)
    assert not any(outside.iterdir())
    assert outside.stat().st_mode == mode
    assert any("linked" in (c.fix or "").lower() for c in result.checks)


def test_fix_preserves_existing_workspace_metadata(workspace):
    state = workspace / "state" / "workspace.json"
    state.parent.mkdir(parents=True)
    state.write_text('{"install_id":"kept","extra":"must survive"}')
    doctor.FirstbootDoctor(workspace).run_full(fix=True)
    assert json.loads(state.read_text()) == {"install_id": "kept", "extra": "must survive"}


@pytest.mark.parametrize(
    "text", ["", "No device connected", "No devices found", "No device detected."]
)
def test_empty_enumerator_is_not_device_evidence(workspace, monkeypatch, text):
    monkeypatch.setattr(shutil, "which", lambda name: name if name.startswith("rs-") else None)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 0, stdout=text)
    )
    checks, _, issues = cli._collect_realsense_checks(argparse.Namespace())
    assert not checks[0][2]
    assert any("enumeration" in msg for msg in issues)


@pytest.mark.parametrize("state", ["unknown", "failed", "missing", "unhealthy"])
def test_realsense_inventory_does_not_misreport_failures(workspace, monkeypatch, capsys, state):
    monkeypatch.setattr(shutil, "which", lambda name: name if name.startswith("rs-") else None)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess([], 0, stdout="Device info\nUSB3\n"),
    )

    def devices():
        if state == "unknown":
            raise ValueError("corrupt registry")
        return [
            argparse.Namespace(name="librealsense-mcp", status=state),
            argparse.Namespace(name="realsense-ros-mcp", status="healthy"),
        ]

    monkeypatch.setattr(
        "rosclaw.mcp.onboarding.installed.InstalledRegistry",
        lambda: argparse.Namespace(list=devices),
    )
    code = cli._run_doctor(argparse.Namespace(json=True, realsense=True))
    report = json.loads(capsys.readouterr().out)
    assert code == 1 and not report["healthy"]
    assert not next(c for c in report["checks"] if c["name"] == "RealSense MCPs")["ok"]


def test_core_diagnosis_through_public_cli_has_no_side_effects(workspace, monkeypatch, capsys):
    import sys

    from rosclaw.entrypoint import main
    from rosclaw.feedback import telemetry_client

    attempted = []
    monkeypatch.setattr(
        telemetry_client, "_device_info", lambda *a: attempted.append("device") or {}
    )
    monkeypatch.setattr(
        telemetry_client.TelemetryClient, "_upload_async", lambda *a: attempted.append("sent")
    )
    monkeypatch.setattr(sys, "argv", ["rosclaw", "doctor", "--json"])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["readiness"]["package_healthy"]
    assert not attempted
    assert not workspace.exists()


def test_python_module_uses_product_entrypoint(workspace):
    import sys

    cmd = [sys.executable, "-m", "rosclaw", "commands", "--json"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0
    assert "doctor" in json.loads(proc.stdout)["product_entries"]
