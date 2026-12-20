"""Tests for the Hardware MCP staged installer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from rosclaw.mcp.onboarding.errors import (
    BindingError,
    InstallationError,
    PermissionDeniedError,
    PreflightError,
)
from rosclaw.mcp.onboarding.installer import InstallEngine, PythonPackageInstaller
from rosclaw.mcp.onboarding.schema import Artifact, McpManifest, PermissionDecl, Permissions


class _FakeInstaller:
    def install(
        self,
        manifest: McpManifest,
        artifact: Artifact,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        return {
            "server_dir": "/fake/server/dir",
            "command": "fake-install",
            "dry_run": dry_run,
        }


@pytest.fixture
def patched_select_installer(monkeypatch: pytest.MonkeyPatch) -> None:
    import rosclaw.mcp.onboarding.installer as installer_module

    monkeypatch.setattr(installer_module, "_select_installer", lambda artifact: _FakeInstaller())


def test_plan_returns_dry_run_info(unitree_manifest: McpManifest, fake_home: Path) -> None:
    engine = InstallEngine(home=fake_home)
    plan = engine.plan("unitree-g1")
    assert plan.manifest.id == "io.rosclaw.hardware.unitree-g1"
    assert plan.solved.version == "1.0.0"
    assert plan.installer_type == "python"
    assert plan.install_command is not None
    assert plan.body_patch.get("mcp_bindings.unitree_g1")
    assert plan.permission_state is not None


def test_install_dry_run_does_not_mutate(
    unitree_manifest: McpManifest,
    fake_home: Path,
    project_root: Path,
    monkeypatch_registry: Any,
    patched_select_installer: None,
) -> None:
    monkeypatch_registry.install("unitree-g1")
    body_path = fake_home / "body" / "body.yaml"
    body_path.parent.mkdir(parents=True, exist_ok=True)
    body_path.write_text("schema_version: rosclaw.body.v1\n", encoding="utf-8")

    engine = InstallEngine(home=fake_home, project_root=project_root)
    result = engine.install("unitree-g1", dry_run=True)

    assert result.success
    assert result.installed_record is not None
    assert result.installed_record.status == "planned"
    assert not (fake_home / "mcp" / "installed.yaml").exists()


def test_install_writes_registry_and_runtime(
    unitree_manifest: McpManifest,
    fake_home: Path,
    project_root: Path,
    monkeypatch_registry: Any,
    patched_select_installer: None,
) -> None:
    monkeypatch_registry.install("unitree-g1")
    body_path = fake_home / "body" / "body.yaml"
    body_path.parent.mkdir(parents=True, exist_ok=True)
    body_path.write_text("schema_version: rosclaw.body.v1\n", encoding="utf-8")

    engine = InstallEngine(home=fake_home, project_root=project_root)
    result = engine.install("unitree-g1", dry_run=False)

    assert result.success, result.errors
    assert result.runtime_config_path is not None
    assert result.runner_script_path is not None
    assert result.installed_record.status == "installed"
    assert result.claude_result is not None


def test_install_preflight_failure_aborts(
    fake_home: Path,
    project_root: Path,
    unitree_manifest: McpManifest,
) -> None:
    from rosclaw.mcp.onboarding.preflight import PreflightRunner

    class _FailingPreflight(PreflightRunner):
        def run(self, manifest: McpManifest, dry_run: bool = False):
            raise PreflightError("simulated preflight failure")

    engine = InstallEngine(
        home=fake_home,
        project_root=project_root,
        preflight_runner=_FailingPreflight(),
    )
    result = engine.install("unitree-g1", dry_run=True)
    assert not result.success
    assert "simulated preflight failure" in result.errors


def test_install_forbidden_permission_raises(
    fake_home: Path,
    project_root: Path,
    monkeypatch_registry: Any,
    patched_select_installer: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rosclaw.mcp.onboarding.hub_client import HubClient

    hub = HubClient(home=fake_home, offline=True)
    manifest = hub.fetch_manifest("io.rosclaw.hardware.unitree-g1")
    manifest.permissions = Permissions(
        required=[PermissionDecl(id="mcp:bad", level="forbidden_by_default")]
    )
    monkeypatch.setattr(hub, "fetch_manifest", lambda manifest_id, version=None: manifest)

    engine = InstallEngine(home=fake_home, project_root=project_root, hub=hub)
    with pytest.raises(PermissionDeniedError):
        engine.install("unitree-g1", dry_run=False)


def test_python_installer_dry_run_returns_command(unitree_manifest: McpManifest) -> None:
    artifact = Artifact(type="python", package="unitree-g1-mcp")
    installer = PythonPackageInstaller()
    info = installer.install(unitree_manifest, artifact, dry_run=True)
    assert info["dry_run"] is True
    assert "unitree-g1-mcp" in info["command"]


def test_failure_preserves_concurrent_body_edit_and_removes_new_records(
    fake_home,
    project_root,
    monkeypatch_registry,
    patched_select_installer,
    monkeypatch,
):
    monkeypatch_registry.install("unitree-g1")
    engine = InstallEngine(home=fake_home, project_root=project_root)
    body = engine.body_binding.resolver.body_yaml_path
    body.parent.mkdir(parents=True, exist_ok=True)
    body.write_text("schema_version: rosclaw.body.v1\n")
    updated = "schema_version: rosclaw.body.v1\nrobot: {serial: changed}\n"

    def fail(*args, **kwargs):
        body.write_text(updated)
        raise OSError("simulated registry failure")

    monkeypatch.setattr(engine.registry, "add", fail)
    with pytest.raises(InstallationError, match="simulated registry failure"):
        engine.install("unitree-g1")
    assert body.read_text() == updated
    assert not engine.lockfile.path.exists()
    assert not engine.permission_store.path.exists()
    assert not (fake_home / "mcp/runtime/unitree-g1.yaml").exists()
    assert not (fake_home / "mcp/bin/rosclaw-mcp-run").exists()
    assert not engine.claude_merge.mcp_json_path.exists()


@pytest.mark.parametrize("operation", ["plan", "install"])
def test_invalid_binding_rejected_before_install(
    fake_home,
    project_root,
    monkeypatch,
    unitree_manifest,
    operation,
):
    engine = InstallEngine(home=fake_home, project_root=project_root)
    solved = engine.version_solver.solve(unitree_manifest.id)
    solved.manifest.body_binding.template["installed_components"] = {"sensors": {}}
    monkeypatch.setattr(engine.version_solver, "solve", lambda *a, **kw: solved)
    monkeypatch.setattr(
        "rosclaw.mcp.onboarding.installer._select_installer",
        lambda *a: pytest.fail("artifact must not run"),
    )
    with pytest.raises(BindingError):
        getattr(engine, operation)("unitree-g1")


def test_post_publish_cleanup_cannot_undo_a_committed_connection(
    fake_home,
    project_root,
    monkeypatch_registry,
    patched_select_installer,
    monkeypatch,
):
    from rosclaw.mcp.onboarding.rollback import RollbackContext

    monkeypatch_registry.install("unitree-g1")
    engine = InstallEngine(home=fake_home, project_root=project_root)
    body = engine.body_binding.resolver.body_yaml_path
    body.parent.mkdir(parents=True, exist_ok=True)
    body.write_text("schema_version: rosclaw.body.v1\n")

    def failed_cleanup(_):
        raise OSError("cannot clean staging")

    monkeypatch.setattr(RollbackContext, "commit", failed_cleanup)
    result = engine.install("unitree-g1")
    assert result.success
    assert result.warnings and "staging" in result.warnings[0]
    assert "unitree_g1" in body.read_text()
    assert engine.registry.get("unitree-g1").status == "installed"


def test_skip_flags_apply_to_the_preview(fake_home, project_root):
    engine = InstallEngine(home=fake_home, project_root=project_root)
    result = engine.install("unitree-g1", dry_run=True, skip_body=True, skip_claude=True)
    assert result.binding_result is None
    assert result.installed_record.body_binding_key is None
    assert result.claude_result is None
    plan = engine.plan("unitree-g1", skip_body=True, skip_claude=True)
    assert not plan.body_patch
    assert plan.claude_action == "skip"


def test_select_installer_unsupported_type() -> None:
    from rosclaw.mcp.onboarding.errors import InstallationError
    from rosclaw.mcp.onboarding.installer import _select_installer

    with pytest.raises(InstallationError):
        _select_installer(Artifact(type="unsupported"))


def test_rollback_does_not_erase_concurrent_denial(
    fake_home, project_root, monkeypatch_registry, patched_select_installer, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from rosclaw.mcp.onboarding.permissions import PermissionStore

    monkeypatch_registry.install("unitree-g1")
    engine = InstallEngine(home=fake_home, project_root=project_root)
    permissions = PermissionStore(fake_home)
    started = Event()
    finished = Event()

    def deny():
        started.set()
        permissions.deny("camera", "read")
        finished.set()

    with ThreadPoolExecutor(1) as pool:
        tasks = []

        def fail(*args, **kwargs):
            tasks.append(pool.submit(deny))
            assert started.wait(3)
            finished.wait(0.3)
            raise OSError("fail before commit")

        monkeypatch.setattr(engine.registry, "add", fail)
        with pytest.raises(InstallationError, match="fail before commit"):
            engine.install("unitree-g1", skip_body=True, skip_claude=True)
        tasks[0].result(timeout=4)
    assert permissions.is_denied("camera", "read")
    assert list(permissions.load()) == ["camera"]
