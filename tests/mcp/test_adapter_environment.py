"""Only explicit, reviewed sources can prepare adapter dependencies."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from rosclaw.mcp.cli import dispatch_mcp_argv
from rosclaw.mcp.onboarding import source_installer as source
from rosclaw.mcp.onboarding.errors import InstallationError, PreflightError
from rosclaw.mcp.onboarding.installer import PythonPackageInstaller
from rosclaw.mcp.onboarding.preflight import PreflightRunner
from rosclaw.mcp.onboarding.runner import generate_runtime_config
from rosclaw.mcp.onboarding.schema import PreflightCheck

from .test_source_installer_revision import _local_source


def _install(*args):
    return dispatch_mcp_argv(["mcp", "install", *args, "--json"])


@pytest.mark.parametrize(
    "flags",
    [
        ["--offline", "--from-git", "https://example.invalid/mcp"],
        ["--offline", "--local-path", "."],
        ["--local-path", ".", "--from-git", "other"],
        ["--local-path", ".", "--revision", "main"],
        ["--local-path", ".", "--version", "2"],
        ["--local-path", ".", "--venv", "unknown"],
        ["--local-path", ".", "--python", "missing/bin/python"],
        ["--local-path", ".", "--python", sys.executable, "--venv", sys.prefix],
        ["unitree-g1", "--offline", "--python", sys.executable],
        ["unitree-g1", "--offline", "--revision", "1.0.0"],
        ["unitree-g1", "--offline", "--no-install-deps"],
    ],
)
@pytest.mark.parametrize("dry", [False, True])
def test_invalid_install_options_fail_before_writing_or_fetching(flags, dry, fake_home, capsys):
    with (
        patch.object(source, "install_from_local_path") as local,
        patch.object(source, "install_from_git") as git,
        patch("rosclaw.mcp.onboarding.installer.InstallEngine.install") as registry,
    ):
        assert _install(*flags, *(["--dry-run"] if dry else [])) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "MCP_INSTALL_OPTIONS"
    assert not (git.called or local.called or registry.called)
    assert not list(fake_home.iterdir())


def test_local_offline_uses_selected_environment(tmp_path, fake_home, capsys, monkeypatch):
    adapter = _local_source(tmp_path, "1")
    (adapter / "requirements.txt").write_text("offline-only\n")
    virtual = tmp_path / "env"
    (virtual / "bin").mkdir(parents=True)
    (virtual / "bin/python").symlink_to(sys.executable)
    (virtual / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
    calls = []
    old = source._run

    def checked(args, *a, **kw):
        calls.append(args[0])
        return old(args, *a, **kw)

    monkeypatch.setattr(source, "_run", checked)
    monkeypatch.chdir(tmp_path)
    assert (
        _install(
            "sensor",
            "--venv",
            "env",
            "--offline",
            "--local-path",
            str(adapter),
            "--no-install-deps",
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["success"]
    assert set(calls) <= {"git"}
    wrapper = fake_home / "mcp/installed/sensor/run_server.py"
    assert str(virtual / "bin/python") in wrapper.read_text()


def test_unavailable_python_never_publishes_an_installation(tmp_path, fake_home):
    result = source.install_from_local_path(
        _local_source(tmp_path, "1"),
        "sensor",
        fake_home,
        python=str(tmp_path / "missing"),
        no_install_deps=True,
    )
    assert not result.success and result.errors
    assert not (fake_home / "mcp/installed.yaml").exists()


def test_source_dependency_failure_cannot_mutate_the_host_or_leave_a_partial_env(
    tmp_path, fake_home, monkeypatch
):
    project = _local_source(tmp_path, "1")
    (project / "requirements.txt").write_text("unavailable==0.0.0\n")
    pip = []
    real = source._run

    def spy(args, *a, **kw):
        if "pip" in args:
            pip.append(Path(args[0]))
            return subprocess.CompletedProcess(args, 1, "", "private-download-url")
        return real(args, *a, **kw)

    monkeypatch.setattr(source, "_run", spy)
    result = source.install_from_local_path(project, "sensor", fake_home)
    assert not result.success and result.errors
    assert len(pip) == 1 and pip[0].is_relative_to(fake_home)
    assert not pip[0].parent.parent.exists()
    assert "private-download-url" not in str(result.errors)


@pytest.mark.parametrize("dry", [False, True])
def test_no_shell_commands_in_preflight(unitree_manifest, dry):
    unitree_manifest.install.preflight = [PreflightCheck("python_version", "echo unrelated")]
    with patch("subprocess.run") as runner:
        runner.return_value = subprocess.CompletedProcess([], 0, "", "")
        with pytest.raises(PreflightError):
            PreflightRunner().run(unitree_manifest, dry_run=dry)
    assert not runner.called


def test_no_install_command_from_manifest(unitree_manifest):
    unitree_manifest.artifact.install = "echo unrelated"
    with patch("subprocess.run") as runner:
        runner.return_value = subprocess.CompletedProcess([], 0, "", "")
        with pytest.raises(InstallationError):
            PythonPackageInstaller().install(unitree_manifest, unitree_manifest.artifact)
        assert not runner.called
    info = PythonPackageInstaller().install(
        unitree_manifest, unitree_manifest.artifact, dry_run=True
    )
    assert "unrelated" not in info["command"]


def test_installed_package_is_launched_with_isolated_interpreter(unitree_manifest):
    transport = generate_runtime_config(unitree_manifest)["transport"]
    assert transport["command"] == sys.executable
    assert transport["args"][:2] == ["-I", "-m"]


def test_removed_interpreter_disables_source_transport(tmp_path, fake_home):
    from rosclaw.mcp.onboarding.stdio_client import McpStdioError, load_runtime_config

    adapter = _local_source(tmp_path, "1")
    executable = tmp_path / "test-python"
    executable.symlink_to(sys.executable)
    result = source.install_from_local_path(
        adapter, "sensor", fake_home, python=str(executable), no_install_deps=True
    )
    assert result.success
    assert load_runtime_config("sensor", fake_home)
    executable.unlink()
    with pytest.raises(McpStdioError, match="MCP_INTERPRETER_UNAVAILABLE"):
        load_runtime_config("sensor", fake_home)


def test_python_adapter_cannot_register_from_working_directory(
    unitree_manifest, tmp_path, monkeypatch
):
    from importlib import metadata
    from unittest.mock import Mock

    package = tmp_path / "rosclaw_mcp_unitree_g1"
    package.mkdir()
    entry = package / "server.py"
    entry.write_text("pass")
    record = Mock(version=unitree_manifest.version, files=[entry.relative_to(tmp_path)])
    record.locate_file.return_value = entry
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(metadata, "distribution", lambda name: record)
    with pytest.raises(InstallationError):
        PythonPackageInstaller().install(unitree_manifest, unitree_manifest.artifact)


@pytest.mark.parametrize("case", ["missing", "link"])
def test_adapter_missing_dependencies_cannot_silently_launch_from_the_host(
    case, tmp_path, fake_home
):
    adapter = _local_source(tmp_path, "1")
    (adapter / "server.py").unlink()
    if case == "link":
        (adapter / "server.py").symlink_to(sys.executable)
    result = source.install_from_local_path(adapter, "sensor", fake_home, no_install_deps=True)
    assert not result.success
    assert not (fake_home / "mcp/installed.yaml").exists()


def test_real_isolated_adapter_upgrade_preserves_working_deployment(tmp_path, fake_home):
    """Use local wheels only. The host must never import the new distribution."""
    import importlib.util
    import zipfile

    from rosclaw.adapter_registry import InstalledRegistry
    from rosclaw.mcp.onboarding.stdio_client import McpStdioError, load_runtime_config

    name = "rosclaw_test_adapter_dependency"
    wheel = tmp_path / f"{name}-1.0-py3-none-any.whl"
    prefix = f"{name}-1.0.dist-info"
    with zipfile.ZipFile(wheel, "w") as handle:
        handle.writestr(f"{name}.py", 'VALUE = "private"')
        handle.writestr(
            f"{prefix}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n"
        )
        handle.writestr(
            f"{prefix}/WHEEL",
            "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        handle.writestr(
            f"{prefix}/RECORD",
            "".join(f"{path},,\n" for path in [*handle.namelist(), f"{prefix}/RECORD"]),
        )
    project = _local_source(tmp_path, "1")
    (project / "requirements.txt").write_text(f"--no-index\n{wheel.as_uri()}\n")
    (project / "server.py").write_text(f"import {name}\nprint({name}.VALUE)")
    assert importlib.util.find_spec(name) is None
    first = source.install_from_local_path(project, "sensor", fake_home)
    assert first.success, first.errors
    registry = InstalledRegistry(fake_home)
    initial = registry.get("sensor")
    env = Path(initial.extra["managed_environment"])
    wrapper = env.parent / "run_server.py"
    assert Path(initial.extra["adapter_python"]) == env / "bin/python"
    assert env.parent == fake_home / "mcp/installed/sensor"
    second = _local_source(tmp_path, "2")
    (second / "requirements.txt").write_text("--no-index\nmissing-package-for-test==0\n")
    failed = source.install_from_local_path(second, "sensor", fake_home)
    assert not failed.success
    assert registry.get("sensor") == initial
    assert list(env.parent.glob("venv-*")) == [env]
    assert subprocess.check_output([sys.executable, str(wrapper)], text=True).strip() == "private"
    assert importlib.util.find_spec(name) is None
    assert load_runtime_config("sensor", fake_home)
    (env / "pyvenv.cfg").unlink()
    with pytest.raises(McpStdioError, match="MCP_ENVIRONMENT_CHANGED"):
        load_runtime_config("sensor", fake_home)


def test_dependency_declaration_appearing_too_late_never_targets_core(
    tmp_path, fake_home, monkeypatch
):
    adapter = _local_source(tmp_path, "1")
    prepare = source._dependencies
    calls = []
    run = source._run

    def changing(project):
        state = prepare(project)
        (project / "requirements.txt").write_text("--no-index\n")
        return state

    def spy(argv, *args, **kwargs):
        if "pip" in argv:
            calls.append(argv)
            return subprocess.CompletedProcess(argv, 1, "", "")
        return run(argv, *args, **kwargs)

    monkeypatch.setattr(source, "_dependencies", changing)
    monkeypatch.setattr(source, "_run", spy)
    source.install_from_local_path(adapter, "sensor", fake_home)
    assert not calls
