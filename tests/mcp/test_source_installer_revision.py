from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rosclaw.mcp.onboarding.installed import InstalledRegistry
from rosclaw.mcp.onboarding.source_installer import (
    install_from_git,
    install_from_local_path,
)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _source_repository(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "source"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "ROSClaw Test")
    _git(repo, "config", "user.email", "test@rosclaw.local")
    (repo / "mcp_server.py").write_text("print('v1')\n", encoding="utf-8")
    _git(repo, "add", "mcp_server.py")
    _git(repo, "commit", "-m", "v1")
    first = _git(repo, "rev-parse", "HEAD")
    (repo / "mcp_server.py").write_text("print('v2')\n", encoding="utf-8")
    _git(repo, "add", "mcp_server.py")
    _git(repo, "commit", "-m", "v2")
    return repo, first, _git(repo, "rev-parse", "HEAD")


def test_source_install_checks_out_exact_locked_commit(tmp_path: Path) -> None:
    repo, first, latest = _source_repository(tmp_path)
    assert first != latest

    result = install_from_git(
        str(repo),
        server_name="locked-mcp",
        home=tmp_path / "home",
        no_install_deps=True,
        revision=first,
    )

    assert result.success
    assert result.commit == first
    assert (result.local_path / "mcp_server.py").read_text(encoding="utf-8") == "print('v1')\n"


def test_source_install_rejects_option_like_revision_without_git_call(tmp_path: Path) -> None:
    result = install_from_git(
        "https://example.invalid/repo.git",
        home=tmp_path / "home",
        no_install_deps=True,
        revision="--upload-pack=evil",
    )

    assert not result.success
    assert result.commit is None
    assert result.errors == ["invalid git revision: '--upload-pack=evil'"]


def test_failed_revision_upgrade_preserves_previous_source(tmp_path: Path) -> None:
    repo, first, _latest = _source_repository(tmp_path)
    home = tmp_path / "home"
    installed = install_from_git(
        str(repo),
        server_name="locked-mcp",
        home=home,
        no_install_deps=True,
        revision=first,
    )
    assert installed.success
    runtime_config = installed.runtime_config_path.read_bytes()

    failed = install_from_git(
        str(repo),
        server_name="locked-mcp",
        home=home,
        no_install_deps=True,
        revision="0" * 40,
    )

    assert not failed.success
    assert (installed.local_path / "mcp_server.py").read_text(encoding="utf-8") == "print('v1')\n"
    assert _git(installed.local_path, "rev-parse", "HEAD") == first
    assert installed.runtime_config_path.read_bytes() == runtime_config
    assert not list(installed.local_path.parent.glob(".source-*"))


def test_failed_registry_update_rolls_back_source_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, first, latest = _source_repository(tmp_path)
    home = tmp_path / "home"
    installed = install_from_git(
        str(repo),
        server_name="locked-mcp",
        home=home,
        no_install_deps=True,
        revision=first,
    )
    assert installed.success
    runtime_config = installed.runtime_config_path.read_bytes()
    registry_path = InstalledRegistry(home=home).path
    registry = registry_path.read_bytes()

    def fail_registry_update(_self, _record) -> None:
        raise OSError("simulated registry write failure")

    monkeypatch.setattr(InstalledRegistry, "add", fail_registry_update)
    failed = install_from_git(
        str(repo),
        server_name="locked-mcp",
        home=home,
        no_install_deps=True,
        revision=latest,
    )

    assert not failed.success
    assert "registry write failure" in failed.errors[-1]
    assert (installed.local_path / "mcp_server.py").read_text(encoding="utf-8") == "print('v1')\n"
    assert _git(installed.local_path, "rev-parse", "HEAD") == first
    assert installed.runtime_config_path.read_bytes() == runtime_config
    assert registry_path.read_bytes() == registry
    assert not list(installed.local_path.parent.glob(".source-*"))


def test_simple_manifest_console_entrypoint_runs_from_selected_python_bin(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "manifest.json").write_text(
        json.dumps(
            {
                "name": "limo-ros-mcp",
                "version": "0.5.2",
                "transport": "stdio",
                "entrypoint": "limo-ros-mcp",
            }
        ),
        encoding="utf-8",
    )

    selected_bin = tmp_path / "selected-python" / "bin"
    selected_bin.mkdir(parents=True)
    selected_python = selected_bin / "python"
    selected_python.symlink_to(sys.executable)
    console_script = selected_bin / "limo-ros-mcp"
    console_script.write_text(
        f"#!{sys.executable}\nimport sys\nprint('console:' + ','.join(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    console_script.chmod(0o755)
    home = tmp_path / "home"
    result = install_from_local_path(
        source,
        server_name="limo-ros-mcp",
        home=home,
        python=str(selected_python),
        no_install_deps=True,
    )
    assert result.success
    wrapper = home / "mcp" / "installed" / "limo-ros-mcp" / "run_server.py"

    completed = subprocess.run(
        [sys.executable, str(wrapper), "probe"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert completed.stdout.strip() == "console:probe"


def _local_source(root: Path, version: str) -> Path:
    path = root / f"server-{version}"
    path.mkdir()
    (path / "server.py").write_text("print('HELLO')\n")
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "name": "sensor",
                "version": version,
                "entrypoint": "server.py",
            }
        )
    )
    return path


@pytest.mark.parametrize("failure", ["deps", "registry", "corrupt", "timeout"])
def test_local_upgrade_preserves_last_good_install(tmp_path, monkeypatch, failure):
    from rosclaw.mcp.onboarding import source_installer

    home = tmp_path / "home"
    initial = _local_source(tmp_path, "1")
    second = _local_source(tmp_path, "2")
    assert install_from_local_path(initial, "sensor", home, no_install_deps=True).success
    registry = InstalledRegistry(home)
    if failure == "corrupt":
        registry.path.write_text("bad: [")
    before = {p: p.read_bytes() for p in home.rglob("*") if p.is_file()}

    def fail(*args, **kwargs):
        raise OSError("registry unavailable")

    def dependencies(source, python, skip, errors):
        if failure == "corrupt":
            pytest.fail("must check registry before invoking pip")
        if failure == "timeout":
            raise subprocess.TimeoutExpired("pip", 60)
        if failure == "deps":
            errors.append("dependency installation failed")

    if failure == "registry":
        monkeypatch.setattr(InstalledRegistry, "add", fail)
    monkeypatch.setattr(source_installer, "_install_dependencies", dependencies)
    result = install_from_local_path(second, "sensor", home)
    assert not result.success and result.errors
    assert {p: p.read_bytes() for p in home.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize(
    "bad",
    [
        "invalid",
        "duplicate",
        "name",
        "path",
        "manifest_link",
        "folder_link",
        "runtime_link",
        "wrapper_link",
    ],
)
def test_source_rejected_before_running_dependencies(tmp_path, monkeypatch, bad):
    from rosclaw.mcp.onboarding import source_installer

    home = tmp_path / "home"
    source = _local_source(tmp_path, "1")
    manifest = source / "manifest.json"
    alias = "sensor"
    marker = tmp_path / "marker"
    marker.write_text("private")
    if bad == "invalid":
        manifest.write_text("bad: [")
    if bad == "duplicate":
        manifest.write_text('{"name":"sensor","name":"sensor"}')
    if bad == "name":
        alias = "../escape"
    if bad == "path":
        manifest.write_text('{"name":"../escape"}')
    if bad == "manifest_link":
        manifest.symlink_to(manifest.rename(tmp_path / "offtree"))
    if bad == "folder_link":
        (home / "mcp").mkdir(parents=True)
        (home / "mcp/installed").symlink_to(tmp_path)
    if bad in ("runtime_link", "wrapper_link"):
        path = (
            home
            / "mcp"
            / ("runtime/sensor.yaml" if bad == "runtime_link" else "installed/sensor/run_server.py")
        )
        path.parent.mkdir(parents=True)
        path.symlink_to(marker)
    monkeypatch.setattr(
        source_installer,
        "_install_dependencies",
        lambda *a, **kw: pytest.fail("must reject before pip"),
    )
    result = install_from_local_path(source, alias, home)
    assert not result.success and result.errors
    assert not (tmp_path / "sensor").exists()
    assert not (home / "mcp/escape").exists()
    assert marker.read_text() == "private"


def test_git_bad_manifest_is_not_inferred(tmp_path):
    repo, _, _ = _source_repository(tmp_path)
    (repo / "manifest.yaml").write_text("oops: [")
    _git(repo, "add", "manifest.yaml")
    _git(repo, "commit", "-m", "broken")
    home = tmp_path / "home"
    result = install_from_git(str(repo), "sensor", home, no_install_deps=True)
    assert not result.success
    assert InstalledRegistry(home).list() == []
    assert not result.local_path.exists()
    assert not list(result.local_path.parent.glob(".source-*"))


def test_git_upgrade_failure_cannot_remove_concurrent_registration(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from rosclaw.adapter_registry import InstalledRecord

    repo, first, latest = _source_repository(tmp_path)
    home = tmp_path / "home"
    assert install_from_git(str(repo), "sensor", home, no_install_deps=True, revision=first).success
    other = InstalledRecord("other", "other", "other", "1", "now", "git", "/opt/other")
    registry = InstalledRegistry(home)
    add = InstalledRegistry.add
    started = Event()
    completed = Event()

    def writer():
        started.set()
        add(registry, other)
        completed.set()

    with ThreadPoolExecutor(1) as pool:
        tasks = []

        def fail(*args, **kwargs):
            tasks.append(pool.submit(writer))
            assert started.wait(3)
            completed.wait(0.3)
            raise OSError("retry later")

        monkeypatch.setattr(InstalledRegistry, "add", fail)
        failed = install_from_git(str(repo), "sensor", home, no_install_deps=True, revision=latest)
        assert not failed.success
        tasks[0].result(timeout=4)
    assert registry.get("other") == other
    assert registry.get("sensor").extra["repo_commit"] == first


@pytest.mark.parametrize("drift", ["unregistered", "local", "edited", "loose-file"])
def test_install_preserves_unowned_source(tmp_path, drift):
    repo, first, latest = _source_repository(tmp_path)
    home = tmp_path / "home"
    source = home / "mcp/installed/sensor/source"
    if drift in {"edited", "loose-file"}:
        assert install_from_git(
            str(repo), "sensor", home, no_install_deps=True, revision=first
        ).success
    else:
        source.mkdir(parents=True)
    preserved = source / ("mcp_server.py" if drift == "edited" else "user.notes")
    preserved.write_text("keep")
    if drift == "local":
        (source / "mcp_server.py").write_text("print('local')\n")
        assert install_from_local_path(source, "sensor", home, no_install_deps=True).success
    result = install_from_git(str(repo), "sensor", home, no_install_deps=True, revision=latest)
    assert not result.success
    assert preserved.read_text() == "keep"


def test_abort_mid_upgrade_blocks_reader_and_writer_without_replaying(tmp_path):
    import os

    repo, first, latest = _source_repository(tmp_path)
    home = tmp_path / "home"
    assert install_from_git(str(repo), "sensor", home, no_install_deps=True, revision=first).success
    code = """
import os
import sys
from rosclaw.mcp.onboarding import source_installer

def killed(*args, **kwargs):
    os._exit(73)

source_installer._install_dependencies = killed
source_installer.install_from_git(sys.argv[1], "sensor", sys.argv[2], revision=sys.argv[3])
"""
    child = subprocess.run(
        [sys.executable, "-c", code, str(repo), str(home), latest], env=os.environ, timeout=20
    )
    assert child.returncode == 73
    registry = InstalledRegistry(home)
    with pytest.raises(ValueError, match="MCP_INSTALL_INCOMPLETE"):
        registry.get("sensor")
    with pytest.raises(ValueError, match="MCP_INSTALL_INCOMPLETE"):
        registry.remove("sensor")
    assert not install_from_git(
        str(repo), "sensor", home, no_install_deps=True, revision=latest
    ).success
    backups = list((home / "mcp/installed/sensor").glob(".source-backup-*"))
    assert len(backups) == 1
    assert _git(backups[0], "rev-parse", "HEAD") == first


@pytest.mark.parametrize("case", ["ignored", "renamed", "after_pip"])
def test_pinned_source_is_checked_before_commit(tmp_path, monkeypatch, case):
    from rosclaw.mcp.onboarding import source_installer

    repo, first, last = _source_repository(tmp_path)
    home = tmp_path / "home"
    original = install_from_git(str(repo), "sensor", home, no_install_deps=True, revision=first)
    assert original.success
    root = original.local_path
    if case == "ignored":
        (root / ".git/info/exclude").write_text("user.data\n")
        (root / "user.data").write_text("keep")
    if case == "renamed":
        (repo / "manifest.json").write_text('{"name":"other"}')
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "rename")
        last = _git(repo, "rev-parse", "HEAD")
    if case == "after_pip":

        def drift(source, *_):
            (source / "mcp_server.py").write_text("unexpected change")

        monkeypatch.setattr(source_installer, "_install_dependencies", drift)
    changed = install_from_git(str(repo), "sensor", home, revision=last)
    assert not changed.success
    if case == "ignored":
        assert (root / "user.data").read_text() == "keep"
    assert _git(root, "rev-parse", "HEAD") == first
    assert (root / "mcp_server.py").read_text() == "print('v1')\n"
    assert InstalledRegistry(home).get("sensor").extra["repo_commit"] == first


def test_git_reinstall_allows_normal_setup_metadata(tmp_path):
    repo, first, latest = _source_repository(tmp_path)
    home = tmp_path / "home"
    item = install_from_git(str(repo), "sensor", home, no_install_deps=True, revision=first)
    assert item.success
    for name in (
        "sensor.egg-info/SOURCES.txt",
        ".pytest_cache/v/cache/nodeids",
        "__pycache__/module.cpython-311.pyc",
    ):
        dest = item.local_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("metadata")
    result = install_from_git(str(repo), "sensor", home, no_install_deps=True, revision=latest)
    assert result.success and result.commit == latest
