"""Exercise the bootstrapper without installing from a package index."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def install(tmp_path):
    home = tmp_path / "a new workspace"
    tools = tmp_path / "test tools"
    tools.mkdir()
    (tools / "python3").symlink_to(sys.executable)
    dest = tmp_path / "fresh bin"
    dest.mkdir()

    def executable(path, code):
        path.write_text("#!/bin/sh\nset -eu\n" + code)
        path.chmod(0o755)

    executable(
        tools / "uv",
        'if [ "$2" = dir ]; then echo "$BIN_DIR"; else printf "%s\\n" "$@" >> "$INSTALL_LOG"; fi\n',
    )
    executable(tools / "rosclaw", 'echo stale >> "$CLI_LOG"\nexit 1\n')
    executable(
        dest / "rosclaw",
        'echo "$*" >> "$CLI_LOG"\nif [ "$1" = "$FAIL" ]; then exit 7; fi\n',
    )
    env = {
        "HOME": str(tmp_path),
        "ROSCLAW_HOME": str(home),
        "ROSCLAW_PYTHON": sys.executable,
        "ROSCLAW_INSTALL_BACKEND": "uv_tool",
        "PATH": os.pathsep.join((str(tools), "/usr/bin", "/bin")),
        "CLI_LOG": str(tmp_path / "cli"),
        "INSTALL_LOG": str(tmp_path / "install"),
        "BIN_DIR": str(dest),
        "FAIL": "",
    }

    def run(**extra):
        script = Path(__file__).resolve().parents[2] / "scripts/get.sh"
        return subprocess.run(
            ["bash", str(script)],
            cwd=tmp_path,
            env=env | extra,
            capture_output=True,
            text=True,
            timeout=15,
        )

    return run, home


def test_dry_run_does_not_write_or_claim_installation(install, tmp_path):
    run, home = install
    result = run(ROSCLAW_DRY_RUN="1")
    assert result.returncode == 0
    assert "installed" not in result.stdout.lower()
    assert not home.exists()
    assert not (tmp_path / "cli").exists() and not (tmp_path / "install").exists()


@pytest.mark.parametrize("path", ["logs", "bin", "config", "state", "venv", "."])
def test_linked_workspace_rejected_before_install(install, path, tmp_path):
    run, home = install
    link = home / path
    link.parent.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "external"
    outside.mkdir()
    link.symlink_to(outside, target_is_directory=True)
    assert run().returncode != 0
    assert not (tmp_path / "install").exists()
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("failure", ["setup", "doctor", ""])
def test_new_launcher_validated_and_failure_propagated(install, tmp_path, failure):
    run, _ = install
    result = run(FAIL=failure, ROSCLAW_VERSION="1.5.0a2")
    assert (result.returncode == 0) == (not failure)
    assert ("CLI installed" in result.stdout) == (not failure)
    assert "rosclaw==1.5.0a2" in (tmp_path / "install").read_text().splitlines()
    expected = ["setup bootstrap --backend uv_tool --json"]
    if failure != "setup":
        expected.append("doctor --bootstrap")
    assert (tmp_path / "cli").read_text().splitlines() == expected


def test_reject_unknown_venv_launcher(install):
    run, home = install
    item = home / "bin/rosclaw"
    item.parent.mkdir(parents=True)
    item.write_text("operator install")
    assert run(ROSCLAW_INSTALL_BACKEND="venv").returncode != 0
    assert item.read_text() == "operator install"
    assert not (home / "venv").exists()
