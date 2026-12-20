"""Startup, repair, and compatibility of the installed workspace commands."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys

import pytest
import yaml
from packaging.version import Version

from rosclaw import __version__
from rosclaw.entrypoint import main


def call(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["rosclaw", *args])
    return main()


@pytest.fixture
def root(tmp_path, monkeypatch):
    home = tmp_path / "work space"
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
    monkeypatch.delenv("ROSCLAW_CHANNEL", raising=False)
    return home


def test_installed_commands_stay_lightweight(root):
    body = """
import sys
from rosclaw.entrypoint import _dispatch
for argv in (["firstboot","--dry-run","--yes","--json"],["profile","list"],["config","path"],["doctor","--json"]):
    sys.argv=["rosclaw", *argv]
    assert _dispatch(argv) == 0
    # Doctor deliberately verifies that the Core runtime imports successfully.
    if argv[0] != "doctor":
        assert "rosclaw.core.runtime" not in sys.modules
    loaded=set(sys.modules).intersection(["rosclaw.cli","mujoco","pyseekdb","rosclaw.mcp.server","torch","openai","anthropic","rosclaw.app.runner","rosclaw.sim.robot_kit"])
    assert not loaded,(argv,loaded)
"""
    result = subprocess.run(
        [sys.executable, "-c", body], text=True, capture_output=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    assert not root.exists()


@pytest.mark.parametrize("profile", ["offline", "cloud", "hybrid", "ros2", "sim"])
def test_workspace_profiles_are_listed_validated_and_preserved(root, profile, monkeypatch, capsys):
    assert call(monkeypatch, "firstboot", "--yes", "--json") == 0
    capsys.readouterr()
    assert call(monkeypatch, "profile", "list") == 0
    assert profile in capsys.readouterr().out
    path = root / "config/rosclaw.yaml"
    before = path.read_bytes()
    assert call(monkeypatch, "profile", "use", profile) == 0
    assert yaml.safe_load(path.read_bytes())["workspace"]["profile"] == profile
    assert any(p.read_bytes() == before for p in root.glob("backups/rosclaw.yaml.*.bak"))
    assert call(monkeypatch, "config", "validate") == 0
    capsys.readouterr()
    assert (
        call(monkeypatch, "profile", "current") == 0 and capsys.readouterr().out.strip() == profile
    )
    assert call(monkeypatch, "firstboot", "--dry-run", "--json") == 0
    assert json.loads(capsys.readouterr().out)["profile"] == profile


@pytest.mark.parametrize(
    "args", [("profile", "use", "cloud"), ("profile", "current"), ("config", "show")]
)
@pytest.mark.parametrize(
    "content",
    ["runtime: [private-marker", "workspace: {}\nworkspace: {profile: hybrid}", "- private-marker"],
)
def test_config_commands_reject_ambiguous_data(root, args, content, monkeypatch, capsys):
    cfg = root / "config/rosclaw.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(content)
    assert call(monkeypatch, *args) == 1
    out = capsys.readouterr()
    assert "private-marker" not in out.out + out.err
    assert cfg.read_text() == content


def test_editor_takes_argument_vector_and_propagates_failure(root, monkeypatch):
    cfg = root / "config/rosclaw.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("workspace: {}")
    received = []

    def fake_run(argv, **kwargs):
        assert not kwargs.get("shell")
        received.append(argv)
        return subprocess.CompletedProcess(argv, 7)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(os, "system", lambda *a: pytest.fail("editor was invoked through a shell"))
    assert call(monkeypatch, "config", "edit", "--editor", "'editor name' --wait") == 7
    assert received == [["editor name", "--wait", str(cfg)]]


def test_bootstrap_reuses_install_state(root, monkeypatch, capsys):
    argv = ("setup", "bootstrap", "--backend", "uv_tool", "--json")
    assert call(monkeypatch, *argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["version"] == __version__
    assert result["backend"] == "uv_tool"
    assert not (root / "config/rosclaw.yaml").exists()
    assert call(monkeypatch, "firstboot", "--yes", "--json") == 0
    path = root / "state/install.json"
    old = json.loads(path.read_bytes())
    assert call(monkeypatch, *argv) == 0
    state = json.loads(path.read_bytes())
    for k in ("firstboot_at", "firstboot_completed", "installed_at", "install_id"):
        assert state[k] == old[k]
    assert state["install_backend"] == "uv_tool"
    assert state["installer_version"] == __version__
    channel = "prerelease" if Version(__version__).is_prerelease else "stable"
    assert state["install_channel"] == channel


@pytest.mark.parametrize(
    "argv",
    [
        ("profile", "use", "hybrid"),
        ("setup", "bootstrap", "--backend", "venv", "--json"),
    ],
)
def test_locked_workspace_has_one_writer(root, monkeypatch, argv):
    assert call(monkeypatch, "firstboot", "--yes", "--json") == 0
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    fd = os.open(root, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        assert call(monkeypatch, *argv) == 1
        assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    finally:
        os.close(fd)


def test_show_config_keeps_credentials_and_comments_local(root, monkeypatch, capsys):
    path = root / "config/rosclaw.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("""
# local-private-annotation
runtime:
  robot_id: lab
  seekdb_url: mysql://reader:private-id@localhost/demo
storage:
  structured:
    dsn: mysql://u:second@localhost/demo
providers:
  - name: local
    api-key: access-local
    headers:
      Authorization: Bearer private-header
    endpoint: https://example.org/?token=private-query
settings:
  media:
    password: private-sample
    access_token: secret-string
""")
    before = path.read_bytes()
    assert call(monkeypatch, "config", "show") == 0
    output = capsys.readouterr()
    for value in (
        "local-private-annotation",
        "private-id",
        "second",
        "access-local",
        "private-header",
        "private-query",
        "private-sample",
        "secret-string",
    ):
        assert value not in output.out + output.err
    assert yaml.safe_load(output.out)["runtime"]["robot_id"] == "lab"
    assert path.read_bytes() == before


def test_missing_editor_failure_is_actionable(root, monkeypatch, capsys):
    path = root / "config/rosclaw.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("workspace: {}")
    assert call(monkeypatch, "config", "edit", "--editor", "/missing/private-path") == 1
    output = capsys.readouterr()
    assert "editor" in output.err.lower()
    assert "private-path" not in output.err
