"""The Linux installer runs outside the package, before any ROSClaw is importable."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux offline installer")


def manager():
    from scripts.release import manage_bundle

    return manage_bundle


def prefix_at(path: Path) -> Path:
    (path / "releases").mkdir(parents=True)
    (path / "bin").mkdir()
    return path


def fake_release(prefix: Path, name: str) -> Path:
    release = prefix / "releases" / name
    binary = release / ".venv/bin"
    binary.mkdir(parents=True)
    for name in manager().COMMANDS:
        (binary / name).write_text(name)
    (release / "manifest.json").write_text(json.dumps({"files": {"fixture": release.name}}))
    return release


def test_activation_restores_both_pointers_on_failed_public_probe(tmp_path, monkeypatch):
    bundle = manager()
    prefix = prefix_at(tmp_path)
    older, active, new = [fake_release(prefix, n) for n in ("first", "active", "new")]
    monkeypatch.setattr(bundle, "check_commands", lambda bin_dir: None)
    bundle.activate(prefix, older)
    bundle.activate(prefix, active)

    def fail(bin_dir):
        assert bin_dir == prefix / "bin"
        for name in bundle.COMMANDS:
            assert (bin_dir / name).resolve() == new / ".venv/bin" / name
        raise RuntimeError("failed public CLI")

    monkeypatch.setattr(bundle, "check_commands", fail)
    with pytest.raises(RuntimeError, match="public CLI"):
        bundle.activate(prefix, new)
    assert (prefix / "current").resolve() == active
    assert (prefix / "previous").resolve() == older
    for name in bundle.COMMANDS:
        assert (prefix / "bin" / name).resolve() == active / ".venv/bin" / name
    assert new.is_dir()


@pytest.mark.parametrize("legacy", [False, True])
def test_reinstall_preserves_last_distinct_rollback_target(tmp_path, legacy):
    bundle = manager()
    prefix = prefix_at(tmp_path)
    older, active, retry, newer = [fake_release(prefix, n) for n in ("old", "new", "retry", "next")]
    for release in (older, active, retry, newer):
        for command in bundle.COMMANDS:
            launcher = release / ".venv/bin" / command
            launcher.write_text("#!/bin/sh\nexit 0\n")
            launcher.chmod(0o755)
    shutil.copyfile(active / "manifest.json", retry / "manifest.json")
    bundle.activate(prefix, older)
    bundle.activate(prefix, active)
    if legacy:
        (prefix / "previous").unlink()
        older = older.rename(prefix / "previous")
    bundle.activate(prefix, retry)
    assert (prefix / "current").resolve() == retry
    assert (prefix / "previous").resolve() == older
    bundle.activate(prefix, newer)
    assert (prefix / "previous").resolve() == retry


def test_repeated_same_build_keeps_most_recent_copy_if_no_distinct_release(tmp_path, monkeypatch):
    bundle = manager()
    prefix = prefix_at(tmp_path)
    first, second, third = [fake_release(prefix, n) for n in ("one", "two", "three")]
    for copy in (second, third):
        shutil.copyfile(first / "manifest.json", copy / "manifest.json")
    monkeypatch.setattr(bundle, "check_commands", lambda bin_dir: None)
    bundle.activate(prefix, first)
    bundle.activate(prefix, second)
    assert (prefix / "previous").resolve() == first
    bundle.activate(prefix, third)
    assert (prefix / "previous").resolve() == second


def test_first_install_failure_leaves_no_broken_launchers(tmp_path, monkeypatch):
    bundle = manager()
    prefix = prefix_at(tmp_path)
    new = fake_release(prefix, "new")

    def fail(bin_dir):
        raise FileNotFoundError("bad interpreter")

    monkeypatch.setattr(bundle, "check_commands", fail)
    with pytest.raises(FileNotFoundError, match="interpreter"):
        bundle.activate(prefix, new)
    assert list((prefix / "bin").iterdir()) == []
    assert not os.path.lexists(prefix / "current")
    assert not os.path.lexists(prefix / "previous")


@pytest.mark.parametrize("path", ["bin", "releases", "current", "previous", "bin/rosclaw"])
def test_refuse_unmanaged_prefix_paths(tmp_path, path):
    bundle = manager()
    prefix = prefix_at(tmp_path / "prefix")
    outside = tmp_path / "unrelated"
    outside.mkdir()
    victim = prefix / path
    if victim.is_dir():
        victim.rmdir()
    victim.symlink_to(outside)
    with pytest.raises(ValueError), bundle.lock_prefix(prefix):
        pytest.fail("unmanaged link accepted")
    assert victim.resolve() == outside
    assert not list(outside.iterdir())


def test_refuse_to_replace_foreign_executable(tmp_path):
    bundle = manager()
    prefix = prefix_at(tmp_path)
    executable = prefix / "bin/rosclaw"
    executable.write_text("local command")
    with pytest.raises(ValueError), bundle.lock_prefix(prefix):
        pytest.fail("unmanaged executable accepted")
    assert executable.read_text() == "local command"


def test_second_writer_cannot_install_or_rollback(tmp_path):
    bundle = manager()
    with bundle.lock_prefix(tmp_path), pytest.raises(BlockingIOError), bundle.lock_prefix(tmp_path):
        pytest.fail("second lock acquired")


def test_parent_reference_is_not_a_release(tmp_path):
    bundle = manager()
    prefix = prefix_at(tmp_path)
    (prefix / "manifest.json").write_text("{}")
    (prefix / "previous").symlink_to("releases/..")
    with pytest.raises(ValueError), bundle.lock_prefix(prefix):
        pytest.fail("parent directory selected as previous")


def test_legacy_directory_survives_failed_public_check(tmp_path, monkeypatch):
    bundle = manager()
    prefix = prefix_at(tmp_path)
    active = prefix / "current"
    active.mkdir()
    (active / "manifest.json").write_text("original")
    old = prefix / "previous"
    old.mkdir()
    (old / "manifest.json").write_text("prior")
    new = fake_release(prefix, "upgrading")

    def fail(bin_dir):
        assert active.resolve() == new
        raise RuntimeError("failed public CLI")

    monkeypatch.setattr(bundle, "check_commands", fail)
    with pytest.raises(RuntimeError, match="public CLI"):
        bundle.activate(prefix, new)
    for path, content in ((active, "original"), (old, "prior")):
        assert not path.is_symlink()
        assert (path / "manifest.json").read_text() == content


@pytest.mark.parametrize("layout", ["legacy", "links", "empty"])
@pytest.mark.parametrize("stop_after", ["current", "bin/rosclaw", "previous"])
def test_next_locked_operation_recovers_process_death(tmp_path, layout, stop_after):
    """Exit without running any Python cleanup, then reopen the same prefix."""

    bundle = manager()
    prefix = prefix_at(tmp_path)
    fake_release(prefix, "new")
    if layout == "empty" and stop_after == "previous":
        stop_after = "bin/rosclawd"
    if layout == "links" and stop_after.startswith("bin/"):
        stop_after = "probe"
    for name in ("current", "previous"):
        if layout != "empty":
            old = fake_release(prefix, "old-" + name)
            if layout == "links":
                (prefix / name).symlink_to(old.relative_to(prefix))
            else:
                old.rename(prefix / name)
    if layout == "links":
        for name in bundle.COMMANDS:
            (prefix / "bin" / name).symlink_to(bundle.command_target(name))
    script = """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import manage_bundle as m
prefix, stop = Path(sys.argv[2]), sys.argv[3]
replace = os.replace
rename = Path.rename
def interrupt(point):
    if point == prefix / stop:
        os._exit(42)
def publish(src, dst):
    replace(src, dst)
    interrupt(dst)
def move(src, dst):
    rename(src, dst)
    interrupt(src)
os.replace = publish
Path.rename = move
m.check_commands = lambda _: interrupt(prefix / "probe")
with m.lock_prefix(prefix):
    m.activate(prefix, prefix / "releases/new")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, Path(bundle.__file__).parent, prefix, stop_after],
        timeout=15,
    )
    assert result.returncode == 42
    with bundle.lock_prefix(prefix):
        for name in ("current", "previous"):
            path = prefix / name
            if layout == "empty":
                assert not os.path.lexists(path)
            elif layout == "links":
                assert path.readlink() == Path("releases") / ("old-" + name)
            else:
                assert path.is_dir() and not path.is_symlink()
        for name in bundle.COMMANDS:
            path = prefix / "bin" / name
            if layout == "links":
                assert path.readlink() == bundle.command_target(name)
            else:
                assert not os.path.lexists(path)


@pytest.mark.parametrize("damage", ["current", "rosclaw", "pending", "missing", "foreign"])
def test_bad_recovery_state_cannot_overwrite_installation(tmp_path, damage):
    bundle = manager()
    prefix = prefix_at(tmp_path)
    active = fake_release(prefix, "active")
    (prefix / "current").symlink_to("releases/active")
    journal = prefix / ".activation-interrupted"
    journal.mkdir()
    inventory = dict.fromkeys(("current", "previous", *bundle.COMMANDS), "absent")
    inventory["previous"] = "backup" if damage == "missing" else "absent"
    (journal / "pending").write_text(json.dumps(inventory))
    if damage == "pending":
        (journal / "pending").unlink()
        (journal / "pending").symlink_to(active / "manifest.json")
    elif damage == "foreign":
        (prefix / "bin/rosclaw").write_text("local")
        (journal / "rosclaw").symlink_to(bundle.command_target("rosclaw"))
    elif damage != "missing":
        (journal / damage).symlink_to("/unrelated")
    with pytest.raises(ValueError), bundle.lock_prefix(prefix):
        pytest.fail("invalid recovery state accepted")
    assert (prefix / "current").resolve() == active
    if damage == "foreign":
        assert (prefix / "bin/rosclaw").read_text() == "local"


def test_daemon_excludes_switch_in_both_directions(tmp_path):
    from rosclaw.daemon.cli import _hold_bundle_release

    prefix = prefix_at(tmp_path)
    release = fake_release(prefix, "build-active")
    (prefix / "current").symlink_to("releases/build-active")
    env = release / ".venv"
    with (
        _hold_bundle_release(env),
        pytest.raises(BlockingIOError, match="Release prefix busy"),
        manager().lock_prefix(prefix),
    ):
        pytest.fail("installer entered while daemon held the prefix")
    with (
        manager().lock_prefix(prefix),
        pytest.raises(RuntimeError, match="in progress"),
        _hold_bundle_release(env),
    ):
        pytest.fail("daemon started during an upgrade")


def test_daemon_rejects_retired_or_uncommitted_environment(tmp_path):
    from rosclaw.daemon.cli import _hold_bundle_release

    prefix = prefix_at(tmp_path)
    retired = fake_release(prefix, "build-old")
    active = fake_release(prefix, "build-new")
    (prefix / "current").symlink_to("releases/build-new")
    with pytest.raises(RuntimeError, match="Inactive"), _hold_bundle_release(retired / ".venv"):
        pytest.fail("retired interpreter started")
    pending = prefix / ".activation-crashed"
    pending.mkdir()
    (pending / "pending").touch()
    with pytest.raises(RuntimeError, match="Incomplete"), _hold_bundle_release(active / ".venv"):
        pytest.fail("uncommitted release started")
    (pending / "pending").unlink()
    with _hold_bundle_release(prefix / "current/.venv"):
        pass


@pytest.mark.parametrize("checkout", [False, True], ids=["source-archive", "git"])
def test_core_staging_preserves_only_required_zoo_inputs(tmp_path, checkout):
    """Exercise the real staging entry point outside the developer checkout."""
    root = Path(__file__).resolve().parents[1]
    repo = tmp_path / "source tree"
    script = Path("scripts/release/stage_core.sh")
    (repo / script.parent).mkdir(parents=True)
    shutil.copyfile(root / script, repo / script)
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copyfile(root / name, repo / name)
    for name in (
        "src/rosclaw",
        "configs",
        "worker_plugins",
        "benchmarks",
        "plugins/rosclaw-harness",
        "plugins/powercontext-physical",
    ):
        directory = repo / name
        directory.mkdir(parents=True)
        (directory / "fixture").touch()
    zoo = Path("e-urdf-zoo")
    required = [zoo / "ur5e/robot.urdf", zoo / "ur5e/robot.eurdf.yaml", zoo / "limo/safety.yaml"]
    for path in required:
        (repo / path.parent).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, repo / path)
    (repo / zoo / "ur5e/robot.mjcf.xml").touch()
    (repo / zoo / "other").mkdir()
    (repo / zoo / "other/robot.urdf").touch()

    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "ROSCLAW_RELEASE_"))}
    env.update(GIT_CEILING_DIRECTORIES=str(tmp_path), GIT_CONFIG_GLOBAL=os.devnull)
    if checkout:

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=repo, env=env, text=True).strip()

        git("init", "-q")
        git("add", ".")
        git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "v1")
        commit = git("rev-parse", "HEAD")
    else:
        commit = "e" * 40
        (repo / "src/rosclaw/_build_stamp.json").write_text(json.dumps({"commit": commit}))

    stage = tmp_path / "outside"
    output = subprocess.check_output(
        ["bash", repo / script, sys.executable, stage, "source"], cwd=tmp_path, env=env, text=True
    )
    assert output.strip() == commit
    files = {p.relative_to(stage): p.read_bytes() for p in (stage / zoo).rglob("*") if p.is_file()}
    assert files == {p: (repo / p).read_bytes() for p in required}


@pytest.mark.parametrize("operation", ["install", "rollback"])
@pytest.mark.parametrize("match", [False, True])
def test_manifest_pin_checks_exact_target_and_still_requires_trust(tmp_path, operation, match):
    prefix = prefix_at(tmp_path / "install")
    current = fake_release(prefix, "active")
    previous = fake_release(prefix, "prior")
    (prefix / "current").symlink_to(current.relative_to(prefix))
    (prefix / "previous").symlink_to(previous.relative_to(prefix))
    bootstrap = tmp_path / "input"
    bootstrap.mkdir()
    installer = bootstrap / "manage_bundle.py"
    shutil.copyfile(manager().__file__, installer)
    (bootstrap / "manifest.json").write_text("{}")
    target = previous if operation == "rollback" else bootstrap
    key = target / "untrusted.pem"
    key.touch()
    pin = manager().digest((target if match else current) / "manifest.json")
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            str(installer),
            operation,
            "--prefix",
            str(prefix),
            "--trusted-key",
            str(key),
            "--expected-manifest-sha256",
            pin,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    expected = "external release key must be outside" if match else "manifest digest mismatch"
    assert expected in result.stderr
    assert (prefix / "current").resolve() == current
    assert (prefix / "previous").resolve() == previous
    assert set((prefix / "releases").iterdir()) == {current, previous}
