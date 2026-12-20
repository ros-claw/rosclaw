"""The Linux installer runs outside the package, before any ROSClaw is importable."""

from __future__ import annotations

import os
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
    (release / "manifest.json").write_text("{}")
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
