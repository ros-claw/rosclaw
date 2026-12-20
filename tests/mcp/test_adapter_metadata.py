"""Installed adapters, pinned versions and local decisions must survive updates."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
import yaml

from rosclaw.adapter_registry import InstalledRecord, InstalledRegistry
from rosclaw.mcp.onboarding.lockfile import LockedPackage, Lockfile
from rosclaw.mcp.onboarding.permissions import PermissionStore
from rosclaw.mcp.onboarding.schema import PermissionDecl, Permissions

STAMP = "2026-12-20T00:00:00Z"


def _record(name="sensor"):
    return InstalledRecord(name, f"io.{name}", name, "1.0.0", STAMP, "git", f"/opt/{name}")


def _write(store, name="sensor"):
    if isinstance(store, InstalledRegistry):
        store.add(_record(name))
    elif isinstance(store, Lockfile):
        store.set(LockedPackage(f"io.{name}", "1.0.0", name, name, STAMP))
    else:
        store.deny(name, "hardware.write")


stores = pytest.mark.parametrize("kind", [InstalledRegistry, Lockfile, PermissionStore])


@stores
@pytest.mark.parametrize(
    "bad",
    [
        "",
        "{}",
        "broken: [",
        "[]",
        "schema_version: '2.0'\n",
        "schema_version: '1.0'\nservers: {}\nservers: {}\n",
        "schema_version: '1.0'\nservers: {sensor: false}\n",
        "schema_version: '1.0'\npackages: []\n",
        "schema_version: '1.0'\nservers: {sensor: {<<: {granted: [write]}}}",
    ],
)
def test_bad_metadata_survives_attempted_update(tmp_path, kind, bad):
    store = kind(tmp_path)
    store.path.parent.mkdir()
    store.path.write_text(bad)
    with pytest.raises(ValueError, match="MCP_METADATA"):
        _write(store)
    assert store.path.read_text() == bad
    with pytest.raises(ValueError, match="MCP_METADATA"):
        store.load()


@stores
def test_invalid_entry_cannot_become_a_live_install_or_grant(tmp_path, kind):
    store = kind(tmp_path)
    _write(store)
    data = yaml.safe_load(store.path.read_bytes())
    if kind is PermissionStore:
        data["servers"]["sensor"]["granted"] = ["hardware.write"]
    elif kind is InstalledRegistry:
        del data["servers"]["sensor"]["status"]
    else:
        data["packages"]["io.sensor"]["manifest_id"] = "io.other"
    store.path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="MCP_METADATA"):
        store.load()


@stores
@pytest.mark.parametrize("link", ["hard", "symbolic", "directory"])
def test_metadata_links_rejected(tmp_path, kind, link):
    store = kind(tmp_path)
    _write(store)
    saved = store.path.read_bytes()
    original = store.path.parent if link == "directory" else store.path
    target = original.rename(tmp_path / "other")
    if link == "hard":
        original.hardlink_to(target)
    else:
        original.symlink_to(target)
    with pytest.raises(ValueError, match="MCP_METADATA"):
        _write(store, "second")
    assert store.path.read_bytes() == saved


@stores
def test_private_atomic_files(tmp_path, kind):
    store = kind(tmp_path)
    store.path.parent.mkdir()
    marker = tmp_path / "other"
    marker.write_text("untouched")
    store.path.with_suffix(".yaml.tmp").symlink_to(marker)
    _write(store)
    assert marker.read_text() == "untouched"
    assert store.path.stat().st_mode & 0o077 == 0
    assert len(store.load()) == 1


@stores
def test_writers_preserve_other_records(tmp_path, kind):
    writers = 8
    gate = Barrier(writers, timeout=5)

    def add(i):
        gate.wait()
        _write(kind(tmp_path), f"unit-{i}")

    with ThreadPoolExecutor(writers) as workers:
        list(workers.map(add, range(writers)))
    assert len(kind(tmp_path).load()) == writers


@pytest.mark.parametrize(
    "field,value", [("server_name", "other"), ("status", "installed"), ("repo_commit", "a")]
)
def test_record_cannot_replace_its_own_identity(tmp_path, field, value):
    store = InstalledRegistry(tmp_path)
    item = _record()
    item.extra[field] = value
    if field == "repo_commit":
        item.server_name = "../outside"
    with pytest.raises(ValueError, match="MCP_METADATA"):
        store.add(item)
    assert store.load() == {}


def test_required_denial_is_still_ungranted(tmp_path):
    store = PermissionStore(tmp_path)
    store.deny("sensor", "capture")
    permissions = Permissions(required=[PermissionDecl(id="capture", level="safe")])
    assert store.list_required_ungranted("sensor", permissions) == ["capture"]


def test_forbidden_declaration_supersedes_an_earlier_grant(tmp_path):
    store = PermissionStore(tmp_path)
    store.grant("sensor", "capture")
    permissions = Permissions(optional=[PermissionDecl(id="capture", level="forbidden_by_default")])
    state = store.apply_effective("sensor", permissions, allow_dangerous=True)
    assert "capture" in state.denied and "capture" not in state.granted


def test_cli_does_not_report_a_corrupt_inventory_as_empty(tmp_path: Path):
    path = InstalledRegistry(tmp_path).path
    path.parent.mkdir()
    path.write_text("server: [PRIVATE_VALUE")
    cmd = [sys.executable, "-m", "rosclaw.entrypoint", "mcp", "list", "--installed", "--json"]
    result = subprocess.run(
        cmd,
        env={**os.environ, "ROSCLAW_HOME": str(tmp_path)},
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode != 0
    assert "PRIVATE_VALUE" not in result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    assert json.loads(result.stdout)["error"]["code"] == "MCP_METADATA_INVALID"
