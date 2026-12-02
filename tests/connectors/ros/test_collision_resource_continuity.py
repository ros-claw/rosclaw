"""Static original mesh proof does not survive replacement, tamper or symlinks."""

import hashlib
import importlib
import json
from pathlib import Path

import pytest

from rosclaw.connectors.ros.context.collision_assets import (
    collision_assets_from_observations,
    staged_collision_resource_pins,
)
from tests.connectors.ros.test_collision_asset_originals import asset, binary


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "integrations/ros_probe/acceptance")
    )
    return importlib.import_module("simulation_collision_resources")


def materialize(root):
    root.mkdir()
    (root / "collision-resources").mkdir()
    row = asset()
    row["uri"] = "/assets/collision-resources/" + row["sha256"] + ".stl"
    raw = (json.dumps([row], indent=2) + "\n").encode()
    (root / "collision-asset-originals.json").write_bytes(raw)
    path = root / "collision-resources" / (row["sha256"] + ".stl")
    path.write_bytes(binary())
    observation = {
        "prepared_collision_assets": {
            "schema_version": "rosclaw.prepared_collision_asset_observation.v1",
            "source": "/assets/collision-asset-originals.json",
            "sha256": hashlib.sha256(raw).hexdigest(),
            "document": raw.decode(),
        }
    }
    return observation, path


def test_exact_manifest_and_original_bytes_are_rechecked_without_authority(module, tmp_path):
    observations, _ = materialize(tmp_path / "assets")
    parsed = collision_assets_from_observations(observations)
    assert parsed is not None and len(parsed[1]) == 1
    guard = module.CollisionResourceContinuity(tmp_path / "assets", observations)
    assert guard.verify(observations) == staged_collision_resource_pins(observations)
    assert len(guard.verify()) == 2
    assert module.CollisionResourceContinuity(tmp_path / "no-assets", {}).verify({}) == {}
    assert collision_assets_from_observations({}) is None


@pytest.mark.parametrize(
    "fault",
    [
        "bytes",
        "manifest",
        "file_replace_same_bytes",
        "file_symlink",
        "resource_dir_symlink",
        "root_symlink",
        "resource_dir_replace",
        "root_replace",
        "native_original_changed",
        "native_original_removed",
    ],
)
def test_any_original_resource_change_latches_even_after_rollback(module, tmp_path, fault):
    root = tmp_path / "assets"
    observations, path = materialize(root)
    guard = module.CollisionResourceContinuity(root, observations)
    current = observations
    if fault == "bytes":
        path.write_bytes(binary() + b"x")
    elif fault == "manifest":
        (root / "collision-asset-originals.json").write_text("[]")
    elif fault == "file_replace_same_bytes":
        # Allocate a separate inode before replacing the original path.
        replacement = tmp_path / "replacement.stl"
        replacement.write_bytes(binary())
        replacement.replace(path)
    elif fault == "file_symlink":
        other = tmp_path / "other.stl"
        other.write_bytes(binary())
        path.unlink()
        path.symlink_to(other)
    elif fault == "resource_dir_symlink":
        (root / "collision-resources").rename(tmp_path / "elsewhere")
        (root / "collision-resources").symlink_to(tmp_path / "elsewhere")
    elif fault == "root_symlink":
        root.rename(tmp_path / "elsewhere")
        root.symlink_to(tmp_path / "elsewhere")
    elif fault == "resource_dir_replace":
        (root / "collision-resources").rename(tmp_path / "old")
        (root / "collision-resources").mkdir()
        (root / "collision-resources" / path.name).write_bytes(binary())
    elif fault == "root_replace":
        root.rename(tmp_path / "old")
        materialize(root)
    elif fault == "native_original_changed":
        current = {
            "prepared_collision_assets": {
                **observations["prepared_collision_assets"],
                "sha256": "0" * 64,
            }
        }
    else:
        current = {}
    with pytest.raises(ValueError, match="continuity rejected"):
        guard.verify(current)
    with pytest.raises(ValueError, match="permanently latched"):
        guard.verify(observations)


@pytest.mark.parametrize(
    "fault", ["document_sha", "manifest_source", "duplicate_json", "unbound_uri"]
)
def test_provenance_document_must_match_exact_originals_and_staged_names(tmp_path, fault):
    observations, _ = materialize(tmp_path / "assets")
    envelope = observations["prepared_collision_assets"]
    if fault == "document_sha":
        envelope["sha256"] = "0" * 64
    elif fault == "manifest_source":
        envelope["source"] = "/etc/arbitrary"
    elif fault == "duplicate_json":
        envelope["document"] = '[{"uri":"first","uri":"second","sha256":"x","content_base64":""}]'
        envelope["sha256"] = hashlib.sha256(envelope["document"].encode()).hexdigest()
    else:
        envelope["document"] = json.dumps([asset()])
        envelope["sha256"] = hashlib.sha256(envelope["document"].encode()).hexdigest()
    with pytest.raises(ValueError):
        staged_collision_resource_pins(observations)


def test_passive_preparse_cannot_replace_fresh_resource_continuity(module, monkeypatch, tmp_path):
    root = tmp_path / "assets"
    observation, mesh = materialize(root)
    container = tmp_path / "container"
    container.touch()
    real_open = module.os.open

    def sdk_path(path):
        if str(path) == "/.dockerenv":
            return container
        if str(path).startswith("/assets/"):
            return root / str(path)[len("/assets/") :]
        return Path(path)

    def sdk_open(path, *args, **kwargs):
        return real_open(root if str(path) == "/assets" else path, *args, **kwargs)

    monkeypatch.setattr(module, "Path", sdk_path)
    monkeypatch.setattr(module.os, "open", sdk_open)
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    result = module.prewarm_prepared_collision_facts()
    assert result == {"scope": "OFFLINE_BYTE_FACTS_ONLY", "execution_authority": "NONE"}
    # Warm parsing cannot hide different actual resource bytes at enrollment.
    mesh.write_bytes(b"changed after passive preparation")
    with pytest.raises(ValueError):
        module.CollisionResourceContinuity(root, observation)


def test_passive_preparse_requires_owned_sdk_boundary(module, monkeypatch):
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "0")
    with pytest.raises(ValueError, match="isolated SDK"):
        module.prewarm_prepared_collision_facts()


def test_preparse_occurs_before_input_not_as_current_admission():
    source = (
        Path(__file__).resolve().parents[3]
        / "integrations/ros_probe/acceptance/simulation_current_process.py"
    ).read_text()
    assert source.index("    prewarm_prepared_collision_facts()") < source.index(
        "    raw = sys.stdin.buffer.readline"
    )
    assert "self._startup_deadline_ns = time.monotonic_ns() + 500_000_000" in source


def test_parsed_original_document_cache_cannot_be_mutated_or_hide_changed_document(tmp_path):
    from rosclaw.connectors.ros.context.collision_assets import _original_document_facts

    _original_document_facts.cache_clear()
    observations, _ = materialize(tmp_path / "assets")
    original = collision_assets_from_observations(observations)
    changed = collision_assets_from_observations(observations)
    changed[0][0]["sha256"] = "0" * 64
    next(iter(changed[1].values()))["local_min"][0] = -999
    assert collision_assets_from_observations(observations) == original
    altered = json.loads(json.dumps(observations))
    altered["prepared_collision_assets"]["document"] += " changed"
    with pytest.raises(ValueError):
        collision_assets_from_observations(altered)
    _original_document_facts.cache_clear()
