"""Tests for Hardware MCP body/e-URDF binding."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from rosclaw.mcp.onboarding.binding import BindingResult, BodyBindingManager, _build_body_patch
from rosclaw.mcp.onboarding.errors import BindingError, BodyNotLinkedError, EurdfProfileMissingError
from rosclaw.mcp.onboarding.schema import (
    BodyBindingTemplate,
    McpManifest,
)


def test_build_body_patch_with_write_paths() -> None:
    binding = BodyBindingTemplate(
        body_type="unitree-g1",
        binding_key="unitree_g1",
        write_paths={"mcpBinding": "mcp_bindings.unitree_g1"},
        template={
            "mcp_bindings": {
                "unitree_g1": {
                    "server": "rosclaw-unitree-g1",
                    "manifest_id": "io.rosclaw.hardware.unitree-g1",
                }
            }
        },
    )
    patch = _build_body_patch(binding)
    assert "mcp_bindings.unitree_g1" in patch
    assert patch["mcp_bindings.unitree_g1"]["server"] == "rosclaw-unitree-g1"


def test_build_body_patch_merge_top_level_untargeted() -> None:
    binding = BodyBindingTemplate(
        body_type="generic",
        binding_key="generic",
        write_paths={"a": "foo.bar"},
        template={"foo": {"bar": 1}, "baz": 2},
    )
    patch = _build_body_patch(binding)
    # baz is a top-level key not targeted, so it should be merged.
    assert patch["foo.bar"] == 1
    assert patch["baz"] == 2


def test_build_body_patch_skips_targeted_prefix() -> None:
    binding = BodyBindingTemplate(
        body_type="generic",
        binding_key="generic",
        write_paths={"a": "foo.bar"},
        template={"foo": {"bar": 1, "other": 2}},
    )
    patch = _build_body_patch(binding)
    assert "foo" not in patch
    assert patch["foo.bar"] == 1


def test_apply_binding_dry_run_missing_required_profile(
    unitree_manifest: McpManifest,
    fake_home: Path,
    monkeypatch_registry: Any,
) -> None:
    manager = BodyBindingManager(workspace=fake_home)
    with pytest.raises(EurdfProfileMissingError):
        manager.apply_binding(unitree_manifest, dry_run=True)


def test_apply_binding_dry_run_with_installed_profile(
    unitree_manifest: McpManifest,
    fake_home: Path,
    monkeypatch_registry: Any,
) -> None:
    monkeypatch_registry.install("unitree-g1")
    manager = BodyBindingManager(workspace=fake_home)
    result = manager.apply_binding(unitree_manifest, dry_run=True)
    assert isinstance(result, BindingResult)
    assert result.binding_key == "unitree_g1"
    assert "mcp_bindings.unitree_g1" in result.patched_paths
    assert result.eurdf_profile == "unitree-g1"
    assert result.eurdf_hash is not None


def test_apply_binding_writes_body_yaml(
    unitree_manifest: McpManifest,
    fake_home: Path,
    monkeypatch_registry: Any,
) -> None:
    monkeypatch_registry.install("unitree-g1")
    # Ensure body.yaml exists.
    body_path = fake_home / "body" / "body.yaml"
    body_path.parent.mkdir(parents=True, exist_ok=True)
    body_path.write_text("schema_version: rosclaw.body.v1\n", encoding="utf-8")

    manager = BodyBindingManager(workspace=fake_home)
    result = manager.apply_binding(unitree_manifest, dry_run=False)

    data = yaml.safe_load(body_path.read_text(encoding="utf-8"))
    assert data["mcp_bindings"]["unitree_g1"]["server"] == "rosclaw-unitree-g1"
    assert result.eurdf_profile == "unitree-g1"


def test_apply_binding_raises_when_body_not_linked(
    unitree_manifest: McpManifest,
    fake_home: Path,
    monkeypatch_registry: Any,
) -> None:
    monkeypatch_registry.install("unitree-g1")
    manager = BodyBindingManager(workspace=fake_home)
    with pytest.raises(BodyNotLinkedError):
        manager.apply_binding(unitree_manifest, dry_run=False)


def test_no_binding_when_manifest_lacks_body_binding(
    unitree_manifest: McpManifest,
    fake_home: Path,
) -> None:
    manifest = unitree_manifest
    manifest.body_binding = None
    manager = BodyBindingManager(workspace=fake_home)
    result = manager.apply_binding(manifest, dry_run=True)
    assert result.binding_key == manifest.server_name
    assert result.patched_paths == []


def test_optional_profile_missing_not_error(
    realsense_manifest: McpManifest,
    fake_home: Path,
    monkeypatch_registry: Any,
) -> None:
    # realsense e-URDF profile is optional.
    manager = BodyBindingManager(workspace=fake_home)
    body_path = fake_home / "body" / "body.yaml"
    body_path.parent.mkdir(parents=True, exist_ok=True)
    body_path.write_text("schema_version: rosclaw.body.v1\n", encoding="utf-8")
    result = manager.apply_binding(realsense_manifest, dry_run=False)
    assert result.eurdf_profile is None
    assert "mcp_bindings.realsense_d455" in result.patched_paths


def test_binding_preserves_unmodelled_fields_and_changes_only_its_entry(
    unitree_manifest,
    fake_home,
    monkeypatch_registry,
):
    monkeypatch_registry.install("unitree-g1")
    seed = Path(__file__).parent / "fixtures/body/unitree-g1.yaml"
    manager = BodyBindingManager(workspace=fake_home)
    path = manager.resolver.body_yaml_path
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_load(seed.read_text())
    expected = body["mcp_bindings"].pop("unitree_g1")
    body["mcp_bindings"]["extra"] = {"server": "unrelated"}
    body["extension"] = {"serial": "user-field"}
    path.write_text(yaml.safe_dump(body))
    result = manager.apply_binding(unitree_manifest)
    assert result.missing_required_fields == []
    body["mcp_bindings"]["unitree_g1"] = expected
    assert yaml.safe_load(path.read_text()) == body
    first = path.read_bytes()
    manager.apply_binding(unitree_manifest)
    assert path.read_bytes() == first
    assert not manager.resolver.eurdf_lock_path.exists()
    assert not manager.resolver.eurdf_profile_path.exists()


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("field", ["identity", "path", "key", "manifest", "server", "empty"])
def test_manifest_cannot_change_other_body_fields(
    unitree_manifest,
    fake_home,
    monkeypatch_registry,
    field,
    dry_run,
):
    monkeypatch_registry.install("unitree-g1")
    binding = unitree_manifest.body_binding
    entry = binding.template["mcp_bindings"]["unitree_g1"]
    if field == "identity":
        binding.template["identity"] = {"serial": "unexpected"}
    elif field == "path":
        binding.write_paths["mcpBinding"] = "capabilities.enabled"
    elif field == "key":
        binding.binding_key = "different"
    elif field == "manifest":
        entry["manifest_id"] = "different"
    elif field == "server":
        entry["server"] = "different"
    else:
        binding.template.clear()
    manager = BodyBindingManager(workspace=fake_home)
    path = manager.resolver.body_yaml_path
    path.parent.mkdir(parents=True, exist_ok=True)
    initial = b"schema_version: rosclaw.body.v1\n"
    path.write_bytes(initial)
    with pytest.raises(BindingError):
        manager.apply_binding(unitree_manifest, dry_run=dry_run)
    assert path.read_bytes() == initial


def test_binding_conflict_is_not_an_overwrite(unitree_manifest, fake_home, monkeypatch_registry):
    monkeypatch_registry.install("unitree-g1")
    manager = BodyBindingManager(workspace=fake_home)
    path = manager.resolver.body_yaml_path
    path.parent.mkdir(parents=True, exist_ok=True)
    seed = b"mcp_bindings: {unitree_g1: {server: external, manifest_id: custom}}\n"
    path.write_bytes(seed)
    with pytest.raises(BindingError, match="already"):
        manager.apply_binding(unitree_manifest)
    assert path.read_bytes() == seed
