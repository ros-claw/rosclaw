"""Offline integrity and publication checks against the optional Zoo package."""

from __future__ import annotations

import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

from rosclaw.eurdf.zoo_client import (
    E_URDF_ZOO_AVAILABLE,
    EurdfZooClient,
    EurdfZooClientError,
)

pytestmark = pytest.mark.skipif(
    not E_URDF_ZOO_AVAILABLE, reason="optional e_urdf_zoo not installed"
)
HAND = "dexhands/inspire_hand/right"


@pytest.fixture
def client(tmp_path):
    robots = Path(__file__).parents[2] / "e-urdf-zoo/robots"
    return EurdfZooClient(zoo_path=robots, cache_dir=tmp_path / "cache")


@pytest.fixture
def source(tmp_path, client):
    # Explicit source names are independent of the nested canonical ID.
    return shutil.copytree(client.zoo_path / HAND, tmp_path / "offline")


def test_cache_pull_can_be_repeated(client, source):
    cached = client.pull(HAND, source_path=source)
    snapshot = {f.relative_to(cached): f.read_bytes() for f in cached.rglob("*") if f.is_file()}
    assert client.pull(HAND) == cached
    assert client.pull(HAND, source_path=source) == cached
    assert {
        f.relative_to(cached): f.read_bytes() for f in cached.rglob("*") if f.is_file()
    } == snapshot


def test_pins_manifest_revision_and_digest(client):
    cached = client.pull(HAND)
    assert client.resolve(HAND).version == "1.0.0"
    assert client.cache_list()[0]["version"] == "1.0.0"
    provenance = yaml.safe_load((cached / ".rosclaw_source.yaml").read_text())
    assert provenance["version"] == "1.0.0"
    assert len(provenance["sha256"]) == 64
    assert client.load(HAND, version="1.0.0").version == "1.0.0"
    with pytest.raises(EurdfZooClientError):
        client.load(HAND, version="9.0.0")


@pytest.mark.parametrize(
    "identifier", ["", ".", "bad/", "a//b", "a/./b", "../foreign", "/abs", "a\\b", "x:2"]
)
def test_reject_noncanonical_cache_key_before_resolution(client, source, identifier):
    with pytest.raises(EurdfZooClientError, match="asset ID"):
        client.resolve(identifier, source_path=source)
    assert not client.cache_dir.exists()


def test_explicit_source_identity_must_match(client, source):
    with pytest.raises(EurdfZooClientError, match="identity"):
        client.pull("dexhands/inspire_hand/left", source_path=source)
    assert not client.cache_dir.exists()


@pytest.mark.parametrize("part", ["model", "semantics"])
def test_references_are_relative_to_the_same_bundle(client, source, part):
    path = source / "manifest.yaml"
    data = yaml.safe_load(path.read_text())
    data[part]["urdf" if part == "model" else "safety_file"] = "../unrelated"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(EurdfZooClientError):
        client.load(HAND, source_path=source)


def test_validate_probes_the_resolved_copy(client, source):
    assert client.validate(HAND, source_path=source)["overall"] != "FAIL"
    (source / "safety.yaml").unlink()
    assert client.validate(HAND, source_path=source)["overall"] == "FAIL"
    with pytest.raises(EurdfZooClientError):
        client.pull(HAND, source_path=source)


def _inventory(source):
    return {
        path.relative_to(source).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize(
    "failure", ["edited", "missing", "extra", "escape", "algorithm", "malformed"]
)
def test_verify_published_checksums_before_import(client, source, failure):
    files = _inventory(source)
    if failure == "edited":
        with (source / "safety.yaml").open("a") as stream:
            stream.write("\n# edited\n")
    if failure == "missing":
        del files["capabilities.yaml"]
    if failure in ("extra", "escape"):
        files["../other" if failure == "escape" else "other"] = "f" * 64
    (source / "checksums.json").write_text(
        "{"
        if failure == "malformed"
        else json.dumps(
            {"algorithm": "other" if failure == "algorithm" else "sha256", "files": files}
        )
    )
    report = client.validate(HAND, source_path=source)
    assert report["overall"] == "FAIL"
    assert report["results"]["checksums.json"]["status"] == "FAIL"
    with pytest.raises(EurdfZooClientError):
        client.get_profile(HAND, source_path=source)
    with pytest.raises(EurdfZooClientError):
        client.pull(HAND, source_path=source)
    assert not (client.cache_dir / HAND).exists()


@pytest.mark.parametrize(
    "field",
    ["inventory", "license", "primary_format", "capabilities", "duplicate", "safety", "alias"],
)
def test_declared_requirements_cannot_be_silently_skipped(client, source, field):
    filename = (
        field
        if field in ("capabilities", "safety")
        else ("capabilities" if field == "duplicate" else "manifest")
    )
    path = source / (filename + ".yaml")
    data = yaml.safe_load(path.read_text())
    if field == "inventory":
        data["checksums"] = {"file": "expected.json"}
    elif field == "alias":
        data["model"]["mujoco_urdf"] = "../outside.urdf"
    elif field == "license":
        data["license"]["import_blocking"] = True
    elif field == "primary_format":
        data["model"]["urdf"] = None
    elif field == "duplicate":
        item = data["capabilities"][0].copy()
        item["real_robot_execution_allowed"] = True
        data["capabilities"].append(item)
    else:
        data["schema_version"] = "unsupported.v2"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(EurdfZooClientError):
        client.pull(HAND, source_path=source)
    assert not (client.cache_dir / HAND).exists()


def test_self_referencing_inventory_excluded_with_a_visible_warning(client, source):
    files = _inventory(source)
    index = source / "checksums.json"
    assert (
        client.validate(HAND, source_path=source)["results"][index.name]["status"]
        == "PASS_WITH_WARNINGS"
    )
    index.write_text(json.dumps({"algorithm": "sha256", "files": files}))
    assert client.validate(HAND, source_path=source)["results"][index.name]["status"] == "PASS"
    files[index.name] = "a" * 64
    index.write_text(json.dumps({"algorithm": "sha256", "files": files}))
    client.pull(HAND, source_path=source)
    report = client.validate(HAND)
    assert report["overall"] == "PASS_WITH_WARNINGS"
    assert report["results"][index.name]["status"] == "PASS_WITH_WARNINGS"
    assert report["bundle_sha256"] == client.resolve(HAND).sha256
    files["safety.yaml"] = "b" * 64
    index.write_text(json.dumps({"algorithm": "sha256", "files": files}))
    assert client.validate(HAND, source_path=source)["overall"] == "FAIL"


def test_never_replace_user_content(client):
    dest = client.cache_dir / HAND
    dest.mkdir(parents=True)
    note = dest / "unmanaged.txt"
    note.write_text("calibration notes")
    with pytest.raises(EurdfZooClientError):
        client.pull(HAND)
    assert note.read_text() == "calibration notes"


def test_never_overwrite_different_content_with_same_id(client, source):
    cached = client.pull(HAND)
    original = (cached / "safety.yaml").read_bytes()
    (source / "safety.yaml").write_bytes(original + b"\n# changed\n")
    with pytest.raises(EurdfZooClientError):
        client.pull(HAND, source_path=source)
    assert (cached / "safety.yaml").read_bytes() == original


def test_mutated_cache_cannot_be_consumed(client):
    dest = client.pull(HAND)
    (dest / "safety.yaml").write_text("unexpected: true\n")
    with pytest.raises(EurdfZooClientError):
        client.load(HAND)
    assert not client.cache_list()


def test_never_follow_directory_or_file_links(client, source, tmp_path):
    (source / "copy").symlink_to(source / "safety.yaml")
    with pytest.raises(EurdfZooClientError):
        client.pull(HAND, source_path=source)
    client.cache_dir.mkdir(exist_ok=True)
    (client.cache_dir / "dexhands").symlink_to(
        client.zoo_path / "dexhands", target_is_directory=True
    )
    assert not client.cache_list()
    with pytest.raises(EurdfZooClientError):
        client.resolve(HAND)


def test_failed_copy_has_no_published_or_partial_bundle(client, monkeypatch):
    def fail(src, dst, *args, **kwargs):
        dst = Path(dst)
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / "manifest.yaml", dst / "manifest.yaml")
        raise OSError("interrupted copy")

    monkeypatch.setattr(shutil, "copytree", fail)
    with pytest.raises((OSError, EurdfZooClientError)):
        client.pull(HAND)
    assert not (client.cache_dir / HAND).exists()
    assert not client.cache_list()


def test_concurrent_pulls_publish_a_single_complete_copy(client, source):
    with ThreadPoolExecutor(max_workers=4) as pool:
        copies = list(pool.map(lambda _: client.pull(HAND, source_path=source), range(8)))
    assert set(copies) == {client.cache_dir / HAND}
    assert len(client.cache_list()) == 1
    assert client.validate(HAND)["overall"] != "FAIL"


def test_conversion_rejects_unreadable_declared_model(client, source):
    (source / "model/model.urdf").write_text("incomplete")
    with pytest.raises(EurdfZooClientError):
        client.get_profile(HAND, source_path=source)


@pytest.mark.parametrize(
    "failure", ["missing", "invalid", "not_robot", "unsupported", "escape", "missing_version"]
)
def test_invalid_bundle_is_not_published(failure, client, source):
    model = source / "model/model.urdf"
    if failure == "missing":
        model.unlink()
    elif failure == "invalid":
        model.write_text("<robot")
    elif failure == "not_robot":
        model.write_text("<test/>")
    elif failure == "escape":
        sandbox = source / "sandbox.yaml"
        sandbox.write_text(sandbox.read_text().replace("model/model.urdf", "../outside"))
    else:
        path = source / "manifest.yaml"
        data = yaml.safe_load(path.read_text())
        if failure == "unsupported":
            data["schema_version"] = "example.v99"
        else:
            del data["asset"]["version"]
        path.write_text(yaml.safe_dump(data))
    with pytest.raises(EurdfZooClientError):
        client.pull(HAND, source_path=source)
    assert not (client.cache_dir / HAND).exists()


def test_manifest_restrictions_and_actual_assets_survive_normalization(client, source):
    path = source / "safety.yaml"
    safety = yaml.safe_load(path.read_text())
    safety["blocked_actions"].append({"id": "release", "reason": "offline only"})
    safety["global_policy"]["real_robot_execution_allowed"] = True
    path.write_text(yaml.safe_dump(safety))
    path = source / "capabilities.yaml"
    caps = yaml.safe_load(path.read_text())
    caps["forbidden_capabilities"] = []
    for cap in caps["capabilities"]:
        cap["real_robot_execution_allowed"] = True
    path.write_text(yaml.safe_dump(caps))
    complete = client.get_profile(HAND, source_path=source)
    assert complete.safety.environment["real_robot_execution_allowed"] is False
    assert complete.capability.precondition_checks["real_robot_execution_allowed"] is False
    assert all(not c["real_robot_execution_allowed"] for c in complete.capability.capabilities)
    normalized = client.get_eurdf_profile(HAND, source_path=source)
    assert normalized.assets == {"urdf": "model/model.urdf"}
    assert normalized.identity["robot_class"] == "end_effector"
    assert normalized.frames == {"root": "base_link", "mounting": "mounting", "tcp": "tcp"}
    assert any(r["id"] == "release" for r in normalized.forbidden_capabilities)
    assert normalized.metadata["bundle_sha256"] == client.resolve(HAND, source_path=source).sha256
    assert not complete.safety.emergency_stop.get("enabled")


def test_global_enable_cannot_lift_capability_restrictions(client, source):
    from rosclaw.body.compiler import EffectiveBodyCompiler
    from rosclaw.body.schema import BodyYaml

    for filename, field in (("manifest.yaml", "runtime_policy"), ("safety.yaml", "global_policy")):
        path = source / filename
        policy = yaml.safe_load(path.read_text())
        policy[field]["real_robot_execution_allowed"] = True
        if filename == "safety.yaml":
            policy["blocked_actions"].append({"id": "open_hand", "reason": "unavailable"})
        path.write_text(yaml.safe_dump(policy))
    path = source / "capabilities.yaml"
    caps = yaml.safe_load(path.read_text())
    caps["capabilities"][0]["real_robot_execution_allowed"] = True
    path.write_text(yaml.safe_dump(caps))
    complete = client.get_profile(HAND, source_path=source)
    assert complete.capability.precondition_checks["real_robot_execution_allowed"] is False
    assert all(not c["real_robot_execution_allowed"] for c in complete.capability.capabilities)
    normalized = client.get_eurdf_profile(HAND, source_path=source)
    assert any(
        r.get("enforcement", {}).get("real_robot_block")
        for r in normalized.forbidden_capabilities
        if r["id"] == "forceful_grasp_without_current_limit"
    )
    effective = EffectiveBodyCompiler().compile(normalized, BodyYaml())
    assert "open_hand" in effective.capabilities["blocked"]
    assert "close_hand_slowly" in effective.capabilities["degraded"]
    assert not effective.capabilities["enabled"]


def test_nested_cache_keys_cannot_mutate_an_existing_bundle(client, source):
    parent = client.pull(HAND)
    child = HAND + "/child"
    manifest = source / "manifest.yaml"
    data = yaml.safe_load(manifest.read_text())
    data["asset"]["id"] = child
    manifest.write_text(yaml.safe_dump(data))
    with pytest.raises(EurdfZooClientError):
        client.pull(child, source_path=source)
    assert client.load(HAND).asset_id == HAND
    assert not (parent / "child").exists()


@pytest.mark.parametrize("asset_id", [HAND, "dexhands/ability_hand/left", "grippers/panda/default"])
def test_cached_body_roundtrip_preserves_exact_bundle(tmp_path, monkeypatch, client, asset_id):
    from rosclaw.body.registry import BodyRegistryError
    from rosclaw.body.resolver import BodyResolver
    from rosclaw.body.service import BodyInstanceService

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    source = shutil.copytree(client.zoo_path / asset_id, tmp_path / "catalog")
    manifest = source / "manifest.yaml"
    data = yaml.safe_load(manifest.read_text())
    data["asset"]["version"] = "2.4.3"
    manifest.write_text(yaml.safe_dump(data))
    cached = EurdfZooClient().pull(asset_id, source_path=source)
    source.rename(tmp_path / "unmounted")
    digest = EurdfZooClient().resolve(asset_id).sha256
    service = BodyInstanceService(workspace=tmp_path)
    result = service.create_or_init(robot=asset_id, name="hand")
    assert result.profile_version == "2.4.3"
    assert result.eurdf_uri == f"rosclaw://eurdf/{asset_id}@2.4.3"
    resolver = BodyResolver(tmp_path)
    effective = resolver.get_effective_body()
    assert effective.source_trace["bundle_sha256"] == digest
    assert effective.identity["robot_class"] == "end_effector"
    assert effective.frames == {
        key: data["robot"][f"{key}_frame"] for key in ("root", "tcp", "mounting")
    }
    assert "isaacsim" not in effective.sandbox["compatible_engines"]
    assert effective.safety["environment"]["real_robot_execution_allowed"] is False
    lock = yaml.safe_load(resolver.eurdf_lock_path.read_text())
    assert lock["bundle_sha256"] == digest
    assert lock["profile_version"] == "2.4.3"
    before = resolver.body_yaml_path.read_bytes()
    with pytest.raises(BodyRegistryError):
        service.create_or_init(robot=asset_id, name="hand", version="1.0.0", force=True)
    assert resolver.body_yaml_path.read_bytes() == before
    cached.rename(tmp_path / "cache-offline")
    assert (
        BodyResolver(tmp_path).get_effective_body().effective_body_hash
        == result.effective_body_hash
    )
