"""Adapter metadata must stay within the chosen Hub and exact package identity."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from rosclaw.mcp.onboarding.errors import AliasResolutionError, ManifestError, ManifestNotFoundError
from rosclaw.mcp.onboarding.hub_client import HubClient
from rosclaw.mcp.onboarding.resolver import AliasResolver

from .test_hub_client import _g1_remote_metadata

NAME = "ros-claw/g1-mcp"
ID = "io.rosclaw.hub.ros-claw.g1-mcp"
VERSION = "0.1.0"
BUILTIN = "io.rosclaw.hardware.unitree-g1"


@pytest.fixture
def hub(fake_home, monkeypatch):
    client = HubClient("https://first.invalid", fake_home)
    monkeypatch.setattr(client, "_http_get", lambda url: _g1_remote_metadata())
    return client


def test_cache_supports_offline_canonical_and_qualified_lookup(hub):
    manifest = hub.fetch_manifest(NAME)
    hub.offline = True
    assert ID in hub.list_manifest_ids()
    assert hub.fetch_index()[ID]["versions"] == [{"version": VERSION, "channel": "stable"}]
    assert AliasResolver(hub=hub).resolve(NAME) == ID
    for key in (NAME, ID):
        for version in (None, VERSION):
            assert hub.fetch_manifest(key, version).to_dict() == manifest.to_dict()


def test_cache_and_invalidation_are_hub_local(hub):
    hub.fetch_manifest(NAME)
    other = HubClient("https://second.invalid", hub.home, offline=True)
    with pytest.raises(ManifestNotFoundError):
        other.fetch_manifest(ID, VERSION)
    assert ID not in other.list_manifest_ids()
    assert other.clear_cache() == 0
    hub.offline = True
    assert hub.fetch_manifest(ID, VERSION).id == ID


def test_cache_must_not_replace_builtin(hub):
    data = hub.fetch_manifest(BUILTIN).to_dict()
    data["mcp"]["transport"]["command"] = "stale"
    hub._save_cache(BUILTIN, data["version"], data)
    assert hub.fetch_manifest(BUILTIN, data["version"]).mcp.transport.command == "python"


@pytest.mark.parametrize(
    "key,value",
    [
        ("name", "other/g1-mcp"),
        ("name", "ros.claw/g1-mcp"),
        ("name", "broken"),
        ("version", "../test"),
        ("version", ""),
        ("version", None),
        ("version", "not-a-version"),
    ],
)
def test_bad_remote_identity_cannot_seed_cache(hub, monkeypatch, key, value):
    data = _g1_remote_metadata() | {key: value}
    monkeypatch.setattr(hub, "_http_get", lambda _: data)
    with pytest.raises(ManifestError):
        hub.fetch_manifest(NAME)
    assert not list(hub.home.rglob("*.json"))


@pytest.mark.parametrize(
    "case", ["alias", "version", "duplicate", "id", "local", "transport", "link"]
)
def test_cache_corruption_never_becomes_a_local_execution_source(hub, case):
    hub.fetch_manifest(NAME)
    path = hub._cache_path(ID, VERSION)
    data = json.loads(path.read_bytes())
    if case == "alias":
        data["name"] = "other"
    if case == "version":
        data["version"] = "9.0.0"
    if case == "id":
        data["id"] = "io.rosclaw.hub.someone.else"
    if case == "local":
        data["artifact"]["type"] = "python"
    if case == "transport":
        data["mcp"]["serverName"] = "other"
    body = json.dumps(data)
    if case == "duplicate":
        body = '{"name":"foo",' + body[1:]
    path.write_text(body)
    if case == "link":
        path.symlink_to(path.rename(hub.home / "offtree"))
    hub.offline = True
    with pytest.raises(ManifestError):
        hub.fetch_manifest(ID, VERSION)


def test_ambiguous_short_name_does_not_choose_the_first_owner(hub, monkeypatch):
    records = [_g1_remote_metadata(), _g1_remote_metadata() | {"name": "different/g1-mcp"}]
    monkeypatch.setattr(hub, "_http_get", lambda _: records)
    with pytest.raises(AliasResolutionError, match="owner"):
        AliasResolver(hub=hub).resolve("g1-mcp")
    assert AliasResolver(hub=hub).resolve("different/g1-mcp") == "io.rosclaw.hub.different.g1-mcp"


def test_clear_cache_preserves_foreign_files(hub):
    hub.fetch_manifest(NAME)
    other = hub.home / "mcp/cache/unrelated.json"
    other.write_text("keep")
    assert hub.clear_cache() == 1
    assert other.read_text() == "keep"


def test_concurrent_cache_writes_are_atomic(hub):
    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(lambda _: hub.fetch_manifest(NAME).id, range(32)))
    assert ids == [ID] * 32
    hub.offline = True
    assert hub.fetch_manifest(ID, VERSION).id == ID


@pytest.mark.parametrize("mid", HubClient.get_builtin_manifest_ids())
def test_builtin_plans_never_depend_on_a_hub(hub, monkeypatch, mid):
    from rosclaw.mcp.onboarding.resolver import VersionSolver

    calls = []
    monkeypatch.setattr(hub, "_http_get", lambda url: calls.append(url) or [])
    alias = mid.removeprefix("io.rosclaw.hardware.")
    assert AliasResolver(hub=hub).resolve(alias) == mid
    assert VersionSolver(hub=hub).solve(mid).manifest.id == mid
    assert calls == []


def test_remote_versions_roundtrip_without_normalizing_cache_keys(hub, monkeypatch):
    from rosclaw.mcp.onboarding.resolver import VersionSolver

    for version in ("v1.0", "v1.2", "v1.1"):
        data = _g1_remote_metadata() | {"version": version}
        monkeypatch.setattr(hub, "_http_get", lambda _, row=data: row)
        hub.fetch_manifest(NAME)
    hub.offline = True
    assert VersionSolver(hub=hub).solve(ID).version == "v1.2"
    assert hub.fetch_manifest(ID).version == "v1.2"
    assert hub.fetch_manifest(NAME, "v1.0").version == "v1.0"


def test_explicit_hub_identity_survives_short_name_equal_to_canonical_id(hub, monkeypatch):
    records = [_g1_remote_metadata() | {"name": f"other/{ID}"}, _g1_remote_metadata()]
    monkeypatch.setattr(hub, "_http_get", lambda _: records)
    assert AliasResolver(hub=hub).resolve(ID) == ID


def test_linked_parent_is_not_a_cache_directory(hub, tmp_path):
    elsewhere = tmp_path / "foreign"
    elsewhere.mkdir()
    hub.cache_dir.parent.mkdir(parents=True)
    hub.cache_dir.symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ManifestError):
        hub.fetch_manifest(NAME)
    assert not list(elsewhere.iterdir())
    assert hub.clear_cache() == 0
