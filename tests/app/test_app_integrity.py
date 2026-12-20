"""An App must execute exactly the manifest bytes that the user installed."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from rosclaw.app.cli import dispatch_app_argv
from rosclaw.app.schema import AppManifest
from rosclaw.app.store import AppStore, AppStoreError

BASE = """apiVersion: rosclaw.io/v1
kind: App
metadata: {name: inspection, version: 1.0.0}
requires: {capabilities: [sensor.read]}
workflow:
  - call: sensor.read
    save_as: sense
    timeout_sec: 20
    input: {kind: rgb}
"""


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "app.yaml"
    path.write_text(BASE)
    return path


@pytest.fixture
def store(tmp_path):
    return AppStore(tmp_path / "home")


@pytest.mark.parametrize(
    "old,new",
    [
        ("sensor.read\n", "sensor.read\n    call: sensor.read\n"),
        ("{kind: rgb}", "{kind: rgb, kind: depth}"),
        ("{kind: rgb}", "{x: &value 2, y: *value}"),
        ("{kind: rgb}", "{<<: {kind: rgb}}"),
        ("{kind: rgb}", "{x: .inf}"),
        ("{kind: rgb}", "{x: .nan}"),
        ("{kind: rgb}", "{1: bad}"),
        ("{kind: rgb}", "{x: 2026-12-20}"),
        ("{kind: rgb}", "{x: !!binary c2Vuc2U=}"),
        ("timeout_sec: 20", "timeout_sec: true"),
        ("timeout_sec: 20", "timeout_sec: '20'"),
        ("save_as: sense", "save_as: input"),
        ("version: 1.0.0", "version: '  1.0.0 '"),
        ("version: 1.0.0", "version: '1.0.0\\n'"),
        ("version: 1.0.0", "version: '1.0." + "7" * 245 + "'"),
    ],
)
def test_manifest_rejects_ambiguous_workflow_fields(source, store, old, new):
    source.write_text(BASE.replace(old, new))
    with pytest.raises((ValueError, AppStoreError)):
        store.install(source)
    assert not store.list_installed()


@pytest.mark.parametrize(
    "corruption",
    ["duplicate", "malformed", "unknown", "alias", "name", "version", "path", "record", "links"],
)
def test_index_must_identify_the_exact_installed_app(source, store, corruption):
    record = store.install(source)
    data = json.loads(store.index_path.read_bytes())
    apps = data["apps"]
    row = apps["inspection"]
    if corruption == "duplicate":
        store.index_path.write_text('{"apps":{},' + json.dumps(data)[1:])
    elif corruption == "links":
        other = store.index_path.with_suffix(".old")
        store.index_path.rename(other)
        store.index_path.symlink_to(other)
    else:
        if corruption == "malformed":
            data = []
        elif corruption == "record":
            apps["inspection"] = 0
        elif corruption == "alias":
            apps["alias"] = apps.pop("inspection")
        elif corruption == "name":
            row["name"] = "../inspection"
        elif corruption == "version":
            row["version"] = "../../output"
        elif corruption == "unknown":
            row["args"] = {"secret": "changed"}
        elif corruption == "path":
            row["path"] = str(Path(record.path).parent / "replacement")
        store.index_path.write_text(json.dumps(data))
    with pytest.raises(AppStoreError):
        store.list_installed()


@pytest.mark.parametrize("force", [False, True])
def test_existing_version_is_rechecked_and_force_can_repair_without_removing_other_files(
    source, store, force
):
    record = store.install(source)
    location = Path(record.path)
    extra = location / "user-notes"
    extra.write_text("user data")
    (location / "app.yaml").write_text(BASE.replace("rgb", "depth"))
    if force:
        store.install(source, force=True)
        assert store.resolve("inspection")[1].workflow[0].input["kind"] == "rgb"
    else:
        with pytest.raises(AppStoreError, match="integrity"):
            store.install(source)
    assert extra.read_text() == "user data"


def test_replacing_same_version_can_never_break_published_record(monkeypatch, store, source):
    initial = store.install(source)
    source.write_text(BASE.replace("rgb", "depth"))

    def interrupted(records):
        raise OSError("storage interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(store, "_save_unlocked", interrupted)
        with pytest.raises((OSError, AppStoreError), match="interrupted"):
            store.install(source, force=True)
    assert store.resolve("inspection@1.0.0")[0] == initial
    newer = store.install(source, force=True)
    assert newer.manifest_digest != initial.manifest_digest
    assert (Path(initial.path) / "app.yaml").read_text() == BASE
    assert store.resolve("inspection")[1].workflow[0].input["kind"] == "depth"


def test_resolve_never_parses_a_second_snapshot(monkeypatch, store, source):
    record = store.install(source)
    original = Path.read_bytes
    path = Path(record.path) / "app.yaml"

    def replace_after_hash(candidate):
        data = original(candidate)
        if candidate == path:
            path.write_text(BASE.replace("rgb", "depth"))
        return data

    monkeypatch.setattr(Path, "read_bytes", replace_after_hash)
    selected, app = store.resolve("inspection")
    assert selected.manifest_digest == "sha256:" + hashlib.sha256(BASE.encode()).hexdigest()
    assert app.workflow[0].input == {"kind": "rgb"}


@pytest.mark.parametrize("part", ["home", "apps", "installed", "parent", "manifest", "source"])
def test_app_store_rejects_symlink_components_even_with_matching_content(
    tmp_path, source, store, part
):
    record = store.install(source)
    path = {
        "home": store.home,
        "apps": store.home / "apps",
        "installed": store.root,
        "parent": store.root / "inspection",
        "manifest": Path(record.path) / "app.yaml",
        "source": source,
    }[part]
    target = tmp_path / "moved"
    path.rename(target)
    path.symlink_to(target)
    with pytest.raises((AppStoreError, ValueError, OSError)):
        if part == "source":
            store.install(source.parent, force=True)
        else:
            AppStore(store.home).resolve("inspection")


def test_index_temporary_files_are_private_and_unique(tmp_path, source, store):
    store.index_path.parent.mkdir(parents=True)
    witness = tmp_path / "keep-me"
    witness.write_text("owned")
    store.index_path.with_suffix(".tmp").symlink_to(witness)
    store.install(source)
    assert witness.read_text() == "owned"
    assert store.index_path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("ref", ["realsense-inspect", "ros-claw/realsense-inspect"])
def test_workspace_names_cannot_shadow_bundled_identifiers(tmp_path, store, monkeypatch, ref):
    monkeypatch.chdir(tmp_path)
    Path(ref).mkdir(parents=True)
    (Path(ref) / "app.yaml").write_text(BASE)
    record = store.install(ref)
    assert record.name == "realsense-inspect"
    assert record.source == ref
    assert store.install(Path(ref).absolute()).name == "inspection"


def test_concurrent_publication_preserves_every_complete_record(tmp_path, store):
    sources = []
    for i in range(8):
        path = tmp_path / f"inspection-{i}.yaml"
        path.write_text(BASE.replace("inspection,", f"inspection-{i},"))
        sources.append(path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(store.install, sources))
    assert records == store.list_installed()
    assert all(store.resolve(item.name)[0] == item for item in records)


@pytest.mark.parametrize("op", ["init", "add", "validate", "install"])
def test_cli_rejects_redirected_manifest_without_overwriting_external_data(
    source, tmp_path, capsys, op
):
    app = tmp_path / "inspection"
    app.mkdir()
    (app / "app.yaml").symlink_to(source)
    command = {
        "init": ["init", "inspection", "--path", str(tmp_path), "--force"],
        "add": ["add", "sensor.check", "--app", str(app)],
        "validate": ["validate", str(app)],
        "install": ["install", str(app), "--home", str(tmp_path / "home")],
    }[op]
    assert dispatch_app_argv(["app", *command, "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert source.read_text() == BASE


def test_bad_yaml_has_a_structured_cli_error_without_data(source, capsys):
    source.write_text("metadata: [TOP_SECRET")
    assert dispatch_app_argv(["app", "validate", str(source), "--json"]) == 2
    response = json.loads(capsys.readouterr().out)
    assert not response["ok"]
    assert "TOP_SECRET" not in str(response)


def test_cli_add_refuses_ambiguous_input_without_writing(source, capsys):
    assert (
        dispatch_app_argv(
            [
                "app",
                "add",
                "sensor.read",
                "--app",
                str(source),
                "--input",
                '{"k":1,"k":2}',
                "--json",
            ]
        )
        == 2
    )
    assert not json.loads(capsys.readouterr().out)["ok"]
    assert source.read_text() == BASE


def test_manifest_size_is_bounded(source):
    source.write_text(BASE + "#" + "z" * 2**20)
    with pytest.raises(ValueError):
        AppManifest.from_path(source)


def test_cli_validate_looks_up_the_same_entry_as_run(tmp_path, monkeypatch, capsys, store, source):
    installed = store.install(source)
    monkeypatch.chdir(tmp_path)
    candidate = tmp_path / "inspection"
    candidate.mkdir()
    (candidate / "app.yaml").write_text(BASE.replace("inspection", "another"))
    assert (
        dispatch_app_argv(["app", "validate", "inspection", "--home", str(store.home), "--json"])
        == 0
    )
    checked = json.loads(capsys.readouterr().out)
    assert checked["name"] == "inspection"
    assert checked["manifest_digest"] == installed.manifest_digest
    assert (
        dispatch_app_argv(["app", "validate", "./inspection", "--home", str(store.home), "--json"])
        == 0
    )
    local = json.loads(capsys.readouterr().out)
    assert local["name"] == "another"
    assert (
        local["manifest_digest"]
        == "sha256:" + hashlib.sha256((candidate / "app.yaml").read_bytes()).hexdigest()
    )


def test_cli_validation_error_omits_inline_secrets(tmp_path, source, capsys):
    source.write_text(BASE.replace("timeout_sec: 20", "timeout_sec: TOP_SECRET"))
    assert (
        dispatch_app_argv(
            ["app", "install", str(source), "--home", str(tmp_path / "home"), "--json"]
        )
        == 2
    )
    response = json.loads(capsys.readouterr().out)
    assert not response["ok"] and "TOP_SECRET" not in str(response)
    assert "timeout_sec" in response["error"]["message"]


@pytest.mark.parametrize("name", ["missing", "ros-claw/missing"])
def test_public_install_namespace_cannot_be_rebound_to_workspace_recipes(
    name, monkeypatch, tmp_path, store
):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / name
    target.mkdir(parents=True)
    (target / "app.yaml").write_text(BASE)
    if name.startswith("ros-claw/"):
        with pytest.raises(AppStoreError):
            store.install(name)
    assert store.install(f"./{name}").name == "inspection"


def test_single_manifest_v1_lock_is_still_readable(source, store):
    record = store.install(source)
    old_path = store.root / record.name / record.version
    raw = json.loads(store.index_path.read_bytes())
    raw["apps"][record.name]["path"] = str(old_path)
    (old_path / "app.yaml").write_bytes(source.read_bytes())
    store.index_path.write_text(json.dumps(raw))
    assert store.resolve("inspection")[1] == AppManifest.from_bytes(source.read_bytes())
    newer = store.install(source, force=True)
    assert Path(newer.path).parent == old_path
    assert (old_path / "app.yaml").read_text() == BASE


def test_manifest_directory_cannot_be_replaced_by_a_yaml_file(store, source):
    record = store.install(source)
    path = Path(record.path)
    (path / "app.yaml").unlink()
    path.rmdir()
    path.write_bytes(source.read_bytes())
    with pytest.raises(AppStoreError):
        store.resolve("inspection")


def test_manifest_must_match_app_identity_even_with_valid_replacement_digest(store, source):
    record = store.install(source)
    raw = json.loads(store.index_path.read_bytes())
    data = BASE.replace("inspection", "another").encode()
    digest = hashlib.sha256(data).hexdigest()
    location = store.root / record.name / record.version / digest
    location.mkdir()
    (location / "app.yaml").write_bytes(data)
    raw["apps"][record.name].update(manifest_digest="sha256:" + digest, path=str(location))
    store.index_path.write_text(json.dumps(raw))
    with pytest.raises(AppStoreError):
        store.resolve(record.name)
