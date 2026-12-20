"""PR-3 GREEN — installing remote official skills actually works (doc §11/§12).

(Was PR-1 RED: ``skill install ros-claw/ros_install`` failed with
"Builtin skill not found". PR-3 implements the real installer.)
"""

from __future__ import annotations

import argparse
import json

import pytest

from rosclaw.skill.cli import add_skill_hub_parsers, cmd_skill_install


class TestSkillInstaller:
    def test_install_namespaced_ref_from_official_registry(self, official_registry, rosclaw_home):
        from rosclaw.skill.installer import SkillInstaller

        receipt = SkillInstaller(rosclaw_home).install("ros-claw/ros_install")
        assert receipt.version == "0.2.0"

        pkg_dir = rosclaw_home / "skills" / "ros-claw" / "ros_install" / "0.2.0"
        assert (pkg_dir / "skill.yaml").exists()
        assert (pkg_dir / "entrypoint.py").exists()

    def test_install_writes_lockfile_with_pinned_digest(self, official_registry, rosclaw_home):
        """doc §11: installed.lock.json pins version + package digest forever."""
        from rosclaw.skill.installer import SkillInstaller

        receipt = SkillInstaller(rosclaw_home).install("ros-claw/ros_install")
        lockfile = rosclaw_home / "skills" / "installed.lock.json"
        entry = json.loads(lockfile.read_text(encoding="utf-8"))["ros-claw/ros_install"]
        assert entry["version"] == "0.2.0"
        assert entry["package_digest"] == receipt.package_digest
        assert entry["package_digest"].startswith("sha256:")
        assert entry["trust"] in {"official_signed", "official"}

    def test_install_rejects_package_digest_mismatch(
        self, official_registry, rosclaw_home, monkeypatch, tmp_path
    ):
        """doc §13: a tampered package must never be extracted."""
        from rosclaw.skill.installer import SkillInstaller, SkillInstallError

        payload = json.loads(official_registry.read_text(encoding="utf-8"))
        payload["skills"][0]["checksums"]["package_sha256"] = "sha256:" + "0" * 64
        tampered = tmp_path / "tampered.json"
        tampered.write_text(json.dumps(payload), encoding="utf-8")
        monkeypatch.setenv("ROSCLAW_SKILLS_REGISTRY_URL", tampered.as_uri())

        with pytest.raises(SkillInstallError):
            SkillInstaller(rosclaw_home).install("ros-claw/ros_install")
        assert not (rosclaw_home / "skills" / "ros-claw").exists()

    def test_install_is_atomic_when_fetch_fails(self, rosclaw_home, monkeypatch):
        from rosclaw.skill.installer import SkillInstaller, SkillInstallError

        monkeypatch.setenv("ROSCLAW_SKILLS_REGISTRY_URL", "http://127.0.0.1:1/unreachable.json")
        with pytest.raises(SkillInstallError):
            SkillInstaller(rosclaw_home).install("ros-claw/ros_install")
        # No half-extracted skill tree may survive a failed install.
        skills_dir = rosclaw_home / "skills" / "ros-claw"
        assert not skills_dir.exists() or not any(skills_dir.rglob("skill.yaml"))

    def test_unknown_namespaced_ref_fails_with_clear_error(self, official_registry, rosclaw_home):
        from rosclaw.skill.installer import SkillInstaller, SkillInstallError

        with pytest.raises(SkillInstallError, match="not found"):
            SkillInstaller(rosclaw_home).install("ros-claw/does_not_exist")


class TestCliSkillInstall:
    def test_cli_install_namespaced_ref_succeeds(self, official_registry, rosclaw_home, capsys):
        """doc §16: `rosclaw skill install ros-claw/ros_install` must work."""
        parser = argparse.ArgumentParser()
        add_skill_hub_parsers(parser.add_subparsers())
        args = parser.parse_args(["install", "ros-claw/ros_install"])
        assert cmd_skill_install(args) == 0
        assert "ros-claw/ros_install" in capsys.readouterr().out


_REF = "ros-claw/ros_install"


def _modify(registry, **fields):
    payload = json.loads(registry.read_text())
    payload["skills"][0].update(fields)
    registry.write_text(json.dumps(payload))


def test_repeat_install_uses_catalog_version_without_replacing_it(official_registry, rosclaw_home):
    from rosclaw.skill.installer import SkillInstaller

    installer = SkillInstaller(rosclaw_home)
    _modify(official_registry, signature_verified=True)
    first = installer.install(_REF)
    assert first.trust == "official"
    lock = installer.lockfile.read_bytes()
    before = first.install_dir.stat().st_ino
    assert installer.install(_REF) == first
    assert installer.lockfile.read_bytes() == lock
    assert first.install_dir.stat().st_ino == before


@pytest.mark.parametrize(
    "kind", ["manifest", "version", "namespace", "duplicate", "link", "trailer", "not_archive"]
)
def test_package_must_match_catalog_before_activation(
    official_registry, rosclaw_home, tmp_path, kind
):
    import hashlib
    import tarfile

    from rosclaw.skill.installer import SkillInstaller, SkillInstallError
    from tests.skill.conftest import (
        ROS_INSTALL_V2_MANIFEST,
        build_package_tarball,
        registry_payload,
    )

    manifest = ROS_INSTALL_V2_MANIFEST
    if kind == "manifest":
        manifest = manifest.replace("name: ros_install", "name: other")
    if kind == "version":
        manifest = manifest.replace("version: 0.2.0", "version: 0.3.0")
    if kind == "namespace":
        manifest = manifest.replace("namespace: ros-claw", "namespace: another")
    if kind == "duplicate":
        manifest += "\nmetadata: {name: ros_install}\n"
    tarball, _ = build_package_tarball(tmp_path, manifest=manifest)
    if kind == "link":
        (tmp_path / "ros_install/other").symlink_to("skill.yaml")
        with tarfile.open(tarball, "w:gz") as tar:
            tar.add(tmp_path / "ros_install", arcname="ros_install")
    if kind == "trailer":
        tarball.write_bytes(tarball.read_bytes()[:-8])
    if kind == "not_archive":
        tarball.write_bytes(b"wrong")
    digest = "sha256:" + hashlib.sha256(tarball.read_bytes()).hexdigest()
    official_registry.write_text(json.dumps(registry_payload(tarball, digest)))
    installer = SkillInstaller(rosclaw_home)
    with pytest.raises(SkillInstallError):
        installer.install(_REF)
    assert not installer.lockfile.exists()
    assert not (installer.skills_dir / _REF / "0.2.0").exists()
    assert not list(installer.skills_dir.glob(".install-*"))


@pytest.mark.parametrize("content", ["[]", "{", '{"legacy":{"version":"../bad"}}', '{"k":1,"k":2}'])
def test_corrupt_installed_index_is_never_replaced(official_registry, rosclaw_home, content):
    from rosclaw.skill.installer import SkillInstaller, SkillInstallError

    installer = SkillInstaller(rosclaw_home)
    installer.skills_dir.mkdir(exist_ok=True)
    installer.lockfile.write_text(content)
    with pytest.raises(SkillInstallError):
        installer.install(_REF)
    assert installer.lockfile.read_text() == content
    assert not (installer.skills_dir / _REF / "0.2.0").exists()


def test_failed_install_does_not_replace_a_user_tree(official_registry, rosclaw_home):
    from rosclaw.skill.installer import SkillInstaller, SkillInstallError

    installer = SkillInstaller(rosclaw_home)
    folder = installer.skills_dir / _REF / "0.2.0"
    folder.mkdir(parents=True)
    (folder / "note").write_text("unrelated")
    with pytest.raises(SkillInstallError):
        installer.install(_REF)
    assert (folder / "note").read_text() == "unrelated"
    assert not installer.lockfile.exists()


def test_index_write_failure_preserves_previous_install(
    official_registry, rosclaw_home, monkeypatch
):
    import os

    from rosclaw.skill.installer import SkillInstaller, SkillInstallError
    from tests.skill.conftest import (
        ROS_INSTALL_V2_MANIFEST,
        build_package_tarball,
        registry_payload,
    )

    installer = SkillInstaller(rosclaw_home)
    original = installer.install(_REF)
    previous = installer.lockfile.read_bytes()
    manifest = ROS_INSTALL_V2_MANIFEST.replace("version: 0.2.0", "version: 0.3.0")
    raw = registry_payload(*build_package_tarball(official_registry.parent, manifest=manifest))
    raw["skills"][0]["version"] = "0.3.0"
    official_registry.write_text(json.dumps(raw))
    replace = os.replace

    def fail_index(src, dst, **kwargs):
        if str(dst).endswith("installed.lock.json"):
            raise OSError("cannot publish index")
        return replace(src, dst, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_index)
        with pytest.raises(SkillInstallError, match="cannot publish index"):
            installer.install(_REF)
    assert installer.lockfile.read_bytes() == previous
    assert (original.install_dir / "skill.yaml").is_file()
    assert not original.install_dir.with_name("0.3.0").exists()
    new = installer.install(_REF)
    assert new.version == "0.3.0" and new.install_dir.is_dir()
    assert original.install_dir.is_dir()


@pytest.mark.parametrize("mutation", ["manifest", "removed", "linked", "added"])
def test_drift_hidden_consistently_by_all_installed_readers(
    official_registry, rosclaw_home, mutation
):
    from rosclaw.skill.installer import SkillInstaller, SkillInstallError
    from rosclaw.skill.service import SkillService
    from rosclaw.skill.sources import InstalledCatalogSource

    installer = SkillInstaller(rosclaw_home)
    path = installer.install(_REF).install_dir
    if mutation == "manifest":
        (path / "skill.yaml").write_text("metadata: {name: modified}")
    elif mutation == "removed":
        (path / "entrypoint.py").unlink()
    elif mutation == "linked":
        (path / "entrypoint.py").rename(rosclaw_home / "original")
        (path / "entrypoint.py").symlink_to(rosclaw_home / "original")
    else:
        (path / "untracked.txt").write_text("x")
    assert not InstalledCatalogSource(rosclaw_home).entries()
    service = SkillService(rosclaw_home)
    assert not service.list_active()
    with pytest.raises(SkillInstallError):
        service.ensure_installed(_REF)


def test_install_refuses_symlinked_namespace(official_registry, rosclaw_home, tmp_path):
    from rosclaw.skill.installer import SkillInstaller, SkillInstallError

    installer = SkillInstaller(rosclaw_home)
    destination = tmp_path / "elsewhere"
    destination.mkdir()
    installer.skills_dir.mkdir(exist_ok=True)
    (installer.skills_dir / "ros-claw").symlink_to(destination, target_is_directory=True)
    with pytest.raises(SkillInstallError):
        installer.install(_REF)
    assert not list(destination.iterdir())


def test_parallel_install_commits_all_distinct_pins(rosclaw_home, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from rosclaw.skill.installer import SkillInstaller
    from tests.skill.conftest import (
        ROS_INSTALL_V2_MANIFEST,
        build_package_tarball,
        registry_payload,
    )

    entries = []
    for index in range(6):
        name = f"skill_{index}"
        manifest = ROS_INSTALL_V2_MANIFEST.replace("name: ros_install", f"name: {name}")
        entry = registry_payload(*build_package_tarball(tmp_path, name=name, manifest=manifest))[
            "skills"
        ][0]
        entry["name"] = f"ros-claw/{name}"
        entries.append(entry)
    registry = tmp_path / "catalog.json"
    registry.write_text(
        json.dumps({"schema_version": "rosclaw.skills_registry.v1", "skills": entries})
    )
    monkeypatch.setenv("ROSCLAW_SKILLS_REGISTRY_URL", registry.as_uri())
    installer = SkillInstaller(rosclaw_home)
    names = [e["name"] for e in entries]
    with ThreadPoolExecutor(max_workers=6) as pool:
        assert [r.name for r in pool.map(installer.install, names)] == names
    assert set(json.loads(installer.lockfile.read_text())) == set(names)


def test_live_skill_service_drops_changed_install(official_registry, rosclaw_home):
    from rosclaw.skill.service import SkillService

    service = SkillService(rosclaw_home)
    path = service.ensure_installed(_REF).install_dir
    assert service.list_active()[0]["name"] == _REF
    (path / "entrypoint.py").write_text("changed")
    assert service.list_active() == []
    assert service.runtime_registry.get_by_name(_REF) is None


def test_cache_from_different_registry_is_discovery_only(
    official_registry, rosclaw_home, tmp_path, monkeypatch
):
    from rosclaw.skill.catalog_service import SkillCatalogService
    from rosclaw.skill.installer import SkillInstaller, SkillInstallError

    assert SkillCatalogService.default(rosclaw_home).get(_REF)
    monkeypatch.setenv("ROSCLAW_SKILLS_REGISTRY_URL", (tmp_path / "missing.json").as_uri())
    hit = SkillCatalogService.default(rosclaw_home).get(_REF)
    assert hit and not hit.installable and not hit.official
    with pytest.raises(SkillInstallError):
        SkillInstaller(rosclaw_home).install(_REF)
    assert not (rosclaw_home / "skills/installed.lock.json").exists()


def test_corrupt_catalog_is_not_cached_or_installed(official_registry, rosclaw_home):
    from rosclaw.skill.installer import SkillInstaller, SkillInstallError
    from rosclaw.skill.sources import OfficialCatalogSource

    source = OfficialCatalogSource(rosclaw_home)
    source.entries()
    before = source.cache_file.read_bytes()
    _modify(official_registry, installable="true", official=1)
    with pytest.raises(SkillInstallError):
        SkillInstaller(rosclaw_home).install(_REF)
    assert before == source.cache_file.read_bytes()


def test_offline_discovery_does_not_acquire_after_cache_failure(official_registry, rosclaw_home):
    from rosclaw.skill.catalog_service import SkillCatalogService

    cache = rosclaw_home / "cache/skills/catalog.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("{")
    official_registry.unlink()
    assert SkillCatalogService.default(rosclaw_home).get(_REF) is None
    assert not (rosclaw_home / "skills/installed.lock.json").exists()
