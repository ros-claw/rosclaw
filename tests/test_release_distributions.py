"""Exercise verification with real miniature archives, without contacting a registry."""

import hashlib
import io
import tarfile
import zipfile
from pathlib import Path

import pytest
import yaml

from scripts.ci.verify_distributions import PACKAGES, check_target, verify

SHA = "f" * 40
VERSION = "1.5.0"


def checksum(dist):
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
        for p in sorted(dist.iterdir())
        if p.name != "SHA256SUMS"
    ]
    raw = "".join(lines).encode()
    (dist / "SHA256SUMS").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def build(dist, damage=None, target=None):
    for name in PACKAGES:
        base = f"{name}-{VERSION}"
        metadata = f"Name: {name.replace('_', '-')}\nVersion: {VERSION}\n"
        stamp = ('{"commit":"' + SHA + '"}').encode()
        stamp_path = f"{name}/_build_stamp.json"
        bad_wheel = (damage == "wheel" and name == "rosclaw") or (name, "wheel") == target
        bad_source = (damage == "source" and name == "rosclaw") or (name, "source") == target
        code = f"{name}/__init__.py"
        if name != "rosclaw" and damage != "pin":
            metadata += f"Requires-Dist: rosclaw=={VERSION}\n"
        if damage == "name":
            metadata += "Name: wrong\n"
        if damage == "version":
            metadata = metadata.replace(VERSION, "1.4.0")
        with zipfile.ZipFile(dist / f"{base}-py3-none-any.whl", "w") as wheel:
            extra = "Requires-Dist: additional-library\n" if target == (name, "metadata") else ""
            wheel.writestr(f"{base}.dist-info/METADATA", metadata + extra)
            if target != (name, "absent"):
                wheel.writestr(stamp_path, b"{}" if bad_wheel else stamp)
            wheel.writestr(code, b"stale" if target == (name, "content") else b"current")
            if name == "rosclaw" and target != (name, "skill"):
                wheel.writestr("rosclaw/harness_data/skill.md", b"skill")
            if name == "rosclaw_sandbox_mujoco" and target != (name, "asset"):
                wheel.writestr(f"{name}/e-urdf-zoo/ur5e/robot.mjcf.xml", b"model")
            if target == (name, "extra"):
                wheel.writestr(f"{name}/extra.py", b"extra")
        with tarfile.open(dist / f"{base}.tar.gz", "w:gz") as source:
            entries = {"PKG-INFO": metadata.encode()}
            entries[f"src/{stamp_path}"] = b"{}" if bad_source else stamp
            entries[f"src/{code}"] = b"current"
            if name == "rosclaw":
                entries["pyproject.toml"] = (
                    b"[tool.hatch.build.targets.wheel.force-include]\n"
                    b'"plugins/harness" = "rosclaw/harness_data"\n'
                )
                entries["plugins/harness/skill.md"] = b"skill"
            if name == "rosclaw_sandbox_mujoco":
                entries["e-urdf-zoo/ur5e/robot.mjcf.xml"] = b"model"
            if target == (name, "omitted"):
                entries[f"src/{name}/omitted.py"] = b"required"
            for path, data in entries.items():
                member = tarfile.TarInfo(f"{base}/{path}")
                member.size = len(data)
                source.addfile(member, io.BytesIO(data))
    return checksum(dist)


@pytest.mark.parametrize("name", ["rosclaw_sandbox_lean", "rosclaw_sandbox_mujoco"])
@pytest.mark.parametrize("damage", ["wheel", "source", "absent", "extra"])
def test_sandbox_must_belong_to_the_same_build(tmp_path, name, damage):
    digest = build(tmp_path, target=(name, damage))
    with pytest.raises(ValueError, match="stamp|payload"):
        verify(tmp_path, VERSION, SHA, digest)


@pytest.mark.parametrize("name", PACKAGES)
@pytest.mark.parametrize("damage", ["content", "omitted", "metadata"])
def test_wheel_must_match_its_source_even_with_correct_stamps(tmp_path, name, damage):
    digest = build(tmp_path, target=(name, damage))
    with pytest.raises(ValueError, match="payload"):
        verify(tmp_path, VERSION, SHA, digest)


@pytest.mark.parametrize("target", [("rosclaw", "skill"), ("rosclaw_sandbox_mujoco", "asset")])
def test_source_resources_must_reach_the_installed_path(tmp_path, target):
    digest = build(tmp_path, target=target)
    with pytest.raises(ValueError, match="payload"):
        verify(tmp_path, VERSION, SHA, digest)


def test_release_manifest(tmp_path):
    digest = build(tmp_path)
    assert verify(tmp_path, VERSION, SHA, digest) == digest
    with pytest.raises(ValueError, match="approved"):
        verify(tmp_path, VERSION, SHA, "0" * 64)


@pytest.mark.parametrize("damage", ["name", "version", "wheel", "source", "pin"])
def test_even_matching_manifest_requires_correct_identity(tmp_path, damage):
    digest = build(tmp_path, damage)
    with pytest.raises(ValueError, match="wrong"):
        verify(tmp_path, VERSION, SHA, digest)


@pytest.mark.parametrize(
    "damage", ["extra", "missing", "duplicate", "traversal", "link", "changed"]
)
def test_exact_set(tmp_path, damage):
    build(tmp_path)
    package = next(tmp_path.glob("*.whl"))
    manifest = tmp_path / "SHA256SUMS"
    if damage == "extra":
        (tmp_path / "foreign.whl").touch()
    elif damage == "missing":
        package.unlink()
    elif damage == "duplicate":
        manifest.write_bytes(manifest.read_bytes() * 2)
    elif damage == "traversal":
        manifest.write_text(manifest.read_text().replace("  rosclaw", "  ../rosclaw"))
    elif damage == "link":
        package.unlink()
        package.symlink_to(manifest)
    else:
        package.write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify(tmp_path, VERSION, SHA)


def test_production_target():
    check_target(VERSION, "v1.5.0", SHA, SHA, False)
    check_target("1.5.0a2", "", "", SHA, True)
    for tag, commit, rehearsal in [
        ("v1.5.0", SHA, True),
        ("v1.5.0", "c" * 40, False),
        ("v1.5.1", SHA, False),
        ("", "", False),
    ]:
        with pytest.raises(ValueError):
            check_target(VERSION, tag, commit, SHA, rehearsal)
    with pytest.raises(ValueError):
        check_target("1.5.0a2", "v1.5.0a2", SHA, SHA, False)


def test_publication_is_manual_and_reuses_the_checked_push():
    ci = yaml.load(Path(".github/workflows/ci.yml").read_text(), Loader=yaml.BaseLoader)
    assert "tags" not in ci["on"]["push"]
    release = ci["jobs"]["release"]
    assert "github.event_name == 'workflow_dispatch' &&" in release["if"]
    assert "github.ref_name == github.event.repository.default_branch" in release["if"]
    steps = release["steps"]
    download = next(s for s in steps if "download-artifact" in s.get("uses", ""))
    assert download["with"]["run-id"] == "${{ steps.candidate.outputs.run_id }}"
    assert download["with"]["name"] == "dist-${{ steps.candidate.outputs.attempt }}"
    assert steps[-2]["if"] == "inputs.publish_testpypi == true"
    assert steps[-1]["if"] == "inputs.publish_testpypi == false && inputs.release_tag != ''"
