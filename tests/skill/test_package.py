"""Tests for packaging and upload."""

import io
import json
import tarfile
from pathlib import Path

import pytest
from pytest import MonkeyPatch

from rosclaw.skill.cli import _copy_template, _init_context
from rosclaw.skill.eval import evaluate_skill
from rosclaw.skill.hash import compute_skill_hashes
from rosclaw.skill.mining import mine_skill_candidate
from rosclaw.skill.models import SkillPackage
from rosclaw.skill.package import (
    package_skill,
    scan_forbidden_content,
    verify_package,
)
from rosclaw.skill.promote import promote_candidate
from rosclaw.skill.upload import build_hub_payload, upload_skill
from rosclaw.skill.validators import validate_package
from tests.skill.evidence_helpers import write_promotion_evidence


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))


TEMPLATE_DIR = (
    Path(__file__).parent.parent.parent / "src" / "rosclaw" / "skill" / "templates" / "default"
)
FIXTURES = Path(__file__).parent / "fixtures" / "practice_sessions"


def _validated_pkg(tmp_path: Path):
    dest = tmp_path / "g1_kick_ball"
    context = _init_context("g1_kick_ball", "ur5e", "manipulation", "ros-claw")
    _copy_template(TEMPLATE_DIR, dest, context)
    pkg = SkillPackage(dest).try_load()
    mine_skill_candidate(pkg, FIXTURES, candidate_id="candidate_0001")
    pkg = SkillPackage(dest).try_load()
    write_promotion_evidence(pkg, "candidate_0001")
    pkg = SkillPackage(dest).try_load()
    evaluate_skill(pkg, candidate_id="candidate_0001", mode="replay")
    pkg = SkillPackage(dest).try_load()
    promote_candidate(pkg, "candidate_0001", "0.1.0")
    return SkillPackage(dest).try_load()


def test_hash_stability(tmp_path: Path):
    pkg = _validated_pkg(tmp_path)
    h1 = compute_skill_hashes(pkg.root, include_evidence=False)
    h2 = compute_skill_hashes(pkg.root, include_evidence=False)
    assert h1["package_hash"] == h2["package_hash"]


def test_promoted_package_hashes_and_snapshot_match_final_state(tmp_path: Path):
    pkg = _validated_pkg(tmp_path)
    validation = validate_package(pkg)
    assert validation.checks["package_integrity"] is True

    snapshot = SkillPackage(pkg.root / ".rosclaw" / "snapshots" / "0.1.0").try_load()
    assert snapshot.skill.metadata.stage == "validated"
    assert snapshot.skill.metadata.version == "0.1.0"


def test_package_creates_archive(tmp_path: Path):
    pkg = _validated_pkg(tmp_path)
    archive = package_skill(pkg, output_dir=tmp_path / "dist")
    assert archive.exists()
    assert archive.name == "g1_kick_ball-0.1.0.tar.gz"


def test_verify_package_passes(tmp_path: Path):
    pkg = _validated_pkg(tmp_path)
    archive = package_skill(pkg, output_dir=tmp_path / "dist")
    result = verify_package(archive)
    assert result["ok"] is True


def test_secret_scan_detects_key(tmp_path: Path):
    pkg = _validated_pkg(tmp_path)
    (pkg.root / "leak.txt").write_text("OPENAI_API_KEY=sk-1234567890abcdef", encoding="utf-8")
    secrets, _ = scan_forbidden_content(pkg.root)
    assert any("OPENAI_API_KEY" in s for s in secrets)


def test_build_hub_payload(tmp_path: Path):
    pkg = _validated_pkg(tmp_path)
    payload = build_hub_payload(pkg, visibility="private")
    assert payload["name"] == "ros-claw/g1_kick_ball"
    assert payload["version"] == "0.1.0"
    assert payload["category"] == "manipulation"
    assert "ur5e" in payload["compatible_robots"]
    assert "manipulator" in payload["robot_types"]


class FakeHubClient:
    def __init__(self, base_url: str, api_key: str) -> None:
        self.calls: list[tuple[str, str, dict]] = []
        self.base_url = base_url
        self.api_key = api_key

    def create_skill(self, payload: dict) -> dict:
        self.calls.append(("POST", "/api/skills", payload))
        return {"status_code": 201, "id": "uuid-1"}

    def update_skill(self, name: str, payload: dict) -> dict:
        self.calls.append(("PUT", f"/api/skills/{name}", payload))
        return {"status_code": 200, "id": "uuid-1"}

    def get_skill(self, name: str) -> dict | None:
        return None


def test_upload_dry_run(tmp_path: Path, monkeypatch: MonkeyPatch):
    pkg = _validated_pkg(tmp_path)
    monkeypatch.setenv("ROSCLAW_ADMIN_API_KEY", "test-key")
    result = upload_skill(pkg, dry_run=True)
    assert result["dry_run"] is True
    assert result["payload"]["name"] == "ros-claw/g1_kick_ball"


def test_upload_receipt_written(tmp_path: Path, monkeypatch: MonkeyPatch):
    pkg = _validated_pkg(tmp_path)
    monkeypatch.setenv("ROSCLAW_ADMIN_API_KEY", "test-key")
    monkeypatch.setattr("rosclaw.skill.upload.SkillHubClient", FakeHubClient)
    monkeypatch.setattr("rosclaw.skill.upload._verify_repo_url", lambda _url: True)
    result = upload_skill(pkg)
    assert result["ok"] is True
    receipt_path = pkg.root / ".rosclaw" / "upload_receipt.json"
    assert receipt_path.exists()
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert data["skill_name"] == "ros-claw/g1_kick_ball"


def test_upload_missing_key(tmp_path: Path):
    pkg = _validated_pkg(tmp_path)
    with pytest.raises(RuntimeError, match="Missing API key"):
        upload_skill(pkg)


@pytest.mark.parametrize("policy", ["none", "summary", "full"])
def test_archive_covers_exact_selected_payload_and_leaves_workspace_unchanged(tmp_path, policy):
    pkg = _validated_pkg(tmp_path)
    for rel in [".rosclaw/private.json", ".rosclaw/upload_receipt.json", "README.md.private"]:
        (pkg.root / rel).write_text("local only")
    (pkg.root / "evidence/videos/raw.bin").write_bytes(b"frames")
    (pkg.root / "tests/verify.py").write_text("test")
    before = {p: p.read_bytes() for p in pkg.root.rglob("*") if p.is_file()}
    archive = package_skill(pkg, tmp_path / "out", include_evidence=policy)
    result = verify_package(archive)
    assert result["ok"], result
    with tarfile.open(archive) as tar:
        names = set(tar.getnames())
        metadata = {".rosclaw/" + name for name in ("lock.yaml", "manifest.json", "hashes.json")}
        assert {n for n in names if n.startswith(".rosclaw/")} == metadata
        assert "README.md.private" not in names
        assert "tests/verify.py" in names
        assert ("evidence/videos/raw.bin" in names) is (policy == "full")
        assert any(n.startswith("evidence/reports/") for n in names) is (policy != "none")
        hashes = json.load(tar.extractfile(".rosclaw/hashes.json"))
        manifest = json.load(tar.extractfile(".rosclaw/manifest.json"))
        assert set(hashes["files"]) == names - metadata
        assert hashes["package_hash"] == manifest["package_hash"] == result["package_hash"]
        assert result["evidence"] == manifest["evidence"] == policy
        assert result["usable_for_real_execution"] is False
    assert before == {p: p.read_bytes() for p in pkg.root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "mutation",
    [
        "changed",
        "extra",
        "missing",
        "link",
        "duplicate",
        "no_hashes",
        "manifest",
        "lock",
        "empty",
    ],
)
def test_verify_archive_rejects_inconsistent_content(tmp_path, mutation):
    pkg = _validated_pkg(tmp_path)
    archive = package_skill(pkg, tmp_path / "out")
    other = tmp_path / "changed.tar.gz"
    with tarfile.open(archive) as src, tarfile.open(other, "w:gz") as dst:
        for item in src:
            name = item.name
            if mutation == "missing" and name == "README.md":
                continue
            if mutation == "no_hashes" and name == ".rosclaw/hashes.json":
                continue
            payload = src.extractfile(item).read()
            if mutation == "changed" and name == "policies/params/default.yaml":
                payload += b"\n# changed\n"
            if mutation == "manifest" and name == ".rosclaw/manifest.json":
                payload = json.dumps(dict(json.loads(payload), version="8.8.8")).encode()
            if mutation == "lock" and name == ".rosclaw/lock.yaml":
                payload = b"hashes: {}"
            if mutation == "empty" and name == ".rosclaw/hashes.json":
                payload = b"{}"
            item.size = len(payload)
            dst.addfile(item, io.BytesIO(payload))
        if mutation in {"extra", "duplicate", "link"}:
            extra = tarfile.TarInfo("README.md" if mutation == "duplicate" else "extra")
            if mutation == "link":
                extra.type, extra.linkname = tarfile.SYMTYPE, "skill.yaml"
            dst.addfile(extra)
    result = verify_package(other)
    assert not result["ok"] and result["errors"]


def test_verify_returns_structured_error_on_truncation(tmp_path):
    archive = tmp_path / "partial.tar.gz"
    archive.write_bytes(b"short")
    result = verify_package(archive)
    assert not result["ok"] and result["errors"]


def test_archive_source_link_fails_without_overwriting_previous_output(tmp_path):
    pkg = _validated_pkg(tmp_path)
    archive = package_skill(pkg, tmp_path / "out")
    before = archive.read_bytes()
    (pkg.root / "policies/linked").symlink_to(pkg.root / "skill.yaml")
    with pytest.raises(ValueError):
        package_skill(pkg, tmp_path / "out")
    assert archive.read_bytes() == before


def test_empty_local_hash_manifest_never_proves_promotion_integrity(tmp_path):
    pkg = _validated_pkg(tmp_path)
    (pkg.root / ".rosclaw/hashes.json").write_text("{}")
    report = validate_package(pkg)
    assert not report.ok
    assert not report.checks["package_integrity"]


def test_changed_validated_policy_cannot_be_resealed_by_packaging(tmp_path):
    pkg = _validated_pkg(tmp_path)
    out = tmp_path / "out"
    archive = package_skill(pkg, out)
    old = archive.read_bytes()
    (pkg.root / "policies/params/default.yaml").write_text("changed: true")
    with pytest.raises(ValueError, match="integrity"):
        package_skill(pkg, out)
    assert archive.read_bytes() == old


def test_archive_and_local_validation_agree_on_full_payload(tmp_path):
    from rosclaw.hub._compat import extractall_tar
    from rosclaw.skill.validators import validate_package_integrity

    pkg = _validated_pkg(tmp_path)
    archive = package_skill(pkg, tmp_path / "out", include_evidence="full")
    destination = tmp_path / "copy"
    with tarfile.open(archive) as tar:
        extractall_tar(tar, destination)
    copy = SkillPackage.load(destination)
    assert validate_package_integrity(copy).checks["package_integrity"]
    (destination / "tests/test_schema.py").write_text("changed")
    assert not validate_package_integrity(copy).ok


def test_truncated_gzip_failure_after_last_tar_file(tmp_path):
    archive = package_skill(_validated_pkg(tmp_path), tmp_path / "out")
    archive.write_bytes(archive.read_bytes()[:-8])
    result = verify_package(archive)
    assert not result["ok"] and result["errors"]


def test_policy_change_after_integrity_check_does_not_ship(tmp_path, monkeypatch):
    from rosclaw.skill import package

    pkg = _validated_pkg(tmp_path)
    out = tmp_path / "out"
    original = package.compute_skill_hashes

    def changed(*args, **kwargs):
        if kwargs.get("archive_evidence") and args[0] == pkg.root:
            (pkg.root / "policies/params/default.yaml").write_text("changed: true")
        return original(*args, **kwargs)

    monkeypatch.setattr(package, "compute_skill_hashes", changed)
    with pytest.raises(ValueError, match="integrity"):
        package_skill(pkg, out)
    assert not list(out.glob("*.tar.gz"))
