"""Packaging logic for ROSClaw skill assets."""

from __future__ import annotations

import io
import json
import os
import re
import tarfile
import tempfile
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from rosclaw.hub._compat import extract_tar_gz
from rosclaw.hub.publisher import scan_secrets
from rosclaw.skill.hash import compute_skill_hashes, sha256_hex
from rosclaw.skill.models import SkillPackage
from rosclaw.skill.validators import validate_package_integrity
from rosclaw.utils.files import open_directory, read_json_object, read_regular_file, regular_file
from rosclaw.utils.yaml import load_unique_yaml

# ---------------------------------------------------------------------------
# Secret and absolute-path scanning
# ---------------------------------------------------------------------------

_SECRET_KEYWORDS = [
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "QWEN_API_KEY",
    "ROSCLAW_API_KEY",
    "ROSCLAW_ADMIN_API_KEY",
    "x-api-key",
    "sk-",
    "Bearer",
]

_ABSOLUTE_PATH_RE = re.compile(
    r"(?:^|\s)(/home/[^\s]+|/mnt/[^\s]+|/Users/[^\s]+|C:\\\\Users\\\\[^\s]+|\\\\[^\s]+)(?:\s|$)"
)


def scan_forbidden_content(root: Path) -> tuple[list[str], list[str]]:
    """Return (secret_findings, absolute_path_findings)."""
    secret_findings: list[str] = []
    path_findings: list[str] = []

    # Reuse the publisher secret scanner as a first pass.
    secret_findings.extend(scan_secrets(root))

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            continue
        # Skip binary-ish files and large artifacts.
        if rel.startswith("evidence/videos/") or rel.endswith(".pt") or rel.endswith(".mcap"):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for keyword in _SECRET_KEYWORDS:
            if keyword in text:
                # Avoid flagging template placeholders and documentation references.
                if keyword == "x-api-key" and rel.endswith(".md"):
                    continue
                if keyword in text and not _is_innocuous_context(text, keyword):
                    secret_findings.append(f"Possible secret {keyword!r} in {rel}")
        for match in _ABSOLUTE_PATH_RE.finditer(text):
            path_findings.append(f"Absolute path {match.group(1)!r} in {rel}")
    return secret_findings, path_findings


def _is_innocuous_context(text: str, keyword: str) -> bool:
    """Heuristic to reduce false positives in docs/templates."""
    for line in text.splitlines():
        if keyword in line:
            lowered = line.lower()
            if "env" in lowered or "export" in lowered or "optional" in lowered:
                # Still require manual review but treat as warning, not error.
                return False
            if "example" in lowered or "your_" in lowered or "placeholder" in lowered:
                return True
    return False


# ---------------------------------------------------------------------------
# Packaging
# ---------------------------------------------------------------------------


def prepare_manifest(pkg: SkillPackage, *, package_hash: str | None = None) -> dict[str, Any]:
    if pkg.skill is None:
        raise RuntimeError("skill.yaml not loaded")
    eurdf = pkg.eurdf_compat or None
    compatible_robots = []
    robot_types: list[str] = []
    if eurdf:
        compatible_robots = [r.robot for r in eurdf.compatible_robots]
        # Infer robot types from names (heuristic).
        for r in eurdf.compatible_robots:
            rt = _infer_robot_type(r.robot)
            if rt and rt not in robot_types:
                robot_types.append(rt)
    return {
        "schema_version": "rosclaw.skill_manifest.v1",
        "name": pkg.skill_id,
        "version": pkg.version,
        "stage": pkg.skill.metadata.stage,
        "package_hash": package_hash or compute_skill_hashes(pkg.root)["package_hash"],
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "entrypoint": pkg.skill.execution.entrypoint.file,
        "required_files": [
            "skill.yaml",
            "README.md",
            "behavior_tree.xml",
            "providers.yaml",
            "e-urdf-compat.yaml",
            "safety.yaml",
            "dojo.yaml",
            "darwin_eval.yaml",
            "lineage.yaml",
        ],
        "hub": {
            "category": pkg.skill.metadata.category,
            "robot_types": robot_types,
            "compatible_robots": compatible_robots,
            "tags": pkg.skill.metadata.tags,
        },
    }


def _infer_robot_type(robot_name: str) -> str | None:
    name = robot_name.lower()
    if "g1" in name or "humanoid" in name:
        return "humanoid"
    if "ur5" in name or "franka" in name or "panda" in name:
        return "manipulator"
    if "go2" in name or "a1" in name or "spot" in name or "quadruped" in name:
        return "legged"
    if "turtle" in name or "mobile" in name:
        return "mobile"
    if "drone" in name or "uav" in name:
        return "drone"
    return None


_LOCK = ".rosclaw/lock.yaml"
_MANIFEST = ".rosclaw/manifest.json"
_HASHES = ".rosclaw/hashes.json"
_METADATA = {_LOCK, _HASHES, _MANIFEST}
_MAX_METADATA = 8 * 1024 * 1024
_PACKAGE_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    EOFError,
    RecursionError,
    yaml.YAMLError,
    tarfile.TarError,
    zlib.error,
)


def _metadata(pkg: SkillPackage, evidence: str, hashes: dict) -> dict[str, bytes]:
    try:
        lock = load_unique_yaml(
            read_regular_file(pkg.root / _LOCK, max_bytes=_MAX_METADATA), plain=True
        )
    except FileNotFoundError:
        lock = {"schema_version": "rosclaw.lock.v1"}
    if not isinstance(lock, dict) or lock.get("schema_version") != "rosclaw.lock.v1":
        raise ValueError("Invalid skill lock")
    lock["hashes"] = hashes["files"]
    lock_bytes = yaml.safe_dump(lock, sort_keys=True).encode()
    manifest = prepare_manifest(pkg, package_hash=hashes["package_hash"])
    manifest["evidence"] = evidence
    manifest["lock_sha256"] = sha256_hex(lock_bytes)
    return {
        _HASHES: json.dumps(hashes, sort_keys=True).encode(),
        _LOCK: lock_bytes,
        _MANIFEST: json.dumps(manifest, sort_keys=True).encode(),
    }


def package_skill(
    pkg: SkillPackage, output_dir: Path, include_evidence: str = "summary", format: str = "tar.gz"
) -> Path:
    return build_archive(pkg, output_dir, include_evidence, format)[0]


def build_archive(
    pkg: SkillPackage,
    output_dir: Path,
    include_evidence: str = "summary",
    format: str = "tar.gz",
) -> tuple[Path, dict[str, Any]]:
    """Build, verify and replace an archive without mutating the evaluated workspace."""
    if format != "tar.gz":
        raise ValueError(f"Unsupported package format: {format}")
    # Freeze the payload before checking the evaluation index. The staged
    # archive must then reproduce these same bytes before it can be published.
    hashes = compute_skill_hashes(pkg.root, archive_evidence=include_evidence)
    pkg = SkillPackage.load(pkg.root)
    if pkg.skill is None:
        raise ValueError("Missing skill metadata")
    validation = validate_package_integrity(pkg)
    if not validation.ok or (
        pkg.skill.metadata.stage not in ("draft", "candidate")
        and not validation.checks["package_integrity"]
    ):
        raise ValueError(
            "Skill integrity check failed. Evaluate and promote the current files first."
        )
    metadata = _metadata(pkg, include_evidence, hashes)
    directory = Path(output_dir).expanduser().absolute()
    archive = directory / f"{pkg.name}-{pkg.version}.tar.gz"
    with (
        open_directory(directory, create=True) as fd,
        tempfile.TemporaryDirectory(dir=directory) as tmp,
    ):
        staged = Path(tmp) / "skill.tar.gz"
        with tarfile.open(staged, "w:gz") as tar:
            for name in hashes["files"]:
                with regular_file(pkg.root / name, None) as (stream, size):
                    item = tarfile.TarInfo(name)
                    item.size = size
                    item.mode = os.fstat(stream.fileno()).st_mode & 0o755
                    tar.addfile(item, stream)
            for name, body in metadata.items():
                item = tarfile.TarInfo(name)
                item.size = len(body)
                tar.addfile(item, io.BytesIO(body))
        result = verify_package(staged)
        if not result["ok"]:
            raise ValueError("Invalid skill archive: " + ", ".join(result["errors"]))
        staged.chmod(0o600)
        with staged.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(staged, archive.name, dst_dir_fd=fd)
        os.fsync(fd)
    return archive, result


def _verify_index(root: Path) -> dict:
    manifest = read_json_object(root / _MANIFEST)
    if not isinstance(manifest.get("evidence"), str):
        raise ValueError("Missing skill evidence selection")
    evidence = manifest["evidence"]
    actual = compute_skill_hashes(root, archive_evidence=evidence)
    stored = read_json_object(root / _HASHES)
    if actual != stored:
        raise ValueError("Archive payload does not match its hash index")
    files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if files != _METADATA.union(actual["files"]):
        raise ValueError("Archive contains files outside the selected payload")
    lock_bytes = read_regular_file(root / _LOCK, max_bytes=_MAX_METADATA)
    lock = load_unique_yaml(lock_bytes, plain=True)
    if (
        not isinstance(lock, dict)
        or lock.get("schema_version") != "rosclaw.lock.v1"
        or lock.get("hashes") != actual["files"]
        or manifest.get("lock_sha256") != sha256_hex(lock_bytes)
    ):
        raise ValueError("Invalid archive lock")
    pkg = SkillPackage.load(root)
    expected = prepare_manifest(pkg, package_hash=actual["package_hash"])
    if any(manifest.get(k) != value for k, value in expected.items() if k != "created_at"):
        raise ValueError("Manifest does not match skill metadata")
    if not set(expected["required_files"] + [expected["entrypoint"]]).issubset(files - _METADATA):
        raise ValueError("Archive is missing a required skill file")
    return manifest


def verify_package(archive_path: Path) -> dict[str, Any]:
    """Check internal consistency. Publisher identity needs an external trusted digest."""
    result: dict[str, Any] = {
        "ok": False,
        "errors": [],
        "warnings": [],
        "files": [],
        "usable_for_real_execution": False,
    }
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with regular_file(archive_path.absolute(), None) as (stream, _):
                result["files"] = extract_tar_gz(stream, root)
            manifest = _verify_index(root)
            secrets, paths = scan_forbidden_content(root)
            result["errors"].extend(f"SECRET: {s}" for s in secrets)
            result["warnings"].extend(f"PATH: {p}" for p in paths)
            result.update(
                ok=not secrets,
                manifest=manifest,
                evidence=manifest["evidence"],
                package_hash=manifest["package_hash"],
            )
    except _PACKAGE_ERRORS as exc:
        result["errors"].append(f"Skill archive verification failed: {exc}")
    return result
