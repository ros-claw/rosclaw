"""Hash helpers for ROSClaw skill packages."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from rosclaw.utils.files import regular_file

_CANDIDATE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_MAX_CANDIDATE_FILE_BYTES = 4 * 1024 * 1024


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    with regular_file(path.absolute(), None) as (handle, _):
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_candidate_id(candidate_id: str) -> str:
    """Validate an identifier before using it in package-relative paths."""

    if not isinstance(candidate_id, str) or not _CANDIDATE_ID_RE.fullmatch(candidate_id):
        raise ValueError("Candidate id must use 1-64 lowercase letters, digits, '_' or '-'")
    return candidate_id


def candidate_artifact_paths(root: Path, candidate_id: str) -> dict[str, Path]:
    candidate_id = validate_candidate_id(candidate_id)
    resolved_root = root.expanduser().resolve()
    return {
        "parameters": resolved_root / "policies" / "params" / f"{candidate_id}.yaml",
        "behavior_tree": resolved_root / f"behavior_tree.{candidate_id}.xml",
    }


def compute_candidate_evidence_hash(root: Path, candidate_id: str) -> str:
    """Bind simulation evidence to the exact candidate inputs it evaluates."""

    hashes: dict[str, str] = {}
    for name, path in candidate_artifact_paths(root, candidate_id).items():
        if not path.is_file() or path.stat().st_size > _MAX_CANDIDATE_FILE_BYTES:
            raise ValueError(f"Candidate artifact is missing or too large: {name}")
        hashes[name] = f"sha256:{sha256_file(path)}"
    payload = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sha256:{sha256_hex(payload)}"


_ROOT_FILES = frozenset(
    {
        "skill.yaml",
        "README.md",
        "SKILL.md",
        "behavior_tree.xml",
        "providers.yaml",
        "e-urdf-compat.yaml",
        "safety.yaml",
        "dojo.yaml",
        "darwin_eval.yaml",
        "lineage.yaml",
        "CHANGELOG.md",
    }
)


def compute_skill_hashes(
    root: Path,
    include_evidence: bool = False,
    exclude_globs: list[str] | None = None,
    *,
    archive_evidence: str | None = None,
) -> dict[str, Any]:
    """Hash the active skill, or the exact publishable payload for an archive."""
    prefixes = ["prompts/", "policies/"]
    if archive_evidence is not None:
        if archive_evidence not in ("none", "summary", "full"):
            raise ValueError("Invalid skill evidence selection")
        prefixes.append("tests/")
        include_evidence = archive_evidence != "none"
    if include_evidence:
        prefixes.append("evidence/" if archive_evidence == "full" else "evidence/reports/")
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if rel.startswith(tuple(exclude_globs or [])):
            continue
        if path.is_symlink() and (
            rel in _ROOT_FILES
            or rel.startswith(tuple(prefixes))
            or any(p.startswith(rel + "/") for p in prefixes)
        ):
            raise ValueError(f"Linked skill asset: {rel}")
        if rel not in _ROOT_FILES and not rel.startswith(tuple(prefixes)):
            continue
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"Invalid skill asset: {rel}")
        files[rel] = f"sha256:{sha256_file(path)}"

    return {
        "schema_version": "rosclaw.hashes.v1",
        **({"evidence": archive_evidence} if archive_evidence is not None else {}),
        "files": files,
        "package_hash": "sha256:" + sha256_hex(json.dumps(files, sort_keys=True).encode()),
    }
