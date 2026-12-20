"""Shared read path for committed local skill metadata."""

from __future__ import annotations

import logging
import re
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from rosclaw.skill.hash import sha256_file, sha256_hex
from rosclaw.utils.files import read_json_object, read_regular_file
from rosclaw.utils.yaml import load_unique_yaml

logger = logging.getLogger(__name__)
_PART = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,127}")
_ERRORS = (OSError, ValueError, TypeError, RecursionError, yaml.YAMLError)


def skill_path(home: Path, ref: str, version: str, *, legacy: bool = False) -> Path:
    parts = ref.split("/")
    if (len(parts) != 2 and not (legacy and len(parts) == 1)) or not all(
        isinstance(v, str) and _PART.fullmatch(v) for v in (*parts, version)
    ):
        raise ValueError("Invalid skill name or version")
    return home.absolute() / "skills" / ref / version


def installed_index(home: Path) -> dict[str, Any]:
    try:
        entries = read_json_object(home / "skills/installed.lock.json")
    except FileNotFoundError:
        return {}
    for name, entry in entries.items():
        if not isinstance(entry, dict):
            raise ValueError("Invalid installed skill record")
        skill_path(home, name, entry.get("version"), legacy=True)
        if "tree_sha256" in entry and not (
            isinstance(entry["tree_sha256"], str)
            and re.fullmatch("[a-f0-9]{64}", entry["tree_sha256"])
            and isinstance(entry.get("package_digest"), str)
            and re.fullmatch(r"sha256:[a-f0-9]{64}", entry["package_digest"])
            and entry.get("trust") in ("official", "third_party")
            and isinstance(entry.get("source_commit"), str)
            and re.fullmatch(r"(?:[a-f0-9]{40})?", entry["source_commit"])
        ):
            raise ValueError("Invalid skill digest")
    return entries


def tree_digest(root: Path) -> str:
    """Bind the installed files separately from the registry archive digest."""
    import json

    files = {}
    for path in sorted(root.rglob("*")):
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError("Expected regular skill asset")
        files[path.relative_to(root).as_posix()] = sha256_file(path)
    if "skill.yaml" not in files:
        raise ValueError("Missing skill manifest")
    return sha256_hex(json.dumps(files, sort_keys=True).encode())


def read_manifest(path: Path, name: str, version: str, *, legacy: bool = False) -> dict:
    raw = read_regular_file(path / "skill.yaml", max_bytes=1024 * 1024)
    data = load_unique_yaml(raw, plain=True)
    if not isinstance(data, dict) or not isinstance(data.get("metadata"), dict):
        raise ValueError("Invalid skill manifest")
    meta = data["metadata"]
    if not legacy and (
        f"{meta.get('namespace')}/{meta.get('name')}" != name or meta.get("version") != version
    ):
        raise ValueError("Skill identity or version does not match catalog")
    if any(
        not isinstance(data.get(key, {}), dict)
        for key in ("capability", "execution", "compatibility")
    ):
        raise ValueError("Malformed skill configuration")
    tags = meta.get("tags", [])
    intents = data.get("capability", {}).get("intents", {})
    if (
        not isinstance(tags, list)
        or not all(isinstance(x, str) for x in tags)
        or not isinstance(intents, dict)
        or not all(
            isinstance(v, list) and all(isinstance(x, str) for x in v) for v in intents.values()
        )
    ):
        raise ValueError("Malformed skill tags or intents")
    return data


def checked_manifest(home: Path, name: str, entry: dict) -> dict:
    path = skill_path(home, name, entry["version"], legacy=True)
    manifest = read_manifest(path, name, entry["version"], legacy="/" not in name)
    if "tree_sha256" in entry and tree_digest(path) != entry["tree_sha256"]:
        raise ValueError("Installed skill has changed")
    return manifest


def installed_skills(home: Path) -> Iterator[tuple[str, dict, dict]]:
    try:
        entries = installed_index(home)
    except _ERRORS as exc:
        logger.warning("Cannot read installed skill index: %s", exc)
        return
    for name, entry in entries.items():
        try:
            manifest = checked_manifest(home, name, entry)
        except _ERRORS as exc:
            logger.warning("Cannot verify installed skill %s: %s", name, exc)
            continue
        if "tree_sha256" not in entry:
            entry = {**entry, "trust": "legacy_unverified", "verification_status": "unverified"}
        yield name, entry, manifest
