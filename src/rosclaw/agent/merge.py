"""Idempotent merge utilities for agent onboarding files."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


class MergeConflictError(Exception):
    """Raised when JSON merge encounters a conflict that requires human review."""

    def __init__(self, conflicts: list[str]) -> None:
        self.conflicts = conflicts
        super().__init__(f"Merge conflicts detected: {conflicts}")


class AgentConfigConflictError(RuntimeError):
    """An existing project file cannot be safely merged."""


def project_text(path: Path) -> str:
    if path.is_symlink():
        raise AgentConfigConflictError(f"Refusing to replace symlink {path}")
    return path.read_bytes().decode("utf-8") if path.exists() else ""


def managed_block_merge(
    existing_content: str,
    new_content: str,
    begin_marker: str,
    end_marker: str,
) -> str:
    """Keep all unmanaged bytes and reject ambiguous or incomplete sections."""
    if not existing_content:
        return new_content
    begin, end = existing_content.find(begin_marker), existing_content.find(end_marker)
    i = new_content.index(begin_marker)
    block = new_content[i : new_content.index(end_marker, i) + len(end_marker)]
    if begin == end == -1:
        return existing_content + "\n\n" + block + "\n"
    if (
        begin < 0
        or end <= begin
        or existing_content.count(begin_marker) != 1
        or existing_content.count(end_marker) != 1
    ):
        raise AgentConfigConflictError(
            f"Expected one ordered pair of {begin_marker} and {end_marker}"
        )
    return existing_content[:begin] + block + existing_content[end + len(end_marker) :]


def _json_merge(
    base: Any,
    override: Any,
    path: str,
    conflicts: list[str],
) -> Any:
    """Recursively merge override into base, collecting conflicts."""
    if isinstance(base, dict) and isinstance(override, dict):
        merged_dict = dict(base)
        for key, value in override.items():
            current_path = f"{path}.{key}" if path else key
            if key not in merged_dict:
                merged_dict[key] = value
            else:
                merged_dict[key] = _json_merge(merged_dict[key], value, current_path, conflicts)
        return merged_dict

    if isinstance(base, list) and isinstance(override, list):
        # For lists we concatenate uniquely while preserving order.
        seen = {json.dumps(item, sort_keys=True): item for item in base}
        merged_list = list(base)
        for item in override:
            key = json.dumps(item, sort_keys=True)
            if key not in seen:
                merged_list.append(item)
                seen[key] = item
        return merged_list

    if base == override:
        return override

    conflicts.append(path)
    # Keep the existing value on conflict; caller is informed via conflicts list.
    return base


def json_merge_with_conflict_detection(
    base: dict[str, Any],
    override: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Deep-merge override into base and return the result plus conflict paths."""
    conflicts: list[str] = []
    merged = _json_merge(base, override, "", conflicts)
    if not isinstance(merged, dict):
        raise MergeConflictError(["root type mismatch"])
    return merged, conflicts


def backup_file(path: Path, backups_dir: Path | None = None) -> Path:
    """Create a timestamped backup of path and return the backup path."""
    if not path.exists():
        return path

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    backup_name = f"{path.name}.{timestamp}.bak"
    backup_dir = path.parent / ".backups" if backups_dir is None else backups_dir
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / backup_name
    shutil.copy2(path, backup_path)
    return backup_path


def read_json_if_exists(path: Path) -> dict[str, Any]:
    """Read JSON from path or return an empty dict."""
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def atomic_write_json(path: Path, data: dict[str, Any], indent: int = 2) -> None:
    atomic_write_text(
        path, json.dumps(data, indent=indent, ensure_ascii=False, sort_keys=True) + "\n"
    )


def atomic_write_text(path: Path, content: str) -> None:
    """Keep temporary files private and unique even for simultaneous installs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(content.encode("utf-8"))
            stream.close()
            if path.exists():
                shutil.copymode(path, tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
