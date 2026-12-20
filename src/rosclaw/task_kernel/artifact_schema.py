"""Bounded local JSON schema checks for operator-scoped artifact export."""

from __future__ import annotations

import hashlib
import stat
from pathlib import Path

from rosclaw.task_kernel.artifact_payload import read_regular_file
from rosclaw.utils.local_schema import (
    MAX_JSON_BYTES,
    MAX_SCHEMA_BYTES,
    local_validator,
    parse_bounded,
)

MAX_ARTIFACT_BYTES = MAX_JSON_BYTES


def validate_export_schema(path: Path, expected_digest: str, payload: bytes) -> None:
    """Validate the exact bytes the caller will copy after verifying their ledger digest."""

    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("ARTIFACT_SCHEMA_UNAVAILABLE")
        if info.st_size > MAX_SCHEMA_BYTES:
            raise ValueError("ARTIFACT_SCHEMA_TOO_LARGE")
    except OSError as exc:
        raise ValueError("ARTIFACT_SCHEMA_UNAVAILABLE") from exc
    try:
        schema_bytes = read_regular_file(path, size_bytes=info.st_size)
    except (OSError, ValueError) as exc:
        raise ValueError("ARTIFACT_SCHEMA_UNAVAILABLE") from exc
    if hashlib.sha256(schema_bytes).hexdigest() != expected_digest:
        raise ValueError("ARTIFACT_SCHEMA_DIGEST_MISMATCH")
    validator = local_validator(schema_bytes)
    value = parse_bounded(payload, maximum_nodes=8192, error="ARTIFACT_JSON_INVALID")
    if not validator.is_valid(value):
        raise ValueError("ARTIFACT_SCHEMA_VALIDATION_FAILED")
