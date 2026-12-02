"""Bounded local JSON schema checks for operator-scoped artifact export."""

from __future__ import annotations

import hashlib
import json
import math
import stat
from pathlib import Path

from rosclaw.task_kernel.artifact_payload import read_regular_file

MAX_ARTIFACT_BYTES = 256 * 1024
_MAX_SCHEMA_BYTES = 64 * 1024
_MAX_DEPTH = 64
_SCHEMA_KEYWORDS = frozenset(
    {
        "type",
        "const",
        "enum",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "title",
        "description",
    }
)


def _check_depth(text: str) -> None:
    depth = 0
    quoted = escaped = False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            if depth > _MAX_DEPTH:
                raise ValueError
        elif char in "]}":
            depth -= 1
            if depth < 0:
                raise ValueError


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError
        result[key] = value
    return result


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError
    return value


def _parse_json(raw: bytes, *, maximum_nodes: int, error: str) -> object:
    try:
        text = raw.decode("utf-8")
        _check_depth(text)
        value = json.loads(
            text,
            object_pairs_hook=_object,
            parse_float=_finite_float,
            parse_constant=_finite_float,
        )
    except (ValueError, RecursionError) as exc:
        raise ValueError(error) from exc
    stack = [value]
    nodes = 0
    while stack:
        item = stack.pop()
        nodes += 1
        if nodes > maximum_nodes:
            raise ValueError(error)
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return value


def _check_schema_vocabulary(schema: object) -> None:
    if not isinstance(schema, dict):
        raise ValueError("ARTIFACT_SCHEMA_INVALID")
    if schema.keys() - _SCHEMA_KEYWORDS:
        raise ValueError("ARTIFACT_SCHEMA_UNSUPPORTED")
    if "properties" in schema:
        properties = schema["properties"]
        if not isinstance(properties, dict):
            raise ValueError("ARTIFACT_SCHEMA_INVALID")
        for child in properties.values():
            _check_schema_vocabulary(child)
    if "items" in schema:
        _check_schema_vocabulary(schema["items"])
    if "additionalProperties" in schema and not isinstance(schema["additionalProperties"], bool):
        _check_schema_vocabulary(schema["additionalProperties"])


def validate_export_schema(path: Path, expected_digest: str, payload: bytes) -> None:
    """Validate the exact bytes the caller will copy after verifying their ledger digest."""
    from jsonschema import Draft202012Validator, SchemaError, validators
    from referencing import Registry

    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("ARTIFACT_SCHEMA_UNAVAILABLE")
        if info.st_size > _MAX_SCHEMA_BYTES:
            raise ValueError("ARTIFACT_SCHEMA_TOO_LARGE")
    except OSError as exc:
        raise ValueError("ARTIFACT_SCHEMA_UNAVAILABLE") from exc
    try:
        schema_bytes = read_regular_file(path, size_bytes=info.st_size)
    except (OSError, ValueError) as exc:
        raise ValueError("ARTIFACT_SCHEMA_UNAVAILABLE") from exc
    if hashlib.sha256(schema_bytes).hexdigest() != expected_digest:
        raise ValueError("ARTIFACT_SCHEMA_DIGEST_MISMATCH")
    schema = _parse_json(schema_bytes, maximum_nodes=256, error="ARTIFACT_SCHEMA_INVALID")
    _check_schema_vocabulary(schema)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError("ARTIFACT_SCHEMA_INVALID") from exc
    value = _parse_json(payload, maximum_nodes=8192, error="ARTIFACT_JSON_INVALID")
    # The declared subset treats only JSON integer lexemes as instances of integer.
    integer = Draft202012Validator.TYPE_CHECKER.redefine("integer", lambda _, obj: type(obj) is int)
    validator = validators.extend(Draft202012Validator, type_checker=integer)
    if not validator(schema, registry=Registry()).is_valid(value):
        raise ValueError("ARTIFACT_SCHEMA_VALIDATION_FAILED")
