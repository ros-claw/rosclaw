"""Bounded JSON Schema validation for local records and Pack action arguments."""

from __future__ import annotations

import json
from decimal import Decimal
from functools import lru_cache
from typing import Any

MAX_JSON_BYTES = 256 * 1024
MAX_SCHEMA_BYTES = 64 * 1024
_MAX_DEPTH = 64
_MAX_NUMBER_CHARS = 1024
_MAX_DECIMAL_EXPONENT = 2048
_LENGTH_KEYWORDS = frozenset({"minItems", "maxItems", "minLength", "maxLength"})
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


def _bounded_integer(token: str) -> int:
    if len(token) > _MAX_NUMBER_CHARS:
        raise ValueError
    return int(token)


def _bounded_decimal(token: str) -> Decimal:
    if len(token) > _MAX_NUMBER_CHARS:
        raise ValueError
    _, separator, exponent = token.lower().partition("e")
    if separator:
        magnitude = exponent.lstrip("+-").lstrip("0") or "0"
        if len(magnitude) > 4 or int(magnitude) > _MAX_DECIMAL_EXPONENT:
            raise ValueError
    value = Decimal(token)
    if not value.is_finite():
        raise ValueError
    return value


def parse_bounded(raw: bytes, *, maximum_nodes: int, error: str) -> object:
    try:
        text = raw.decode("utf-8")
        _check_depth(text)
        value = json.loads(
            text,
            object_pairs_hook=_object,
            parse_int=_bounded_integer,
            parse_float=_bounded_decimal,
            parse_constant=_bounded_decimal,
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


def _check_schema_vocabulary(schema: object, *, closed: bool) -> None:
    if not isinstance(schema, dict):
        raise ValueError("ARTIFACT_SCHEMA_INVALID")
    if schema.keys() - _SCHEMA_KEYWORDS:
        raise ValueError("ARTIFACT_SCHEMA_UNSUPPORTED")
    # The meta-schema allows integral numeric length bounds. Its integer type
    # checker does not recognize Decimal, so convert only those exact bounds.
    for keyword in _LENGTH_KEYWORDS.intersection(schema):
        bound = schema[keyword]
        if isinstance(bound, Decimal) and bound == bound.to_integral_value():
            schema[keyword] = int(bound)
    if closed and "const" not in schema and "enum" not in schema:
        # A union may also accept arbitrary containers. Require each nested
        # value to be finite by enumeration or constrained by type and shape.
        kind = schema.get("type")
        kinds = kind if isinstance(kind, list) else [kind]
        if kind is None or ("object" in kinds and schema.get("additionalProperties") is not False):
            raise ValueError("PACK_SCHEMA_OPEN")
        if "array" in kinds and "items" not in schema:
            raise ValueError("PACK_SCHEMA_OPEN")
    if "properties" in schema:
        properties = schema["properties"]
        if not isinstance(properties, dict):
            raise ValueError("ARTIFACT_SCHEMA_INVALID")
        for child in properties.values():
            _check_schema_vocabulary(child, closed=closed)
    if "items" in schema:
        _check_schema_vocabulary(schema["items"], closed=closed)
    if "additionalProperties" in schema and not isinstance(schema["additionalProperties"], bool):
        _check_schema_vocabulary(schema["additionalProperties"], closed=closed)


@lru_cache(maxsize=32)
def _compile(raw: bytes, closed: bool) -> Any:
    # Match integer lexemes exactly. Remote references and open vocabularies
    # have no place on an execution path.
    from jsonschema import Draft202012Validator, SchemaError, validators
    from referencing import Registry

    schema = parse_bounded(raw, maximum_nodes=256, error="ARTIFACT_SCHEMA_INVALID")
    _check_schema_vocabulary(schema, closed=closed)
    if closed and (not isinstance(schema, dict) or schema.get("type") != "object"):
        raise ValueError("PACK_SCHEMA_NOT_OBJECT")
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError("ARTIFACT_SCHEMA_INVALID") from exc
    integer = Draft202012Validator.TYPE_CHECKER.redefine("integer", lambda _, obj: type(obj) is int)
    validator = validators.extend(Draft202012Validator, type_checker=integer)
    return validator(schema, registry=Registry())


def local_validator(raw: bytes, *, closed: bool = False) -> Any:
    if len(raw) > MAX_SCHEMA_BYTES:
        raise ValueError("ARTIFACT_SCHEMA_TOO_LARGE")
    return _compile(raw, closed)


def input_validator(schema: object) -> Any:
    """Compile a closed Pack input contract keyed by its exact serialized content."""
    raw = json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    return local_validator(raw, closed=True)


def argument_value(arguments: dict[str, Any]) -> object:
    raw = json.dumps(arguments, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError("INVALID_ARGUMENTS")
    return parse_bounded(raw, maximum_nodes=8192, error="INVALID_ARGUMENTS")


def valid_arguments(validator: Any, arguments: dict[str, Any]) -> bool:
    return bool(validator.is_valid(argument_value(arguments)))
