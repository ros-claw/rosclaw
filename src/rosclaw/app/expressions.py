"""Resolve explicit data dependencies and check receipt fields without eval."""

from __future__ import annotations

import json
import re
from typing import Any

from rosclaw.utils.files import parse_json_value

_PATH = r"[a-z][a-z0-9_]*(?:\.(?:[a-zA-Z_][a-zA-Z_0-9]*|0|[1-9][0-9]{0,8}))+"
_TEMPLATE = re.compile(r"\$\{(" + _PATH + r")\}")
_EQUAL = re.compile(r"(" + _PATH + r")\s*==\s*(.+)")
_EXISTS = re.compile(r"(" + _PATH + r")\.exists")


def _resolve_path(path: str, context: dict[str, Any]) -> Any:
    current: Any = context
    for component in path.split("."):
        if isinstance(current, dict) and component in current:
            current = current[component]
        elif isinstance(current, list) and component.isdigit() and int(component) < len(current):
            current = current[int(component)]
        else:
            raise ValueError(f"Missing App context field {path}")
    return current


def resolve(value: Any, context: dict[str, Any], *, available: set[str] | None = None) -> Any:
    """Check names at load and all input parameters before the first submission."""
    if isinstance(value, dict):
        if any("${" in key for key in value):
            raise ValueError("App input keys must be literal")
        return {key: resolve(item, context, available=available) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve(item, context, available=available) for item in value]
    if not isinstance(value, str) or "${" not in value:
        return value

    def lookup(match: re.Match[str]) -> Any:
        path = match.group(1)
        root = path.partition(".")[0]
        if available is not None:
            if root not in available:
                raise ValueError(f"Undeclared or forward App reference {root}")
            if root not in context:
                return match.group(0)
        return _resolve_path(path, context)

    exact = _TEMPLATE.fullmatch(value)
    if exact:
        return lookup(exact)
    if "${" in _TEMPLATE.sub("", value):
        raise ValueError("Invalid App template")

    def render(match: re.Match[str]) -> str:
        result = lookup(match)
        if isinstance(result, (list, dict)):
            return json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False)
        return str(result)

    return _TEMPLATE.sub(render, value)


def parse_rule(rule: str) -> tuple[str, Any]:
    """None is the existence operator. Equality uses typed scalars only."""
    if exists := _EXISTS.fullmatch(rule):
        return exists.group(1), None
    if not (equal := _EQUAL.fullmatch(rule)):
        raise ValueError("Expected a receipt field with .exists or == scalar")
    path, token = equal.groups()
    if token in ("True", "False"):
        return path, token == "True"
    if token not in {"true", "false", "None", "null", "NaN", "Infinity"} and re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_.-]*", token
    ):
        return path, token
    value = parse_json_value(token)
    if value is None or isinstance(value, (dict, list)):
        raise ValueError("App comparisons require a non-null scalar")
    return path, value


def verify_rule(rule: str, context: dict[str, Any]) -> dict[str, Any]:
    path, expected = parse_rule(rule)
    try:
        actual = _resolve_path(path, context)
    except ValueError:
        return {"rule": rule, "passed": False}
    if expected is None:
        passed = actual is not None and actual != "" and actual != [] and actual != {}
    else:
        passed = type(actual) is type(expected) and actual == expected
    return {"rule": rule, "passed": passed}


def validate_template(validator: Any, value: dict[str, Any], template: dict[str, Any]) -> None:
    """Check fixed constraints, deferring only comparisons that need previous receipts."""
    from rosclaw.utils.local_schema import argument_value

    def deferred(item: Any) -> bool:
        if isinstance(item, dict):
            return any(deferred(x) for x in item.values())
        if isinstance(item, list):
            return any(deferred(x) for x in item)
        return isinstance(item, str) and any(
            not match.group(1).startswith("input.") for match in _TEMPLATE.finditer(item)
        )

    for error in validator.iter_errors(argument_value(value)):
        # Validation runs again, without exceptions, after all substitutions.
        source: Any = template
        for part in error.absolute_path:
            if isinstance(source, str):
                # A container supplied by an App parameter is already known.
                break
            source = source[part]
        if (isinstance(source, str) or error.validator in {"const", "enum"}) and deferred(source):
            continue
        raise ValueError("Invalid static arguments")
