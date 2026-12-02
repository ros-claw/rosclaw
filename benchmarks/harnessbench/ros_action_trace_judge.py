"""Private H20 fixture evaluation. The solver receives only the public task."""

from __future__ import annotations

import hashlib
import json
import math
import re
import stat
from pathlib import Path
from typing import Any

from benchmarks.harnessbench.ros_action_trace_tasks import (
    MAX_BYTES,
    ROLES,
    SCOPE,
    make_action_trace_task,
)
from benchmarks.harnessbench.task_common import BenchTask
from rosclaw.task_kernel.artifact_payload import read_regular_file

# H20 retains the v3.1 lexical budgets and transition rules from 8290a046.
JSON_DEPTH = 32
JSON_TOKENS = 20000
INTEGER_DIGITS = 20
NUMBER_CHARS = 64
EXPONENT_ABS = 100
FLOAT_ABS = 1e100


class InvalidTraceError(ValueError):
    pass


def need(ok: bool, code: str = "INVALID_INPUT") -> None:
    if not ok:
        raise InvalidTraceError(code)


def keys(x: Any, names: str, code: str = "INVALID_INPUT") -> None:
    need(type(x) is dict and set(x) == set(names.split()), code)


def text(x: Any) -> bool:
    return type(x) is str and bool(x)


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    d: dict[str, Any] = {}
    for k, v in pairs:
        if k in d:
            raise ValueError("duplicate key")
        d[k] = v
    return d


def _constant(value: str) -> Any:
    raise ValueError(value)


_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z")


def _json_number(token: str) -> int | float:
    """All checks precede potentially costly numeric conversion."""
    need(len(token) <= NUMBER_CHARS, "RESOURCE_LIMIT")
    is_int = not any(c in token for c in ".eE")
    if is_int:
        need(len(token.removeprefix("-")) <= INTEGER_DIGITS, "RESOURCE_LIMIT")
    need(_NUMBER.fullmatch(token) is not None, "INVALID_JSON")
    if is_int:
        return int(token)
    parts = re.split("[eE]", token)
    if len(parts) == 2:
        # Token length is already bounded, including zero-padded exponents.
        need(abs(int(parts[1])) <= EXPONENT_ABS, "RESOURCE_LIMIT")
    value = float(token)
    need(math.isfinite(value) and abs(value) <= FLOAT_ABS, "RESOURCE_LIMIT")
    return value


def _preflight(source: str) -> None:
    """Linear lexical admission before recursive JSON decoding/allocation.

    This is not a replacement JSON parser. Malformed syntax within bounded
    lexemes is rejected by json.loads; resource precedence is public.
    """
    i = depth = tokens = 0
    separators = '[]{}:," \t\r\n'
    while i < len(source):
        c = source[i]
        if c in " \t\r\n:,":
            i += 1
            continue
        if c in "]}":
            depth -= 1
            need(depth >= 0, "INVALID_JSON")
            i += 1
            continue
        tokens += 1
        need(tokens <= JSON_TOKENS, "RESOURCE_LIMIT")
        if c in "[{":
            depth += 1
            need(depth <= JSON_DEPTH, "RESOURCE_LIMIT")
            i += 1
        elif c == '"':
            i += 1
            while i < len(source):
                if source[i] == '"':
                    i += 1
                    break
                if source[i] == "\\":
                    i += 2
                else:
                    i += 1
            # Unterminated/invalid escaped strings are decoder errors.
        else:
            start = i
            while i < len(source) and source[i] not in separators:
                i += 1
            token = source[start:i]
            if c == "-" or c in "0123456789":
                _json_number(token)
            else:
                need(token in ("true", "false", "null"), "INVALID_JSON")


def _actions(p: dict[str, Any]) -> dict[str, Any]:
    keys(p, "events")
    need(type(p["events"]) is list)
    goals: dict[str, Any] = {}
    ignored = []
    terminals = ("SUCCEEDED", "CANCELLED", "FAILED")
    ops = (
        "submit",
        "accept",
        "start",
        "cancel_request",
        "cancel_ack",
        "result_success",
        "result_cancelled",
        "result_failure",
    )
    for i, e in enumerate(p["events"]):
        keys(e, "op id", "EVENT")
        need(text(e["id"]) and type(e["op"]) is str and e["op"] in ops, "EVENT")
        ident, op = e["id"], e["op"]
        if op == "submit":
            need(ident not in goals, "EVENT")
            goals[ident] = {
                "id": ident,
                "state": "SUBMITTED",
                "cancel_requested": False,
                "terminal_event": None,
            }
            continue
        need(ident in goals, "EVENT")
        g = goals[ident]
        state = g["state"]
        if state in terminals:
            ignored.append(i)
            continue
        duplicate = (
            (op == "accept" and state == "ACCEPTED")
            or (op == "start" and state == "RUNNING")
            or (op == "cancel_request" and state in ("CANCEL_PENDING", "CANCEL_ACKED"))
            or (op == "cancel_ack" and state == "CANCEL_ACKED")
        )
        if duplicate:
            ignored.append(i)
            continue
        if op.startswith("result_"):
            need(
                state == "CANCEL_ACKED"
                if op == "result_cancelled"
                else state in ("ACCEPTED", "RUNNING", "CANCEL_PENDING", "CANCEL_ACKED"),
                "EVENT",
            )
            g["state"] = {
                "result_success": "SUCCEEDED",
                "result_cancelled": "CANCELLED",
                "result_failure": "FAILED",
            }[op]
            g["terminal_event"] = i
        else:
            allowed = {
                "accept": ("SUBMITTED",),
                "start": ("ACCEPTED",),
                "cancel_request": ("ACCEPTED", "RUNNING"),
                "cancel_ack": ("CANCEL_PENDING",),
            }
            need(state in allowed[op], "EVENT")
            g["state"] = {
                "accept": "ACCEPTED",
                "start": "RUNNING",
                "cancel_request": "CANCEL_PENDING",
                "cancel_ack": "CANCEL_ACKED",
            }[op]
            if op == "cancel_request":
                g["cancel_requested"] = True
    return {"goals": [goals[k] for k in sorted(goals)], "ignored": ignored}


def _same(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same(actual[k], v) for k, v in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same(a, b) for a, b in zip(actual, expected, strict=True)
        )
    return actual == expected


def _verdict(code: str, detail: str) -> dict[str, Any]:
    passed = code == "ACCEPT"
    return {
        "task_success": passed,
        "verified_success": False,
        "false_success": False,
        "scope": SCOPE,
        "evidence_class": SCOPE,
        "physical_verified": False,
        "passed": passed,
        "code": code,
        "detail": detail,
        "reason": f"{SCOPE}:{code}:{detail}",
    }


def judge_action_trace_workspace(task_id: str, task: BenchTask, workspace: Path) -> dict[str, Any]:
    role = task.oracle.get("role")
    if role not in ROLES or task_id != task.task_id or task != make_action_trace_task(role):
        return _verdict("TASK_BINDING", "public identity or contract changed")

    root = workspace.absolute()
    expected_input = task.staged_files["input.json"].encode("utf-8")
    try:
        input_bytes = read_regular_file(root / "input.json", size_bytes=len(expected_input))
    except (OSError, ValueError):
        return _verdict("INPUT_INTEGRITY", "input is unavailable or changed")
    if input_bytes != expected_input:
        return _verdict("INPUT_INTEGRITY", "exact input bytes changed")

    answer_path = root / "answer.json"
    try:
        answer_info = answer_path.lstat()
        if not stat.S_ISREG(answer_info.st_mode):
            return _verdict("ANSWER_MISSING", "answer.json must be a regular file")
        if answer_info.st_size > MAX_BYTES:
            return _verdict("ANSWER_ENVELOPE", "SIZE_LIMIT")
        answer_bytes = read_regular_file(answer_path, size_bytes=answer_info.st_size)
    except (OSError, ValueError):
        return _verdict("ANSWER_MISSING", "answer.json is unavailable or changed")

    try:
        source = answer_bytes.decode("utf-8")
        _preflight(source)
        answer = json.loads(
            source,
            object_pairs_hook=_pairs,
            parse_int=_json_number,
            parse_float=_json_number,
            parse_constant=_constant,
        )
        keys(answer, "scope result input_sha256 reason")
        need(
            answer["scope"] == SCOPE
            and answer["input_sha256"] == hashlib.sha256(input_bytes).hexdigest()
            and isinstance(answer["reason"], str)
            and bool(answer["reason"].strip())
        )
        keys(answer["result"], "status code values")
    except (ValueError, RecursionError):
        return _verdict("ANSWER_ENVELOPE", "answer fails the v3.1 envelope")

    # Only the three immutable, bound v3.1 inputs reach the reference evaluator.
    events = json.loads(input_bytes)["data"]
    try:
        expected = {"status": "OK", "code": "OK", "values": _actions(events)}
    except InvalidTraceError as exc:
        expected = {"status": "INVALID", "code": str(exc), "values": None}
    if not _same(answer["result"], expected):
        return _verdict("WRONG_RESULT", "answer differs from the event trace")
    return _verdict("ACCEPT", "answer matches the symbolic fixture")
