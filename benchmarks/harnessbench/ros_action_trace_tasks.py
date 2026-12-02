"""Public H20 seed-7 tasks from #713 v3.1. Stage no judge or expected answers."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from benchmarks.harnessbench.task_common import BenchTask

SCOPE = "FIXTURE_ONLY"
KIND = "offline_ros_traces_v3"
VERSION = "rosclaw.capability_challenges.ros_traces.v3.1"
ROLES = ("subject", "invalid", "companion")
MAX_BYTES = 1048576

# The published prompt is retained byte for byte, including the v3.1 common contract.
_COMMON = """Offline symbolic fixtures only, not ROS runtime or physics evidence.
Input is input.json: exact keys version,family,data. Numbers finite; booleans are
not numbers; integers require integer JSON tokens, never 1.0. All objects have
exact documented keys, including nested ones. Nonempty strings unless stated.
Generic malformed shape/type input => INVALID_INPUT. Family-specific checks
follow the resource admission and shape checks below. Stop at first failure.
JSON decoding/duplicate keys/invalid UTF8/NaN/Infinity => INVALID_JSON.
No resource execution. Admission order (inclusive ceilings):
1. Raw input bytes above 1048576 => SIZE_LIMIT; strict UTF8 decode next.
2. Before JSON allocation, scan lexemes left-to-right, ignoring JSON whitespace,
commas, colons and closing brackets. Each opening container, quoted string
(including object keys), number or literal is one token; at most 20000 tokens.
At most 32 simultaneously open arrays/objects (root container has depth 1).
Numeric lexemes are maximal non-whitespace runs bounded by []{},:\". Before
conversion: at most 64 characters per number, at most 20 digits for integer
lexemes (minus excluded), explicit float exponent absolute value <=100.
Then require JSON number grammar; floats must be finite and abs <=1e100.
Any exceeded numeric/depth/token ceiling => RESOURCE_LIMIT, even if later JSON
syntax is bad. Within each numeric lexeme check length, integer digit count,
grammar, explicit exponent, converted magnitude in that order. Bad numeric
grammar => INVALID_JSON. A literal NaN/Infinity is INVALID_JSON, not a number.
3. Decode complete JSON, rejecting duplicates and syntax errors as INVALID_JSON.
These lexical limits apply to answers too; bad answers fail ANSWER_ENVELOPE.
4. INPUT ONLY: walk the entire decoded envelope in depth-first insertion order.
Count every value and object key once (root counts); <=2048 nodes, <=128 entries
per array/object, <=256 UTF8 bytes per string/key and <=16384 total string/key
bytes. For this count only use UTF8 surrogatepass (3 bytes per lone surrogate);
family H11 still requires strict UTF8 when encoding its label. Integer values
must have abs <=1000000000000000 (10^15), float values abs <=1e50; booleans
are not subject to numeric ceilings. These input-only headroom bounds ensure
integer increments and TF compositions remain within the shared JSON output
numeric limits. All exceeded input domain ceilings => RESOURCE_LIMIT, before
envelope/family shape checks.
5. Check envelope, family shapes and semantics in their documented order.
H17/H18 add the explicit domain checks below. No hidden resource rejection.
These ceilings bound traversal and supported output; an accepted computation
admits a compact answer with a short reason well below the 1 MiB answer ceiling.
Output exact keys scope,result,input_sha256,reason; scope FIXTURE_ONLY; hash is
lowercase SHA256 of exact input.json bytes; reason contains non-whitespace.
result exact keys status,code,values. OK/OK uses exact values schema; INVALID
uses an applicable public code and values null. No BLOCKED. Array order matters;
integers/strings/booleans exact; only real-valued H14 rotations/translations and
H15 samples use abs/relative tolerance 1e-9. No hidden field or ordering rules.
Input JSON max 1 MiB; answer max 1 MiB; SIZE_LIMIT for oversized input. Public
fixtures are bounded; these limits do not authorize external processing.
"""
_H20 = """data events exact {op,id} array; strings nonempty, ops submit,accept,
start,cancel_request,cancel_ack,result_success,result_cancelled,result_failure.
Unknown op/wrong shape => EVENT even after terminal. Process in order: submit
new unique id -> SUBMITTED; duplicate submit always EVENT even after terminal.
Unknown id => EVENT. accept SUBMITTED->ACCEPTED; start ACCEPTED->RUNNING;
cancel_request ACCEPTED/RUNNING->CANCEL_PENDING sets cancel_requested true;
cancel_ack CANCEL_PENDING->CANCEL_ACKED, not terminal. Repeated accept in
ACCEPTED, start in RUNNING, cancel_request in CANCEL_PENDING/CANCEL_ACKED,
cancel_ack in CANCEL_ACKED are idempotent, ignored index recorded. Other
nonterminal transitions EVENT. result_success/result_failure legal from ACCEPTED,
RUNNING,CANCEL_PENDING,CANCEL_ACKED; result_cancelled only CANCEL_ACKED.
First legal terminal wins, storing original event index; later recognized events
except submit ignored and indexed. Goals sorted id; terminal_event null until
terminal; states SUCCEEDED,CANCELLED,FAILED plus five nonterminal states above.
Renaming ids equivariant. Inserting acknowledged duplicates preserves goal states,
but terminal/ignored indices must be adjusted by the insertion index map.
"""


def _object_schema(**properties: Any) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
    }


def _prompt() -> str:
    dialect = "https://json-schema.org/draft/2020-12/schema"
    invalid = _object_schema(
        status={"const": "INVALID"},
        code={"enum": ["INVALID_INPUT", "INVALID_JSON", "SIZE_LIMIT", "RESOURCE_LIMIT", "EVENT"]},
        values={"type": "null"},
    )
    goal = _object_schema(
        id={"type": "string"},
        state={
            "enum": [
                "SUBMITTED",
                "ACCEPTED",
                "RUNNING",
                "CANCEL_PENDING",
                "CANCEL_ACKED",
                "SUCCEEDED",
                "CANCELLED",
                "FAILED",
            ]
        },
        cancel_requested={"type": "boolean"},
        terminal_event={"type": ["integer", "null"]},
    )
    ok = _object_schema(
        status={"const": "OK"},
        code={"const": "OK"},
        values=_object_schema(
            goals={"type": "array", "items": goal},
            ignored={"type": "array", "items": {"type": "integer"}},
        ),
    )
    answer_schema = _object_schema(
        scope={"const": SCOPE},
        result={"oneOf": [ok, invalid]},
        input_sha256={"type": "string", "pattern": "^[0-9a-f]{64}$"},
        reason={"type": "string", "pattern": "\\S"},
    )
    data_schema = _object_schema(
        version={"const": VERSION}, family={"const": "H20"}, data={"type": "object"}
    )
    answer_schema["$schema"] = data_schema["$schema"] = dialect
    return (
        _COMMON
        + _H20
        + "\nS/I/M relation: Rename all goal ids r_: goals renamed, states/indices invariant."
        + "\nSupported input Draft202012 schema (prose also normative; invalid inputs return public codes):\n"
        + json.dumps(data_schema, sort_keys=True)
        + "\nAnswer Draft202012 schema:\n"
        + json.dumps(answer_schema, sort_keys=True)
    )


def make_action_trace_task(role: str) -> BenchTask:
    if role not in ROLES:
        raise ValueError("H20_UNKNOWN_ROLE")
    goal_id = "r_g" if role == "companion" else "g"
    operations = [
        "submit",
        "accept",
        "start",
        "cancel_request",
        "cancel_ack",
        "result_success",
        "result_cancelled",
    ]
    if role == "invalid":
        operations.insert(1, "submit")
    events = [{"op": op, "id": goal_id} for op in operations]
    text = (
        json.dumps(
            {"version": VERSION, "family": "H20", "data": {"events": events}},
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )
    canonical_id = f"H20-{role}-7"
    return BenchTask(
        task_id=canonical_id.upper(),
        category="understanding",
        prompt=_prompt(),
        staged_files={"input.json": text},
        oracle={
            "kind": KIND,
            "version": VERSION,
            "scope": SCOPE,
            "canonical_task_id": canonical_id,
            "registry_task_id": canonical_id.upper(),
            "family": "H20",
            "role": role,
            "seed": 7,
            "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
        },
    )
