"""Check one known active historical receipt with the installed Core and viewer identity."""

import argparse
import asyncio
import hashlib
import json
import os
import re
import time

from rosclaw.contracts.physical_memory import PhysicalMemoryQuery
from rosclaw.kernel.contracts import EvidenceDomain
from rosclaw.memory.physical_cli import query_configured_physical_memory
from rosclaw.memory.runtime_retrieval.powercontext import verified_link
from rosclaw.utils.files import parse_json_object
from rosclaw_receipts.physical import FAMILY, HistoricalReceipt, validate_powercontext_scope

# Pin the 1.6.2 Markdown trust notice and heading preceding the first item.
# A different envelope needs review even if the service also updates its digest.
_HEADER_SHA256 = "8e9386fd8541dcc9b7a3cbe1514c646fe8fca2657b3ce267426ac765156e5d59"
_RECEIPT_SCHEMA = "powercontext.prepared-context-receipt.v1"
_CONTEXT_BYTES = 8000


def _digest(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode()).hexdigest()


def _prepared_matches(result: dict, fact: dict, scope: str) -> bool:
    """Require the sole delivered item and its selection receipt to agree with SQL."""
    receipt = result.get("receipt")
    content = result.get("content")
    if not isinstance(receipt, dict) or not isinstance(content, str):
        return False
    original = HistoricalReceipt.from_history(fact)
    link = fact["powercontext"]
    revision = link["revision"]
    item = (
        f"### {FAMILY} 1\n\n"
        f'    Scope: "{scope}"\n'
        f'    Artifact: family="{FAMILY}", id="{original.artifact_id}", revision={revision}\n'
        "    Truncated: no\n\n"
    ) + "\n".join(">     " + line for line in original.render().splitlines())
    length = len(content.encode())
    selected = [
        {
            "kind": FAMILY,
            "artifact_address": {
                "scope_id": scope,
                "artifact": {
                    "family": FAMILY,
                    "artifact_id": original.artifact_id,
                    "revision": revision,
                },
            },
            "rendered_bytes": len(item.encode()),
            "truncated": False,
        }
    ]
    suffix = item + "\n\nEND_POWERCONTEXT_PREPARED_TEXT_V1"
    return (
        result.get("schema") == "powercontext.prepared-context.v1"
        and result.get("status") == "ready"
        and type(result.get("content_bytes")) is int
        and result["content_bytes"] == length <= _CONTEXT_BYTES
        and content.endswith(suffix)
        and hashlib.sha256(content[: -len(suffix)].encode()).hexdigest() == _HEADER_SHA256
        and receipt.get("schema") == receipt.get("policy_id") == _RECEIPT_SCHEMA
        and isinstance(receipt.get("receipt_id"), str)
        and bool(receipt["receipt_id"])
        and receipt.get("query_digest") == _digest(original.action_id)
        and receipt.get("content_digest") == _digest(content)
        and type(receipt.get("used_bytes")) is int
        and receipt["used_bytes"] == length
        and type(receipt.get("requested_max_bytes")) is int
        and receipt["requested_max_bytes"] == _CONTEXT_BYTES
        and receipt.get("truncated") is False
        and receipt.get("non_deterministic") is False
        and receipt.get("omitted") == []
        and json.dumps(receipt.get("selected"), sort_keys=True)
        == json.dumps(selected, sort_keys=True)
    )


async def _check_search(
    hit: dict, body: str, scope: str, socket: str, token: str, timeout: float, prepare: bool
) -> str:
    """Exercise the search worker separately from direct revision readback."""
    import httpx2

    validate_powercontext_scope(scope)
    if not os.path.isabs(socket) or not re.fullmatch(r"[!-~]{1,4096}", token):
        return "INVALID_VIEWER"
    fact = dict(
        hit,
        body_id=body,
        action_id=hit["value"]["action_id"],
        evidence_domain=hit["evidence"]["domain"],
    )
    filters = {"body_id": body, "evidence_domain": fact["evidence_domain"]}
    path = f"/v1/scopes/{scope}/artifacts/{FAMILY}/search"
    search = {"filters": filters, "mode": "verify"}
    payload = {"query": fact["action_id"], "limit": 2, **search}
    if prepare:
        path = "/v1/context/prepare"
        section = {"family": FAMILY, "limit": 2, "search": search}
        payload = {
            "scope_id": scope,
            "query": fact["action_id"],
            "max_bytes": _CONTEXT_BYTES,
            "include_receipt": True,
            "assembly": {"sections": [section]},
        }
    async with (
        asyncio.timeout(timeout),
        httpx2.AsyncClient(
            transport=httpx2.AsyncHTTPTransport(uds=socket, trust_env=False),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"},
            trust_env=False,
            follow_redirects=False,
            timeout=timeout,
        ) as client,
        client.stream("POST", path, json=payload) as response,
    ):
        if response.status_code in (401, 403):
            return "POWERCONTEXT_ACCESS_DENIED"
        if response.headers.get("content-encoding", "identity") != "identity":
            return "INVALID_SEARCH"
        data = bytearray()
        async for chunk in response.aiter_raw():
            if len(data) + len(chunk) > 65536:
                return "INVALID_SEARCH"
            data.extend(chunk)
        result = parse_json_object(bytes(data))
        if response.status_code != 200:
            error = result.get("error")
            code = error.get("code") if isinstance(error, dict) else None
            if (response.status_code, code) in {
                (424, "receipt_store_unavailable"),
                (504, "plugin_timeout"),
                (503, "plugin_unavailable"),
            }:
                return code.upper()
            return "INVALID_SEARCH"
    if prepare:
        return "READY" if _prepared_matches(result, fact, scope) else "CONTEXT_MISMATCH"
    matches = result.get("results")
    if (
        result.get("scope_id", scope) != scope
        or not isinstance(matches, list)
        or any(not isinstance(row, dict) or row.get("scope_id", scope) != scope for row in matches)
    ):
        return "INVALID_SEARCH"
    checked = verified_link(fact, lambda *_: result, time.monotonic())
    if checked["status"] != "FOUND" or checked["link"] != hit["powercontext"]:
        return "SEARCH_MISMATCH"
    return "READY"


def _search_status(hit: dict, body: str, timeout: float = 6, prepare: bool = False) -> str:
    try:
        import httpx2
    except ImportError:
        return "SEARCH_UNVERIFIED"
    try:
        return asyncio.run(
            _check_search(
                hit,
                body,
                os.environ["ROSCLAW_PC_SCOPE"],
                os.environ["ROSCLAW_PC_SOCKET"],
                os.environ["ROSCLAW_PC_READ_TOKEN"],
                timeout,
                prepare,
            )
        )
    except (TimeoutError, httpx2.TimeoutException):
        return "PLUGIN_TIMEOUT"
    except Exception:  # Redact endpoint, headers and response content on any failure.
        return "SEARCH_UNVERIFIED"


def configure_probe(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--body", required=True)
    parser.add_argument("--domain", required=True, choices=list(EvidenceDomain))
    parser.add_argument("--action-id", required=True)
    parser.add_argument("--digest", required=True, help="Expected immutable SeekDB fact SHA-256")
    parser.add_argument("--attempts", type=int, default=12)
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=30000,
        help="Overall readiness budget including retries and backoff (default 30000 ms)",
    )
    parser.add_argument(
        "--prepared-context",
        action="store_true",
        help="Also verify PowerContext 1.6.2 prepared text and its selection receipt",
    )
    parser.set_defaults(v2=True, v2_handler=lambda args: run_probe(args, parser))


def run_probe(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not re.fullmatch("[a-f0-9]{64}", args.digest) or not 1 <= args.attempts <= 30:
        parser.error("Supply a lowercase SHA-256 digest and 1 to 30 attempts")
    if not 1 <= args.timeout_ms <= 300_000:
        parser.error("Supply a total budget of 1 to 300000 ms")
    try:
        query = PhysicalMemoryQuery(
            body_id=args.body,
            allowed_domains=[args.domain],
            action_id=args.action_id,
            include_powercontext=True,
        )
    except ValueError:
        parser.error("Invalid receipt selector")

    deadline = time.monotonic_ns() + args.timeout_ms * 1_000_000
    pinned_fact: str | None = None
    pinned_link: str | None = None

    def binding() -> tuple[str | None, ...]:
        return tuple(
            os.environ.get(key)
            for key in (
                "ROSCLAW_MEMORY_SCOPE",
                "ROSCLAW_MEMORY_SEEKDB_URL",
                "ROSCLAW_PC_SCOPE",
                "ROSCLAW_PC_SOCKET",
                "ROSCLAW_PC_READ_TOKEN",
            )
        )

    viewer = binding()

    def remaining_ms() -> int:
        return (deadline - time.monotonic_ns()) // 1_000_000

    def read(stage: str) -> tuple[str, dict]:
        nonlocal pinned_fact, pinned_link
        if binding() != viewer:
            return "LINK_CHANGED", {}
        budget = min(query.timeout_ms, remaining_ms())
        if budget < 1:
            return "PROBE_TIMEOUT", {}
        request = query.model_copy(update={"timeout_ms": budget})
        report = measure(stage, query_configured_physical_memory, request)
        hits = report.get("hits", [])
        changed = "LINK_CHANGED" if pinned_fact is not None else "EXPECTED_FACT_REQUIRED"
        if len(hits) != 1:
            return changed, {}
        if not isinstance(hits[0], dict):
            return "UNVERIFIED", {}
        if report.get("body_id") != args.body or binding() != viewer:
            return changed, {}
        hit = hits[0]
        evidence = hit["evidence"]
        if (
            evidence["domain"] != args.domain
            or evidence["scope_id"] != viewer[0]
            or evidence["digest_sha256"] != args.digest
            or hit["value"]["action_id"] != args.action_id
        ):
            return changed, {}
        # A cold worker may require more than one attempt. Pin the first SQL
        # fact even if its viewer read timed out, and the first verified link.
        fact = json.dumps([evidence, hit["value"], hit.get("recorded_at")], sort_keys=True)
        if pinned_fact is not None and pinned_fact != fact:
            return "LINK_CHANGED", {}
        pinned_fact = fact
        link = hit.get("powercontext", {})
        if report["status"] != "FOUND" or link.get("family") != FAMILY:
            return omission(report, "LINK_CHANGED" if pinned_link else "LINK_REQUIRED"), {}
        revision = json.dumps(link, sort_keys=True)
        if pinned_link is not None and pinned_link != revision:
            return "LINK_CHANGED", {}
        pinned_link = revision
        return "READY", hit

    def check() -> str:
        status, hit = read("read")
        for stage in ("search", "prepare") if args.prepared_context else ("search",):
            if status != "READY":
                return status
            if binding() != viewer:
                return "LINK_CHANGED"
            budget = min(6000, remaining_ms())
            if budget < 1:
                return "PROBE_TIMEOUT"
            status = measure(
                stage, _search_status, hit, args.body, budget / 1000, stage == "prepare"
            )
        if status != "READY":
            return status
        # Worker search can outlive the original viewer check.
        return read("recheck")[0]

    def omission(report: dict, fallback: str) -> str:
        reason = report.get("omissions", {}).get("powercontext", fallback)
        if reason in {
            "SOURCE_UNAVAILABLE",
            "SOURCE_NOT_FOUND",
            "SOURCE_MISMATCH",
            "TIMEOUT",
            "POWERCONTEXT_ACCESS_DENIED",
            "ARTIFACT_MISMATCH",
            "ARTIFACT_AMBIGUOUS",
            "ARTIFACT_NOT_FOUND",
            "ARTIFACT_WITHDRAWN",
            "UNSUPPORTED_RECEIPT",
        }:
            return reason
        return fallback

    def measure(name, fn, *params):
        start = time.monotonic_ns()
        try:
            return fn(*params)
        finally:
            stages[name] = (time.monotonic_ns() - start) // 1_000_000

    for attempt in range(1, args.attempts + 1):
        stages: dict[str, int] = {}
        started = time.monotonic_ns()
        try:
            status = check()
        except Exception:  # Never print a private credential, endpoint or response.
            status = "UNVERIFIED"
        retry = (
            status in {"TIMEOUT", "SOURCE_UNAVAILABLE", "PLUGIN_TIMEOUT", "PLUGIN_UNAVAILABLE"}
            and attempt < args.attempts
        )
        if remaining_ms() < 1 or (retry and remaining_ms() <= 1000):
            status, retry = "PROBE_TIMEOUT", False
        elapsed = (time.monotonic_ns() - started) // 1_000_000
        print(
            json.dumps(
                {"attempt": attempt, "status": status, "elapsed_ms": elapsed, "stages_ms": stages}
            ),
            flush=True,
        )
        if status == "READY":
            return 0
        # A loaded plugin can still be starting. Never retry a missing or rejected link.
        if not retry:
            break
        time.sleep(1)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    configure_probe(parser)
    return run_probe(parser.parse_args(argv), parser)
