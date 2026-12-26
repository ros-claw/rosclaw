"""Check one known active historical receipt with the installed Core and viewer identity."""

import argparse
import asyncio
import json
import os
import re
import time

from rosclaw.contracts.physical_memory import PhysicalMemoryQuery
from rosclaw.kernel.contracts import EvidenceDomain
from rosclaw.memory.physical_cli import query_configured_physical_memory
from rosclaw.memory.runtime_retrieval.powercontext import verified_link
from rosclaw.utils.files import parse_json_object
from rosclaw_receipts.physical import validate_powercontext_scope


async def _check_search(hit: dict, body: str, scope: str, socket: str, token: str) -> str:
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
    payload = {
        "query": fact["action_id"],
        "filters": {"body_id": body, "evidence_domain": fact["evidence_domain"]},
        "limit": 2,
    }
    async with (
        asyncio.timeout(6),
        httpx2.AsyncClient(
            transport=httpx2.AsyncHTTPTransport(uds=socket, trust_env=False),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"},
            trust_env=False,
            follow_redirects=False,
            timeout=6,
        ) as client,
        client.stream(
            "POST", f"/v1/scopes/{scope}/artifacts/physical-memory/search", json=payload
        ) as response,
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
                (504, "plugin_timeout"),
                (503, "plugin_unavailable"),
            }:
                return code.upper()
            return "INVALID_SEARCH"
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


def _search_status(hit: dict, body: str) -> str:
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
    parser.set_defaults(v2=True, v2_handler=lambda args: run_probe(args, parser))


def run_probe(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not re.fullmatch("[a-f0-9]{64}", args.digest) or not 1 <= args.attempts <= 30:
        parser.error("Supply a lowercase SHA-256 digest and 1 to 30 attempts")
    try:
        query = PhysicalMemoryQuery(
            body_id=args.body,
            allowed_domains=[args.domain],
            action_id=args.action_id,
            include_powercontext=True,
        )
    except ValueError:
        parser.error("Invalid receipt selector")

    def check() -> str:
        report = measure("read", query_configured_physical_memory, query)
        hits = report.get("hits", [])
        if len(hits) != 1:
            return "EXPECTED_FACT_REQUIRED"
        hit = hits[0]
        evidence = hit["evidence"]
        if (
            report["body_id"] != args.body
            or evidence["domain"] != args.domain
            or evidence["scope_id"] != os.environ.get("ROSCLAW_MEMORY_SCOPE")
            or evidence["digest_sha256"] != args.digest
            or hit["value"]["action_id"] != args.action_id
        ):
            return "EXPECTED_FACT_REQUIRED"
        if (
            report["status"] != "FOUND"
            or hit.get("powercontext", {}).get("family") != "physical-memory"
        ):
            return omission(report, "LINK_REQUIRED")
        status = measure("search", _search_status, hit, args.body)
        if status != "READY":
            return status
        # Worker search can outlive the original viewer check.
        latest = measure("recheck", query_configured_physical_memory, query)
        rows = latest.get("hits", [])
        if (
            latest.get("status") != "FOUND"
            or latest.get("body_id") != args.body
            or len(rows) != 1
            or rows[0].get("evidence") != evidence
            or rows[0].get("value") != hit["value"]
            or rows[0].get("powercontext") != hit["powercontext"]
        ):
            return omission(latest, "LINK_CHANGED")
        return "READY"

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
        if (
            status not in {"TIMEOUT", "SOURCE_UNAVAILABLE", "PLUGIN_TIMEOUT", "PLUGIN_UNAVAILABLE"}
            or attempt == args.attempts
        ):
            break
        time.sleep(1)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    configure_probe(parser)
    return run_probe(parser.parse_args(argv), parser)
