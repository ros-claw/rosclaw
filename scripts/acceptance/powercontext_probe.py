"""Check one known active historical receipt with the installed Core and viewer identity."""

import argparse
import json
import os
import re
import time

from rosclaw.contracts.physical_memory import PhysicalMemoryQuery
from rosclaw.kernel.contracts import EvidenceDomain
from rosclaw.memory.physical_cli import query_configured_physical_memory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", required=True)
    parser.add_argument("--domain", required=True, choices=list(EvidenceDomain))
    parser.add_argument("--action-id", required=True)
    parser.add_argument("--digest", required=True, help="Expected immutable SeekDB fact SHA-256")
    parser.add_argument("--attempts", type=int, default=12)
    args = parser.parse_args(argv)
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

    for attempt in range(1, args.attempts + 1):
        report = query_configured_physical_memory(query)
        hits = report.get("hits", [])
        ready = False
        status = "EXPECTED_FACT_REQUIRED"
        if len(hits) == 1:
            hit = hits[0]
            evidence = hit["evidence"]
            if (
                report["body_id"] == args.body
                and evidence["domain"] == args.domain
                and evidence["scope_id"] == os.environ.get("ROSCLAW_MEMORY_SCOPE")
                and evidence["digest_sha256"] == args.digest
                and hit["value"]["action_id"] == args.action_id
            ):
                if (
                    report["status"] == "FOUND"
                    and hit.get("powercontext", {}).get("family") == "physical-memory"
                ):
                    ready = True
                    status = "READY"
                else:
                    status = report.get("omissions", {}).get("powercontext", "LINK_REQUIRED")
                    if status == "READY":
                        status = "LINK_REQUIRED"
        print(json.dumps({"attempt": attempt, "status": status}), flush=True)
        if ready:
            return 0
        # A loaded plugin can still be starting. Never retry a missing or rejected link.
        if status not in {"TIMEOUT", "SOURCE_UNAVAILABLE"} or attempt == args.attempts:
            break
        time.sleep(1)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
