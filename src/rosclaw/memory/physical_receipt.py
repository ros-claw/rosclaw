"""Read historical receipts for isolated plugins through the Core memory facade."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import rosclaw_receipts
from rosclaw.contracts.common import fact_time_key
from rosclaw.contracts.physical_memory import EpisodeSearch, PhysicalMemoryQuery
from rosclaw.memory.runtime_retrieval import build_retrieval_facade
from rosclaw.memory.seekdb_client import SeekDBSQLStore
from rosclaw_receipts.physical import (
    FAMILY,
    MAX_BATCH,
    PROJECTION,
    RESULTS,
    SOURCE_TYPE,
    HistoricalReceipt,
    HistorySelector,
    ReaderRequest,
    ReceiptLocator,
    contract_digest,
    validate_powercontext_scope,
)

__all__ = [
    "FAMILY",
    "PROJECTION",
    "SOURCE_TYPE",
    "HistoricalReceipt",
    "ReceiptLocator",
    "validate_powercontext_scope",
]


def _latest_receipt(
    store: SeekDBSQLStore, scope: str, selector: HistorySelector
) -> HistoricalReceipt | None:
    """Resolve the newest matching episode, then recheck the full original fact."""
    facade = build_retrieval_facade()
    query = PhysicalMemoryQuery(
        purpose="HISTORY",
        body_id=selector.body_id,
        allowed_domains=[selector.evidence_domain.value],
        episode_search=EpisodeSearch(capability_id=selector.capability_id, candidate_limit=2),
        top_k=2,
    )
    report = facade.retrieve_physical(query, trusted_scope_id=scope, store=store)
    hits = report["hits"]
    if not hits or set(report["omissions"].values()) - {"CANDIDATE_WINDOW_LIMIT"}:
        return None
    first = hits[0]
    if len(hits) > 1 and fact_time_key(first["recorded_at"]) == fact_time_key(
        hits[1]["recorded_at"]
    ):
        return None
    fact = facade.retrieve_action_receipt(
        store,
        trusted_scope_id=scope,
        body_id=selector.body_id,
        action_id=first["value"]["action_id"],
        evidence_domain=selector.evidence_domain,
    )
    if fact["status"] != "FOUND" or fact["evidence"] != first["evidence"]:
        return None
    receipt = HistoricalReceipt.from_history(fact)
    return receipt if receipt.capability_id == selector.capability_id else None


def _read_batch(
    store: SeekDBSQLStore, scope: str, locators: list[ReceiptLocator]
) -> list[HistoricalReceipt | None]:
    facade = build_retrieval_facade()
    results: list[HistoricalReceipt | None] = []
    for locator in locators:
        report = facade.retrieve_action_receipt(
            store,
            trusted_scope_id=scope,
            body_id=locator.body_id,
            action_id=locator.action_id,
            evidence_domain=locator.evidence_domain,
        )
        if (
            report["status"] != "FOUND"
            or report["evidence"]["digest_sha256"] != locator.digest_sha256
        ):
            results.append(None)
            continue
        results.append(HistoricalReceipt.from_history(report))
    return results


def main(argv: list[str] | None = None) -> int:
    """Read one batch or identify the installed contract without touching a store."""
    args = sys.argv[1:] if argv is None else argv
    if args == ["--contract-digest"]:
        try:
            print(contract_digest(Path(rosclaw_receipts.__file__).parent))
        except OSError:
            return 2
        return 0
    if args:
        return 2
    scope = os.environ.get("ROSCLAW_MEMORY_SCOPE")
    url = os.environ.get("ROSCLAW_MEMORY_SEEKDB_URL")
    if not scope or not url:
        return 2
    try:
        payload = sys.stdin.buffer.read(1024 * MAX_BATCH + 1)
        if len(payload) > 1024 * MAX_BATCH:
            return 2
        message = ReaderRequest.model_validate_json(payload)
        if message.contract != contract_digest(Path(rosclaw_receipts.__file__).parent):
            return 2
        request = message.request
        store = SeekDBSQLStore(url, pool_size=1, connect_timeout=2, read_timeout=2)
        try:
            if isinstance(request, HistorySelector):
                result = [_latest_receipt(store, scope, request)]
            else:
                result = _read_batch(store, scope, request)
        finally:
            store.disconnect()
        sys.stdout.buffer.write(RESULTS.dump_json(result))
    except Exception:
        # Do not disclose connection or receipt details on the plugin channel.
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
