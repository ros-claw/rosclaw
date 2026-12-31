"""Scoped, read-only routing for exact physical evidence."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Sequence
from concurrent.futures import Future, wait
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore, Thread
from time import monotonic
from typing import TYPE_CHECKING, Any, Protocol

from rosclaw.contracts.common import fact_time_key
from rosclaw.contracts.observation import (
    DIAGNOSTIC_SOURCES,
    observation_age_valid,
    observation_kind,
    valid_replay_source,
)
from rosclaw.contracts.physical_memory import (
    EpisodeSearch as EpisodeSearch,
)
from rosclaw.contracts.physical_memory import (
    PhysicalMemoryQuery as PhysicalMemoryQuery,
)
from rosclaw.contracts.physical_memory import (
    ProcedureSelector as ProcedureSelector,
)
from rosclaw.contracts.physical_memory import (
    RecordingWindow as RecordingWindow,
)
from rosclaw.daemon.receipt_feed import project_legacy_identity, project_receipt
from rosclaw.kernel.contracts import (
    EvidenceDomain,
    dispatch_acceptance,
)
from rosclaw.memory.seekdb_client import validate_physical_fact

from .recorded_observations import RecordingMatches, RecordingStreamsPage, VisualComparison

if TYPE_CHECKING:
    from rosclaw.sandbox.replay_analysis import RecordingBudget
    from rosclaw.simforge.champion_registry import SimulationChampionRegistry

    from .facade import MemoryRetrievalFacade, ReceiptFactReader
    from .powercontext import ArtifactLookup

logger = logging.getLogger(__name__)

# A timed-out reader may still be blocked in its driver. Partition the
# eight slots so optional corroboration cannot starve SQL or live state.
_READ_SLOTS = BoundedSemaphore(4)
_RESERVED_SLOTS = {"body": BoundedSemaphore(2), "powercontext": BoundedSemaphore(2)}
_LIVE_FIELDS = {
    "body_id": str,
    "body_snapshot_hash": str,
    "evidence_domain": str,
    "observation_state": str,
    "age_ms": int,
    "is_stale": bool,
    "binding_current": bool,
    "source": str,
    "daemon_instance_id": str,
}


class PhysicalFactReader(Protocol):
    def read_receipt_facts(self, filters: dict[str, str]) -> list[dict]: ...

    def recent_recordings(
        self, *, scope_id: str, body_id: str, limit: int, domains: tuple[str, ...]
    ) -> list[dict]: ...

    def find_practice_recordings(
        self, *, scope_id: str, body_id: str, practice_id: str, domains: tuple[str, ...]
    ) -> list[dict]: ...

    def read_practice_recording_fact(self, *, scope_id: str, fact_id: str) -> dict | None: ...

    def search_receipt_facts(
        self, filters: dict[str, str], *, not_before: str | None, limit: int, before: str | None = None
    ) -> list[dict]: ...


@dataclass(frozen=True)
class _Read:
    expert: str
    load: Callable[[], dict[str, Any]]


def _bounded_read(read: _Read) -> Future[dict[str, Any]]:
    future: Future[dict[str, Any]] = Future()
    slots = _RESERVED_SLOTS.get(read.expert, _READ_SLOTS)
    if not slots.acquire(blocking=False):
        future.set_result({"status": "READ_CAPACITY_EXHAUSTED"})
        return future

    def run() -> None:
        try:
            result = read.load()
        except Exception as exc:
            # Registration is trusted. Only the error type may cross the data boundary.
            logger.debug("Physical memory read %s failed (%s)", read.expert, type(exc).__name__)
            result = {"status": "SOURCE_UNAVAILABLE"}
        finally:
            slots.release()
        future.set_result(result)

    try:
        Thread(target=run, daemon=True, name=f"physical-memory:{read.expert}").start()
    except RuntimeError:
        slots.release()
        future.set_result({"status": "READ_CAPACITY_EXHAUSTED"})
    return future


def _load_recording(
    store: PhysicalFactReader,
    query: PhysicalMemoryQuery,
    scope: str,
    root: Path | None,
    deadline: float,
) -> dict[str, Any]:
    if not query.recording_domains:
        return {"status": "DOMAIN_NOT_ALLOWED"}
    from rosclaw.sandbox.replay_analysis import RecordingBudget

    budget = RecordingBudget(deadline=deadline)
    if query.recording_search and (ref := query.recording_search.similar_to):
        window = query.recording_window
        assert window is not None
        comparison = VisualComparison(ref)
        seed = query.model_copy(update={
            "recent_recordings": False,
            "recording_id": ref.recording_id,
            "expected_recording_fact_sha256": ref.expected_recording_fact_sha256,
            "practice_id": ref.practice_id,
            "recording_window": window.model_copy(
                update={"start_ns": ref.log_time_ns, "end_ns": ref.log_time_ns}
            ),
        })
        source = _read_exact_recording(store, seed, scope, root, budget, comparison)
        if source["status"] != "FOUND":
            return source
        if comparison.reference is None:
            return {"status": "VISUAL_EMBEDDING_UNVERIFIED"}
        comparison.recording_id = source["evidence"]["evidence_id"]
        comparison.reference_digest = source["evidence"]["digest_sha256"]
        # Even when both are allowed, never compare a fixture with an unlabeled capture.
        query = query.model_copy(update={"allowed_domains": [source["evidence"]["domain"]]})
        result = _recording_candidates(store, query, scope, root, budget, comparison)
        if result["status"] != "FOUND":
            return result
        # The reference may be outside the candidate page. Resolve the
        # original selector again, including ambiguity and domain checks
        # for named batches. The sealed digest binds the already read MCAP.
        if budget.expired():
            return {"status": "TIMEOUT"}
        selector = seed.model_copy(update={"recording_search": None, "recording_window": None})
        current = _read_exact_recording(store, selector, scope, root, budget, comparison)
        if current["status"] != "FOUND":
            return current
        if current["evidence"] != source["evidence"]:
            return {"status": "FACT_IDENTITY_CONFLICT"}
        return result
    return _recording_candidates(store, query, scope, root, budget, None)


def _recording_candidates(
    store: PhysicalFactReader,
    query: PhysicalMemoryQuery,
    scope: str,
    root: Path | None,
    budget: RecordingBudget,
    comparison: VisualComparison | None,
) -> dict[str, Any]:
    if not query.recent_recordings:
        return _read_exact_recording(store, query, scope, root, budget, comparison)

    # Search a bounded candidate set before applying the result limit.
    limit = 20 if query.recording_search else min(query.top_k, 20)
    rows = store.recent_recordings(
        scope_id=scope, body_id=query.body_id, limit=limit + 1, domains=query.recording_domains
    )
    if len(rows) > limit + 1:
        # A reader that ignores the bounded page could hide a conflicting identity.
        return {"status": "CANDIDATE_WINDOW_LIMIT"}
    matches = []
    omission = "CANDIDATE_WINDOW_LIMIT" if len(rows) > limit else None
    # Check the bounded page, including the lookahead, before spending
    # any decode budget. A repeated row cannot count as another capture.
    distinct: dict[str, dict[str, Any]] = {}
    for row in rows:
        if budget.expired():
            return {"status": "TIMEOUT"}
        # Readers may reuse mutable asset metadata while other windows decode.
        row = deepcopy(row)
        if issue := _recording_issue(row, query, scope, comparison):
            return {"status": issue}
        first = distinct.setdefault(row["id"], row)
        if first["content_hash"] != row["content_hash"]:
            return {"status": "FACT_IDENTITY_CONFLICT"}
    for row in list(distinct.values())[:limit]:
        if budget.expired():
            return {"status": "TIMEOUT"}
        match = _recording_match(row, query, root, budget, comparison)
        status = match["status"]
        if status in {
            "RECORDED_OBSERVATIONS_MISSING",
            "RECORDED_OBSERVATION_MATCH_MISSING",
            "RECORDING_MODALITY_MATCH_MISSING",
        }:
            continue
        if status == "RECORDING_SIZE_LIMIT":
            omission = status
            break
        if status in {
            "VISUAL_PROPOSAL_UNVERIFIED", "VISUAL_EMBEDDING_UNVERIFIED", "RGBD_DEPTH_UNVERIFIED"
        }:
            omission = status
            continue
        if status != "FOUND":
            return match
        omission = match.get("omission", omission)
        matches.append(match)
    if query.recording_search:
        matches.sort(key=lambda m: RecordingMatches.rank(m["value"]["window"]["matches"][0]))
    missing = "RECORDING_MODALITY_MATCH_MISSING" if rows else "FACT_NOT_FOUND"
    return {
        "status": "FOUND" if matches else (omission or missing),
        "matches": matches,
        "omission": omission,
    }


def _read_exact_recording(
    store: PhysicalFactReader,
    query: PhysicalMemoryQuery,
    scope: str,
    root: Path | None,
    budget: RecordingBudget,
    comparison: VisualComparison | None,
) -> dict[str, Any]:
    try:
        if query.practice_id:
            rows = store.find_practice_recordings(
                scope_id=scope, body_id=query.body_id, practice_id=query.practice_id,
                domains=query.recording_domains,
            )
            if any(row.get("practice_id") != query.practice_id for row in rows):
                return {"status": "FACT_SCOPE_MISMATCH"}
            if len(rows) > 1:
                return {"status": "RECORDING_AMBIGUOUS"}
            fact = rows[0] if rows else None
        else:
            assert query.recording_id is not None
            fact = store.read_practice_recording_fact(scope_id=scope, fact_id=query.recording_id)
    except ValueError:
        return {"status": "FACT_INTEGRITY_ERROR"}
    if fact is None:
        return {"status": "FACT_NOT_FOUND"}
    fact = deepcopy(fact)
    if query.recording_id and fact.get("id") != query.recording_id:
        return {"status": "FACT_SCOPE_MISMATCH"}
    if issue := _recording_issue(fact, query, scope, comparison):
        return {"status": issue}
    return _recording_match(fact, query, root, budget, comparison)


def _recording_issue(
    fact: dict[str, Any],
    query: PhysicalMemoryQuery,
    scope: str,
    comparison: VisualComparison | None,
) -> str | None:
    if (
        fact.get("scope_id") != scope or fact.get("body_id") != query.body_id
        or fact.get("evidence_domain") not in query.recording_domains
    ):
        return "FACT_SCOPE_MISMATCH"
    try:
        validate_physical_fact("practice_recording_facts", fact)
    except ValueError:
        return "FACT_INTEGRITY_ERROR"
    if (
        comparison is not None
        and comparison.reference_digest is not None
        and comparison.recording_id == fact["id"]
        and comparison.reference_digest != fact["content_hash"]
    ):
        return "FACT_IDENTITY_CONFLICT"
    return None


def _recording_match(
    fact: dict[str, Any],
    query: PhysicalMemoryQuery,
    root: Path | None,
    budget: RecordingBudget,
    comparison: VisualComparison | None,
) -> dict[str, Any]:
    digest = fact["content_hash"]
    expected = query.expected_recording_fact_sha256
    if expected is not None and expected != digest:
        return {"status": "FACT_DIGEST_MISMATCH"}
    asset = fact["asset"]
    result: dict[str, Any] = {
        "status": "FOUND",
        "recorded_at": fact.get("recorded_at"),
        "evidence": {
            "scope_id": fact["scope_id"],
            "evidence_id": fact["id"],
            "revision": digest,
            "domain": fact["evidence_domain"],
            "digest_sha256": digest,
            "ref": f"seekdb:practice-recording:{fact['id']}",
        },
        "value": {
            "body_id": query.body_id,
            "practice_id": fact["practice_id"],
            "episode_id": fact["episode_id"],
            "asset": {k: asset[k] for k in ("sha256", "media_type", "size_bytes")},
        },
    }
    if query.recording_window or query.recording_streams or query.recording_search:
        window = _load_window(query, fact, root, budget, comparison)
        if window["status"] != "FOUND":
            return window
        if query.recording_streams is None:
            result["value"]["window"] = window["value"]
            if window["value"].get("unverified_observations"):
                result["omission"] = window["value"]["omission"]
        else:
            page = window["value"]
            result["value"]["recording_streams"] = page
            if page["streams_truncated"] or page["incomplete_observations"]:
                result["omission"] = "INCOMPLETE_RECORDING_CONTEXTS"
            elif page["earlier_end_ns"] is not None:
                result["omission"] = "EARLIER_RECORDING_PAGE"
    return result


def _load_window(
    query: PhysicalMemoryQuery,
    fact: dict[str, Any],
    root: Path | None,
    budget: RecordingBudget,
    comparison: VisualComparison | None,
) -> dict[str, Any]:
    from rosclaw.sandbox.replay_analysis import check_recording
    from rosclaw.storage.practice_recording_facts import read_verified_recording
    from rosclaw.storage.recording_index import discovery_window

    if root is None:
        return {"status": "RECORDINGS_ROOT_NOT_CONFIGURED"}
    window = query.recording_window
    raw_time = query.recording_search.log_time_ns if query.recording_search else None
    page = None
    if budget.expired():
        return {"status": "TIMEOUT"}
    if "chunks_v1" not in fact["asset"] and fact["asset"]["size_bytes"] > budget.remaining:
        return {"status": "RECORDING_SIZE_LIMIT"}
    try:
        if raw_time is not None:
            start = end = raw_time
        elif window is None:
            assert query.recording_streams is not None
            until = query.recording_streams.end_ns
            end = 2**64 - 1 if until is None else until
            start, earlier = discovery_window(fact["asset"], end, budget.remaining)
            page = RecordingStreamsPage(earlier)
        else:
            start, end = window.start_ns, window.end_ns
        content = read_verified_recording(
            root, fact, byte_limit=budget.remaining, window=(start, end)
        )
    except OverflowError:
        return {"status": "RECORDING_SIZE_LIMIT"}
    except (OSError, ValueError, KeyError):
        return {"status": "RECORDING_INTEGRITY_ERROR"}
    details = {
        "robot_id": fact.get("robot_id"),
        "practice_id": fact["practice_id"],
        "start_ns": start,
        "end_ns": end,
    }
    if window is not None:
        details["match"] = {
            **window.model_dump(exclude={"start_ns", "end_ns"}, exclude_none=True),
            "body_id": fact["body_id"],
        }
    matches = None
    if query.recording_search is not None:
        matches = RecordingMatches(
            query.recording_search, fact["asset"]["sha256"], query.top_k, comparison
        )
    checked = check_recording(
        content,
        details,
        fact["content_hash"],
        scoped_body_id=query.body_id,
        scoped_domain=fact["evidence_domain"],
        budget=budget,
        on_match=page.add if page else matches.add if matches else None,
    )
    if page and (checked.verdict == "PASS" or (
        page.earlier_end_ns is not None and checked.reason == "RECORDED_OBSERVATIONS_MISSING"
    )):
        return {"status": "FOUND", "value": page.summary()}
    if checked.verdict != "PASS":
        return {"status": checked.reason}
    value = (
        {"raw_pixels_only": True, "time_basis": "MCAP_LOG_TIME"}
        if raw_time is not None
        else {**checked.details, "selector": details["match"], "time_basis": "MCAP_LOG_TIME"}
    )
    if matches is not None:
        if not matches.count:
            return {"status": matches.missing}
        if matches.query.event_id is not None and matches.count != 1:
            return {"status": "RECORDING_EVENT_AMBIGUOUS"}
        value.update(matches.summary())
        if matches.unverified:
            value["unverified_observations"] = matches.unverified
            value["omission"] = matches.missing
    return {"status": "FOUND", "value": value}


def comparable_observation(value: dict[str, Any]) -> bool:
    """A matching snapshot alone says nothing about the current sample."""
    source = value.get("source")
    domain = value.get("evidence_domain")
    if (
        value.get("binding_current") is not True
        or value.get("observation_comparable", True) is not True
        or not observation_age_valid(value.get("is_stale"), value.get("age_ms"))
        or value["is_stale"]
        or not isinstance(source, str)
        or not domain
        or domain == "UNKNOWN"
    ):
        return False
    if domain == "REPLAY":
        return value.get("observation_state") == "replay" and valid_replay_source(source)
    kind = observation_kind(source)
    if value.get("observation_state") != "live" or source in DIAGNOSTIC_SOURCES:
        return False
    return kind == "unverified" or (kind == "synthetic" and domain == "FIXTURE")


def body_in_scope(value: dict[str, Any], trusted_scope_id: str) -> bool:
    """Local providers may already be scoped. An explicit scope must always agree."""
    return "scope_id" not in value or value["scope_id"] == trusted_scope_id


def project_current_body(
    value: dict[str, Any],
    *,
    body_id: str,
    trusted_scope_id: str,
    allowed_domains: Sequence[str],
) -> dict[str, Any]:
    """Expose only the requested body's public scalar fields on either read path."""
    if not isinstance(value, dict) or not value.get("body_id"):
        return {"status": "CURRENT_BODY_UNAVAILABLE"}
    if value["body_id"] != body_id or not body_in_scope(value, trusted_scope_id):
        return {"status": "CURRENT_BODY_SCOPE_MISMATCH"}
    domain = value.get("evidence_domain")
    if domain not in (None, "UNKNOWN") and domain not in allowed_domains:
        return {"status": "CURRENT_BODY_DOMAIN_NOT_ALLOWED"}
    body: dict[str, Any] = {}
    valid = value.get("observation_comparable", True) is True
    for key, expected in _LIVE_FIELDS.items():
        if key not in value:
            continue
        field = value[key]
        if field is None or type(field) is expected or (expected is str and isinstance(field, str)):
            body[key] = field
        else:
            valid = False
    body["observation_comparable"] = valid and comparable_observation(body)
    return {"status": "FOUND", "value": body}


def _load_current_body(
    query: PhysicalMemoryQuery,
    trusted_scope_id: str,
    current_body: Callable[[], dict[str, Any]] | None,
) -> dict[str, Any]:
    return project_current_body(
        current_body() if current_body is not None else {},
        body_id=query.body_id,
        trusted_scope_id=trusted_scope_id,
        allowed_domains=query.allowed_domains,
    )


def receipt_match(
    row: dict[str, Any], *, summary: bool = False, max_bytes: int | None = None
) -> dict[str, Any]:
    """Validate the sealed row before reducing its fields or deriving a readback request."""
    try:
        validate_physical_fact("daemon_receipt_facts", row)
        receipt = row["receipt"]
        # Older offline imports may contain an entire private ledger receipt.
        if "schema_version" in receipt:
            receipt = project_receipt(receipt, row["action_id"])
        else:
            if max_bytes is not None and _size(receipt) > max_bytes:
                return {"status": "CONTEXT_BUDGET_INSUFFICIENT"}
            receipt = project_legacy_identity(receipt)
    except (KeyError, ValueError, TypeError):
        return {"status": "FACT_INTEGRITY_ERROR"}

    return {
        "status": "FOUND",
        "receipt_kind": "EPISODE_SUMMARY" if summary else "HISTORICAL_FACT",
        "dispatch_acceptance": dispatch_acceptance(receipt),
        "get_execution_receipt": {
            "run_reference": row["action_id"],
            "expected_fact_sha256": row["content_hash"],
        },
        "evidence": {
            "scope_id": row["scope_id"],
            "evidence_id": row["id"],
            "revision": str(row["source_sequence"]),
            "domain": row["evidence_domain"],
            "digest_sha256": row["content_hash"],
            "ref": f"seekdb:daemon-receipt:{row['id']}",
        },
        "recorded_at": row["recorded_at"],
        "value": {
            key: receipt.get(key)
            for key in ("action_id", "body_id", "body_snapshot_hash", "capability_id",
                        "evidence_domain", "final_state", "fault_code")
        } if summary else receipt,
    }


def _read_receipt(
    facade: MemoryRetrievalFacade, store: ReceiptFactReader, query: PhysicalMemoryQuery, scope: str,
    action_id: str,
) -> dict[str, Any]:
    domain = next(domain for domain in query.allowed_domains if domain != "UNKNOWN")
    return facade.retrieve_action_receipt(
        store,
        trusted_scope_id=scope,
        body_id=query.body_id,
        action_id=action_id,
        evidence_domain=EvidenceDomain(domain),
        expected_fact_sha256=query.expected_fact_sha256,
        max_bytes=query.max_bytes,
    )


def _search_episodes(store: PhysicalFactReader, query: PhysicalMemoryQuery, scope: str) -> dict[str, Any]:
    search = query.episode_search
    assert search is not None
    domain = next(domain for domain in query.allowed_domains if domain != "UNKNOWN")
    filters = {"scope_id": scope, "body_id": query.body_id, "evidence_domain": domain}
    selectors = {
        key: value
        for key, value in (
            ("capability_id", search.capability_id),
            ("final_state", search.final_state),
            ("fault_code", search.fault_code),
        )
        if value is not None
    }
    start = fact_time_key(search.not_before) if search.not_before else None
    end = fact_time_key(search.before) if search.before else None
    candidates = store.search_receipt_facts(
        {**filters, **selectors},
        not_before=search.not_before,
        before=search.before,
        limit=search.candidate_limit,
    )
    # A reader that ignored LIMIT may hide a conflicting version beyond the cut.
    # Refuse the page without scanning unbounded data or returning a partial winner.
    if len(candidates) > search.candidate_limit:
        return {"status": "CANDIDATE_WINDOW_LIMIT"}
    if any(row.get(key) != value for row in candidates for key, value in filters.items()):
        return {"status": "FACT_SCOPE_MISMATCH"}
    matches = []
    seen: dict[str, str] = {}
    for row in candidates:
        match = receipt_match(row, summary=True)
        if match["status"] != "FOUND":
            return match
        # A paginated reader can repeat a boundary row. Conflicting sealed
        # versions of one identity must never win by arrival order.
        identity, digest = row["id"], row["content_hash"]
        if identity in seen:
            if seen[identity] != digest:
                return {"status": "FACT_IDENTITY_CONFLICT"}
            continue
        seen[identity] = digest
        receipt = match["value"]
        if any(receipt.get(key) != value for key, value in selectors.items()):
            continue
        recorded = fact_time_key(match["recorded_at"])
        if (start is not None and recorded < start) or (end is not None and recorded >= end):
            continue
        matches.append({**filters, **match})
    # Preserve the SQL order even when reading through an external fact reader.
    # UTC timestamps can use different offsets or omit trailing fractions.
    matches.sort(key=lambda match: match["evidence"]["evidence_id"])
    matches.sort(key=lambda match: fact_time_key(match["recorded_at"]), reverse=True)
    return {
        "status": "FOUND" if matches else "FACT_NOT_FOUND",
        "matches": matches,
        "candidate_window_full": len(candidates) >= search.candidate_limit,
    }


def _read_procedure(
    facade: MemoryRetrievalFacade,
    registry_factory: Callable[[], SimulationChampionRegistry | None] | None,
    query: PhysicalMemoryQuery,
    scope: str,
) -> dict[str, Any]:
    selector = query.procedure
    assert selector is not None
    try:
        registry = registry_factory() if registry_factory is not None else None
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        return {"status": "RELEASE_UNAVAILABLE"}
    if registry is None:
        return {"status": "RELEASE_CONNECTION_NOT_CONFIGURED"}
    release = facade.retrieve_active_procedure(
        registry,
        trusted_scope_id=scope,
        body_id=query.body_id,
        skill_id=selector.skill_id,
        body_snapshot_hash=selector.body_snapshot_hash,
        evidence_domain=EvidenceDomain.SIMULATION,
    )
    if release["status"] != "FOUND":
        return {"status": release["status"]}
    return {
        "status": "FOUND",
        "evidence": release["evidence"],
        "value": release["release"],
    }


def retrieve_physical(
    facade: MemoryRetrievalFacade,
    query: PhysicalMemoryQuery,
    *,
    trusted_scope_id: str,
    store: PhysicalFactReader | None = None,
    current_body: Callable[[], dict[str, Any]] | None = None,
    recordings_root: Path | None = None,
    procedure_registry: Callable[[], SimulationChampionRegistry | None] | None = None,
    artifact_lookup: ArtifactLookup | None = None,
) -> dict[str, Any]:
    if not re.fullmatch(r"\S{1,160}", trusted_scope_id):
        raise ValueError("a bounded trusted scope is required")
    deadline = monotonic() + query.timeout_ms / 1000
    reads: list[_Read] = []
    unavailable = {"status": "HISTORY_CONNECTION_NOT_CONFIGURED"}
    action_id = query.action_id
    if action_id is not None:
        reads.append(
            _Read(
                "task-episodic",
                lambda: (
                    _read_receipt(facade, store, query, trusted_scope_id, action_id)
                    if store is not None
                    else unavailable
                ),
            )
        )
    elif query.episode_search is not None:
        reads.append(_Read(
            "task-episodic",
            lambda: _search_episodes(store, query, trusted_scope_id) if store is not None else unavailable,
        ))
    if query.compare_current_body:
        reads.append(
            _Read("body", lambda: _load_current_body(query, trusted_scope_id, current_body))
        )
    if query.recent_recordings or query.recording_id or query.practice_id:
        reads.append(
            _Read(
                query.recording_search.modality
                if query.recording_search is not None
                else "recording",
                lambda: (
                    _load_recording(store, query, trusted_scope_id, recordings_root, deadline)
                    if store is not None
                    else unavailable
                ),
            )
        )
    if query.procedure is not None:
        reads.append(
            _Read(
                "procedural",
                lambda: _read_procedure(facade, procedure_registry, query, trusted_scope_id),
            )
        )

    def exact_fact(selected_id: str) -> dict[str, Any]:
        assert store is not None
        return _read_receipt(facade, store, query, trusted_scope_id, selected_id)

    return run_physical_reads(
        facade, query, trusted_scope_id, reads, deadline,
        exact_fact=exact_fact, artifact_lookup=artifact_lookup,
    )


def run_physical_reads(
    facade: MemoryRetrievalFacade,
    query: PhysicalMemoryQuery,
    trusted_scope_id: str,
    reads: list[_Read],
    deadline: float,
    *,
    archive_sha256: str | None = None,
    exact_fact: Callable[[str], dict[str, Any]] | None = None,
    artifact_lookup: ArtifactLookup | None = None,
) -> dict[str, Any]:
    """One budget and evidence policy for live and explicitly archived reads."""
    selected = reads[: query.max_experts]
    omissions = {read.expert: "EXPERT_BUDGET" for read in reads[query.max_experts :]}
    futures = {read.expert: _bounded_read(read) for read in selected if monotonic() < deadline}
    finished, _ = wait(futures.values(), timeout=max(0.0, deadline - monotonic()))
    results: dict[str, dict[str, Any]] = {
        read.expert: futures[read.expert].result()
        if futures.get(read.expert) in finished
        else {"status": "TIMEOUT"}
        for read in selected
    }
    statuses = {expert: data["status"] for expert, data in results.items()}
    omissions.update({key: status for key, status in statuses.items() if status != "FOUND"})
    report: dict[str, Any] = {
        "schema_version": "rosclaw.physical-memory-result.v1",
        "scope_id": trusted_scope_id,
        "body_id": query.body_id,
        "purpose": query.purpose,
        "status": "PARTIAL" if omissions else "FOUND",
        "authorization_granted": False,
        "selected_experts": list(results),
        "expert_status": statuses,
        "current_body": results.get("body", {}).get("value"),
        "hits": [],
        "omissions": omissions,
    }
    body_field = "current_body"
    if archive_sha256 is not None:
        body_field = "snapshot_body"
        report["schema_version"] = "rosclaw.physical-archive-result.v1"
        report["archive_sha256"] = archive_sha256
        report[body_field], report["current_body"] = report["current_body"], None
    if _size(report) > query.max_bytes and report[body_field] is not None:
        report[body_field] = None
        omissions["body"] = "CONTEXT_BUDGET_INSUFFICIENT"
    for expert, result in results.items():
        if result.get("omission"):
            omissions[expert] = result["omission"]
        if expert == "body" or result["status"] != "FOUND":
            if result.get("candidate_window_full"):
                omissions[expert] = "CANDIDATE_WINDOW_LIMIT"
            continue
        if result.get("candidate_window_full"):
            omissions[expert] = "CANDIDATE_WINDOW_LIMIT"
        for match in result.get("matches", [result]):
            hit = {
                "experts": [expert],
                "evidence": match["evidence"],
                "historical": True,
                "usable_for_real_execution": False,
                "recorded_at": match.get("recorded_at"),
                "value": match["value"],
            }
            if expert == "task-episodic":
                if archive_sha256 is None:
                    for key in ("receipt_kind", "dispatch_acceptance", "get_execution_receipt"):
                        hit[key] = match[key]
                if report[body_field] is not None:
                    hit["experts"].append("body")
                    body = report[body_field]
                    hit["compatibility"] = facade.body_history_compatibility(match, body)
                    if archive_sha256 is not None:
                        hit["snapshot_compatibility"] = (
                            facade.body_snapshot_compatibility(match, body)
                            if body.get("observation_state") in ("live", "replay")
                            else "CURRENT_OBSERVATION_UNAVAILABLE"
                        )
            if len(report["hits"]) >= query.top_k:
                omissions.setdefault(expert, "TOP_K_BUDGET")
                break
            report["hits"].append(hit)
            if _size(report) > query.max_bytes:
                omissions.setdefault(expert, "CONTEXT_BUDGET_INSUFFICIENT")
                search = query.recording_search
                if (
                    search is None
                    or expert != search.modality
                    or not _fit_ranked_window(report, hit, query.max_bytes)
                ):
                    report["hits"].pop()
                # A shorter, lower-ranked recording or episode must not take its place.
                break
    if query.include_powercontext:
        assert exact_fact is not None and archive_sha256 is None
        lookup = (lambda _: results["task-episodic"]) if query.action_id is not None else exact_fact
        _link_artifact(report, query, lookup, artifact_lookup, deadline)
        if query.include_powercontext == "required":
            # Check after linking and byte budgeting. A valid SQL fact alone
            # cannot answer a question that requires the original Source.
            report["hits"] = [hit for hit in report["hits"] if "powercontext" in hit]
    if report["hits"] or report[body_field] is not None:
        report["status"] = "PARTIAL" if omissions else "FOUND"
    else:
        report["status"] = "ABSTAIN"
    return fit_physical_report(report, query.max_bytes)


def _fit_ranked_window(report: dict[str, Any], hit: dict[str, Any], limit: int) -> bool:
    """Keep the longest ranked prefix that fits, with its full context and provenance."""
    window = hit["value"].get("window")
    if not window or not window.get("matches"):
        return False
    matches = window["matches"]
    # Only shrink the response, never the evidence returned by the reader.
    reduced = {**window, "matches": [], "matches_truncated": True}
    hit["value"] = {**hit["value"], "window": reduced}
    report["status"] = "PARTIAL"
    remaining = limit - _size(report)
    for sample in matches:
        # _size uses JSON's default comma + space separator.
        remaining -= _size(sample) + (2 if reduced["matches"] else 0)
        if remaining < 0:
            break
        reduced["matches"].append(sample)
    return bool(reduced["matches"])


def fit_physical_report(report: dict[str, Any], limit: int) -> dict[str, Any]:
    """Preserve evidence and explicit omissions before redundant routing summaries."""
    if _size(report) <= limit:
        return report
    compact = report.copy()
    for field in ("selected_experts", "expert_status"):
        compact.pop(field, None)
        if _size(compact) <= limit:
            return compact
    failure = {
        "schema_version": report["schema_version"],
        "status": "CONTEXT_BUDGET_INSUFFICIENT",
        "authorization_granted": False,
        "usable_for_real_execution": False,
    }
    # Two valid multi-byte identifiers can exceed the entire budget.
    if "scope_id" in report and "body_id" in report:
        scoped = {**failure, "scope_id": report["scope_id"], "body_id": report["body_id"]}
        if _size(scoped) <= limit:
            return scoped
    return failure


def _link_artifact(
    report: dict[str, Any],
    query: PhysicalMemoryQuery,
    exact_fact: Callable[[str], dict[str, Any]],
    lookup: ArtifactLookup | None,
    deadline: float,
) -> None:
    """Only spend spare read and context budgets on corroborating a returned SQL hit."""
    from .powercontext import verified_link

    expert = "powercontext"
    omissions = report["omissions"]
    if len(report["selected_experts"]) >= query.max_experts:
        omissions[expert] = "EXPERT_BUDGET"
        return
    hit = next((h for h in report["hits"] if "task-episodic" in h["experts"]), None)
    report["selected_experts"].append(expert)
    if hit is None:
        result = {"status": "VERIFIED_FACT_REQUIRED"}
    elif lookup is None:
        result = {"status": "POWERCONTEXT_NOT_CONFIGURED"}
    elif _size(report) + 128 > query.max_bytes:
        # Two SHA-256 identifiers alone need 128 bytes.
        result = {"status": "CONTEXT_BUDGET_INSUFFICIENT"}
    elif monotonic() >= deadline:
        result = {"status": "TIMEOUT"}
    else:
        # Check exactly one returned episode, never the first SQL candidate
        # or an item removed by a filter, top_k or the response byte limit.
        def verify() -> dict[str, Any]:
            assert hit is not None and lookup is not None
            fact = exact_fact(hit["value"]["action_id"])
            if fact.get("status") != "FOUND" or fact["evidence"] != hit["evidence"]:
                return {"status": "VERIFIED_FACT_REQUIRED"}
            if monotonic() >= deadline:
                return {"status": "TIMEOUT"}
            return verified_link(
                fact, lookup, deadline, require_source=query.include_powercontext == "required"
            )

        future = _bounded_read(_Read(expert, verify))
        try:
            result = future.result(timeout=max(0.0, deadline - monotonic()))
        except TimeoutError:
            result = {"status": "TIMEOUT"}
    report["expert_status"][expert] = result["status"]
    if result["status"] != "FOUND":
        omissions[expert] = result["status"]
    else:
        assert hit is not None
        hit["experts"].append(expert)
        hit[expert] = result["link"]
        if _size(report) > query.max_bytes:
            hit["experts"].remove(expert)
            del hit[expert]
            omissions[expert] = "CONTEXT_BUDGET_INSUFFICIENT"


def _size(value: dict[str, Any]) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))
