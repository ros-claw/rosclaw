"""Versioned native retriever — queries the ACTIVE physical collection (v4 §3.5).

Pipeline::

    Query Normalization
    → Exact Entity Extraction
    → Hard Metadata Filter
    → Query Embedding (or BM25-only when provider is None)
    → ACTIVE Collection Hybrid
    → Exact Entity Validation
    → Optional Reranker
    → ACTIVE and source revalidation
    → Candidates

Cross-body behavior is purpose-driven (v4 §3.2/§7.4): when the query names
exactly one hand and the body-constrained query starves, ``HUMAN_SEARCH`` /
``AUTO_HYPOTHESIS`` may retry unfiltered with the cross-body rows annotated,
``MEMORY_CONTEXT`` demotes them, and ``KNOW_REASONING`` / ``HOW_INTERVENTION``
never retry — an automatic intervention path must not borrow another body's
experience.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable
from typing import Any

from rosclaw.embedding.protocol import EmbeddingProvider
from rosclaw.memory.models import MemoryItem
from rosclaw.memory.repository import CandidateSnapshot
from rosclaw.memory.retrieval import MemoryQuery, QueryTerms

from .active_resolver import (
    ActiveCollectionResolver,
    ActiveIndexDescriptor,
)
from .result import (
    CROSS_BODY_ANNOTATE,
    PurposePolicy,
    RetrievalCandidate,
    RetrievalPurpose,
)

logger = logging.getLogger("rosclaw.memory.v2.runtime_retrieval.native_retriever")

SCORE_SEMANTICS_HYBRID = (
    "native RRF over BM25 + manual-embedding KNN legs (rank_constant=60), "
    "physical entity, evidence, recency and term overlap applied post-fusion; ranks, not similarities"
)
SCORE_SEMANTICS_BM25 = (
    "native BM25 + metadata, evidence, recency and term overlap (embedding provider unavailable); ranks, not similarities"
)


INTERVENTION_WINDOW_MIN = 50
INTERVENTION_ACTIONABILITY_BOOST = 3.0


def ranked_candidates(
    items: Iterable[MemoryItem], query: MemoryQuery, terms: QueryTerms, policy: PurposePolicy,
    *, semantics: str, descriptor: ActiveIndexDescriptor | None = None,
    rerank: bool = False,
) -> list[RetrievalCandidate]:
    """Rank eligible records from either store, preserving unknown attributions."""
    intervention = policy.purpose is RetrievalPurpose.HOW_INTERVENTION
    if policy.requires_failure_evidence(query.outcome):
        scoped = query if intervention and query.intervention_scope else None
        items = (item for item in items if terms.supports_intervention(item, query=scoped))
    ranked = terms.rank(
        items, query, recovery_boost=INTERVENTION_ACTIONABILITY_BOOST if intervention else 1.0,
        # BM25 already used corpus statistics. Its shortlist is a biased sample.
        preselected=descriptor is not None,
    )
    joints = terms.exact.get("joints") or []
    failures = terms.exact.get("failure_types") or []
    wanted = (terms.wanted_body, joints[0] if len(joints) == 1 else None,
              failures[0] if len(failures) == 1 else None)
    candidates: list[RetrievalCandidate] = []
    for _, _, item in ranked:
        actual = (item.body_id, item.joint_name, item.failure_type)
        matches = [
            None if expected is None or value is None else value == expected
            for expected, value in zip(wanted, actual, strict=True)
        ]
        cross_body = matches[0] is False
        if cross_body and not policy.cross_body_allowed:
            continue
        candidates.append(RetrievalCandidate(
            memory_id=item.memory_id,
            memory_type=item.memory_type,
            vector_rank=None,
            bm25_rank=None,
            fusion_rank=len(candidates) + 1,
            rerank_score=None,
            exact_entity_match=any(wanted) and all(
                match is True for key, match in zip(wanted, matches, strict=True) if key
            ),
            body_match=matches[0],
            joint_match=matches[1],
            failure_type_match=matches[2],
            physical_collection=descriptor.physical_collection if descriptor else None,
            embedding_profile_id=descriptor.embedding_profile_id if descriptor else None,
            score_semantics=semantics,
            cross_body_reference=cross_body and policy.cross_body == CROSS_BODY_ANNOTATE,
            item=item,
        ))
        if not rerank and len(candidates) >= query.limit:
            break
    return candidates


def validated_candidates(
    candidates: list[RetrievalCandidate], query: MemoryQuery,
    snapshot: CandidateSnapshot, read: Callable[[list[str]], dict[str, dict[str, Any]]],
) -> list[RetrievalCandidate]:
    """Do not return an old score for a changed, withdrawn or expired record."""
    if not candidates:
        return []
    current = snapshot.unchanged(read([c.memory_id for c in candidates]))
    eligible = [
        c for c in candidates
        if c.memory_id in current and c.item is not None and query.accepts(c.item)
    ]
    for rank, candidate in enumerate(eligible, start=1):
        candidate.fusion_rank = rank
    return eligible


class CandidateValidationError(RuntimeError):
    """A selected candidate could not be verified. Do not widen the search."""


class VersionedNativeRetriever:
    """Hybrid retrieval against one ACTIVE physical collection."""

    def __init__(
        self, store: Any, *, reranker: Any | None = None,
        read_source: Callable[[list[str]], dict[str, dict[str, Any]]] | None = None,
    ) -> None:
        self._read_source = read_source
        self._store = store
        self._reranker = reranker

    def retrieve(
        self,
        query: MemoryQuery,
        descriptor: ActiveIndexDescriptor,
        provider: EmbeddingProvider | None,
        *,
        policy: PurposePolicy,
        terms: QueryTerms,
    ) -> tuple[list[RetrievalCandidate], dict[str, Any]]:
        """Returns ``(candidates, notes)``; notes disclose mode/cross-body/reranker."""
        text = query.text or ""
        filters = {"status": "active", **query.filters()}
        # Exclude irrelevant observations before either BM25 or KNN consumes
        # its window. The source and final read still enforce all constraints.
        if kinds := list(dict.fromkeys(query.memory_types)):
            filters["memory_type"] = kinds[0] if len(kinds) == 1 else {"$in": kinds}
        if query.time_range is not None:
            start, end = query.time_range
            filters["event_time"] = {"$gte": start, "$lte": end}
        if query.minimum_confidence > 0:
            filters["confidence"] = {"$gte": query.minimum_confidence, "$lte": 1}
        limit = max(1, query.limit)
        # The intervention path scans a wider pool so recovery-bearing
        # memories reach the actionability re-ranking below even when the
        # corpus holds many near-duplicate failure records.
        window = (
            max(INTERVENTION_WINDOW_MIN, limit * 10)
            if policy.purpose is RetrievalPurpose.HOW_INTERVENTION
            else max(20, limit * 4)
        )

        notes: dict[str, Any] = {
            "vector": provider is not None,
            "cross_body_retry": "not_needed",
            "reranker_applied": False,
            "candidate_window": window,
        }
        if policy.purpose is RetrievalPurpose.HOW_INTERVENTION:
            notes["intervention_actionability_boost"] = (
                f"recovery_hint x{INTERVENTION_ACTIONABILITY_BOOST}"
            )

        constrained = terms.wanted_body is not None and "body_id" not in filters
        if constrained:
            filters["body_id"] = terms.wanted_body

        # Retry only changes metadata constraints, never the query embedding.
        vector = provider.encode_queries([text])[0] if provider is not None else None
        # A local-language report and a canonical event can share no BM25
        # tokens. Exact aliases and scoped symptom hints only expand BM25.
        # Keep the original text for embedding, rechecks and reranking.
        lexical = text
        review = terms.review_fault(query) if policy.purpose is RetrievalPurpose.HOW_INTERVENTION else None
        if (
            policy.requires_failure_evidence(query.outcome)
            and (terms.exact.get("failure_types") or review)
            and not terms.denied
            and all(len(values) == 1 for values in terms.exact.values())
        ):
            present = set(text.lower().split())
            if review:
                lexical += " " + review
            for key in ("joints", "gestures", "failure_types"):
                if (names := terms.exact.get(key)) and names[0] not in present:
                    lexical += " " + names[0]
        rows = self._search(descriptor.physical_collection, lexical, filters, window, vector)

        if constrained and not rows:
            if not policy.cross_body_allowed:
                notes["cross_body_retry"] = "disabled_for_purpose"
            else:
                unfiltered = dict(filters)
                unfiltered.pop("body_id", None)
                rows = self._search(
                    descriptor.physical_collection, lexical, unfiltered, window, vector
                )
                notes["cross_body_retry"] = policy.cross_body  # annotate | demote

        # Rehydrate the current source before using any indexed content or scope.
        if rows and self._read_source is not None:
            ids = list(dict.fromkeys(str(row["id"]) for row in rows))
            current = self._current_records(descriptor, ids)
            rows = [current[key] for key in ids if key in current and current[key].get("id") == key]
            if len(rows) != len(ids):
                notes["invalidated"] = True
        rerank = self._reranker is not None and bool(text.strip())
        try:
            snapshot = CandidateSnapshot(rows, query)
        except (KeyError, ValueError, TypeError) as exc:
            raise CandidateValidationError("candidate_recheck_failed") from exc
        items = snapshot.items
        if len(items) != len(rows):
            notes["invalidated"] = True
        candidates = ranked_candidates(
            items, query, terms, policy,
            semantics=SCORE_SEMANTICS_HYBRID if vector is not None else SCORE_SEMANTICS_BM25,
            descriptor=descriptor, rerank=rerank,
        )
        if not candidates:
            if items and policy.requires_failure_evidence(query.outcome):
                notes["rejected"] = True
            return [], notes
        if self._reranker is not None and rerank:
            try:
                documents = [c.item.document if c.item else "" for c in candidates]
                scores = [float(score) for score in self._reranker.score(text, documents)]
                if len(scores) != len(candidates) or not all(map(math.isfinite, scores)):
                    raise ValueError("reranker must return one finite score per candidate")
                for candidate, score in zip(candidates, scores, strict=True):
                    candidate.rerank_score = score
                candidates.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
                notes["reranker_applied"] = True
            except Exception as exc:  # noqa: BLE001
                # The reranker is an optional re-ordering layer; a failure
                # must not drop the already-retrieved candidates.
                logger.warning("reranker failed; keeping fused order (%s)", type(exc).__name__)
                notes["reranker_error"] = type(exc).__name__

        # Check the index before the final source read, which also checks access.
        try:
            active = ActiveCollectionResolver(self._store).resolve(descriptor.logical_name)
        except Exception as exc:
            raise CandidateValidationError("active_index_recheck_failed") from exc
        if active != descriptor:
            raise CandidateValidationError("active_index_changed")

        eligible = validated_candidates(
            candidates, query, snapshot, lambda ids: self._current_records(descriptor, ids),
        )
        if len(eligible) != len(candidates):
            notes["invalidated"] = True
        return eligible[: max(0, query.limit)], notes

    # ------------------------------------------------------------------

    def _current_records(
        self, descriptor: ActiveIndexDescriptor, ids: list[str],
    ) -> dict[str, dict[str, Any]]:
        try:
            if self._read_source is not None:
                return self._read_source(ids)
            return self._store.read_collection_items(descriptor.physical_collection, ids)
        except Exception as exc:
            raise CandidateValidationError("candidate_recheck_failed") from exc

    def _search(
        self,
        collection: str,
        text: str,
        filters: dict[str, Any],
        window: int,
        vector: list[float] | None,
    ) -> list[dict[str, Any]]:
        if vector is None:
            return self._store.fulltext_search(
                collection, text, filters=filters or None, limit=window
            )
        return self._store.hybrid_search(
            collection,
            text,
            filters=filters or None,
            limit=window,
            candidate_window=window,
            query_embedding=vector,
        )
