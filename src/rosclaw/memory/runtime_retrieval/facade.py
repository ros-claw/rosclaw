"""MemoryRetrievalFacade — the single query entry for runtime memory (v4 §3.2).

CLI, Runtime, KNOW, HOW, and AUTO all retrieve through this facade.  It
resolves the canonical ACTIVE index, pins the embedding provider to the
ACTIVE descriptor, runs the versioned native retriever, and degrades through
the declared fallback chain — always disclosing mode and reason.

Modules must not construct ``SeekDBRetrievalStore.similar``
/ ``VersionedCollectionManager.shadow_query`` for serving queries; those are
build-time or legacy-compat paths only.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from rosclaw.embedding.errors import EmbeddingUnavailableError
from rosclaw.kernel.contracts import EvidenceDomain
from rosclaw.memory.repository import MemoryRepository
from rosclaw.memory.retrieval import MemoryQuery, QueryTerms

from .active_resolver import ActiveCollectionResolver, ActiveIndexUnavailableError
from .fallback import (
    MODE_ABSTAIN,
    MODE_ACTIVE_BM25,
    MODE_SOURCE_LEXICAL,
    REASON_ACTIVE_UNAVAILABLE,
    REASON_NATIVE_STORE_UNAVAILABLE,
    REASON_NO_MEMORY_STORE,
    REASON_PROVIDER_UNAVAILABLE,
    hybrid_mode_for,
)
from .native_retriever import (
    CandidateValidationError,
    VersionedNativeRetriever,
    ranked_candidates,
    validated_candidates,
)
from .physical import (
    PhysicalFactReader,
    PhysicalMemoryQuery,
    body_in_scope,
    comparable_observation,
    project_current_body,
    receipt_match,
    retrieve_physical,
)
from .provider_resolver import EmbeddingProviderResolver, ProviderUnavailableError
from .result import (
    PurposePolicy,
    RetrievalAttempt,
    RetrievalPurpose,
    RetrievalResponse,
    policy_for,
)

if TYPE_CHECKING:
    from rosclaw.simforge.champion_registry import SimulationChampionRegistry

    from .powercontext import ArtifactLookup

logger = logging.getLogger("rosclaw.memory.v2.runtime_retrieval.facade")

DEFAULT_LOGICAL_NAME = "memory_items"


class ReceiptFactReader(Protocol):
    def read_receipt_facts(self, filters: dict[str, str]) -> list[dict]: ...


class MemoryRetrievalFacade:
    """Unified retrieval over the canonical ACTIVE index with declared fallback."""

    def __init__(
        self,
        *,
        native_store: Any | None = None,
        source_store: Any | None = None,
        provider_resolver: EmbeddingProviderResolver | None = None,
        reranker: Any | None = None,
        logical_name: str = DEFAULT_LOGICAL_NAME,
        recency_reference: float | None = None,
    ) -> None:
        self._native_store = native_store
        self._source_store = source_store
        self._provider_resolver = provider_resolver or EmbeddingProviderResolver()
        self._reranker = reranker
        self._logical_name = logical_name
        self._recency_reference = recency_reference

    @property
    def logical_name(self) -> str:
        return self._logical_name

    def attach_index(self, source: Any, native: Any) -> None:
        """Resume indexed reads after the associated SQL source opens its index."""
        if source is None or source is not self._source_store or native is None:
            raise ValueError("Mismatched retrieval source")
        if self._native_store is not None and self._native_store is not native:
            raise ValueError("Cannot replace an attached index")
        self._native_store = native

    def retrieve_physical(
        self,
        query: PhysicalMemoryQuery,
        *,
        trusted_scope_id: str,
        store: PhysicalFactReader | None = None,
        current_body: Callable[[], dict[str, Any]] | None = None,
        recordings_root: Path | None = None,
        procedure_registry: Callable[[], SimulationChampionRegistry | None] | None = None,
        artifact_lookup: ArtifactLookup | None = None,
    ) -> dict[str, Any]:
        return retrieve_physical(
            self,
            query,
            trusted_scope_id=trusted_scope_id,
            store=store,
            current_body=current_body,
            recordings_root=recordings_root,
            procedure_registry=procedure_registry,
            artifact_lookup=artifact_lookup,
        )

    def retrieve_action_receipt(
        self,
        store: ReceiptFactReader,
        *,
        trusted_scope_id: str,
        body_id: str,
        action_id: str,
        evidence_domain: EvidenceDomain,
        max_bytes: int | None = None,
        expected_fact_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Read one historical fact from a trusted, scoped data-plane connection."""
        filters = {
            "scope_id": trusted_scope_id,
            "body_id": body_id,
            "action_id": action_id,
            "evidence_domain": EvidenceDomain(evidence_domain).value,
        }
        if any(
            not value or len(value) > 160 or value != value.strip() for value in filters.values()
        ):
            raise ValueError(
                "Exact receipt reads require bounded scope, body and action identifiers"
            )
        result = {
            "schema_version": "rosclaw.memory-action-receipt.v1",
            **filters,
            "expert": "task-episodic",
            "historical": True,
        }
        selectors = filters.copy()
        if expected_fact_sha256 is not None:
            if not isinstance(expected_fact_sha256, str) or not re.fullmatch(
                "[0-9a-f]{64}", expected_fact_sha256
            ):
                raise ValueError("expected_fact_sha256 must be a lowercase SHA-256 digest")
            selectors["content_hash"] = expected_fact_sha256
        rows = store.read_receipt_facts(selectors)
        if not rows:
            return {**result, "status": "FACT_NOT_FOUND"}
        if any(row.get(key) != value for row in rows for key, value in filters.items()):
            return {**result, "status": "FACT_SCOPE_MISMATCH"}
        if len(rows) != 1:
            return {**result, "status": "FACT_AMBIGUOUS"}
        if expected_fact_sha256 is not None and rows[0].get("content_hash") != expected_fact_sha256:
            return {**result, "status": "FACT_DIGEST_MISMATCH"}
        return {**result, **receipt_match(rows[0], max_bytes=max_bytes)}

    def compare_body_history(
        self,
        store: ReceiptFactReader,
        *,
        trusted_scope_id: str,
        body_id: str,
        action_id: str,
        evidence_domain: EvidenceDomain,
        live_body_state: dict[str, Any],
        expected_fact_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Compare authenticated historical evidence with a separately read Body identity."""
        history = self.retrieve_action_receipt(
            store,
            trusted_scope_id=trusted_scope_id,
            body_id=body_id,
            action_id=action_id,
            evidence_domain=evidence_domain,
            expected_fact_sha256=expected_fact_sha256,
        )
        current = project_current_body(
            live_body_state,
            body_id=body_id,
            trusted_scope_id=trusted_scope_id,
            allowed_domains=(history["evidence_domain"],),
        )
        result = {
            "schema_version": "rosclaw.memory-body-history.v1",
            "expert": "body",
            "status": history["status"],
            "current_body_state": current.get("value"),
            "historical_body_state": None,
            "compatibility": "HISTORY_UNAVAILABLE",
        }
        if history["status"] != "FOUND":
            return result

        revision = history["value"].get("body_snapshot_hash")
        compatibility = current["status"]
        if compatibility == "FOUND":
            compatibility = self.body_history_compatibility(history, current["value"])
        elif compatibility == "CURRENT_BODY_DOMAIN_NOT_ALLOWED":
            compatibility = "DOMAIN_MISMATCH"
        elif compatibility == "CURRENT_BODY_SCOPE_MISMATCH" and body_in_scope(
            live_body_state, trusted_scope_id
        ):
            compatibility = "BODY_MISMATCH"
        return {
            **result,
            "compatibility": compatibility,
            "historical_body_state": {
                "body_id": body_id,
                "body_snapshot_hash": revision if isinstance(revision, str) else None,
                "action_id": action_id,
                "evidence_domain": history["evidence_domain"],
                "recorded_at": history["recorded_at"],
                "evidence": history["evidence"],
                "usable_for_real_execution": False,
            },
        }

    @staticmethod
    def body_history_compatibility(history: dict[str, Any], live: dict[str, Any]) -> str:
        result = MemoryRetrievalFacade.body_snapshot_compatibility(history, live)
        if result == "MATCH" and not comparable_observation(live):
            return "CURRENT_OBSERVATION_UNAVAILABLE"
        return result

    @staticmethod
    def body_snapshot_compatibility(history: dict[str, Any], live: dict[str, Any]) -> str:
        """Compare the bound identity only. This does not establish freshness."""
        if not body_in_scope(live, history["scope_id"]):
            return "CURRENT_BODY_SCOPE_MISMATCH"
        revision = history["value"].get("body_snapshot_hash")
        active_revision = live.get("body_snapshot_hash")
        active_domain = live.get("evidence_domain")
        if not live.get("body_id"):
            return "CURRENT_BODY_UNAVAILABLE"
        if live["body_id"] != history["body_id"]:
            return "BODY_MISMATCH"
        if not isinstance(revision, str) or not revision or not active_revision:
            return "REVISION_UNKNOWN"
        if revision != active_revision:
            return "BODY_REVISION_MISMATCH"
        if not active_domain or active_domain == "UNKNOWN":
            return "DOMAIN_UNKNOWN"
        if active_domain != history["evidence_domain"]:
            return "DOMAIN_MISMATCH"
        return "MATCH"

    def retrieve_active_procedure(
        self,
        registry: SimulationChampionRegistry,
        *,
        trusted_scope_id: str,
        skill_id: str,
        body_id: str,
        body_snapshot_hash: str,
        evidence_domain: EvidenceDomain,
    ) -> dict[str, Any]:
        """Read procedural planning evidence from the configured simulation release registry."""
        from rosclaw.simforge.tasks.contact_push_v3 import (
            CONTACT_PUSH_BODY_HASH,
            CONTACT_PUSH_BODY_ID,
            CONTACT_PUSH_TASK_ID,
        )

        result = {
            "schema_version": "rosclaw.memory-procedure.v1",
            "expert": "procedural",
            "purpose": "PLAN",
            "skill_id": skill_id,
            "body_id": body_id,
            "body_snapshot_hash": body_snapshot_hash,
            "evidence_domain": evidence_domain,
            "authorization_granted": False,
            "usable_for_real_execution": False,
        }
        if not re.fullmatch(r"simforge:[0-9a-f]{32}", trusted_scope_id):
            return {**result, "status": "RELEASE_SCOPE_UNBOUND"}
        result["scope_id"] = trusted_scope_id
        if (skill_id, body_id, body_snapshot_hash, evidence_domain) != (
            CONTACT_PUSH_TASK_ID,
            CONTACT_PUSH_BODY_ID,
            CONTACT_PUSH_BODY_HASH,
            EvidenceDomain.SIMULATION,
        ):
            return {**result, "status": "RELEASE_INCOMPATIBLE"}
        try:
            release = registry.read_active_release(
                registry_id=trusted_scope_id.removeprefix("simforge:"),
                task_id=skill_id,
                body_snapshot_hash=body_snapshot_hash,
            )
        except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            return {**result, "status": "RELEASE_UNAVAILABLE"}
        if release is None:
            return {**result, "status": "RELEASE_NOT_FOUND"}
        return {
            **result,
            "status": "FOUND",
            "compatibility": "EXACT",
            "release": {
                "state": "ACTIVE",
                "candidate_digest": release.candidate_digest,
                "promotion_digest": release.promotion_digest,
                "dataset_snapshot_digest": release.dataset_snapshot_digest,
                "environment_digest": release.environment_digest,
                "operation": release.operation,
                "reviewer_key_fingerprint": release.reviewer_key_fingerprint,
            },
            "evidence": {
                "scope_id": trusted_scope_id,
                "evidence_id": release.receipt_hash,
                "revision": str(release.runtime_generation),
                "domain": evidence_domain,
                "digest_sha256": release.receipt_hash.removeprefix("sha256:"),
                "ref": f"simforge:champion-release:{release.receipt_hash}",
            },
        }

    def retrieve(
        self,
        query: MemoryQuery,
        *,
        purpose: RetrievalPurpose | str = RetrievalPurpose.HUMAN_SEARCH,
    ) -> RetrievalResponse:
        policy = policy_for(purpose)
        purpose = policy.purpose
        request = query.snapshot()
        if request is None or request.limit <= 0:
            return RetrievalResponse(
                retrieval_mode=MODE_ABSTAIN, logical_collection=self._logical_name,
                physical_collection=None, embedding_profile_id=None, purpose=purpose,
                fallback=False, fallback_reason=None, reranker_required=policy.reranker_required,
                attempts=[] if request is not None else [
                    RetrievalAttempt(mode=MODE_ABSTAIN, ok=False, reason="invalid_query_scope"),
                ],
            )
        query = request
        if policy.requires_failure_evidence(query.outcome):
            # SQL must check linked evidence during hydration and before returning results.
            query = replace(query, safety_filter=True)
        terms = QueryTerms(query.text or "", recency_reference=self._recency_reference)
        # A textual hand is a search constraint, never a substitute for a
        # caller-supplied body when reviewing a scoped tracking symptom.
        if (
            not policy.cross_body_allowed and not query.body_id
            and terms.wanted_body and not query.intervention_scope
        ):
            query = replace(query, body_id=terms.wanted_body)
        attempts: list[RetrievalAttempt] = []

        # 1) ACTIVE physical collection on the native SeekDB engine.
        if self._native_store is not None:
            response = self._try_native(query, terms, policy=policy, attempts=attempts)
            if response is not None:
                return response
        else:
            attempts.append(
                RetrievalAttempt(
                    mode="active_hybrid",
                    ok=False,
                    reason=REASON_NATIVE_STORE_UNAVAILABLE,
                )
            )

        # 2) Canonical Memory V2 lexical (source-of-truth store, no vectors).
        # The fallback reason names why the PRIMARY path could not serve —
        # the first failed attempt — while `attempts` keeps the full chain.
        if self._source_store is not None:
            try:
                repository = MemoryRepository(self._source_store)
                snapshot = repository.candidate_snapshot(query)
                items = snapshot.items
                candidates = ranked_candidates(
                    items, query, terms, policy,
                    semantics="source lexical+metadata fusion (source-of-truth store, "
                    "no embedding); fusion scores, not similarities",
                )
                reason = next(
                    (a.reason for a in attempts if a.reason),
                    REASON_ACTIVE_UNAVAILABLE,
                )
                eligible = validated_candidates(
                    candidates, query, snapshot, lambda ids: repository.candidate_records(query, ids=ids),
                )
                if len(eligible) != len(candidates):
                    attempts.append(RetrievalAttempt(
                        mode=MODE_SOURCE_LEXICAL, ok=True, reason="candidate_invalidated",
                    ))
                elif items and not candidates and policy.requires_failure_evidence(query.outcome):
                    attempts.append(RetrievalAttempt(
                        mode=MODE_SOURCE_LEXICAL, ok=True, reason="intervention_evidence_rejected",
                    ))
                return RetrievalResponse(
                    retrieval_mode=MODE_SOURCE_LEXICAL,
                    logical_collection=self._logical_name,
                    physical_collection=None,
                    embedding_profile_id=None,
                    purpose=purpose,
                    fallback=True,
                    fallback_reason=reason,
                    candidates=eligible,
                    attempts=attempts,
                    reranker_required=policy.reranker_required,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("source lexical fallback failed: %s", type(exc).__name__)
                attempts.append(
                    RetrievalAttempt(mode=MODE_SOURCE_LEXICAL, ok=False, reason=type(exc).__name__)
                )
        else:
            attempts.append(
                RetrievalAttempt(
                    mode=MODE_SOURCE_LEXICAL,
                    ok=False,
                    reason="source store not configured",
                )
            )

        # 3) Nothing can serve — abstain honestly (v4 §3.7).  The reason is
        # the root cause (first failed attempt), not the last link tried.
        reason = next(
            (a.reason for a in attempts if a.reason),
            REASON_NO_MEMORY_STORE,
        )
        return RetrievalResponse(
            retrieval_mode=MODE_ABSTAIN,
            logical_collection=self._logical_name,
            physical_collection=None,
            embedding_profile_id=None,
            purpose=purpose,
            fallback=True,
            fallback_reason=reason,
            candidates=[],
            attempts=attempts,
            reranker_required=policy.reranker_required,
        )

    # ------------------------------------------------------------------

    def _try_native(
        self,
        query: MemoryQuery,
        terms: QueryTerms,
        *,
        policy: PurposePolicy,
        attempts: list[RetrievalAttempt],
    ) -> RetrievalResponse | None:
        purpose = policy.purpose
        try:
            descriptor = ActiveCollectionResolver(self._native_store).resolve(self._logical_name)
        except ActiveIndexUnavailableError as exc:
            attempts.append(RetrievalAttempt(mode="active_hybrid", ok=False, reason=exc.reason))
            return None
        except Exception as exc:  # noqa: BLE001
            attempts.append(
                RetrievalAttempt(
                    mode="active_hybrid",
                    ok=False,
                    reason=f"{REASON_NATIVE_STORE_UNAVAILABLE}:{type(exc).__name__}",
                )
            )
            return None

        source = self._source_store
        reader = None
        if self._logical_name == DEFAULT_LOGICAL_NAME and source is not None:
            repository = MemoryRepository(source)

            def read_candidates(ids: list[str]) -> dict[str, dict[str, Any]]:
                return repository.candidate_records(query, ids=ids)

            reader = read_candidates
        retriever = VersionedNativeRetriever(
            self._native_store, reranker=self._reranker, read_source=reader,
        )
        mode = hybrid_mode_for(descriptor.embedding_profile_id)

        provider = None
        provider_reason: str | None = None
        try:
            provider = self._provider_resolver.resolve(descriptor)
        except ProviderUnavailableError as exc:
            provider_reason = f"{REASON_PROVIDER_UNAVAILABLE}:{exc.reason}"
            attempts.append(RetrievalAttempt(mode=mode, ok=False, reason=provider_reason))

        # Both search modes must pass the same post-ranking checks. Only an
        # unavailable embedding provider warrants a second search on this index.
        while True:
            serving_mode = mode if provider is not None else MODE_ACTIVE_BM25
            try:
                candidates, notes = retriever.retrieve(query, descriptor, provider, policy=policy, terms=terms)
                break
            except CandidateValidationError as exc:
                # A failed freshness or access check is final for this request.
                attempts.append(RetrievalAttempt(mode=serving_mode, ok=False, reason=str(exc)))
                return RetrievalResponse(
                    retrieval_mode=MODE_ABSTAIN, logical_collection=self._logical_name,
                    physical_collection=None, embedding_profile_id=None, purpose=purpose,
                    fallback=True, fallback_reason=str(exc), attempts=attempts,
                    reranker_required=policy.reranker_required,
                )
            except EmbeddingUnavailableError as exc:
                provider_reason = f"{REASON_PROVIDER_UNAVAILABLE}:{exc}"
                attempts.append(RetrievalAttempt(mode=serving_mode, ok=False, reason=provider_reason))
                if provider is None:
                    return None
                provider = None
            except Exception as exc:  # noqa: BLE001
                attempts.append(RetrievalAttempt(
                    mode=serving_mode, ok=False,
                    reason=f"{REASON_NATIVE_STORE_UNAVAILABLE}:{type(exc).__name__}",
                ))
                return None

        reason = "intervention_evidence_rejected" if notes.get("rejected") else None
        if notes.get("invalidated"):
            reason = "candidate_invalidated"
        attempts.append(RetrievalAttempt(mode=serving_mode, ok=True, reason=reason))
        return RetrievalResponse(
            retrieval_mode=serving_mode,
            logical_collection=self._logical_name,
            physical_collection=descriptor.physical_collection,
            embedding_profile_id=descriptor.embedding_profile_id,
            purpose=purpose,
            fallback=provider is None,
            fallback_reason=provider_reason,
            candidates=candidates,
            attempts=attempts,
            reranker_applied=bool(notes.get("reranker_applied")),
            reranker_required=policy.reranker_required,
        )


def build_retrieval_facade(
    *,
    native_store: Any | None = None,
    source_store: Any | None = None,
    provider_resolver: EmbeddingProviderResolver | None = None,
    reranker: Any | None = None,
    logical_name: str = DEFAULT_LOGICAL_NAME,
    recency_reference: float | None = None,
) -> MemoryRetrievalFacade:
    """Construct the facade.  Either store may be None; the facade degrades
    through the declared chain instead of failing at construction time."""
    return MemoryRetrievalFacade(
        native_store=native_store,
        source_store=source_store,
        provider_resolver=provider_resolver,
        reranker=reranker,
        logical_name=logical_name,
        recency_reference=recency_reference,
    )
