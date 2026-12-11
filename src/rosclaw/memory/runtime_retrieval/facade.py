"""MemoryRetrievalFacade — the single query entry for runtime memory (v4 §3.2).

CLI, Runtime, KNOW, HOW, and AUTO all retrieve through this facade.  It
resolves the canonical ACTIVE index, pins the embedding provider to the
ACTIVE descriptor, runs the versioned native retriever, and degrades through
the declared fallback chain — always disclosing mode and reason.

Modules must not construct ``SQLiteVectorStore`` / ``SeekDBRetrievalStore.similar``
/ ``VersionedCollectionManager.shadow_query`` for serving queries; those are
build-time or legacy-compat paths only.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from rosclaw.embedding.errors import EmbeddingUnavailableError
from rosclaw.kernel.contracts import EvidenceDomain
from rosclaw.memory.repository import MemoryRepository
from rosclaw.memory.retrieval import MemoryQuery, MemoryRetriever
from rosclaw.storage.outbox import _canonical_sha256

from .active_resolver import ActiveCollectionResolver, ActiveIndexUnavailableError
from .fallback import (
    MODE_ABSTAIN,
    MODE_ACTIVE_BM25,
    MODE_SQLITE_LEXICAL,
    REASON_ACTIVE_UNAVAILABLE,
    REASON_NATIVE_STORE_UNAVAILABLE,
    REASON_NO_MEMORY_STORE,
    REASON_PROVIDER_UNAVAILABLE,
    hybrid_mode_for,
)
from .native_retriever import VersionedNativeRetriever
from .physical import PhysicalFactReader, PhysicalMemoryQuery, retrieve_physical
from .provider_resolver import EmbeddingProviderResolver, ProviderUnavailableError
from .result import (
    RetrievalAttempt,
    RetrievalCandidate,
    RetrievalPurpose,
    RetrievalResponse,
    policy_for,
)

if TYPE_CHECKING:
    from rosclaw.simforge.champion_registry import SimulationChampionRegistry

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
        sqlite_store: Any | None = None,
        provider_resolver: EmbeddingProviderResolver | None = None,
        reranker: Any | None = None,
        logical_name: str = DEFAULT_LOGICAL_NAME,
    ) -> None:
        self._native_store = native_store
        self._sqlite_store = sqlite_store
        self._provider_resolver = provider_resolver or EmbeddingProviderResolver()
        self._reranker = reranker
        self._logical_name = logical_name

    @property
    def logical_name(self) -> str:
        return self._logical_name

    def retrieve_physical(
        self,
        query: PhysicalMemoryQuery,
        *,
        trusted_scope_id: str,
        store: PhysicalFactReader | None = None,
        current_body: Callable[[], dict[str, Any]] | None = None,
        recordings_root: Path | None = None,
        procedure_registry: Callable[[], SimulationChampionRegistry | None] | None = None,
    ) -> dict[str, Any]:
        return retrieve_physical(
            self,
            query,
            trusted_scope_id=trusted_scope_id,
            store=store,
            current_body=current_body,
            recordings_root=recordings_root,
            procedure_registry=procedure_registry,
        )

    def retrieve_action_receipt(
        self,
        store: ReceiptFactReader,
        *,
        trusted_scope_id: str,
        body_id: str,
        action_id: str,
        evidence_domain: EvidenceDomain,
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
        rows = store.read_receipt_facts(filters)
        if not rows:
            return {**result, "status": "FACT_NOT_FOUND"}
        if any(row.get(key) != value for row in rows for key, value in filters.items()):
            return {**result, "status": "FACT_SCOPE_MISMATCH"}
        if len(rows) != 1:
            return {**result, "status": "FACT_AMBIGUOUS"}
        (row,) = rows
        digest = row.get("content_hash")
        receipt = row.get("receipt")
        if (
            digest != _canonical_sha256({k: v for k, v in row.items() if k != "content_hash"})
            or not isinstance(receipt, dict)
            or any(
                receipt.get(key) != filters[key]
                for key in ("body_id", "action_id", "evidence_domain")
            )
        ):
            return {**result, "status": "FACT_INTEGRITY_ERROR"}
        return {
            **result,
            "status": "FOUND",
            "evidence": {
                "scope_id": trusted_scope_id,
                "evidence_id": row["id"],
                "revision": str(row["source_sequence"]),
                "domain": filters["evidence_domain"],
                "digest_sha256": digest,
                "ref": f"seekdb:daemon-receipt:{row['id']}",
            },
            "recorded_at": row["recorded_at"],
            "value": receipt,
        }

    def compare_body_history(
        self,
        store: ReceiptFactReader,
        *,
        trusted_scope_id: str,
        body_id: str,
        action_id: str,
        evidence_domain: EvidenceDomain,
        live_body_state: dict[str, Any],
    ) -> dict[str, Any]:
        """Compare authenticated historical evidence with a separately read Body identity."""
        history = self.retrieve_action_receipt(
            store,
            trusted_scope_id=trusted_scope_id,
            body_id=body_id,
            action_id=action_id,
            evidence_domain=evidence_domain,
        )
        result = {
            "schema_version": "rosclaw.memory-body-history.v1",
            "expert": "body",
            "status": history["status"],
            "current_body_state": live_body_state,
            "historical_body_state": None,
            "compatibility": "HISTORY_UNAVAILABLE",
        }
        if history["status"] != "FOUND":
            return result

        revision = history["value"].get("body_snapshot_hash")
        return {
            **result,
            "compatibility": self.body_history_compatibility(history, live_body_state),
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
        if live.get("observation_comparable") is False:
            return "CURRENT_OBSERVATION_UNAVAILABLE"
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
        purpose: RetrievalPurpose = RetrievalPurpose.HUMAN_SEARCH,
    ) -> RetrievalResponse:
        policy = policy_for(purpose)
        attempts: list[RetrievalAttempt] = []

        # 1) ACTIVE physical collection on the native SeekDB engine.
        if self._native_store is not None:
            response = self._try_native(query, policy=policy, attempts=attempts)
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

        # 2) SQLite Memory V2 lexical (source-of-truth store, no vectors).
        # The fallback reason names why the PRIMARY path could not serve —
        # the first failed attempt — while `attempts` keeps the full chain.
        if self._sqlite_store is not None:
            try:
                candidates = self._sqlite_candidates(query)
                reason = next(
                    (a.reason for a in attempts if a.reason),
                    REASON_ACTIVE_UNAVAILABLE,
                )
                return RetrievalResponse(
                    retrieval_mode=MODE_SQLITE_LEXICAL,
                    logical_collection=self._logical_name,
                    physical_collection=None,
                    embedding_profile_id=None,
                    purpose=purpose,
                    fallback=True,
                    fallback_reason=reason,
                    candidates=candidates,
                    attempts=attempts,
                    reranker_required=policy.reranker_required,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("sqlite lexical fallback failed: %s", exc)
                attempts.append(
                    RetrievalAttempt(mode=MODE_SQLITE_LEXICAL, ok=False, reason=str(exc))
                )
        else:
            attempts.append(
                RetrievalAttempt(
                    mode=MODE_SQLITE_LEXICAL,
                    ok=False,
                    reason="sqlite store not configured",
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
        *,
        policy: Any,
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
                    reason=f"{REASON_NATIVE_STORE_UNAVAILABLE}:{exc}",
                )
            )
            return None

        retriever = VersionedNativeRetriever(self._native_store, reranker=self._reranker)
        mode = hybrid_mode_for(descriptor.embedding_profile_id)

        provider = None
        provider_reason: str | None = None
        try:
            provider = self._provider_resolver.resolve(descriptor)
        except ProviderUnavailableError as exc:
            provider_reason = f"{REASON_PROVIDER_UNAVAILABLE}:{exc.reason}"
            attempts.append(RetrievalAttempt(mode=mode, ok=False, reason=provider_reason))

        if provider is not None:
            try:
                candidates, notes = retriever.retrieve(query, descriptor, provider, policy=policy)
                attempts.append(RetrievalAttempt(mode=mode, ok=True))
                return RetrievalResponse(
                    retrieval_mode=mode,
                    logical_collection=self._logical_name,
                    physical_collection=descriptor.physical_collection,
                    embedding_profile_id=descriptor.embedding_profile_id,
                    purpose=purpose,
                    fallback=False,
                    fallback_reason=None,
                    candidates=candidates,
                    attempts=attempts,
                    reranker_applied=bool(notes.get("reranker_applied")),
                    reranker_required=policy.reranker_required,
                )
            except EmbeddingUnavailableError as exc:
                provider_reason = f"{REASON_PROVIDER_UNAVAILABLE}:{exc}"
                attempts.append(RetrievalAttempt(mode=mode, ok=False, reason=provider_reason))
            except Exception as exc:  # noqa: BLE001
                attempts.append(
                    RetrievalAttempt(
                        mode=mode,
                        ok=False,
                        reason=f"{REASON_NATIVE_STORE_UNAVAILABLE}:{exc}",
                    )
                )
                return None

        # Declared degradation: BM25 + metadata on the ACTIVE collection,
        # never another model's vectors (v4 §3.4).
        try:
            candidates, notes = retriever.retrieve(query, descriptor, None, policy=policy)
        except Exception as exc:  # noqa: BLE001
            attempts.append(RetrievalAttempt(mode=MODE_ACTIVE_BM25, ok=False, reason=str(exc)))
            return None
        return RetrievalResponse(
            retrieval_mode=MODE_ACTIVE_BM25,
            logical_collection=self._logical_name,
            physical_collection=descriptor.physical_collection,
            embedding_profile_id=descriptor.embedding_profile_id,
            purpose=purpose,
            fallback=True,
            fallback_reason=provider_reason or REASON_PROVIDER_UNAVAILABLE,
            candidates=candidates,
            attempts=attempts,
            reranker_applied=bool(notes.get("reranker_applied")),
            reranker_required=policy.reranker_required,
        )

    def _sqlite_candidates(self, query: MemoryQuery) -> list[RetrievalCandidate]:
        repo = MemoryRepository(self._sqlite_store)
        retriever = MemoryRetriever(repo)  # lexical + metadata only, no vector
        results = retriever.retrieve(query)
        # Exact-entity disclosure computed from the query, not assumed:
        # the lexical path validates entities the same way the native one
        # does (unknown stays unknown).
        from rosclaw.memory.document import extract_exact_terms

        exact = extract_exact_terms(query.text or "")
        candidates: list[RetrievalCandidate] = []
        for result in results:
            item = result.memory
            body_match = joint_match = failure_match = None
            exact_entity = False
            if exact:
                record = item.to_record()
                from rosclaw.memory.runtime_retrieval.native_retriever import _entity_matches

                matches = _entity_matches(record, exact)
                body_match = matches["body_match"]
                joint_match = matches["joint_match"]
                failure_match = matches["failure_type_match"]
                exact_entity = bool(matches["exact_entity_match"])
            candidates.append(
                RetrievalCandidate(
                    memory_id=item.memory_id,
                    memory_type=item.memory_type,
                    vector_rank=None,
                    bm25_rank=None,
                    fusion_rank=result.rank,
                    rerank_score=None,
                    exact_entity_match=exact_entity,
                    body_match=body_match,
                    joint_match=joint_match,
                    failure_type_match=failure_match,
                    physical_collection=None,
                    embedding_profile_id=None,
                    score_semantics=(
                        "sqlite lexical+metadata fusion (source-of-truth store, "
                        "no embedding); fusion scores, not similarities"
                    ),
                    item=item,
                )
            )
        return candidates


def build_retrieval_facade(
    *,
    native_store: Any | None = None,
    sqlite_store: Any | None = None,
    provider_resolver: EmbeddingProviderResolver | None = None,
    reranker: Any | None = None,
    logical_name: str = DEFAULT_LOGICAL_NAME,
) -> MemoryRetrievalFacade:
    """Construct the facade.  Either store may be None; the facade degrades
    through the declared chain instead of failing at construction time."""
    return MemoryRetrievalFacade(
        native_store=native_store,
        sqlite_store=sqlite_store,
        provider_resolver=provider_resolver,
        reranker=reranker,
        logical_name=logical_name,
    )
