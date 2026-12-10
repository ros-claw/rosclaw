"""Memory 2.0 CLI handlers — registered into the existing ``rosclaw memory`` group.

New subcommands: ``verify``, ``consolidate``, ``forget``, ``index``,
``benchmark``, ``distill``.  The legacy ``status``/``query``/``explain``
subcommands gain a ``--v2`` flag that routes to the Memory 2.0 handlers
without changing legacy behavior.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from rosclaw.firstboot.config import load_rosclaw_yaml
from rosclaw.firstboot.workspace import resolve_home
from rosclaw.memory.consolidate import MemoryConsolidator
from rosclaw.memory.distill import distill_session_dir
from rosclaw.memory.gate import MemoryWriteGate
from rosclaw.memory.index import (
    SQLITE_HARD_MAX_RECORDS,
    EmbeddingIndexManager,
    IndexModelMismatchError,
    memory_embedding_text,
)
from rosclaw.memory.repository import MemoryRepository
from rosclaw.memory.retrieval import MemoryQuery, MemoryRetriever, SafetyRetrievalPolicy
from rosclaw.memory.runtime_retrieval import (
    MemoryRetrievalFacade,
    RetrievalHealthProbe,
    RetrievalPurpose,
    build_retrieval_facade,
)
from rosclaw.memory.seekdb_client import SQLiteStructuredStore
from rosclaw.storage.factory import StoreFactory
from rosclaw.storage.seekdb_native import SeekDBRetrievalStore
from rosclaw.storage.vector import SQLiteVectorStore, TfidfEmbedder

# ADR-0010 compat (PR-DF-01): keep the pre-rename module attribute
SQLiteKnowledgeStore = SQLiteStructuredStore
StorageFactory = StoreFactory
SeekDBNativeStore = SeekDBRetrievalStore

# Score-semantics disclosure: a vector score only has meaning relative to the
# backend that produced it.  Never present a local TF-IDF cosine as a native
# SeekDB vector score (or vice versa).
_SCORE_SEMANTICS = {
    "tfidf_cosine_local": (
        "vector_score is cosine similarity of a locally-fitted TF-IDF embedding "
        "(SQLite store); corpus-dependent, NOT comparable to native SeekDB scores"
    ),
    "seekdb_native_1_minus_distance": (
        "vector_score is 1 - distance from the SeekDB server-side embedder, "
        "computed natively by the SeekDB engine"
    ),
}


class _QueryTextPassthrough:
    """Embedder stand-in that hands the raw query text to a native backend."""

    def encode(self, text: str) -> str:
        return text


class _NativeSeekDBVectorAdapter:
    """Adapt :meth:`SeekDBRetrievalStore.similar` to the retriever's
    ``vector_store.search(table, embedding, limit)`` protocol.

    The server embeds the query text itself, so ``embedding`` here is the raw
    query text supplied by :class:`_QueryTextPassthrough`.
    """

    def __init__(self, client: SeekDBRetrievalStore):
        self._client = client

    def search(self, table: str, embedding: Any, *, limit: int) -> list[dict[str, Any]]:
        hits = self._client.similar(table, str(embedding), limit=limit)
        return [{"record_id": hit.get("id"), "score": float(hit.get("score", 0.0))} for hit in hits]


def _resolve_store_path(args: argparse.Namespace) -> str:
    if getattr(args, "v2_path", None):
        return args.v2_path
    home = resolve_home()
    cfg = load_rosclaw_yaml(home) or {}
    runtime_cfg = cfg.get("runtime", {})
    return runtime_cfg.get("seekdb_path") or str(home / "data" / "memory" / "knowledge.sqlite")


def _open_stack(args: argparse.Namespace, *, with_vector: bool = False):
    """Open the knowledge store via :class:`StoreFactory` and build the
    retrieval stack on top.

    Backend resolution order: ``--backend`` → ``--seekdb-url`` /
    ``ROSCLAW_SEEKDB_URL`` → ``runtime.seekdb_backend`` from rosclaw.yaml →
    legacy SQLite path (``--v2-path`` / rosclaw.yaml / default).  Returns
    ``(client, repo, vector, embedder, meta)`` where ``meta`` discloses the
    actual backend and score semantics so callers never present TF-IDF
    scores as native SeekDB vector scores.
    """
    import os

    backend = getattr(args, "backend", None)
    url = getattr(args, "seekdb_url", None) or os.environ.get("ROSCLAW_SEEKDB_URL")
    path = _resolve_store_path(args)
    if backend is None and not url and getattr(args, "v2_path", None) is None:
        # Honor the workspace's configured backend (seekdb_embedded /
        # seekdb_server / mysql) instead of always forcing the legacy
        # sqlite path — otherwise switching the workspace to a native
        # SeekDB backend silently breaks the v2 stack.  An explicit
        # ``--v2-path`` keeps its legacy sqlite meaning and wins.
        home = resolve_home()
        cfg = load_rosclaw_yaml(home) or {}
        backend = (cfg.get("runtime", {}) or {}).get("seekdb_backend") or None
    client = StoreFactory.create_structured_store(
        backend=backend or ("sqlite" if not url else None),
        url=url,
        path=path,
    )
    client.connect()
    repo = MemoryRepository(client)
    if isinstance(client, SeekDBRetrievalStore):
        # PR-MEM-5 (v4 §3.8): every write through this repository is also
        # projected into the ACTIVE versioned collection (best-effort,
        # watermarked) so runtime queries never serve a stale generation.
        from rosclaw.storage.versioned_projection import ActiveProjection

        repo = MemoryRepository(client, projection=ActiveProjection(client))

    meta: dict[str, Any] = {
        "backend": type(client).__name__,
        "store": url or path,
    }
    vector = None
    embedder = None
    if with_vector:
        if isinstance(client, SeekDBRetrievalStore):
            vector = _NativeSeekDBVectorAdapter(client)
            embedder = _QueryTextPassthrough()
            meta["vector_source"] = "seekdb_native"
            meta["score_semantics"] = _SCORE_SEMANTICS["seekdb_native_1_minus_distance"]
            with contextlib.suppress(Exception):
                meta["embedder"] = client.embedding_info("memory_items")
        elif isinstance(client, SQLiteStructuredStore):
            vector = SQLiteVectorStore(client)
            embedder = TfidfEmbedder()
            corpus = [
                memory_embedding_text(item) for item in repo.query(limit=SQLITE_HARD_MAX_RECORDS)
            ]
            embedder.fit(corpus)
            meta["vector_source"] = "sqlite_tfidf"
            meta["score_semantics"] = _SCORE_SEMANTICS["tfidf_cosine_local"]
        else:
            meta["vector_source"] = "unavailable"
            meta["score_semantics"] = (
                f"backend {type(client).__name__} has no vector path in the v2 CLI; "
                "retrieval is lexical+metadata only"
            )
    return client, repo, vector, embedder, meta


def _close(client: Any) -> None:
    with contextlib.suppress(Exception):
        client.disconnect()


def _build_facade(
    args: argparse.Namespace,
    client: Any,
    *,
    with_reranker: bool = False,
) -> tuple[MemoryRetrievalFacade | None, Any]:
    """Build the runtime retrieval facade for the opened store (v4 §3.6).

    On a native SeekDB backend the facade serves from the canonical ACTIVE
    physical collection; the local SQLite store (when it exists on disk) is
    attached as the declared lexical fallback.  On a SQLite backend the
    facade serves the lexical mode directly.  Returns ``(facade, cleanup)``
    where facade is ``None`` for backends with no facade path (mysql/memory)
    — the legacy retriever keeps its previous behavior there — and cleanup
    closes any additionally opened fallback store.
    """
    native = client if isinstance(client, SeekDBRetrievalStore) else None
    sqlite = client if isinstance(client, SQLiteStructuredStore) else None
    opened: list[Any] = []
    if native is not None and sqlite is None:
        sqlite_path = Path(_resolve_store_path(args)).expanduser()
        if sqlite_path.is_file():
            with contextlib.suppress(Exception):
                fallback_sqlite = SQLiteStructuredStore(str(sqlite_path))
                fallback_sqlite.connect()
                sqlite = fallback_sqlite
                opened.append(fallback_sqlite)
    if native is None and sqlite is None:
        return None, lambda: None
    reranker = None
    if with_reranker:
        from rosclaw.embedding.reranker import Qwen3RerankerProvider

        reranker = Qwen3RerankerProvider()

    def _cleanup() -> None:
        for extra in opened:
            _close(extra)

    return (
        build_retrieval_facade(
            native_store=native,
            sqlite_store=sqlite,
            reranker=reranker,
        ),
        _cleanup,
    )


def _facade_purpose(args: argparse.Namespace) -> RetrievalPurpose:
    raw = getattr(args, "purpose", None) or RetrievalPurpose.HUMAN_SEARCH.value
    return RetrievalPurpose(raw)


def _emit(payload: Any, **json_kwargs: Any) -> None:
    """Print a JSON payload and flush stdout immediately.

    The embedded SeekDB engine's teardown path can bypass Python's stdio
    flush at process exit; without an explicit flush, block-buffered output
    (pipe/file redirect) is silently lost — the command exits 0 having
    printed nothing.
    """
    print(json.dumps(payload, **json_kwargs))
    sys.stdout.flush()


def cmd_memory_v2_status(args: argparse.Namespace) -> int:
    client, repo, _, _, meta = _open_stack(args)
    try:
        by_type: dict[str, int] = {}
        for row in client.query("memory_items", limit=10000):
            if row.get("status", "active") == "active":
                memory_type = row.get("memory_type", "?")
                by_type[memory_type] = by_type.get(memory_type, 0) + 1
        if isinstance(client, SeekDBRetrievalStore):
            index_info: Any = {
                "mode": "seekdb_native_server_side",
                "memory_items": client.embedding_info("memory_items"),
            }
        elif isinstance(client, SQLiteStructuredStore):
            index_info = EmbeddingIndexManager(client, SQLiteVectorStore(client)).status()["active"]
        else:
            index_info = {"mode": "unsupported", "backend": type(client).__name__}
        result = {
            "backend": meta["backend"],
            "store": meta["store"],
            "store_path": _resolve_store_path(args),
            "total_active": sum(by_type.values()),
            "by_type": by_type,
            "legacy_experience_graph": client.count("experience_graph"),
            "index": index_info,
        }
    finally:
        _close(client)
    _emit(result, indent=2, ensure_ascii=False)
    return 0


def cmd_memory_v2_query(args: argparse.Namespace) -> int:
    client, repo, vector, embedder, meta = _open_stack(args, with_vector=not args.no_vector)
    facade, facade_cleanup = _build_facade(
        args, client, with_reranker=getattr(args, "reranker", False)
    )
    try:
        query = MemoryQuery(
            text=args.query,
            memory_types=getattr(args, "type", None) or [],
            tenant_id=getattr(args, "tenant_id", None),
            project_id=getattr(args, "project_id", None),
            site_id=getattr(args, "site_id", None),
            robot_id=getattr(args, "robot_id", None),
            body_id=getattr(args, "body_id", None),
            task_id=getattr(args, "task_id", None),
            limit=args.limit,
        )
        if facade is not None:
            # PR-MEM-5 (v4 §3.6): the canonical query path — ACTIVE physical
            # collection with the pinned provider, declared fallback chain.
            response = facade.retrieve(query, purpose=_facade_purpose(args))
            output = response.to_dict()
            output["retrieval"] = {
                "backend": meta["backend"],
                "store": meta["store"],
                "retrieval_mode": response.retrieval_mode,
                "physical_collection": response.physical_collection,
                "embedding_profile_id": response.embedding_profile_id,
                "fallback": response.fallback,
                "fallback_reason": response.fallback_reason,
                "score_semantics": response.score_semantics,
            }
            if getattr(args, "safety_filter", False):
                output["safety_filter"] = (
                    "applied upstream: purpose policy + exact-entity validation "
                    "in the retrieval facade"
                )
        else:
            if vector is not None and not isinstance(client, SeekDBRetrievalStore):
                manager = EmbeddingIndexManager(client, vector)
                if manager.active_index() is not None:
                    manager.check_query_embedder(embedder)
            retriever = MemoryRetriever(repo, vector_store=vector, embedder=embedder)
            results = retriever.retrieve(query)
            if getattr(args, "safety_filter", False):
                results = SafetyRetrievalPolicy().filter(results, query)
            output = {
                "retrieval": meta,
                "results": [r.to_dict() for r in results],
            }
    except IndexModelMismatchError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    finally:
        facade_cleanup()
        _close(client)
    _emit(output, indent=2, ensure_ascii=False)
    return 0


def cmd_memory_v2_explain(args: argparse.Namespace) -> int:
    if not getattr(args, "memory_id", None):
        print("memory explain --v2 requires --memory-id", file=sys.stderr)
        return 2
    client, repo, vector, embedder, meta = _open_stack(args, with_vector=not args.no_vector)
    facade, facade_cleanup = _build_facade(
        args, client, with_reranker=getattr(args, "reranker", False)
    )
    try:
        query = MemoryQuery(
            text=getattr(args, "text", "") or "",
            tenant_id=getattr(args, "tenant_id", None),
            project_id=getattr(args, "project_id", None),
            site_id=getattr(args, "site_id", None),
            robot_id=getattr(args, "robot_id", None),
        )
        if facade is not None:
            # PR-MEM-5 (v4 §3.6): explain reports the ACTIVE truth — which
            # physical collection and provider served (or would serve) the
            # query, and where the memory ranks inside that path.
            response = facade.retrieve(
                MemoryQuery(**{**vars(query), "limit": 500}),
                purpose=_facade_purpose(args),
            )
            output = next(
                (c.to_dict() for c in response.candidates if c.memory_id == args.memory_id),
                {"memory_id": args.memory_id, "found": False, "reason": "not in result set"},
            )
            output["trace"] = repo.trace(args.memory_id)
            output["retrieval"] = {
                "backend": meta["backend"],
                "store": meta["store"],
                "retrieval_mode": response.retrieval_mode,
                "physical_collection": response.physical_collection,
                "embedding_profile_id": response.embedding_profile_id,
                "fallback": response.fallback,
                "fallback_reason": response.fallback_reason,
                "score_semantics": response.score_semantics,
            }
        else:
            if vector is not None and not isinstance(client, SeekDBRetrievalStore):
                manager = EmbeddingIndexManager(client, vector)
                if manager.active_index() is not None:
                    manager.check_query_embedder(embedder)
            retriever = MemoryRetriever(repo, vector_store=vector, embedder=embedder)
            output = retriever.explain(args.memory_id, query)
            output["trace"] = repo.trace(args.memory_id)
            # Retrieval-backend disclosure (P0): backend + score semantics so a
            # TF-IDF cosine is never mistaken for a native SeekDB vector score.
            output["retrieval"] = meta
    except IndexModelMismatchError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    finally:
        facade_cleanup()
        _close(client)
    _emit(output, indent=2, ensure_ascii=False)
    return 0 if output.get("found", True) else 1


def cmd_memory_v2_active(args: argparse.Namespace) -> int:
    """Report the canonical ACTIVE index and the serving path (v4 §15).

    Truthful by construction: the probe reads the registry pointer and the
    engine catalog, never assumes.  Exit 2 when no ACTIVE index can serve
    (the printed fallback chain states what queries would do instead).
    """
    client, _, _, _, _meta = _open_stack(args)
    facade, facade_cleanup = _build_facade(args, client)
    exit_code = 0
    try:
        native = client if isinstance(client, SeekDBRetrievalStore) else None
        sqlite = client if isinstance(client, SQLiteStructuredStore) else None
        probe = RetrievalHealthProbe(
            native_store=native,
            sqlite_store=sqlite,
            provider_resolver=getattr(facade, "_provider_resolver", None) if facade else None,
            logical_name=getattr(args, "logical", "memory_items"),
        )
        output = probe.probe(probe_provider=getattr(args, "probe_provider", False))
        active = output.get("active") or {}
        if not active.get("ok"):
            exit_code = 2
    finally:
        facade_cleanup()
        _close(client)
    _emit(output, indent=2, ensure_ascii=False, default=str)
    return exit_code


def cmd_memory_v2_verify(args: argparse.Namespace) -> int:
    """Verify every active memory is traceable to evidence."""
    client, repo, _, _, _meta = _open_stack(args)
    try:
        items = repo.query(limit=10000)
        untraceable = [i.memory_id for i in items if not repo.trace(i.memory_id)["traceable"]]
        result = {
            "checked": len(items),
            "untraceable": len(untraceable),
            "untraceable_ids": untraceable[:20],
            "passed": not untraceable,
        }
    finally:
        _close(client)
    _emit(result, indent=2, ensure_ascii=False)
    return 0 if result["passed"] else 1


def cmd_memory_v2_consolidate(args: argparse.Namespace) -> int:
    client, repo, _, _, _meta = _open_stack(args)
    try:
        result = MemoryConsolidator(repo).consolidate(robot_id=getattr(args, "robot_id", None))
        output = vars(result)
    finally:
        _close(client)
    _emit(output, indent=2, ensure_ascii=False)
    return 0


def cmd_memory_v2_forget(args: argparse.Namespace) -> int:
    """Delete a memory and sync the vector index."""
    client, repo, vector, _, _meta = _open_stack(args, with_vector=True)
    try:
        item = repo.get(args.memory_id)
        if item is None:
            _emit({"deleted": False, "reason": "not found"})
            return 1
        client.delete("memory_items", args.memory_id)
        for evidence in repo.evidence_for(args.memory_id):
            client.delete("memory_evidence", evidence.evidence_id)
        if isinstance(client, SeekDBRetrievalStore):
            # The server-side embedder re-indexes on delete; nudge visibility.
            client.refresh_index("memory_items")
            from rosclaw.storage.versioned_projection import ActiveProjection

            ActiveProjection(client).project_delete(args.memory_id)
            index_deleted = True
        else:
            index_deleted = EmbeddingIndexManager(client, vector).on_memory_deleted(args.memory_id)
        output = {"deleted": True, "memory_id": args.memory_id, "index_synced": index_deleted}
    finally:
        _close(client)
    _emit(output, indent=2)
    return 0


def cmd_memory_v2_distill(args: argparse.Namespace) -> int:
    """Distill a practice session into Memory 2.0."""
    client, repo, _, _, _meta = _open_stack(args)
    try:
        gate = MemoryWriteGate(repo)
        result = distill_session_dir(args.session_dir, gate=gate, repository=repo)
        output = {
            "practice_id": result.practice_id,
            "candidates": result.candidates,
            "stored": result.stored,
            "merged": result.merged,
            "updated": result.updated,
            "ignored": result.ignored,
            "quarantined": result.quarantined,
        }
    finally:
        _close(client)
    _emit(output, indent=2, ensure_ascii=False)
    return 0


def cmd_memory_v2_index_status(args: argparse.Namespace) -> int:
    client, repo, vector, _, _meta = _open_stack(args, with_vector=True)
    try:
        if isinstance(client, SeekDBRetrievalStore):
            output = {
                "mode": "seekdb_native_server_side",
                "detail": (
                    "embedding is computed by the SeekDB server-side embedder; "
                    "there is no local TF-IDF index registry"
                ),
                "memory_items": client.embedding_info("memory_items"),
                "count": client.count("memory_items"),
            }
        elif isinstance(client, SQLiteStructuredStore):
            output = EmbeddingIndexManager(client, vector).status()
        else:
            output = {"mode": "unsupported", "backend": type(client).__name__}
    finally:
        _close(client)
    _emit(output, indent=2, ensure_ascii=False, default=str)
    return 0


def cmd_memory_v2_index_describe(args: argparse.Namespace) -> int:
    """Truth fields for a versioned multilingual index (数据库优化v3 §13):
    backend, collection, embedding model + revision + dimension,
    analyzer, vector source, score semantics, reranker, fallback state."""
    client, _, _, _, _meta = _open_stack(args)
    exit_code = 0
    try:
        from rosclaw.embedding.registry import get_provider
        from rosclaw.storage.versioned_collections import VersionedCollectionManager

        if not isinstance(client, SeekDBRetrievalStore):
            output = {
                "ok": False,
                "error": "versioned multilingual indexes require a native SeekDB backend",
                "backend": type(client).__name__,
            }
            exit_code = 2
        else:
            provider = get_provider(args.profile, cache_path=args.cache or None)
            mgr = VersionedCollectionManager(client, provider)
            output = mgr.describe(args.logical)
            output["requested_provider_health"] = (
                provider.health()
                if getattr(args, "probe_provider", False)
                else {"checked": False, "reason": "use --probe-provider to load and test the model"}
            )
    finally:
        _close(client)
    _emit(output, indent=2, ensure_ascii=False, default=str)
    return exit_code


def cmd_memory_v2_index_rebuild(args: argparse.Namespace) -> int:
    client, repo, vector, _, _meta = _open_stack(args, with_vector=True)
    try:
        if isinstance(client, SeekDBRetrievalStore):
            client.refresh_index("memory_items")
            output = {
                "rebuilt": False,
                "mode": "seekdb_native_server_side",
                "detail": (
                    "server-side embedding is automatic on write; "
                    "issued refresh_index instead of a local TF-IDF rebuild"
                ),
            }
        elif isinstance(client, SQLiteStructuredStore):
            embedder = TfidfEmbedder()
            items = repo.query(limit=200000)
            manager = EmbeddingIndexManager(client, vector)
            record = manager.build(items, embedder)
            output = {"rebuilt": True, "index": record}
        else:
            output = {"rebuilt": False, "mode": "unsupported", "backend": type(client).__name__}
    finally:
        _close(client)
    _emit(output, indent=2, ensure_ascii=False, default=str)
    return 0


def cmd_memory_v2_benchmark(args: argparse.Namespace) -> int:
    import subprocess

    module_path = Path(__file__).resolve()
    candidates = [
        module_path.parents[2] / "benchmarks" / "memory" / "run_benchmark.py",
        module_path.parents[3] / "benchmarks" / "memory" / "run_benchmark.py",
        module_path.parents[4] / "benchmarks" / "memory" / "run_benchmark.py",
    ]
    script = next((candidate for candidate in candidates if candidate.is_file()), None)
    if script is None:
        searched = ", ".join(str(candidate) for candidate in candidates)
        print(f"benchmark harness not found (searched: {searched})", file=sys.stderr)
        return 1
    return subprocess.call([sys.executable, str(script)])


def cmd_memory_v2_index_sync(args: argparse.Namespace) -> int:
    """Catch up the ACTIVE physical collection to the source of truth (v4 §3.8).

    Repairs projection lag: memories written while no ACTIVE pointer existed,
    or whose projection failed (provider unavailable), are embedded and
    upserted; rows whose memory is no longer active are removed.
    """
    client, repo, _, _, _meta = _open_stack(args)
    exit_code = 0
    try:
        if not isinstance(client, SeekDBRetrievalStore):
            _emit(
                {
                    "ok": False,
                    "error": "index sync requires a native SeekDB backend",
                    "backend": type(client).__name__,
                },
                indent=2,
                ensure_ascii=False,
            )
            return 2
        from rosclaw.embedding.registry import get_provider
        from rosclaw.memory.runtime_retrieval import (
            ActiveCollectionResolver,
            ActiveIndexUnavailableError,
        )
        from rosclaw.storage.versioned_projection import catch_up_collection

        logical = getattr(args, "logical", "memory_items")
        try:
            descriptor = ActiveCollectionResolver(client).resolve(logical)
        except ActiveIndexUnavailableError as exc:
            _emit({"ok": False, "reason": exc.reason, "detail": exc.detail}, indent=2)
            return 2
        provider = get_provider(descriptor.embedding_profile_id)
        report = catch_up_collection(
            client,
            repo,
            logical,
            descriptor.physical_collection,
            provider,
        )
        output = {"ok": True, **report}
    finally:
        _close(client)
    _emit(output, indent=2, ensure_ascii=False, default=str)
    return exit_code


def cmd_memory_v2_index_rollback(args: argparse.Namespace) -> int:
    """Roll the ACTIVE pointer back to the previous generation (v4 §3.8).

    The OLD collection is never assumed current: catch-up against the
    source of truth runs first and the pointer switch aborts if the
    catch-up cannot verify.
    """
    client, repo, _, _, _meta = _open_stack(args)
    try:
        if not isinstance(client, SeekDBRetrievalStore):
            _emit(
                {
                    "ok": False,
                    "error": "index rollback requires a native SeekDB backend",
                    "backend": type(client).__name__,
                },
                indent=2,
                ensure_ascii=False,
            )
            return 2
        from rosclaw.embedding.registry import get_provider
        from rosclaw.storage.versioned_collections import VersionedCollectionManager
        from rosclaw.storage.versioned_projection import (
            catch_up_collection,
            descriptor_for_row,
        )

        logical = getattr(args, "logical", "memory_items")

        def _catch_up(target_row: dict) -> None:
            descriptor = descriptor_for_row(target_row, logical)
            provider = get_provider(descriptor.embedding_profile_id)
            catch_up_collection(client, repo, logical, descriptor.physical_collection, provider)

        # Provider for the post-switch verify: resolved after the pointer
        # flip is known; the manager verifies with require_provider_match=False.
        mgr = VersionedCollectionManager(client, None)
        restored = mgr.rollback(logical, catch_up=_catch_up)
        output = {
            "ok": True,
            "active_collection": restored.get("physical_collection"),
            "embedding_profile_id": restored.get("embedding_profile_id"),
            "activated_at": restored.get("activated_at"),
            "catch_up": "completed",
        }
        _emit(output, indent=2, ensure_ascii=False, default=str)
        return 0
    except Exception as exc:  # noqa: BLE001
        _emit({"ok": False, "error": str(exc)}, indent=2, ensure_ascii=False)
        return 2
    finally:
        _close(client)


def _add_backend_arguments(p: Any) -> None:
    """Add StoreFactory backend selection args to a v2 parser."""
    p.add_argument(
        "--backend",
        choices=["sqlite", "seekdb_embedded", "seekdb_server", "mysql", "memory"],
        default=None,
        help="Knowledge-store backend (default: sqlite at --v2-path, or derived from --seekdb-url)",
    )
    p.add_argument(
        "--seekdb-url",
        default=None,
        help="Backend DSN, e.g. seekdb://root@127.0.0.1:2881/rosclaw (or ROSCLAW_SEEKDB_URL)",
    )


def _read_current_body(*, timeout_sec: float) -> dict[str, Any]:
    from rosclaw.daemon.client import DaemonClient, DaemonClientError

    try:
        inventory = DaemonClient(timeout_sec=timeout_sec).get_capability_inventory()
        body = inventory["body"]
        observation = inventory["observation"]
        if inventory.get("inventory_owner") == "rosclawd" and body.get("configured"):
            # Sense does not classify live ROS sources by execution domain.
            return {
                "body_id": body.get("instance_id"),
                "body_snapshot_hash": body.get("body_snapshot_hash"),
                "evidence_domain": "REPLAY" if observation["state"] == "replay" else None,
                "observation_state": observation["state"],
                "age_ms": observation.get("age_ms"),
                "source": observation.get("source"),
                "daemon_instance_id": inventory.get("daemon_instance_id"),
            }
    except (DaemonClientError, OSError, KeyError, TypeError):
        pass
    return {}


def cmd_memory_action_receipt(args: argparse.Namespace) -> int:
    from pymysql import Error as SQLError

    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    scope = os.environ.get("ROSCLAW_MEMORY_SCOPE")
    url = os.environ.get("ROSCLAW_MEMORY_SEEKDB_URL")
    if not scope or not url:
        print(json.dumps({"status": "HISTORY_CONNECTION_NOT_CONFIGURED"}))
        return 2

    store = None
    try:
        store = SeekDBSQLStore(url, pool_size=1, connect_timeout=2, read_timeout=2)
        facade = build_retrieval_facade()
        query = {
            "trusted_scope_id": scope,
            "body_id": args.body,
            "action_id": args.action_id,
            "evidence_domain": args.domain,
        }
        if getattr(args, "compare_current_body", False):
            result = facade.compare_body_history(
                store, live_body_state=_read_current_body(timeout_sec=2), **query
            )
        else:
            result = facade.retrieve_action_receipt(store, **query)
    except ValueError:
        result = {"status": "HISTORY_QUERY_INVALID"}
    except (SQLError, OSError):
        result = {"status": "HISTORY_UNAVAILABLE"}
    finally:
        if store is not None:
            store.disconnect()
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "FOUND" else 1


def cmd_memory_physical(args: argparse.Namespace) -> int:
    from math import ceil

    from rosclaw.memory.runtime_retrieval.physical import PhysicalMemoryQuery, RecordingWindow
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    scope = os.environ.get("ROSCLAW_MEMORY_SCOPE")
    url = os.environ.get("ROSCLAW_MEMORY_SEEKDB_URL")
    recordings_root = os.environ.get("ROSCLAW_PRACTICE_DATA_ROOT")
    if not scope:
        _emit({"status": "MEMORY_SCOPE_NOT_CONFIGURED"})
        return 2

    try:
        query = PhysicalMemoryQuery(
            body_id=args.body,
            allowed_domains=args.domain,
            purpose=args.purpose,
            action_id=args.action_id,
            recording_id=args.recording_id,
            recording_window=(
                RecordingWindow.model_validate_json(args.recording_window)
                if args.recording_window is not None
                else None
            ),
            compare_current_body=args.compare_current_body,
            max_experts=args.max_experts,
            max_bytes=args.max_bytes,
            top_k=args.top_k,
            timeout_ms=args.timeout_ms,
        )
        timeout_sec = ceil(query.timeout_ms / 1000)

        class ReadOnlySQL:
            # Each bounded reader closes its own connection even when the response deadline passed.
            @contextlib.contextmanager
            def _connection(self):
                store = SeekDBSQLStore(
                    url,
                    pool_size=1,
                    connect_timeout=timeout_sec,
                    read_timeout=timeout_sec,
                    write_timeout=timeout_sec,
                )
                try:
                    yield store
                finally:
                    store.disconnect()

            def read_receipt_facts(self, filters: dict[str, str]) -> list[dict]:
                with self._connection() as store:
                    return store.read_receipt_facts(filters)

            def read_practice_recording_fact(self, *, scope_id: str, fact_id: str) -> dict | None:
                with self._connection() as store:
                    return store.read_practice_recording_fact(scope_id=scope_id, fact_id=fact_id)

        result = build_retrieval_facade().retrieve_physical(
            query,
            trusted_scope_id=scope,
            store=ReadOnlySQL() if url is not None else None,
            current_body=lambda: _read_current_body(timeout_sec=query.timeout_ms / 1000),
            recordings_root=Path(recordings_root) if recordings_root else None,
        )
    except ValueError:
        _emit({"status": "PHYSICAL_MEMORY_QUERY_INVALID"})
        return 2
    _emit(result, ensure_ascii=False)
    return 0 if result["status"] in {"FOUND", "PARTIAL"} else 1


def cmd_memory_procedure(args: argparse.Namespace) -> int:
    scope = os.environ.get("ROSCLAW_MEMORY_SCOPE")
    home = resolve_home()
    config = load_rosclaw_yaml(home)
    memory = config.get("memory") if isinstance(config, dict) else None
    release_config = memory.get("procedural_release") if isinstance(memory, dict) else None
    required = ("registry", "reviewer_public_key", "holdout_public_key", "stress_public_key")
    unavailable = {"authorization_granted": False, "usable_for_real_execution": False}
    if (
        not scope
        or not isinstance(release_config, dict)
        or any(
            not isinstance(release_config.get(key), str) or not release_config[key].strip()
            for key in required
        )
    ):
        _emit({**unavailable, "status": "RELEASE_CONNECTION_NOT_CONFIGURED"})
        return 2

    try:
        from rosclaw.simforge.champion_registry import SimulationChampionRegistry
        from rosclaw.simforge.release_approval import read_release_text

        paths = {key: home / "config" / Path(release_config[key]).expanduser() for key in required}
        registry = SimulationChampionRegistry(
            root=paths["registry"],
            source_checkout=Path(__file__).resolve().parents[3],
            reviewer_public_key=read_release_text(paths["reviewer_public_key"]),
            holdout_public_key=read_release_text(paths["holdout_public_key"]),
            stress_public_key_path=paths["stress_public_key"],
            create=False,
        )
        result = build_retrieval_facade().retrieve_active_procedure(
            registry,
            trusted_scope_id=scope,
            skill_id=args.skill_id,
            body_id=args.body,
            body_snapshot_hash=args.body_snapshot_hash,
            evidence_domain=args.domain,
        )
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        result = {**unavailable, "status": "RELEASE_UNAVAILABLE"}
    _emit(result, indent=2 if args.json else None)
    return 0 if result["status"] == "FOUND" else 1


def register_memory_v2_commands(memory_subparsers: Any) -> None:
    """Register Memory 2.0 subcommands into the existing memory group."""
    p = memory_subparsers.add_parser(
        "active", help="Show the canonical ACTIVE index + serving path (v2, PR-MEM-5)"
    )
    p.add_argument("--logical", default="memory_items")
    p.add_argument(
        "--probe-provider",
        action="store_true",
        help="also resolve the pinned provider and include its health probe",
    )
    p.add_argument("--v2-path", default=None)
    _add_backend_arguments(p)
    p.set_defaults(v2_handler=cmd_memory_v2_active)

    from rosclaw.kernel.contracts import EvidenceDomain

    p = memory_subparsers.add_parser(
        "action-receipt", help="Read a scoped historical action receipt"
    )
    p.add_argument("action_id")
    p.add_argument("--body", required=True)
    p.add_argument("--domain", choices=list(EvidenceDomain), required=True)
    p.add_argument(
        "--compare-current-body",
        action="store_true",
        help="Compare the receipt's body revision with the current daemon inventory",
    )
    p.set_defaults(v2_handler=cmd_memory_action_receipt)

    p = memory_subparsers.add_parser("physical", help="Read exact physical evidence within a scope")
    p.add_argument("--body", required=True)
    p.add_argument("--domain", action="append", choices=[*EvidenceDomain, "UNKNOWN"], required=True)
    p.add_argument("--purpose", choices=["DIAGNOSIS", "HISTORY", "PLAN"], default="DIAGNOSIS")
    p.add_argument("--action-id")
    p.add_argument("--recording-id", help="Sealed Practice fact ID, requiring --domain UNKNOWN")
    p.add_argument("--recording-window", help="JSON selector for an exact MCAP window")
    p.add_argument("--compare-current-body", action="store_true")
    p.add_argument("--max-experts", type=int, default=3)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-bytes", type=int, default=16000)
    p.add_argument("--timeout-ms", type=int, default=1500)
    p.set_defaults(v2=True, v2_handler=cmd_memory_physical)

    p = memory_subparsers.add_parser(
        "procedure",
        help="Read a verified active procedure for an exact simulation body",
        description="Read the active ContactPush simulation release and its signed provenance.",
        epilog=(
            "Set ROSCLAW_MEMORY_SCOPE to simforge:<approved registry ID>. Configure registry, "
            "reviewer_public_key, holdout_public_key, and stress_public_key in "
            "memory.procedural_release in the ROSClaw home config/rosclaw.yaml."
        ),
    )
    p.add_argument("skill_id", help="Published skill identifier, currently contact_push_v3")
    p.add_argument("--body", required=True, help="Exact simulation body identifier")
    p.add_argument("--body-snapshot-hash", required=True, help="Exact simulation body digest")
    p.add_argument("--domain", choices=list(EvidenceDomain), required=True)
    p.add_argument("--json", action="store_true", help="Pretty-print the JSON result")
    p.set_defaults(v2=True, v2_handler=cmd_memory_procedure)

    p = memory_subparsers.add_parser("verify", help="Verify all memories are traceable (v2)")
    p.add_argument("--v2-path", default=None, help="SQLite knowledge store path")
    _add_backend_arguments(p)
    p.set_defaults(v2_handler=cmd_memory_v2_verify)

    p = memory_subparsers.add_parser("consolidate", help="Run memory consolidation (v2)")
    p.add_argument("--robot-id", default=None)
    p.add_argument("--v2-path", default=None)
    _add_backend_arguments(p)
    p.set_defaults(v2_handler=cmd_memory_v2_consolidate)

    p = memory_subparsers.add_parser("forget", help="Delete a memory and sync the index (v2)")
    p.add_argument("memory_id")
    p.add_argument("--v2-path", default=None)
    _add_backend_arguments(p)
    p.set_defaults(v2_handler=cmd_memory_v2_forget)

    p = memory_subparsers.add_parser("distill", help="Distill a practice session into memory (v2)")
    p.add_argument("session_dir", help="Practice session directory")
    p.add_argument("--v2-path", default=None)
    _add_backend_arguments(p)
    p.set_defaults(v2_handler=cmd_memory_v2_distill)

    p = memory_subparsers.add_parser("index", help="Embedding index operations (v2)")
    index_sub = p.add_subparsers(dest="index_command")
    pi = index_sub.add_parser("status", help="Index registry status")
    pi.add_argument("--v2-path", default=None)
    _add_backend_arguments(pi)
    pi.set_defaults(v2_handler=cmd_memory_v2_index_status)
    pi = index_sub.add_parser("rebuild", help="Rebuild the embedding index")
    pi.add_argument("--v2-path", default=None)
    _add_backend_arguments(pi)
    pi.set_defaults(v2_handler=cmd_memory_v2_index_rebuild)
    pi = index_sub.add_parser(
        "describe", help="Versioned multilingual index truth fields (profile, analyzer, registry)"
    )
    pi.add_argument("--v2-path", default=None)
    pi.add_argument("--logical", default="memory_items")
    pi.add_argument("--profile", default="qwen3_06b_1024_v1")
    pi.add_argument("--cache", default=None, help="embedding cache sqlite path (optional)")
    pi.add_argument(
        "--probe-provider",
        action="store_true",
        help="load the requested local model and include a health probe",
    )
    _add_backend_arguments(pi)
    pi.set_defaults(v2_handler=cmd_memory_v2_index_describe)
    pi = index_sub.add_parser(
        "sync", help="Catch up the ACTIVE physical collection to the source of truth (PR-MEM-5)"
    )
    pi.add_argument("--v2-path", default=None)
    pi.add_argument("--logical", default="memory_items")
    _add_backend_arguments(pi)
    pi.set_defaults(v2_handler=cmd_memory_v2_index_sync)
    pi = index_sub.add_parser(
        "rollback",
        help="Roll ACTIVE back to the previous generation (catch-up enforced, PR-MEM-5)",
    )
    pi.add_argument("--v2-path", default=None)
    pi.add_argument("--logical", default="memory_items")
    _add_backend_arguments(pi)
    pi.set_defaults(v2_handler=cmd_memory_v2_index_rollback)

    p = memory_subparsers.add_parser("benchmark", help="Run the retrieval benchmark (v2)")
    p.set_defaults(v2_handler=cmd_memory_v2_benchmark)


def extend_legacy_memory_parsers(
    status_parser: Any, query_parser: Any, explain_parser: Any
) -> None:
    """Add ``--v2`` routing flags to the legacy memory subcommands."""
    status_parser.add_argument("--v2", action="store_true", help="Use Memory 2.0 status")
    status_parser.add_argument("--v2-path", default=None)
    _add_backend_arguments(status_parser)
    status_parser.set_defaults(v2_handler=cmd_memory_v2_status)

    query_parser.add_argument("--v2", action="store_true", help="Use Memory 2.0 hybrid retrieval")
    query_parser.add_argument("--v2-path", default=None)
    query_parser.add_argument("--type", action="append", help="Memory type filter (v2)")
    query_parser.add_argument("--tenant-id", default=None)
    query_parser.add_argument("--project-id", default=None)
    query_parser.add_argument("--site-id", default=None)
    query_parser.add_argument("--robot-id", default=None)
    query_parser.add_argument("--body-id", default=None)
    query_parser.add_argument("--task-id", default=None)
    query_parser.add_argument("--no-vector", action="store_true")
    query_parser.add_argument("--safety-filter", action="store_true")
    query_parser.add_argument(
        "--purpose",
        choices=[p.value for p in RetrievalPurpose],
        default=RetrievalPurpose.HUMAN_SEARCH.value,
        help="retrieval purpose (v4 §3.2): selects cross-body and reranker policy",
    )
    query_parser.add_argument(
        "--reranker",
        action="store_true",
        help="apply the pinned Qwen3 reranker post-fusion (loads the local model)",
    )
    _add_backend_arguments(query_parser)
    query_parser.set_defaults(v2_handler=cmd_memory_v2_query)

    explain_parser.add_argument("--v2", action="store_true", help="Use Memory 2.0 explain")
    explain_parser.add_argument("--v2-path", default=None)
    explain_parser.add_argument("--memory-id", default=None, help="Memory id (v2)")
    explain_parser.add_argument("--text", default="", help="Query text (v2)")
    explain_parser.add_argument("--tenant-id", default=None)
    explain_parser.add_argument("--project-id", default=None)
    explain_parser.add_argument("--site-id", default=None)
    explain_parser.add_argument("--robot-id", default=None)
    explain_parser.add_argument("--no-vector", action="store_true")
    explain_parser.add_argument(
        "--purpose",
        choices=[p.value for p in RetrievalPurpose],
        default=RetrievalPurpose.HUMAN_SEARCH.value,
        help="retrieval purpose (v4 §3.2)",
    )
    explain_parser.add_argument(
        "--reranker",
        action="store_true",
        help="apply the pinned Qwen3 reranker post-fusion (loads the local model)",
    )
    _add_backend_arguments(explain_parser)
    explain_parser.set_defaults(v2_handler=cmd_memory_v2_explain)
