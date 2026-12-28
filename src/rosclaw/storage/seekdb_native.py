"""Native SeekDB backend via pyseekdb (PR-SDB-1, §7).

``SeekDBRetrievalStore`` implements the :class:`StructuredStore` knowledge-store
interface on top of native SeekDB collections — one collection per knowledge
table.  Records live as collection metadata; the local pinned MiniLM
provider vectorizes the document text, giving:

* native vector search (:meth:`similar`);
* native BM25 full-text (``hybrid_search`` ``where_document.$contains``);
* native metadata filters (``where``);
* native RRF hybrid fusion on server deployments (:meth:`hybrid_search`);
* deterministic RRF over two engine-filtered legs on embedded pyseekdb 1.3.0.

Nothing here is a Python full-table scan masquerading as native SeekDB:
relational ``query()`` with filters uses SeekDB's own metadata filtering;
when an ``order_by`` is requested the result is sorted client-side *after*
the filtered fetch, which is documented in the docstring.

Two deployments share the class:

* embedded — ``SeekDBRetrievalStore(path="~/.rosclaw/data/seekdb")``;
* server — ``SeekDBRetrievalStore(host=..., port=2881, user=..., password=...)``
  (also works against OceanBase, which speaks the same protocol).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

from rosclaw.memory.seekdb_client import StructuredStore, projection_destination
from rosclaw.storage.seekdb_compat import detect_capabilities, log_capabilities

if TYPE_CHECKING:
    from rosclaw.embedding.minilm import MiniLMProvider

# ADR-0010 compat (PR-DF-01): keep the pre-rename module attribute
SeekDBClient = StructuredStore


logger = logging.getLogger("rosclaw.storage.seekdb_native")

# Build records, active pointers and watermarks are metadata, never search documents.
REGISTRY_TABLE = "projection_registry"
_EMBEDDED_PATH_LOCK = Lock()
_EMBEDDED_PROCESS_TARGET: tuple[str, str] | None = None

# Fields whose text is used as the embedding document, per table family.
# Task/outcome fields lead: without them the episode document degrades to an
# opaque ``artifact_uri=...`` key-value dump, which is useless for retrieval
# (found while decomposing a CJK-vs-English BM25 check on the RPS episodes).
_TEXT_FIELDS = (
    "title",
    "document",
    "content",
    "instruction",
    "description",
    "summary",
    "task_name",
    "task_id",
    "task",
    "skill_id",
    "outcome",
    "result",
    "error_details",
    "subject",
    "predicate",
    "object",
    "condition",
    "action",
    "name",
    "root_cause",
    "recovery_hint",
    "hypothesis",
    "rejection_reason",
)


def _require_pyseekdb():
    try:
        import pyseekdb
    except ImportError as exc:  # pragma: no cover - depends on optional dep
        raise ImportError(
            "pyseekdb is required for the native SeekDB backend. "
            "Install it with: pip install 'rosclaw[seekdb]' (or pip install pyseekdb)"
        ) from exc
    _warn_on_unvalidated_pyseekdb(pyseekdb)
    return pyseekdb


def _validate_sdk_once() -> None:
    """PR-SDB-140-1: process-wide fail-fast on the known-bad SDK.

    Runs at most once per process; the known-bad raise happens on the FIRST
    native-store construction, never mid-query.
    """
    global _sdk_validated
    if _sdk_validated:
        return
    from rosclaw.storage.seekdb_compat import (
        installed_distribution_version,
        validate_sdk_version,
    )

    validate_sdk_version(installed_distribution_version("pyseekdb"))
    _sdk_validated = True


_sdk_validated = False


_warned_pyseekdb_version = False


def _warn_on_unvalidated_pyseekdb(pyseekdb: Any) -> None:
    """One-time startup warning when the SDK is outside the validated matrix.

    pyseekdb 1.4.0 is known-incompatible with the embedded engine (broken
    SQL generation).  We warn loudly at connect time instead of failing
    later with opaque engine errors.
    """
    global _warned_pyseekdb_version
    if _warned_pyseekdb_version:
        return
    _warned_pyseekdb_version = True
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            installed = version("pyseekdb")
        except PackageNotFoundError:
            return
    except Exception:  # noqa: BLE001
        return
    from rosclaw.storage.seekdb_compat import (
        CANDIDATE_SDK_VERSIONS,
        VALIDATED_SDK_VERSIONS,
        validate_sdk_version,
    )

    # PR-SDB-140-1: the matrix lives in seekdb_compat now.  Known-bad raises
    # (fail fast); untested warns.  The once-per-process guard above stays.
    validate_sdk_version(installed)
    validated = VALIDATED_SDK_VERSIONS | CANDIDATE_SDK_VERSIONS
    del validated  # matrix display owned by seekdb_compat


def _is_collection_not_found(exc: Exception) -> bool:
    """True only when pyseekdb reports the collection itself is missing.

    pyseekdb raises plain ``ValueError``/``RuntimeError`` for most SDK
    failures; the missing-collection shapes observed on the real engine
    are::

        RuntimeError  OB_TABLE_NOT_EXIST(1146): Table ... doesn't exist
        ValueError    Collection ('x') not found: Table('...') not exists
        ValueError    Collection 'x' does not exist

    Anything else — including ``OB_ERR_BAD_DATABASE(1049)`` (unknown
    database), auth, permission, network, SQL syntax — must NOT be
    treated as a missing collection (数据库优化v3 §2.4).
    """
    msg = str(exc)
    lowered = msg.lower()
    if "OB_ERR_BAD_DATABASE" in msg or "(1049)" in msg:
        return False
    return (
        "OB_TABLE_NOT_EXIST" in msg
        or "(1146)" in msg
        or (
            ("collection" in lowered or "table" in lowered)
            and any(
                marker in lowered
                for marker in ("not found", "not exists", "doesn't exist", "does not exist")
            )
        )
    )


def _is_database_exists(exc: Exception) -> bool:
    """True only for the benign 'database already exists' condition."""
    msg = str(exc).lower()
    return "ob_err_database_exist" in msg or ("database" in msg and "already exists" in msg)


class UnsupportedOperationError(RuntimeError):
    """Raised when a backend cannot honor the requested semantics.

    数据库优化v3 §2.3 — never wrap a partial/client-side approximation
    as if it were the global operation.
    """


class SeekDBRetrievalStore(StructuredStore):
    """Native SeekDB knowledge store (embedded or server)."""

    def __init__(
        self,
        *,
        path: str | None = None,
        host: str | None = None,
        port: int = 2881,
        user: str = "",
        password: str = "",
        database: str = "rosclaw",
        protocol: str | None = None,
        unix_socket: str | None = None,
        provision: bool = False,
    ):
        if path is None and host is None and unix_socket is None:
            raise ValueError(
                "SeekDBRetrievalStore requires either path (embedded) or host (server)"
            )
        if path is None and not user:
            raise ValueError("SeekDB server retrieval requires an explicit user")
        self._provision = provision or path is not None
        self._path = path
        self._host = host
        self._port = port
        self._user = user
        self._password = password
        self._database = database
        # PR-SDB-140-5 (P0-7): 1.4 local-runtime connection_options() may be
        # a Unix socket, not host/port.  It is the instance's identity —
        # carried through to the client, never dropped for a default TCP
        # endpoint.
        self._unix_socket = unix_socket
        self._client: Any | None = None
        self._client_stack: ExitStack | None = None
        self._collections: dict[str, Any] = {}
        self._capabilities: Any | None = None
        self._minilm: MiniLMProvider | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def projection_destination(self) -> str:
        """Direct native writes carry payloads, never SQL change notifications."""
        return "index:" + projection_destination(
            host=self._host, port=self._port, database=self._database,
            unix_socket=self._unix_socket, path=self._path,
        )

    def connect(self) -> None:
        if self._client is not None:
            return
        _validate_sdk_once()
        pyseekdb = _require_pyseekdb()
        if self._path is not None:
            self._claim_embedded_target()
            with pyseekdb.AdminClient(path=self._path) as admin:
                self._ensure_database(admin)
            client_context = pyseekdb.Client(path=self._path, database=self._database)
        else:
            # When the runtime gave us a Unix socket, pymysql uses it and
            # host is cosmetic — pyseekdb passes **kwargs to pymysql.
            import pymysql

            endpoint: dict[str, Any] = {
                "host": self._host or "localhost",
                "port": self._port,
                "user": self._user,
                "password": self._password,
                "connect_timeout": 5,
                "read_timeout": 10,
                "write_timeout": 10,
            }
            if self._unix_socket:
                endpoint["unix_socket"] = self._unix_socket
            if self._provision:
                with pyseekdb.AdminClient(**endpoint) as admin:
                    self._ensure_database(admin)

            # Some SDK versions return [] from list_collections even when the
            # server rejected the database selection. Verify the exact schema
            # before publishing a usable client. The probe requires no DDL.
            with (
                pymysql.connect(database=self._database, **endpoint) as connection,
                connection.cursor() as cursor,
            ):
                cursor.execute("SELECT DATABASE()")
                if cursor.fetchone() != (self._database,):
                    raise ConnectionError("SeekDB retrieval schema mismatch")
            client_context = pyseekdb.Client(database=self._database, **endpoint)
        stack = ExitStack()
        try:
            self._client = stack.enter_context(client_context)
            self._client_stack = stack
            self._wait_ready()
        except BaseException:
            self._client = None
            self._client_stack = None
            stack.close()
            raise
        self._capabilities = detect_capabilities(path=self._path, host=self._host)
        log_capabilities(self._capabilities)
        logger.info(
            "SeekDBRetrievalStore connected (%s, database=%s)",
            f"embedded:{self._path}" if self._path else f"server:{self._host}:{self._port}",
            self._database,
        )

    @property
    def capabilities(self) -> Any:
        """Detected after connect(); None before (PR-SDB-140-1)."""
        return self._capabilities

    def _claim_embedded_target(self) -> None:
        """Prevent pylibseekdb from silently reusing another process-global target."""
        if self._path is None:
            return
        path = str(Path(self._path).resolve())
        target = (path, self._database)
        global _EMBEDDED_PROCESS_TARGET
        with _EMBEDDED_PATH_LOCK:
            if _EMBEDDED_PROCESS_TARGET is None:
                _EMBEDDED_PROCESS_TARGET = target
            elif target != _EMBEDDED_PROCESS_TARGET:
                claimed_path, claimed_database = _EMBEDDED_PROCESS_TARGET
                raise RuntimeError(
                    "pylibseekdb supports one embedded path/database target per process; "
                    f"this process already uses path={claimed_path!r}, "
                    f"database={claimed_database!r} and cannot open path={path!r}, "
                    f"database={self._database!r}. Reuse the existing target or start "
                    "a separate process."
                )
        self._path = path

    def _wait_ready(self, timeout_s: float = 30.0) -> None:
        """Block until the (embedded) engine answers catalog queries.

        The embedded SeekDB engine opens asynchronously; under load (full
        suite) early catalog calls can hit a not-yet-ready engine and lose
        writes or report missing collections.  Probe with retries so callers
        never see a half-open engine.
        """
        import time

        deadline = time.monotonic() + timeout_s
        last_exc: Exception | None = None
        while time.monotonic() < deadline:
            try:
                self._client.list_collections()
                return
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(0.5)
        raise RuntimeError(
            f"SeekDBRetrievalStore engine not ready within {timeout_s}s: {last_exc}"
        ) from last_exc

    def _ensure_database(self, admin: Any) -> None:
        try:
            admin.create_database(self._database)
            logger.info("Created SeekDB database %s", self._database)
        except Exception as exc:
            # 数据库优化v3 §2.4: only "already exists" is benign; auth,
            # permission and network failures must surface immediately.
            if not _is_database_exists(exc):
                raise
            logger.debug("create_database(%s): already exists", self._database)

    def is_connected(self) -> bool:
        return self._client is not None

    def disconnect(self) -> None:
        stack = self._client_stack
        self._client = None
        self._client_stack = None
        self._collections = {}
        if stack is not None:
            stack.close()

    # ------------------------------------------------------------------
    # Collections
    # ------------------------------------------------------------------

    def _collection(self, table: str) -> Any:
        if table in self._collections:
            return self._collections[table]
        client = self._client
        if client is None:
            raise RuntimeError("SeekDBRetrievalStore is not connected")
        try:
            collection = client.get_collection(table)
        except Exception as exc:
            # 数据库优化v3 §2.4: only a genuine "collection not found" may
            # trigger creation.  Auth/permission/network/unknown failures
            # must surface, never masquerade as a missing collection.
            if not _is_collection_not_found(exc):
                raise
            if not self._provision:
                if table == REGISTRY_TABLE:
                    raise ConnectionError("SeekDB index registry not provisioned") from exc
                raise
            collection = client.create_collection(name=table)
        self._collections[table] = collection
        return collection

    @staticmethod
    def _document_text(record: dict) -> str:
        # Text fields from the top level AND the nested metadata dict — the
        # episode schema nests task_name/session info under ``metadata``, and
        # without looking inside, the document degenerates to an opaque
        # ``artifact_uri=...`` dump (useless for both BM25 and embedding).
        metadata = record.get("metadata")
        sources = [record]
        if isinstance(metadata, dict):
            sources.append(metadata)
        seen: set[str] = set()
        parts: list[str] = []
        for source in sources:
            for key in _TEXT_FIELDS:
                value = source.get(key)
                if value and str(value) not in seen:
                    seen.add(str(value))
                    parts.append(str(value))
        if parts:
            return "\n".join(parts)
        # Fallback: embed a compact dump so every record is searchable.
        return " ".join(
            f"{key}={value}" for key, value in sorted(record.items()) if value is not None
        )

    @staticmethod
    def _metadata(record: dict) -> dict[str, Any]:
        """Collection metadata must be JSON-primitive."""
        meta: dict[str, Any] = {}
        for key, value in record.items():
            if value is None or isinstance(value, (str, int, float, bool)):
                meta[key] = value
            else:
                import json

                meta[key] = json.dumps(value, ensure_ascii=False)
        return meta

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def _local_vectors(self, collection: Any, texts: list[str]) -> dict[str, Any]:
        """Supply explicit vectors so the default SDK embedder cannot fetch weights."""
        ef = getattr(collection, "embedding_function", None)
        if getattr(ef, "model_name", None) != "all-MiniLM-L6-v2":
            return {}
        # A custom encoder may reuse the same display name with other weights.
        from pyseekdb import DefaultEmbeddingFunction

        from rosclaw.embedding.minilm import MiniLMProvider

        if type(ef) is not DefaultEmbeddingFunction:
            return {}

        if self._minilm is None:
            self._minilm = MiniLMProvider()
        return {"embeddings": self._minilm.encode_documents(texts)}

    def _vector_query(self, collection: Any, text: str) -> dict[str, Any]:
        vectors = self._local_vectors(collection, [text])
        if vectors:
            return {"query_embeddings": vectors["embeddings"]}
        return {"query_texts": [text]}

    def _upsert(self, table: str, records: list[dict]) -> list[str]:
        import uuid

        ids = [str(row.get("id") or row.get("memory_id") or uuid.uuid4()) for row in records]
        metadata = [
            self._metadata({**row, "id": key})
            for key, row in zip(ids, records, strict=True)
        ]
        # pyseekdb automatically embeds any supplied documents. The registry
        # must work offline, including during a missing-provider fallback.
        documents = None if table == REGISTRY_TABLE else [self._document_text(r) for r in records]
        collection = self._collection(table)
        vectors = self._local_vectors(collection, documents) if documents else {}
        collection.upsert(ids=ids, metadatas=metadata, documents=documents, **vectors)
        return ids

    def insert(self, table: str, record: dict) -> str:
        return self._upsert(table, [record])[0]

    def insert_many(self, table: str, records: list[dict]) -> int:
        """Batch upsert and refresh only searchable collections."""
        if not records:
            return 0
        ids = self._upsert(table, records)
        if table != REGISTRY_TABLE:
            self.refresh_index(table)
        return len(ids)

    def import_collection(self, table: str, rows: Iterator[dict]) -> None:
        """Only for offline migration to a new collection. Refresh once at the end."""
        collection = self._collection(table)
        if collection.count():
            raise ValueError("collection destination changed")
        while batch := list(islice(rows, 256)):
            self._upsert(table, batch)
        if collection.count():
            self.refresh_index(table)

    def snapshot_rows(self, table: str) -> Iterator[dict]:
        """Read a frozen legacy collection in ID order without loading all its metadata."""
        collection = self._collection(table)
        count = collection.count()
        keys: list[str] = []
        for offset in range(0, count, 512):
            result = collection.get(offset=offset, limit=512, include=[])
            keys.extend(result["ids"])
        if len(keys) != count or len(set(keys)) != count:
            raise ValueError("incomplete collection ID scan")
        keys.sort()
        for start in range(0, count, 256):
            page = keys[start : start + 256]
            result = collection.get(ids=page, include=["metadatas"])
            rows = dict(zip(result["ids"], result["metadatas"], strict=True))
            if len(result["ids"]) != len(page) or rows.keys() != set(page):
                raise ValueError("incomplete collection metadata")
            for key in page:
                fields = rows[key]
                if not isinstance(fields, dict) or fields.get("id", key) != key:
                    raise ValueError("collection metadata identity mismatch")
                yield {**fields, "id": key}
        if collection.count() != count:
            raise ValueError("collection changed during export")

    def refresh_index(self, table: str, *, strict: bool = True) -> None:
        """Force the vector index to pick up recent writes.

        PR-SDB-140-1 (outline §九/十三): explicit refreshes are strict by
        default — a failed refresh on a write→searchable path must raise,
        not vanish into a debug log (seekdb 1.4 fixed an embedded refresh
        timeout; only a strict caller can prove it).  Only background
        best-effort maintenance may pass ``strict=False``.
        """
        try:
            self._collection(table).refresh_index()
        except Exception as exc:  # noqa: BLE001
            if strict:
                raise
            logger.debug("refresh_index(%s): %s", table, exc)

    def query(
        self,
        table: str,
        filters: dict | None = None,
        order_by: str | None = None,
        limit: int = 100,
    ) -> list[dict]:
        collection = self._collection(table)
        result = collection.get(
            where=filters or None,
            limit=limit,
            include=["metadatas"],
        )
        records = self._records_from_result(result)
        if order_by:
            # 数据库优化v3 §2.3: pyseekdb ``get`` exposes no global ORDER BY
            # (limit+offset only).  Sorting the first ``limit`` rows
            # client-side is a LOCAL order masquerading as a global one, so
            # the native store fails loudly instead.
            raise UnsupportedOperationError(
                "SeekDBRetrievalStore does not support order_by "
                "(pyseekdb has no global ORDER BY; client-side top-N sorting "
                "is not a substitute). Use time-indexed tables or filter + "
                "paginate instead."
            )
        return records[:limit]

    @staticmethod
    def _records_from_result(result: dict | None) -> list[dict]:
        if not result:
            return []
        ids = result.get("ids") or []
        metadatas = result.get("metadatas") or []
        # Native calls issue one query. Reject ambiguous batches and never
        # let an indexed metadata field impersonate a different fact.
        if ids and isinstance(ids[0], list):
            if len(ids) != 1 or len(metadatas) > 1:
                raise ValueError("unexpected collection result batch")
            ids = ids[0]
            metadatas = metadatas[0] if metadatas else []
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate collection identity")
        records = []
        for key, fields in zip(ids, metadatas, strict=True):
            if not isinstance(key, str) or not key or not isinstance(fields, dict) or fields.get("id", key) != key:
                raise ValueError("collection metadata identity mismatch")
            records.append({**fields, "id": key})
        return records

    def read_memory_items(self, ids: list[str]) -> dict[str, dict]:
        return self.read_collection_items("memory_items", ids)

    def read_collection_items(self, table: str, ids: list[str]) -> dict[str, dict]:
        """Read exact metadata by collection key without embedding or text search."""
        if not ids:
            return {}
        result = self._collection(table).get(ids=ids, include=["metadatas"])
        rows = {row["id"]: row for row in self._records_from_result(result)}
        if not rows.keys() <= set(ids):
            raise ValueError("unexpected memory item identity")
        return rows

    def update(self, table: str, record_id: str, updates: dict) -> bool:
        collection = self._collection(table)
        existing = collection.get(ids=[record_id], include=["metadatas", "documents"])
        rows = self._records_from_result(existing)
        if not rows:
            return False
        if len(rows) != 1 or rows[0]["id"] != record_id or updates.get("id", record_id) != record_id:
            raise ValueError("collection identity cannot change")
        metadata = rows[0]
        metadata.update(self._metadata(updates))
        document = table != REGISTRY_TABLE and updates and self._document_text({**metadata, **updates})
        collection.update(
            ids=[record_id],
            documents=[document] if document else None,
            metadatas=[metadata],
            **(self._local_vectors(collection, [document]) if document else {}),
        )
        return True

    def count(self, table: str, filters: dict | None = None) -> int:
        collection = self._collection(table)
        if not filters:
            return int(collection.count())
        # 数据库优化v3 §2.3: cursor-paginate instead of a hidden 100k cap.
        total = 0
        page = 1000
        offset = 0
        while True:
            result = collection.get(where=filters, limit=page, offset=offset, include=[])
            n = len((result or {}).get("ids") or [])
            total += n
            if n < page:
                return total
            offset += n

    def delete(self, table: str, record_id: str) -> bool:
        collection = self._collection(table)
        existing = collection.get(ids=[record_id], include=[])
        if not (existing or {}).get("ids"):
            return False
        collection.delete(ids=[record_id])
        return True

    def delete_where(self, table: str, filters: dict) -> int:
        # 数据库优化v3 §2.3: paginated collection + chunked delete (no cap).
        # Empty filter dict means "all rows" (matches historical
        # ``delete_where(table, {})`` cleanup semantics).
        collection = self._collection(table)
        where = filters or None
        deleted = 0
        page = 1000
        while True:
            result = collection.get(where=where, limit=page, include=[])
            ids = list((result or {}).get("ids") or [])
            if not ids:
                return deleted
            collection.delete(ids=ids)
            deleted += len(ids)

    # ------------------------------------------------------------------
    # Native retrieval
    # ------------------------------------------------------------------

    def similar(
        self,
        table: str,
        query_text: str,
        filters: dict | None = None,
        limit: int = 5,
    ) -> list[dict]:
        """Native vector search with optional metadata pre-filter."""
        collection = self._collection(table)
        result = collection.query(
            **self._vector_query(collection, query_text),
            where=filters or None,
            n_results=limit,
            include=["metadatas", "distances"],
        )
        records = self._records_from_result(result)
        distances = (result or {}).get("distances") or [[]]
        flat = distances[0] if distances and isinstance(distances[0], list) else distances
        for record, distance in zip(records, flat, strict=False):
            record["score"] = 1.0 - float(distance) if distance is not None else 0.0
        return records

    def hybrid_search(
        self,
        table: str,
        query_text: str,
        filters: dict | None = None,
        limit: int = 5,
        candidate_window: int | None = None,
        query_embedding: list[float] | None = None,
    ) -> list[dict]:
        """Native BM25 + vector + metadata filter with RRF fusion.

        数据库优化v3 §2.1: BOTH legs receive the SAME hard metadata
        filter — previously only the KNN leg was filtered, so BM25 hits
        from other robots/bodies/tenants leaked through RRF fusion.

        ``candidate_window`` widens each leg's shortlist before fusion
        (defaults to ``limit``).  ``query_embedding`` switches the KNN leg
        from the collection's built-in embedder to a caller-supplied
        vector (manual multilingual embeddings, 数据库优化v3 §8.1); the
        caller is responsible for using the model/dimension that matches
        the collection — mixing models is forbidden.
        """
        collection = self._collection(table)
        window = max(candidate_window or 0, limit)
        knn: dict[str, Any] = {"n_results": window}
        if query_embedding is not None:
            knn["query_embeddings"] = [query_embedding]
        else:
            knn.update(self._vector_query(collection, query_text))
        if filters:
            knn["where"] = filters
        query_leg: dict[str, Any] = {
            "where_document": {"$contains": query_text},
            "n_results": window,
        }
        if filters:
            query_leg["where"] = filters
        if self._path is not None:
            # pyseekdb 1.3.0's embedded DBMS_HYBRID_SEARCH emits malformed
            # FULL JOIN SQL when both filtered legs are combined (the server
            # engine does not).  Keep both filters inside the engine, execute
            # the BM25/KNN legs independently, then apply the same RRF formula
            # deterministically.  This is not a post-retrieval security filter.
            return self._embedded_filtered_rrf(
                collection,
                query_leg=query_leg,
                knn_leg=knn,
                window=window,
                limit=limit,
            )

        result = collection.hybrid_search(
            query=query_leg,
            knn=knn,
            rank={"rrf": {"rank_window_size": window, "rank_constant": 60}},
            n_results=limit,
            include=["metadatas"],
        )
        return self._records_from_result(result)

    def fulltext_search(
        self,
        table: str,
        query_text: str,
        filters: dict | None = None,
        limit: int = 5,
    ) -> list[dict]:
        """Native BM25 search with an engine-side metadata filter.

        This is the explicit degradation path for manual-embedding
        collections when their local embedding provider is unavailable.
        """
        query_leg: dict[str, Any] = {
            "where_document": {"$contains": query_text},
            "n_results": limit,
        }
        if filters:
            query_leg["where"] = filters
        result = self._collection(table).hybrid_search(
            query=query_leg,
            n_results=limit,
            include=["metadatas"],
        )
        return self._records_from_result(result)

    def _embedded_filtered_rrf(
        self,
        collection: Any,
        *,
        query_leg: dict[str, Any],
        knn_leg: dict[str, Any],
        window: int,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Fuse two natively filtered embedded searches with RRF.

        pyseekdb returns each leg in rank order.  Metadata is retained from
        either leg and IDs provide a stable final tie-break, so identical
        inputs produce identical output even when two documents have the same
        fused rank.
        """
        bm25_result = collection.hybrid_search(
            query=query_leg,
            n_results=window,
            include=["metadatas"],
        )
        knn_result = collection.hybrid_search(
            knn=knn_leg,
            n_results=window,
            include=["metadatas"],
        )
        legs = (
            self._records_from_result(bm25_result),
            self._records_from_result(knn_result),
        )
        scores: dict[str, float] = {}
        best_rank: dict[str, int] = {}
        records: dict[str, dict[str, Any]] = {}
        rank_constant = 60
        for leg in legs:
            for rank, record in enumerate(leg[:window], start=1):
                record_id = str(record.get("id") or "")
                if not record_id:
                    continue
                records.setdefault(record_id, record)
                scores[record_id] = scores.get(record_id, 0.0) + 1.0 / (rank_constant + rank)
                best_rank[record_id] = min(best_rank.get(record_id, rank), rank)
        ranked_ids = sorted(
            records,
            key=lambda record_id: (-scores[record_id], best_rank[record_id], record_id),
        )
        return [records[record_id] for record_id in ranked_ids[:limit]]

    def embedding_info(self, table: str) -> dict[str, Any]:
        """Model identity of the collection's built-in embedder (for §6.5 registry)."""
        collection = self._collection(table)
        info: dict[str, Any] = {}
        try:
            ef = collection.embedding_function
            info["embedder_type"] = type(ef).__name__ if ef is not None else None
            info["model_name"] = getattr(ef, "model_name", None) or getattr(ef, "_model_name", None)
        except Exception:  # noqa: BLE001
            pass
        try:
            info["dimension"] = collection.dimension
        except Exception:  # noqa: BLE001
            info["dimension"] = None
        return info

    # ------------------------------------------------------------------
    # Diagnostics (db doctor)
    # ------------------------------------------------------------------

    def list_collections(self) -> list[str]:
        """Names of all collections in the current database (engine catalog)."""
        client = self._client
        if client is None:
            raise RuntimeError("SeekDBRetrievalStore is not connected")
        return sorted(getattr(c, "name", str(c)) for c in client.list_collections())

    def deployment_info(self) -> dict[str, Any]:
        """Deployment descriptor for diagnostics (embedded path / server DSN).

        Never includes the password.
        """
        if self._path is not None:
            return {"mode": "embedded", "path": self._path, "database": self._database}
        return {
            "mode": "server",
            "host": self._host,
            "port": self._port,
            "user": self._user,
            "database": self._database,
        }


# Deployment-specific aliases matching the PR-SDB-1 naming (§7.3).
class SeekDBEmbeddedRetrievalStore(SeekDBRetrievalStore):
    """Embedded SeekDB knowledge store.

    pylibseekdb owns process-global engine state, so one process must reuse the
    same path and database. Use another process for a different embedded target.
    """

    def __init__(self, path: str = "~/.rosclaw/data/seekdb", database: str = "rosclaw"):
        super().__init__(path=str(Path(path).expanduser()), database=database)


class SeekDBServerRetrievalStore(SeekDBRetrievalStore):
    """Server-mode SeekDB / OceanBase knowledge store."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 2881,
        user: str = "",
        password: str = "",
        database: str = "rosclaw",
        unix_socket: str | None = None,
        provision: bool = False,
    ):
        super().__init__(
            host=host,
            port=port,
            user=user,
            password=password,
            database=database,
            unix_socket=unix_socket,
            provision=provision,
        )


if TYPE_CHECKING:
    from rosclaw.embedding.minilm import MiniLMProvider

# ADR-0010 compatibility aliases (PR-DF-01): pre-rename names.
SeekDBNativeStore = SeekDBRetrievalStore
SeekDBEmbeddedStore = SeekDBEmbeddedRetrievalStore
SeekDBServerStore = SeekDBServerRetrievalStore
