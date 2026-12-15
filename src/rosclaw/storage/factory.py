"""Storage factory for ROSClaw.

Centralizes selection and health-checking of the knowledge-store backend
(Memory / SQLite / MySQL-compatible SeekDB/OceanBase).  Other modules should
use :class:`StoreFactory` instead of importing backend classes directly so
that backend detection, URL validation, and observability stay in one place.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from rosclaw.memory.seekdb_client import (
    InMemoryStructuredStore,
    SeekDBSQLStore,
    SQLiteStructuredStore,
    StructuredStore,
)
from rosclaw.storage.vector import TfidfEmbedder

logger = logging.getLogger("rosclaw.storage.factory")

_SQL_SCHEMES = {"sqlite", "mysql", "mysql+pymysql", "seekdb"}


def _sanitize_url(url: str) -> str:
    """Return a display-safe version of a SQL DSN with password redacted."""
    try:
        parsed = urlparse(url)
        if parsed.password:
            return url.replace(f":{parsed.password}@", ":***@", 1)
    except Exception:  # noqa: BLE001
        pass
    return url


def _is_http_url(url: str) -> bool:
    return str(url).lower().startswith(("http://", "https://"))


def _detect_backend_from_url(url: str | None) -> str | None:
    """Return a backend short name if *url* is unambiguous, else None."""
    if not url:
        return None
    parsed = urlparse(str(url))
    scheme = parsed.scheme.lower()
    if scheme in _SQL_SCHEMES:
        if scheme == "sqlite":
            return "sqlite"
        return "mysql"
    if _is_http_url(str(url)):
        return "http"
    return None


class StoreConfigurationError(ValueError):
    """An actionable storage configuration error safe to show in CLI output."""


def resolve_store_config(
    cfg: dict[str, Any],
    home: Path,
    *,
    backend: str | None = None,
    url: str | None = None,
    path: str | None = None,
) -> dict[str, Any]:
    """CLI overrides > environment DSN > canonical and legacy workspace settings."""
    structured = (cfg.get("storage") or {}).get("structured") or {}
    legacy = cfg.get("runtime") or {}
    selected = backend.lower() if backend else None
    if path and (url or selected in {"mysql", "seekdb_server"}):
        raise StoreConfigurationError("Specify either a SQL URL or a fixture path")
    if path and not selected:
        selected = "sqlite"
    if not url and selected not in {"memory", "sqlite", "seekdb_embedded", "local_runtime"}:
        url = os.environ.get("ROSCLAW_SEEKDB_URL")
    if url and not selected:
        selected = _detect_backend_from_url(url) or "mysql"
    if not selected:
        selected = str(structured.get("backend") or legacy.get("seekdb_backend") or "mysql").lower()
        if selected == "sqlite" and structured.get("fixture") is not True:
            raise StoreConfigurationError(
                "Legacy SQLite workspace detected. Configure ROSCLAW_SEEKDB_URL and import "
                "experience_graph with memory migrate --source-sqlite PATH. For tests only, "
                "set storage.structured.fixture to true or select --backend sqlite explicitly."
            )
    if not url and selected in {"mysql", "seekdb_server"}:
        url = structured.get("dsn") or legacy.get("seekdb_url")
    if selected in {"sqlite", "seekdb_embedded", "local_runtime"}:
        path = path or structured.get("path") or legacy.get("seekdb_path")
        if not path:
            path = str(home / "data" / ("memory/knowledge.sqlite" if selected == "sqlite" else "seekdb"))
    return {"backend": selected, "url": url, "path": path}


class StoreFactory:
    """Create and inspect knowledge-store backends from runtime configuration."""

    @staticmethod
    def create_structured_store(
        *,
        backend: str | None = None,
        url: str | None = None,
        path: str | None = None,
        pool_size: int = 4,
        vector_enabled: bool = False,
        embedder: Any | None = None,
    ) -> StructuredStore:
        """Return a :class:`StructuredStore` for the chosen backend.

        Resolution order:
        1. If ``backend`` is explicitly provided, it wins (after validating the
           URL is not an HTTP URL for a SQL backend).
        2. If ``url`` is provided and has a recognizable scheme, derive the
           backend from it.
        3. Otherwise require a configured SeekDB SQL server.

        :param backend: ``memory``, ``sqlite``, or ``mysql``.
        :param url: SQL DSN or bare path. HTTP URLs are rejected for SQL backends.
        :param path: SQLite file path; used when ``url`` is absent or empty.
        :param pool_size: Reserved for future connection-pool sizing; currently
            passed through to MySQL-compatible backends.
        :raises ValueError: on ambiguous or unsupported backend configuration.
        """
        if not backend and not url and not path:
            url = os.environ.get("ROSCLAW_SEEKDB_URL")
        detected = _detect_backend_from_url(url)
        chosen = StoreFactory.resolve_backend(backend=backend, url=url)

        # PR-SDB-140-4 (outline §五): ROSCLAW_SEEKDB_MODE makes the SeekDB
        # deployment mode EXPLICIT instead of guessed from path/host:
        #   legacy_embedded | local_runtime | server
        # An explicit mode wins over URL-derived detection and validates the
        # pairing (fail closed on contradiction — §十六).
        mode = os.environ.get("ROSCLAW_SEEKDB_MODE", "").strip().lower()
        if mode:
            mode_map = {
                "legacy_embedded": "seekdb_embedded",
                "local_runtime": "local_runtime",
                "server": "mysql",
            }
            if mode not in mode_map:
                raise ValueError(
                    f"ROSCLAW_SEEKDB_MODE={mode!r} is not a deployment mode "
                    f"(supported: {', '.join(mode_map)})."
                )
            mapped = mode_map[mode]
            if mode == "server" and backend == "seekdb_server":
                mapped = "seekdb_server"
            if backend and backend.lower() not in (mapped, "memory"):
                raise ValueError(
                    f"ROSCLAW_SEEKDB_MODE={mode} conflicts with seekdb_backend={backend!r}; "
                    "set one or the other, not both."
                )
            chosen = mapped

        if chosen == "local_runtime":
            # The 1.4 background-process embedded path (PREVIEW, x86_64 only
            # today).  PR-SDB-140-5 (P0-7/8/9): the store is a composition
            # that OWNS the runtime lifecycle — no orphaned runtime, no
            # dropped unix_socket, attach instead of fail when another
            # process already owns the instance.
            from rosclaw.storage.seekdb_runtime import (
                LocalRuntimeStructuredStore,
                LocalRuntimeUnavailableError,
                SeekDBLocalRuntime,
            )

            if not SeekDBLocalRuntime.available():
                raise LocalRuntimeUnavailableError(
                    "ROSCLAW_SEEKDB_MODE=local_runtime but the 'seekdb' bindings "
                    "package is unavailable on this platform (1.4.0.dev2 ships "
                    "x86_64 wheels only).  Choose server or legacy_embedded."
                )
            rt_dir = path or os.environ.get("ROSCLAW_SEEKDB_PATH") or ""
            if not rt_dir:
                raise ValueError(
                    "local_runtime requires seekdb_path (or ROSCLAW_SEEKDB_PATH) "
                    "for the runtime's db directory."
                )
            logger.info("Knowledge store backend: local_runtime (%s)", rt_dir)
            return LocalRuntimeStructuredStore(rt_dir)

        if chosen == "http":
            raise ValueError(
                "backend='http' is not a knowledge-store backend. "
                "For the rosclaw_practice HTTP bridge use seekdb_http_url / "
                "ROSCLAW_PRACTICE_HTTP_ADAPTER_URL; for SQL use sqlite:// or mysql://."
            )

        if chosen == "memory":
            if detected == "http":
                raise ValueError(
                    "seekdb_backend='memory' but seekdb_url looks like an HTTP endpoint (redacted). "
                    "Use seekdb_http_url / ROSCLAW_PRACTICE_HTTP_ADAPTER_URL for the HTTP bridge."
                )
            logger.info("Knowledge store backend: memory")
            return InMemoryStructuredStore()

        if chosen == "sqlite":
            if url and "://" in url and detected != "sqlite":
                raise StoreConfigurationError("SQLite fixture requires a file path or sqlite:// URL")
            db_path = None
            if url:
                db_path = str(url)
                if db_path.lower().startswith("sqlite://"):
                    db_path = db_path[len("sqlite://") :]
            if not db_path:
                db_path = path
            if not db_path:
                raise ValueError("seekdb_backend='sqlite' requires seekdb_path or a sqlite:// URL.")
            logger.info("Knowledge store backend: sqlite (%s)", db_path)
            return SQLiteStructuredStore(
                db_path,
                vector_enabled=vector_enabled,
                embedder=embedder or (TfidfEmbedder() if vector_enabled else None),
            )

        if chosen == "mysql":
            if not url:
                raise StoreConfigurationError(
                    "seekdb_backend='mysql' requires seekdb_url (e.g. "
                    "seekdb://rosclaw@127.0.0.1:2881/rosclaw). "
                    "Use ROSCLAW_SEEKDB_URL to set the SQL DSN."
                )
            if _is_http_url(url):
                raise ValueError(
                    "seekdb_backend='mysql' but seekdb_url looks like an HTTP endpoint (redacted). "
                    "For the rosclaw_practice HTTP bridge use seekdb_http_url / "
                    "ROSCLAW_PRACTICE_HTTP_ADAPTER_URL; for SQL use mysql:// or seekdb://."
                )
            logger.info("Knowledge store backend: SeekDB SQL")
            try:
                return SeekDBSQLStore(str(url), pool_size=pool_size)
            except ValueError as exc:
                raise StoreConfigurationError(
                    "Invalid ROSCLAW_SEEKDB_URL. Specify a SeekDB user, host, port and database."
                ) from exc

        if chosen == "seekdb_embedded":
            from rosclaw.storage.seekdb_native import SeekDBEmbeddedRetrievalStore

            if url and "://" in url:
                raise StoreConfigurationError("Embedded SeekDB requires a local directory")
            db_path = path or url
            logger.info("Knowledge store backend: seekdb_embedded (%s)", db_path or "default")
            if db_path:
                return SeekDBEmbeddedRetrievalStore(path=db_path)
            return SeekDBEmbeddedRetrievalStore()

        if chosen == "seekdb_server":
            from rosclaw.storage.seekdb_native import SeekDBServerRetrievalStore

            if not url:
                raise ValueError(
                    "seekdb_backend='seekdb_server' requires seekdb_url "
                    "(e.g. seekdb://rosclaw@host:2881/db)."
                )
            if _is_http_url(url):
                raise ValueError(
                    "seekdb_backend='seekdb_server' but seekdb_url looks like HTTP (redacted)."
                )
            parsed = urlparse(str(url))
            if not parsed.username:
                raise StoreConfigurationError("Specify a SeekDB user in ROSCLAW_SEEKDB_URL")
            logger.info("Knowledge store backend: seekdb_server")
            return SeekDBServerRetrievalStore(
                host=parsed.hostname or "127.0.0.1",
                port=parsed.port or 2881,
                user=parsed.username,
                password=parsed.password or "",
                database=parsed.path.lstrip("/") or "rosclaw",
            )

        raise ValueError(
            f"Unknown knowledge-store backend '{chosen}'. "
            "Supported: memory, sqlite, mysql, seekdb_embedded, seekdb_server."
        )

    @staticmethod
    def resolve_backend(
        *,
        backend: str | None = None,
        url: str | None = None,
    ) -> str:
        """Return the backend that :meth:`create_structured_store` would select."""
        detected = _detect_backend_from_url(url)
        if backend == "memory" and detected:
            return detected
        return (backend or detected or "mysql").lower()

    @staticmethod
    def ping(client: StructuredStore) -> dict[str, Any]:
        """Ping *client* and return latency/health metadata.

        The client is connected if necessary.  For SQLite, the WAL size is also
        reported so operators can spot checkpoint pressure.
        """
        result: dict[str, Any] = {
            "backend": type(client).__name__,
            "connected": False,
            "latency_ms": None,
            "error": None,
        }
        import time

        try:
            client.connect()
            t0 = time.perf_counter()
            # InMemoryStructuredStore does not support arbitrary SQL; count a known table.
            if isinstance(client, InMemoryStructuredStore):
                client.count("experience_graph", {})
            else:
                client.count("experience_graph", {})
            result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
            result["connected"] = True
        except Exception as exc:  # noqa: BLE001
            result["error"] = str(exc)
            return result

        if isinstance(client, SQLiteStructuredStore):
            try:
                db_path = Path(client._db_path).expanduser()
                wal_path = db_path.parent / f"{db_path.name}-wal"
                result["wal_size_bytes"] = wal_path.stat().st_size if wal_path.exists() else 0
                result["wal_size_mb"] = round(result["wal_size_bytes"] / (1024 * 1024), 3)
            except Exception:  # noqa: BLE001
                pass

        return result

    @staticmethod
    def create_knowledge_store(**kwargs: Any) -> StructuredStore:
        """Deprecated alias for :meth:`create_structured_store` (ADR-0010)."""
        return StoreFactory.create_structured_store(**kwargs)

    @staticmethod
    def capabilities(client: StructuredStore) -> dict[str, bool]:
        """Return capability flags for *client*."""
        from rosclaw.storage.seekdb_native import SeekDBRetrievalStore

        has_vector = False
        if isinstance(client, SQLiteStructuredStore):
            has_vector = getattr(client, "_vector_enabled", False)
        elif isinstance(client, SeekDBRetrievalStore):
            has_vector = True
        return {
            "persistent": not isinstance(client, InMemoryStructuredStore),
            "sql": isinstance(client, (SQLiteStructuredStore, SeekDBSQLStore)),
            "mysql": isinstance(client, SeekDBSQLStore),
            "sqlite": isinstance(client, SQLiteStructuredStore),
            "vector": has_vector,
            "native_seekdb": isinstance(client, SeekDBRetrievalStore),
        }


# ADR-0010 compatibility aliases (PR-DF-01).
StorageFactory = StoreFactory


# ADR-0010 compatibility aliases (PR-DF-01).
StorageFactory = StoreFactory


def workspace_store(*, url: str | None = None, path: str | None = None) -> StructuredStore:
    """Resolve the same configured store for direct SDK use and CLI operations."""
    from rosclaw.firstboot.config import load_rosclaw_yaml
    from rosclaw.firstboot.workspace import resolve_home

    home = resolve_home()
    config = resolve_store_config(load_rosclaw_yaml(home), home, url=url, path=path)
    return StoreFactory.create_structured_store(**config)


def open_memory_store(args: Any) -> tuple[StructuredStore, dict[str, Any]]:
    """Open one configured domain store for Memory, HOW and regime commands."""
    from rosclaw.firstboot.config import load_rosclaw_yaml
    from rosclaw.firstboot.workspace import resolve_home

    home = resolve_home()
    cfg = load_rosclaw_yaml(home) or {}
    storage = cfg.get("storage") or {}
    config = resolve_store_config(
        cfg, home,
        backend=getattr(args, "backend", None), url=getattr(args, "seekdb_url", None),
        path=getattr(args, "v2_path", None),
    )
    client = StoreFactory.create_structured_store(**config)
    try:
        client.connect()
        if isinstance(client, SeekDBSQLStore) and (
            (storage.get("retrieval") or {}).get("enabled", storage.get("vector_enabled", False))
            or getattr(args, "index_command", None)
            or getattr(args, "memory_command", None) == "active"
        ):
            client.open_retrieval(provision=getattr(args, "index_command", None) == "rebuild")
    except Exception:
        client.disconnect()
        raise
    meta: dict[str, Any] = {
        "backend": type(client).__name__,
        "store": config["path"] or config["backend"],
        "store_path": config["path"],
    }
    return client, meta


def retrieval_store(client: Any) -> Any:
    """Return only the projection explicitly associated with this client."""
    from rosclaw.storage.seekdb_native import SeekDBRetrievalStore

    if isinstance(client, SeekDBSQLStore):
        return client.retrieval
    return client if isinstance(client, SeekDBRetrievalStore) else None
