"""Read-only import of pre-1.5 archives. Never provision or upgrade the source."""

import contextlib
import json
import sqlite3
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rosclaw.memory.seekdb_client import ROSCLAW_STRUCTURED_SCHEMAS, SeekDBSQLStore
from rosclaw.storage.snapshot_files import OfflineSnapshotError, _offline_sqlite_stamp


class LegacyArchive:
    """Read a consistent snapshot for a migration or an explicit archive query."""

    _validate_table_and_columns = staticmethod(SeekDBSQLStore._validate_table_and_columns)

    def __init__(self, db_path: str):
        self._db_path = Path(db_path).expanduser().absolute()
        self._stamp: tuple[int, ...] | None = None
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.RLock()

    def connect(self) -> None:
        with self._lock:
            if self._conn is not None:
                self.verify_snapshot()
                return
            try:
                self._stamp = _offline_sqlite_stamp(self._db_path)
            except FileNotFoundError as exc:
                raise sqlite3.OperationalError("legacy archive not found") from exc
            uri = self._db_path.as_uri() + "?mode=ro&immutable=1"
            conn = sqlite3.connect(uri, uri=True)
            try:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA query_only=ON")
                conn.execute("BEGIN")
                self.verify_snapshot()
            except BaseException:
                conn.close()
                raise
            self._conn = conn

    def verify_snapshot(self) -> None:
        if self._stamp is None or self._stamp != _offline_sqlite_stamp(self._db_path):
            raise OfflineSnapshotError("SQLite recovery copy changed during inspection")

    def is_connected(self) -> bool:
        return self._conn is not None

    def disconnect(self) -> None:
        with self._lock:
            if self._conn:
                self._conn.close()
                self._conn = None
                self._stamp = None

    @property
    def _connection(self) -> Any:
        if self._conn is None:
            self.connect()
        assert self._conn is not None
        self.verify_snapshot()
        return self._conn

    # Columns that are persisted as JSON strings and should be re-hydrated on read.
    _JSON_COLUMN_NAMES: frozenset[str] = frozenset(
        {
            "body_sense_evidence",
            "changes",
            "cot_trace",
            "data",
            "delta",
            "dofs",
            "error_details",
            "evidence_refs",
            "failures",
            "improvement",
            "metrics",
            "metadata",
            "original_outcome",
            "parameter_patch",
            "payload",
            "policy_params",
            "prerequisites",
            "real_value",
            "retry_outcome",
            "search_space",
            "sim_value",
            "tags",
            "trajectory",
        }
    )

    def _json_columns(self, table: str) -> list[str]:
        """Return the columns of *table* that should be JSON-deserialized."""
        schema = ROSCLAW_STRUCTURED_SCHEMAS.get(table, {})
        return [col for col in schema.get("columns", {}) if col in self._JSON_COLUMN_NAMES]

    def query(
        self,
        table: str,
        filters: dict | None = None,
        order_by: str | None = None,
        limit: int = 100,
    ) -> list[dict]:
        where, params = self._where(table, filters)
        sql = f"SELECT * FROM {table}{where}"
        if order_by:
            direction = "DESC" if order_by.startswith("-") else "ASC"
            key = order_by.lstrip("-")
            self._validate_table_and_columns(table, [key])
            sql += f" ORDER BY {key} {direction}"
        sql += " LIMIT ?"
        params.append(max(0, int(limit)))
        with self._lock:
            cursor = self._connection.execute(sql, params)
            rows = cursor.fetchall()
            self.verify_snapshot()
        results = []
        json_columns = self._json_columns(table)
        for row in rows:
            record = dict(row)
            for k in json_columns:
                v = record.get(k)
                if isinstance(v, str) and (v.startswith("[") or v.startswith("{")):
                    with contextlib.suppress(json.JSONDecodeError):
                        record[k] = json.loads(v)
            results.append(record)
        return results

    def count(self, table: str, filters: dict | None = None) -> int:
        where, params = self._where(table, filters)
        sql = f"SELECT COUNT(*) FROM {table}{where}"
        with self._lock:
            cursor = self._connection.execute(sql, params)
            count = cursor.fetchone()[0]
            self.verify_snapshot()
            return count

    def list_tables(self) -> list[str]:
        with self._lock:
            tables = [
                row[0]
                for row in self._connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT GLOB 'sqlite_*'"
                )
            ]
            self.verify_snapshot()
            return tables

    def snapshot_rows(self, table: str) -> Iterator[dict[str, Any]]:
        """Export raw cells under the read transaction opened by connect()."""
        self._validate_table_and_columns(table)
        with (
            self._lock,
            contextlib.closing(
                self._connection.execute(f'SELECT * FROM "{table}" ORDER BY id COLLATE BINARY')
            ) as cursor,
        ):
            for row in cursor:
                yield dict(row)
            self.verify_snapshot()

    def _where(self, table: str, filters: dict | None) -> tuple[str, list[Any]]:
        self._validate_table_and_columns(table, list(filters or {}))
        if not filters:
            return "", []
        # SQLite IS with bound parameters handles both exact values and NULL.
        return " WHERE " + " AND ".join(f"{key} IS ?" for key in filters), list(filters.values())
