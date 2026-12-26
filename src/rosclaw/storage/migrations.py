"""Checksummed SQL migrations for the SeekDB domain schema."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("rosclaw.storage.migrations")


def _split_statements(sql: str) -> list[str]:
    """Split a SQL script into individual statements.

    Handles single-line ``--`` comments, ``/* */`` block comments, and string
    literals delimited by ``'`` or ``\"``.  Semicolons inside strings or
    comments are ignored so that migrations containing punctuation in data do
    not get mangled.
    """
    statements: list[str] = []
    current: list[str] = []
    i = 0
    n = len(sql)
    in_line_comment = False
    in_block_comment = False
    in_string = False
    string_char = ""

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue

        if in_string:
            if ch == "\\" and nxt:
                current.extend([ch, nxt])
                i += 2
                continue
            if ch == string_char:
                if nxt == string_char:
                    current.extend([ch, nxt])
                    i += 2
                    continue
                in_string = False
                string_char = ""
            current.append(ch)
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
            continue

        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue

        if ch in ("'", '"'):
            in_string = True
            string_char = ch
            current.append(ch)
            i += 1
            continue

        if ch == ";":
            stmt = "".join(current).strip()
            if stmt:
                statements.append(stmt)
            current = []
            i += 1
            continue

        current.append(ch)
        i += 1

    stmt = "".join(current).strip()
    if stmt:
        statements.append(stmt)
    return statements


class MigrationIntegrityError(RuntimeError):
    """The database history cannot be reconciled with this distribution."""


@dataclass(frozen=True)
class _Script:
    version: str
    sql: str
    checksum: str


def _read_backend(sql: str) -> str:
    """Migration headers and executed SQL must come from the same bytes."""
    first = sql.partition("\n")[0]
    match = re.fullmatch(r"--\s*backend:\s*(mysql|sqlite|all)\s*", first, re.I)
    if match:
        return match.group(1).lower()
    if re.match(r"\s*--\s*backend\b", first, re.I):
        raise ValueError("Invalid migration backend marker")
    return "all"


class MigrationRunner:
    """Apply versioned SQL migrations and track them in ``schema_migrations``."""

    def __init__(self, migrations_dir: Path | str | None = None) -> None:
        self._migrations_dir = (
            Path(migrations_dir) if migrations_dir else Path(__file__).parent / "migrations"
        )

    def _plan(self, connection: Any, backend: str, *, bootstrap: bool) -> list[_Script]:
        if backend != "mysql":
            raise ValueError("Domain migrations require SeekDB SQL (mysql)")
        scripts: dict[str, _Script] = {}
        numbers: set[int] = set()
        for path in sorted(self._migrations_dir.glob("*.sql")):
            version = self._version_from_filename(path)
            data = path.read_bytes()
            sql = data.decode("utf-8")
            if _read_backend(sql) not in {"all", backend}:
                continue
            if int(version) in numbers:
                raise ValueError(f"Duplicate migration version {version}")
            numbers.add(int(version))
            scripts[version] = _Script(version, sql, hashlib.sha256(data).hexdigest())
        if not scripts:
            raise MigrationIntegrityError("Migration scripts unavailable for SeekDB")
        if bootstrap:
            self._ensure_table(connection)
        highest_applied = -1
        for row in self._applied_versions(connection):
            script = scripts.pop(row["version"], None)
            if script is None:
                raise MigrationIntegrityError("Migration version absent or ambiguous")
            if row.get("checksum") != script.checksum:
                raise MigrationIntegrityError(f"Migration {script.version} checksum mismatch")
            highest_applied = max(highest_applied, int(script.version))
        pending = sorted(scripts.values(), key=lambda script: int(script.version))
        if pending and int(pending[0].version) < highest_applied:
            raise MigrationIntegrityError("Migration history contains a gap")
        return pending

    def apply(
        self,
        connection: Any,
        backend: str,
        *,
        prepare: Callable[[Any], None] | None = None,
    ) -> list[str]:
        """Check all applied scripts before domain DDL, then run the exact verified bytes."""
        plan = self._plan(connection, backend, bootstrap=True)
        if prepare is not None:
            prepare(connection)
        for script in plan:
            logger.info("Applying migration %s for backend %s", script.version, backend)
            try:
                self._execute_script(connection, script.sql)
                self._record(connection, script.version, script.checksum)
                connection.commit()
            except Exception:
                with contextlib.suppress(Exception):
                    connection.rollback()
                raise
        return [script.version for script in plan]

    @staticmethod
    def _version_from_filename(path: Path) -> str:
        """Migration versions are the leading numeric token of the filename."""
        match = re.match(r"([0-9]+)", path.name)
        if not match:
            raise ValueError(f"Migration filename must start with a version number: {path.name}")
        return match.group(1)

    def pending(self, connection: Any, backend: str) -> list[str]:
        """Return versions of migrations that have not yet been applied.

        This is a read-only helper for ``db status`` / ``db doctor``; it does
        not modify the database.
        """
        return [script.version for script in self._plan(connection, backend, bootstrap=False)]

    @staticmethod
    def _ensure_table(connection: Any) -> None:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version VARCHAR(64) PRIMARY KEY,
                    applied_at DOUBLE NOT NULL,
                    checksum VARCHAR(64) NULL
                ) DEFAULT CHARACTER SET utf8mb4
                """
            )

    @staticmethod
    def _applied_versions(connection: Any) -> list[dict[str, Any]]:
        with connection.cursor() as cursor:
            cursor.execute("SELECT version, applied_at, checksum FROM schema_migrations")
            rows = cursor.fetchall()
            return MigrationRunner._rows_as_dicts(cursor, rows)

    @staticmethod
    def _rows_as_dicts(cursor: Any, rows: list[Any]) -> list[dict[str, Any]]:
        """Convert cursor rows to dicts regardless of cursor type."""
        if not rows:
            return []
        # If rows are already dict-like, preserve them.
        first = rows[0]
        if isinstance(first, dict):
            return [dict(r) for r in rows]
        # PyMySQL tuple rows: map from cursor.description.
        columns = [desc[0] for desc in getattr(cursor, "description", []) or []]
        return [dict(zip(columns, row, strict=True)) for row in rows]

    @staticmethod
    def _record(connection: Any, version: str, checksum: str) -> None:
        with connection.cursor() as cursor:
            cursor.execute(
                "INSERT INTO schema_migrations (version, applied_at, checksum) VALUES (%s, %s, %s)",
                (version, time.time(), checksum),
            )

    @staticmethod
    def _execute_script(connection: Any, sql: str) -> None:

        # MySQL: prefer multi=True so the server parses statements itself.
        # This correctly handles triggers, stored procedures, and backtick
        # identifiers that a naive semicolon split would mangle.
        with connection.cursor() as cursor:
            try:
                multi_supported = hasattr(cursor, "execute") and "multi" in (
                    cursor.execute.__code__.co_varnames
                    if hasattr(cursor.execute, "__code__")
                    else []
                )
            except Exception:  # noqa: BLE001
                multi_supported = False

            if multi_supported:
                for result in cursor.execute(sql, multi=True):
                    # Consume any result sets so the protocol stays clean.
                    if getattr(result, "with_rows", False):
                        result.fetchall()
            else:
                for statement in _split_statements(sql):
                    cursor.execute(statement)
