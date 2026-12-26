"""Tests for rosclaw.storage.migrations."""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from rosclaw.storage.migrations import MigrationRunner, _split_statements


def test_packaged_migrations_only_target_seekdb():
    backend = "mysql"
    import re

    from rosclaw.storage.migrations import _read_backend

    folder = Path(__file__).parents[2] / "src/rosclaw/storage/migrations"
    tables = {"schema_migrations"}
    if backend == "mysql":
        # The structured MySQL store creates its canonical tables before its
        # migration runner. SQLite-only Agentd tables are not in this schema.
        from rosclaw.memory.seekdb_client import ROSCLAW_STRUCTURED_SCHEMAS

        tables.update(ROSCLAW_STRUCTURED_SCHEMAS)
    for path in sorted(folder.glob("*.sql"), key=lambda p: int(p.name.split("_")[0])):
        assert _read_backend(path.read_text()) in {"mysql", "all"}
        for statement in _split_statements(path.read_text()):
            created = re.match(
                r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?`?(\w+)", statement, re.I
            )
            altered = re.match(r"ALTER\s+TABLE\s+`?(\w+)", statement, re.I)
            if created:
                tables.add(created.group(1).lower())
            if altered:
                assert altered.group(1).lower() in tables, (backend, path.name, altered.group(1))


class _FakeMySQLResult:
    """Result set returned by a fake multi=True execution."""

    def __init__(self, with_rows: bool = False, rows: list[tuple[Any, ...]] | None = None) -> None:
        self.with_rows = with_rows
        self._rows = rows or []

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows


class _FakeMySQLCursor:
    """Cursor mock that supports ``cursor.execute(sql, multi=True)``."""

    def __init__(self) -> None:
        self.executed: list[tuple[Any, ...]] = []
        self.multi_scripts: list[str] = []
        self._tables: set[str] = set()
        self._migrations: list[tuple[str, float, str | None]] = []
        self._description: tuple[tuple[str, ...], ...] | None = None
        self._rows: list[tuple[Any, ...]] = []

    def execute(
        self, sql: str, *args: Any, multi: bool = False, **kwargs: Any
    ) -> list[_FakeMySQLResult]:
        if multi:
            self.multi_scripts.append(sql)
            results: list[_FakeMySQLResult] = []
            for statement in _split_statements(sql):
                results.extend(self._run_one(statement))
            return results
        results = list(self._run_one(sql, args[0] if args else ()))
        if results:
            self._rows = results[0].fetchall()
        return []

    def _run_one(
        self, sql: str, params: tuple[Any, ...] = ()
    ) -> Generator[_FakeMySQLResult, None, None]:
        self.executed.append((sql, params))
        upper = sql.strip().upper()
        if upper.startswith("CREATE TABLE"):
            # Extract table name naively for the fake, tolerating "IF NOT EXISTS".
            tokens = sql.split()
            idx = tokens.index("TABLE") + 1
            if tokens[idx].upper() == "IF":
                idx = tokens.index("EXISTS", idx) + 1
            name = tokens[idx].strip("`(")
            self._tables.add(name)
        elif upper.startswith("INSERT INTO SCHEMA_MIGRATIONS"):
            version, applied_at, checksum = params
            assert all(m[0] != version for m in self._migrations)
            self._migrations.append((version, applied_at, checksum))
        elif upper.startswith("SELECT VERSION, APPLIED_AT"):
            self._description = (("version",), ("applied_at",), ("checksum",))
            self._rows = list(self._migrations)
            yield _FakeMySQLResult(with_rows=True, rows=self._rows)
            return
        yield _FakeMySQLResult(with_rows=False)

    @property
    def description(self) -> tuple[tuple[str, ...], ...] | None:
        return self._description

    def fetchall(self) -> list[tuple[Any, ...]]:
        rows = self._rows
        self._rows = []
        return rows

    def __enter__(self) -> _FakeMySQLCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        pass


class _FakeMySQLConnection:
    """PyMySQL-style connection mock."""

    def __init__(self) -> None:
        self.cursor_instance = _FakeMySQLCursor()
        self.committed = False

    @contextmanager
    def cursor(self) -> Generator[_FakeMySQLCursor, None, None]:
        yield self.cursor_instance

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        pass


def test_migrations_refuse_sqlite_before_writing() -> None:
    conn = sqlite3.connect(":memory:")
    for action in (MigrationRunner().apply, MigrationRunner().pending):
        with pytest.raises(ValueError, match="SeekDB"):
            action(conn, "sqlite")
    assert not list(conn.execute("SELECT name FROM sqlite_master"))
    conn.close()


def test_migration_tracks_versions(tmp_path: Path) -> None:
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    (migrations_dir / "001_first.sql").write_text("-- backend: all\nSELECT 1;", encoding="utf-8")
    (migrations_dir / "002_second.sql").write_text("-- backend: all\nSELECT 1;", encoding="utf-8")

    conn = _FakeMySQLConnection()
    runner = MigrationRunner(migrations_dir)
    assert runner.apply(conn, "mysql") == ["001", "002"]
    assert runner.apply(conn, "mysql") == []


def test_migration_rejects_checksum_drift(tmp_path: Path) -> None:
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    migration = migrations_dir / "001_first.sql"
    migration.write_text("-- backend: mysql\nSELECT 1;", encoding="utf-8")
    conn = _FakeMySQLConnection()
    runner = MigrationRunner(migrations_dir)
    assert runner.apply(conn, "mysql") == ["001"]

    migration.write_text("-- backend: mysql\nSELECT 2;", encoding="utf-8")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        runner.apply(conn, "mysql")


def test_migration_bad_filename(tmp_path: Path) -> None:
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    (migrations_dir / "bad_name.sql").write_text("SELECT 1;", encoding="utf-8")
    conn = _FakeMySQLConnection()
    with pytest.raises(ValueError, match="version number"):
        MigrationRunner(migrations_dir).apply(conn, "mysql")


def test_failed_migration_rolls_back_and_leaves_version_pending(tmp_path, monkeypatch):
    from unittest.mock import Mock

    (tmp_path / "001_first.sql").write_text("SELECT 1;")
    conn = _FakeMySQLConnection()
    runner = MigrationRunner(tmp_path)
    rollback = Mock()
    monkeypatch.setattr(conn, "rollback", rollback)
    monkeypatch.setattr(runner, "_execute_script", Mock(side_effect=RuntimeError("DDL failed")))
    with pytest.raises(RuntimeError, match="DDL failed"):
        runner.apply(conn, "mysql")
    rollback.assert_called_once()
    assert runner.pending(conn, "mysql") == ["001"]


def test_migration_applies_mysql(tmp_path: Path) -> None:
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    (migrations_dir / "001_create_table.sql").write_text(
        "-- backend: all\nCREATE TABLE IF NOT EXISTS test_table (id VARCHAR(64) PRIMARY KEY);",
        encoding="utf-8",
    )
    (migrations_dir / "002_sqlite_only.sql").write_text(
        "-- backend: sqlite\nCREATE TABLE IF NOT EXISTS sqlite_only (id TEXT PRIMARY KEY);",
        encoding="utf-8",
    )

    conn = _FakeMySQLConnection()
    runner = MigrationRunner(migrations_dir)
    applied = runner.apply(conn, "mysql")
    assert "001" in applied
    assert "002" not in applied
    assert conn.committed
    assert "test_table" in conn.cursor_instance._tables
    assert "schema_migrations" in conn.cursor_instance._tables
    assert "sqlite_only" not in conn.cursor_instance._tables
    assert any(m[0] == "001" for m in conn.cursor_instance._migrations)


def test_mysql_complex_sql_passed_whole(tmp_path: Path) -> None:
    """MySQL multi=True should receive the full script so triggers/procedures survive."""
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    trigger_sql = (
        "-- backend: mysql\n"
        "CREATE TRIGGER log_insert BEFORE INSERT ON test_table\n"
        "FOR EACH ROW BEGIN\n"
        "  INSERT INTO audit_log (msg) VALUES ('new row');\n"
        "END;"
    )
    (migrations_dir / "001_trigger.sql").write_text(trigger_sql, encoding="utf-8")

    conn = _FakeMySQLConnection()
    MigrationRunner(migrations_dir).apply(conn, "mysql")
    # The multi=True path should submit the whole script in one call.
    assert any(trigger_sql in script for script in conn.cursor_instance.multi_scripts)


def test_rows_as_dicts_handles_tuple_rows() -> None:
    class FakeCursor:
        description = (("version",), ("applied_at",), ("checksum",))

    cursor = FakeCursor()
    rows = [("001", 1.0, "abc"), ("002", 2.0, "def")]
    result = MigrationRunner._rows_as_dicts(cursor, rows)
    assert result == [
        {"version": "001", "applied_at": 1.0, "checksum": "abc"},
        {"version": "002", "applied_at": 2.0, "checksum": "def"},
    ]


def test_suffixed_migrations_must_carry_backend_marker() -> None:
    """PR-SDB-140-2: a ``*_sqlite.sql`` / ``*_mysql.sql`` filename without a
    first-line ``-- backend:`` marker defaults to "all" and LEAKS onto the
    other engine — 013's ``receipt_id TEXT PRIMARY KEY`` broke the seekdb
    1.4.0 server's table bootstrap (MySQL error 1167: TEXT can't be a key).

    Every migration file must carry an explicit first-line marker
    (``sqlite`` / ``mysql`` / ``all``) — "unmarked means all" was the bug
    class; "all" must now be a deliberate declaration.
    """
    migrations_dir = Path(__file__).parents[2] / "src" / "rosclaw" / "storage" / "migrations"
    offenders: list[str] = []
    for path in sorted(migrations_dir.glob("*.sql")):
        name = path.name
        first_line = path.read_text(encoding="utf-8").splitlines()[0]
        import re as _re

        match = _re.match(r"^--\s*backend:\s*(\w+)", first_line)
        suffix_backend = (
            "sqlite"
            if name.endswith("_sqlite.sql")
            else "mysql"
            if name.endswith("_mysql.sql")
            else None
        )
        if match is None:
            offenders.append(f"{name} (no marker)")
        elif suffix_backend is not None and match.group(1).lower() != suffix_backend:
            offenders.append(f"{name} (marker {match.group(1)!r} != suffix {suffix_backend!r})")
        elif suffix_backend is None and match.group(1).lower() not in ("all", "sqlite", "mysql"):
            offenders.append(f"{name} (unknown target {match.group(1)!r})")
    assert not offenders, f"migrations leaking across engines (missing/wrong marker): {offenders}"


@pytest.mark.parametrize("operation", ["apply", "pending"])
def test_drift_detected_before_earlier_pending_script_or_new_schema(tmp_path, operation):
    late = tmp_path / "037_applied.sql"
    late.write_text("-- backend: mysql\nSELECT 37;")
    conn = _FakeMySQLConnection()
    runner = MigrationRunner(tmp_path)
    assert runner.apply(conn, "mysql") == ["037"]
    early = tmp_path / "001_pending.sql"
    early.write_text("CREATE TABLE unintended (id INT PRIMARY KEY);")
    late.write_text("-- backend: mysql\nSELECT 38;")
    before = list(conn.cursor_instance._migrations)
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        getattr(runner, operation)(conn, "mysql")
    assert conn.cursor_instance._migrations == before
    assert "unintended" not in conn.cursor_instance._tables


@pytest.mark.parametrize("operation", ["apply", "pending"])
@pytest.mark.parametrize("other", ["001_renamed", "1_duplicate", "0001_collision"])
def test_multiple_scripts_for_same_version_rejected_before_writes(tmp_path, operation, other):
    (tmp_path / "001_first.sql").write_text("-- backend: mysql\nSELECT 1;")
    (tmp_path / f"{other}.sql").write_text("-- backend: all\nSELECT 2;")
    conn = _FakeMySQLConnection()
    with pytest.raises(ValueError, match="Duplicate"):
        getattr(MigrationRunner(tmp_path), operation)(conn, "mysql")
    assert not conn.cursor_instance._migrations and not conn.cursor_instance._tables


@pytest.mark.parametrize("operation", ["apply", "pending"])
@pytest.mark.parametrize("case", ["unrecognized", "absent", "alias", "blank", "missing"])
def test_unverifiable_history_fails_before_next_version(tmp_path, operation, case):
    first = tmp_path / "001_first.sql"
    first.write_text("-- backend: mysql\nSELECT 1;")
    conn = _FakeMySQLConnection()
    runner = MigrationRunner(tmp_path)
    assert runner.apply(conn, "mysql") == ["001"]
    (tmp_path / "002_next.sql").write_text("SELECT 2;")
    rows = conn.cursor_instance._migrations
    if case == "unrecognized":
        rows.append(("999", 123.0, "a" * 64))
    elif case == "absent":
        first.unlink()
    else:
        ver, ts, checksum = rows[0]
        rows[0] = (
            "1" if case == "alias" else ver,
            ts,
            {"blank": "", "missing": None}.get(case, checksum),
        )
    before = list(rows)
    with pytest.raises(RuntimeError, match="Migration"):
        getattr(runner, operation)(conn, "mysql")
    assert before == conn.cursor_instance._migrations
    assert not any(r[0] == "002" for r in rows)


def test_sql_execution_uses_the_exact_bytes_that_were_verified(tmp_path, monkeypatch):
    import hashlib

    first, changed = b"-- backend: mysql\nSELECT 1;", b"-- backend: mysql\nSELECT 2;"
    file = tmp_path / "001_first.sql"
    file.write_bytes(first)
    runner = MigrationRunner(tmp_path)
    conn = _FakeMySQLConnection()
    original = Path.read_bytes

    def replaced(path):
        data = original(path)
        if path == file:
            path.write_bytes(changed)
        return data

    monkeypatch.setattr(Path, "read_bytes", replaced)
    executed = []
    monkeypatch.setattr(runner, "_execute_script", lambda conn, sql: executed.append(sql.encode()))
    assert runner.apply(conn, "mysql") == ["001"]
    assert executed == [first]
    assert conn.cursor_instance._migrations[0][2] == hashlib.sha256(executed[0]).hexdigest()


@pytest.mark.parametrize("operation", ["pending", "apply"])
def test_applied_versions_must_form_a_prefix(tmp_path, operation):
    conn = _FakeMySQLConnection()
    (tmp_path / "001_first.sql").write_text("-- backend: mysql\nSELECT 1;")
    (tmp_path / "037_second.sql").write_text("-- backend: mysql\nSELECT 37;")
    runner = MigrationRunner(tmp_path)
    assert runner.apply(conn, "mysql") == ["001", "037"]
    rows = conn.cursor_instance._migrations
    rows.pop(0)
    with pytest.raises(RuntimeError, match="Migration"):
        getattr(runner, operation)(conn, "mysql")
    assert [row[0] for row in conn.cursor_instance._migrations] == ["037"]


@pytest.mark.parametrize("header", [
    "-- backend: other", "-- backend: mysql-test", " -- backend: sqlite", "-- backend: ",
])
def test_invalid_migration_marker_cannot_silently_skip_a_script(tmp_path, header):
    (tmp_path / "001_first.sql").write_text(header + "\nSELECT 1;")
    conn = _FakeMySQLConnection()
    with pytest.raises(ValueError, match="backend"):
        MigrationRunner(tmp_path).apply(conn, "mysql")
    assert not conn.cursor_instance.executed


def test_rollback_disconnect_does_not_replace_migration_failure(tmp_path, monkeypatch):
    (tmp_path / "001_first.sql").write_text("-- backend: all\nSELECT 1;")
    conn = _FakeMySQLConnection()
    runner = MigrationRunner(tmp_path)
    calls = []

    def fail_script(*args):
        calls.append("sql")
        raise ValueError("invalid statement")

    def fail_cleanup():
        calls.append("rollback")
        raise ConnectionError("rollback disconnected")

    monkeypatch.setattr(runner, "_execute_script", fail_script)
    monkeypatch.setattr(conn, "rollback", fail_cleanup)
    with pytest.raises(ValueError, match="invalid statement"):
        runner.apply(conn, "mysql")
    assert calls == ["sql", "rollback"]
    assert not conn.cursor_instance._migrations
