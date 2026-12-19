"""Consolidated integration tests for the Phase 1 storage unification layer.

These tests exercise ``StorageFactory``, ``OutboxStore``, ``VectorStore``,
and ``MigrationRunner`` together through the public ``rosclaw.storage`` API.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from rosclaw.storage import StorageFactory
from rosclaw.storage.factory import _sanitize_url
from rosclaw.storage.migrations import MigrationRunner
from rosclaw.storage.outbox import OutboxStore


class TestStorageFactoryUnification:
    def test_factory_rejects_http_url_for_sql_backend(self) -> None:
        with pytest.raises(ValueError, match="HTTP"):
            StorageFactory.create_knowledge_store(
                backend="mysql",
                url="http://localhost:2882",
            )

    def test_sanitize_url_redacts_password(self) -> None:
        url = "mysql://root:secret@127.0.0.1:2881/rosclaw"
        assert _sanitize_url(url) == "mysql://root:***@127.0.0.1:2881/rosclaw"


class TestOutboxAndMigrationsTogether:
    def test_outbox_migrations_and_stats(self, tmp_path: Path) -> None:
        db_path = tmp_path / "outbox.sqlite"
        outbox = OutboxStore(db_path=str(db_path))
        stats = outbox.stats()
        assert stats == {
            "total": 0,
            "pending": 0,
            "inflight": 0,
            "retry": 0,
            "delivered": 0,
            "failed": 0,
            "dead_letters": 0,
            "oldest_pending_sec": None,
            "oldest_unacknowledged_sec": None,
        }

    def test_migration_runner_baseline_idempotent(self) -> None:
        from tests.storage.test_migrations import _FakeMySQLConnection

        conn = _FakeMySQLConnection()
        runner = MigrationRunner()
        assert "001" in runner.apply(conn, "mysql")
        assert runner.apply(conn, "mysql") == []
        assert "schema_migrations" in conn.cursor_instance._tables

    def test_split_statements_ignores_semicolons_in_strings(self) -> None:
        from rosclaw.storage.migrations import _split_statements

        sql = """
        INSERT INTO t (name) VALUES ('a;b'); -- inline comment; ignore
        UPDATE t SET name = 'c' WHERE id = 1;
        /* block ; comment */
        SELECT * FROM t;
        """
        statements = _split_statements(sql)
        assert statements == [
            "INSERT INTO t (name) VALUES ('a;b')",
            "UPDATE t SET name = 'c' WHERE id = 1",
            "SELECT * FROM t",
        ]

    def test_migration_runner_commits_mysql(self, tmp_path: Path) -> None:
        from rosclaw.storage.migrations import MigrationRunner

        migrations_dir = tmp_path / "migs"
        migrations_dir.mkdir()
        migrations_dir.joinpath("001_test.sql").write_text(
            "CREATE TABLE demo (id INT PRIMARY KEY);", encoding="utf-8"
        )

        commits: list[None] = []
        executed: list[str] = []

        class FakeCursor:
            def execute(self, sql: str, params: tuple | None = None) -> None:
                executed.append(sql)

            def fetchall(self) -> list[dict[str, Any]]:
                return []

            def __enter__(self) -> FakeCursor:
                return self

            def __exit__(self, *args: Any) -> None:
                pass

        class FakeConnection:
            def __init__(self) -> None:
                self._cursor = FakeCursor()

            def cursor(self) -> FakeCursor:
                return self._cursor

            def commit(self) -> None:
                commits.append(None)

        conn = FakeConnection()
        runner = MigrationRunner(migrations_dir=str(migrations_dir))
        applied = runner.apply(conn, "mysql")
        assert applied == ["001"]
        assert commits, "MigrationRunner must commit MySQL migrations"
        assert any("schema_migrations" in sql for sql in executed)
