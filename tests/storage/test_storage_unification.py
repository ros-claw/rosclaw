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

    @pytest.mark.parametrize("url", [
        "seekdb://sender:CANARY@[bad/robot",
        "seekdb://sender:pw@db/robot?password=CANARY#CANARY",
        "seekdb://sender:pw@db:CANARY/robot",
        "seekdb://sender:pw/CANARY@db/robot",
        "sender:CANARY@db",
        "seekdb://sender:pa%23ss@host/robot#CANARY",
    ])
    def test_invalid_sql_destinations_do_not_echo_or_bind(self, tmp_path, url):
        from rosclaw.storage.fact_delivery import bind_sql_destination, destination_binding

        assert "CANARY" not in _sanitize_url(url)
        for backend in ("mysql", "seekdb_server"):
            with pytest.raises(ValueError) as exc:
                StorageFactory.create_structured_store(backend=backend, url=url)
            assert "CANARY" not in str(exc.value)
        with pytest.raises(ValueError) as exc:
            bind_sql_destination(tmp_path / "queue", url)
        assert "CANARY" not in str(exc.value)
        assert not destination_binding(tmp_path / "queue").exists()

    @pytest.mark.parametrize("url", [
        "seekdb://sender@/robot", "seekdb://sender@db:0/robot", "mysql://:pw@host/robot",
        "mysql://sender@db//robot", "seekdb://sender@db:/robot", "seekdb://sender@db/robot/other",
        "seekdb://sender%00name@db/robot", "seekdb://sender:a%2@db/robot",
        "seekdb://sender@db/robot\n", "mysql://sender:pw@db/robot;other",
        "seekdb://sender@[::1]else:2881/robot", "seekdb://sender@db%2fremote/robot",
        "seekdb://sender@[::1]:0/robot", "seekdb://sender@db", "seekdb://sender@db/",
    ])
    def test_reject_ambiguous_sql_destination_before_binding(self, tmp_path, url):
        from rosclaw.storage.fact_delivery import bind_sql_destination, destination_binding

        for backend in ("mysql", "seekdb_server"):
            with pytest.raises(ValueError):
                StorageFactory.create_structured_store(backend=backend, url=url)
        queue = tmp_path / "queue"
        with pytest.raises(ValueError):
            bind_sql_destination(queue, url)
        assert not destination_binding(queue).exists()

    def test_legacy_config_cannot_override_sql_explicitly_with_padded_url(self, tmp_path):
        from rosclaw.storage.factory import resolve_store_config

        with pytest.raises(ValueError, match="Legacy SQLite"):
            resolve_store_config({}, tmp_path, backend="memory", url=" sqlite:///legacy.db")

    def test_sql_and_retrieval_profile_share_one_identity(self, tmp_path):
        import hashlib

        from rosclaw.storage.fact_delivery import bind_sql_destination, destination_binding

        url = "mysql+pymysql://user%40tenant:pa%3Ass%40%23%2B%3F@[::1]:2882/lab"
        for backend in ("mysql", "seekdb_server"):
            store = StorageFactory.create_structured_store(backend=backend, url=url)
            assert (store._host, store._port, store._database) == ("::1", 2882, "lab")
            assert (store._user, store._password) == ("user@tenant", "pa:ss@#+?")
        queue = tmp_path / "queue"
        assert bind_sql_destination(queue, url) == url
        assert destination_binding(queue).read_text() == hashlib.sha256(b"::1\0" b"2882\0lab").hexdigest()
        rotated = "seekdb://user%40tenant:next@[::1]:2882/lab"
        assert bind_sql_destination(queue, rotated) == rotated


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
