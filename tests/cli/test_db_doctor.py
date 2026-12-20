"""Tests for rosclaw db status / doctor CLI commands."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path


class TestDbStatus:
    def test_db_status_memory_json(self, capsys):
        from rosclaw.cli import main

        sys.argv = ["rosclaw", "db", "status", "--backend", "memory", "--json"]
        assert main() == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["backend"] == "memory"
        assert data["ping"]["connected"] is True
        assert data["capabilities"]["persistent"] is False

    def test_db_status_unknown_backend(self, capsys):
        from rosclaw.cli import main

        sys.argv = ["rosclaw", "db", "status", "--backend", "postgres", "--json"]
        assert main() == 1
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["connected"] is False
        assert "postgres" in data["error"]


class TestDbDoctor:
    def test_db_doctor_memory_json(self, tmp_path: Path, capsys, monkeypatch):
        from rosclaw.cli import main

        home = tmp_path / "rosclaw_home"
        home.mkdir()
        practice_root = tmp_path / "practice"
        practice_root.mkdir()

        def _resolve_home():
            return home

        monkeypatch.setattr("rosclaw.storage.cli.resolve_home", _resolve_home)

        config_path = home / "config"
        config_path.mkdir(parents=True)
        config_path.joinpath("rosclaw.yaml").write_text(
            f"schema_version: '1.0'\n"
            f"workspace:\n  home: {home}\n"
            f"runtime:\n  seekdb_backend: memory\n"
            f"practice:\n  output_dir: {practice_root}\n",
            encoding="utf-8",
        )

        sys.argv = ["rosclaw", "db", "doctor", "--backend", "memory", "--json"]
        assert main() == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["checks"]
        assert not data["issues"]

    def test_db_doctor_detects_http_url_mismatch(self, capsys):
        from rosclaw.cli import main

        sys.argv = [
            "rosclaw",
            "db",
            "doctor",
            "--backend",
            "mysql",
            "--url",
            "http://localhost:2882",
            "--json",
        ]
        assert main() == 1
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert any("HTTP" in issue for issue in data["issues"])

    def test_db_doctor_outbox_stats(self, tmp_path: Path, capsys, monkeypatch):
        from rosclaw.cli import main

        home = tmp_path / "rosclaw_home"
        home.mkdir()
        practice_root = tmp_path / "practice"
        practice_root.mkdir()

        def _resolve_home():
            return home

        monkeypatch.setattr("rosclaw.storage.cli.resolve_home", _resolve_home)

        # Create a rosclaw.yaml that enables the outbox.
        config_path = home / "config"
        config_path.mkdir(parents=True)
        config_path.joinpath("rosclaw.yaml").write_text(
            f"schema_version: '1.0'\n"
            f"workspace:\n  home: {home}\n"
            f"runtime:\n  seekdb_backend: memory\n"
            f"practice:\n  output_dir: {practice_root}\n"
            f"storage:\n  outbox_enabled: true\n",
            encoding="utf-8",
        )

        sys.argv = ["rosclaw", "db", "doctor", "--json"]
        assert main() == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["outbox"]["total"] == 0
        assert data["outbox"]["pending"] == 0
        assert not (home / "storage" / "outbox.sqlite").exists()
        assert [c["name"] for c in data["checks"]].count("outbox") == 1

        from rosclaw.storage.outbox import OutboxStore

        path = home / "storage" / "outbox.sqlite"
        queue = OutboxStore(str(path))
        try:
            queue.mark_failed(queue.enqueue("t", {"i": 1}), "failure", max_retries=1)
            queue.enqueue("t", {"i": 2})
        finally:
            queue.close()
        original = path.read_bytes()
        assert main() == 1
        report = json.loads(capsys.readouterr().out)
        assert report["outbox"]["pending"] == report["outbox"]["dead_letters"] == 1
        assert [c["ok"] for c in report["checks"] if c["name"] == "outbox"] == [False]
        assert len([i for i in report["issues"] if "dead-letter" in i]) == 1
        sys.argv = ["rosclaw", "db", "status", "--json"]
        assert main() == 0
        assert json.loads(capsys.readouterr().out)["outbox"]["pending"] == 1
        assert path.read_bytes() == original

    def test_db_doctor_detects_event_count_mismatch(self, tmp_path: Path, capsys, monkeypatch):
        from rosclaw.cli import main

        home = tmp_path / "rosclaw_home"
        home.mkdir()
        practice_root = tmp_path / "practice"
        practice_root.mkdir()

        def _resolve_home():
            return home

        monkeypatch.setattr("rosclaw.storage.cli.resolve_home", _resolve_home)

        config_path = home / "config"
        config_path.mkdir(parents=True)
        config_path.joinpath("rosclaw.yaml").write_text(
            f"schema_version: '1.0'\n"
            f"workspace:\n  home: {home}\n"
            f"runtime:\n  seekdb_backend: memory\n"
            f"practice:\n  output_dir: {practice_root}\n",
            encoding="utf-8",
        )

        session_dir = practice_root / "sessions" / "prac_test_0001"
        raw_dir = session_dir / "raw"
        raw_dir.mkdir(parents=True)
        session_dir.joinpath("episode.json").write_text(
            json.dumps({"event_count": 5}),
            encoding="utf-8",
        )
        raw_dir.joinpath("events.jsonl").write_text(
            "{}\n{}\n{}\n",
            encoding="utf-8",
        )

        sys.argv = ["rosclaw", "db", "doctor", "--json"]
        assert main() == 1
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert any("event_count" in issue for issue in data["issues"])
        assert data["latest_session"]["events_jsonl_lines"] == 3
        assert data["latest_session"]["event_count"] == 5

    def test_db_doctor_detects_timeline_residual(self, tmp_path: Path, capsys, monkeypatch):
        from rosclaw.cli import main

        home = tmp_path / "rosclaw_home"
        home.mkdir()
        practice_root = tmp_path / "practice"
        practice_root.mkdir()

        def _resolve_home():
            return home

        monkeypatch.setattr("rosclaw.storage.cli.resolve_home", _resolve_home)

        config_path = home / "config"
        config_path.mkdir(parents=True)
        config_path.joinpath("rosclaw.yaml").write_text(
            f"schema_version: '1.0'\n"
            f"workspace:\n  home: {home}\n"
            f"runtime:\n  seekdb_backend: memory\n"
            f"practice:\n  output_dir: {practice_root}\n",
            encoding="utf-8",
        )

        session_dir = practice_root / "sessions" / "prac_test_0002"
        raw_dir = session_dir / "raw"
        raw_dir.mkdir(parents=True)
        session_dir.joinpath("episode.json").write_text(
            json.dumps({"event_count": 1}),
            encoding="utf-8",
        )
        raw_dir.joinpath("events.jsonl").write_text("{}\n", encoding="utf-8")
        session_dir.joinpath("timeline.jsonl").write_text("{}\n", encoding="utf-8")

        sys.argv = ["rosclaw", "db", "doctor", "--json"]
        assert main() == 1
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert any("timeline.jsonl" in issue for issue in data["issues"])


class TestDbStatusExtensions:
    def test_db_status_reports_vector_disabled_for_memory(self, capsys):
        from rosclaw.cli import main

        sys.argv = ["rosclaw", "db", "status", "--backend", "memory", "--json"]
        assert main() == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["vector"]["enabled"] is False


class TestMigrationStatusHelper:
    def test_migration_status_memory_is_zero(self):
        from rosclaw.storage.cli import _migration_status

        result = _migration_status(object(), "memory")
        assert result == {"pending": 0, "versions": []}

    def test_migration_status_mysql_uses_context_manager(self, monkeypatch):
        from rosclaw.storage.cli import _migration_status

        class FakeConnection:
            pass

        class FakeClient:
            @property
            def _connection(self):
                @contextlib.contextmanager
                def _cm():
                    yield FakeConnection()

                return _cm()

        captured = []

        def fake_pending(_self, connection, backend):
            captured.append(connection)
            return ["003"]

        monkeypatch.setattr("rosclaw.storage.cli.MigrationRunner.pending", fake_pending)
        result = _migration_status(FakeClient(), "mysql")
        assert result == {"pending": 1, "versions": ["003"]}
        assert len(captured) == 1
        assert isinstance(captured[0], FakeConnection)


def test_db_commands_do_not_boot_the_robot_cli(tmp_path, monkeypatch, capsys):
    from rosclaw.entrypoint import _dispatch

    monkeypatch.setitem(sys.modules, "rosclaw.cli", None)
    monkeypatch.setattr(sys, "argv", ["rosclaw"])
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    assert _dispatch(["db", "receipt-facts", "--outbox", str(tmp_path / "missing")]) == 1
    assert "existing outbox" in capsys.readouterr().err
    assert _dispatch(["db", "status", "--backend", "memory", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["backend"] == "memory"
    monkeypatch.delenv("ROSCLAW_SEEKDB_URL", raising=False)
    assert _dispatch(["db", "provision"]) == 2
    assert "ROSCLAW_SEEKDB_URL" in capsys.readouterr().err


def test_fact_status_never_uses_workspace_or_admin_credentials(tmp_path, monkeypatch, capsys):
    from unittest.mock import patch

    from rosclaw.entrypoint import _dispatch
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://admin:CANARY@db/history")
    read_dsn = "seekdb://reader:CANARY@db/site"
    command = ["db", "status", "--facts", "--json"]
    with (
        patch("rosclaw.storage.cli._load_storage_config", side_effect=AssertionError),
        patch.object(SeekDBSQLStore, "_open_connection") as connect,
    ):
        for scope, url, flags in (
            ("lab", "", []),
            ("", read_dsn, []),
            ("invalid scope", read_dsn, []),
            ("lab", "seekdb://reader:CANARY@[broken/db", []),
            ("lab", read_dsn, ["--backend", "memory"]),
            ("lab", read_dsn, ["--path", str(tmp_path)]),
            ("lab", read_dsn, ["--url", read_dsn]),
        ):
            monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", scope)
            monkeypatch.setenv("ROSCLAW_MEMORY_SEEKDB_URL", url)
            assert _dispatch([*command, *flags]) == 2
            capture = capsys.readouterr()
            assert "CANARY" not in capture.out + capture.err
            assert json.loads(capture.out)["status"] == "HISTORY_CONFIGURATION_INVALID"
        connect.assert_not_called()


def test_failed_ping_prevents_followup_connections_and_fixes(tmp_path, monkeypatch, capsys):
    from unittest.mock import MagicMock, patch

    from rosclaw.entrypoint import _dispatch
    from rosclaw.storage.cli import StoreFactory

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://reader@db/history")
    result = {"connected": False, "error": "connection failed"}
    for command in (["status"], ["doctor", "--fix"]):
        client = MagicMock()
        with (
            patch("rosclaw.storage.cli._create_client", return_value=client),
            patch.object(StoreFactory, "ping", return_value=result),
            patch("rosclaw.storage.cli.MigrationRunner") as runner,
        ):
            assert _dispatch(["db", *command, "--json"]) == 1
            assert "connection failed" in capsys.readouterr().out
            runner.assert_not_called()
            client._connection.__enter__.assert_not_called()
            client.query.assert_not_called()
            client.disconnect.assert_called_once()


def test_sql_diagnostics_report_driver_code_without_driver_payload(tmp_path, monkeypatch, capsys):
    from unittest.mock import patch

    import pymysql

    from rosclaw.entrypoint import _dispatch
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://writer:CANARY@db/history")
    failure = pymysql.err.OperationalError(1045, "private CANARY")
    with patch.object(SeekDBSQLStore, "_open_connection", side_effect=failure):
        for action in (["status", "--json"], ["doctor", "--json"], ["provision"]):
            assert _dispatch(["db", *action]) == 1
            capture = capsys.readouterr()
            report = capture.out + capture.err
            assert "1045" in report and "CANARY" not in report


def test_db_status_keeps_client_initialization_failure_private(tmp_path, monkeypatch, capsys):
    from unittest.mock import patch

    import pymysql

    from rosclaw.entrypoint import _dispatch

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    failure = pymysql.err.OperationalError(1045, "private CANARY")
    with patch("rosclaw.storage.cli._create_client", side_effect=failure):
        for flags in ([], ["--json"]):
            assert _dispatch(["db", "status", *flags]) == 1
            capture = capsys.readouterr()
            assert "1045" in capture.out + capture.err
            assert "CANARY" not in capture.out + capture.err


def test_db_rejects_invalid_url_without_disclosing_authority(tmp_path, monkeypatch, capsys):
    from unittest.mock import patch

    from rosclaw.entrypoint import _dispatch
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    with patch.object(SeekDBSQLStore, "_open_connection") as open_conn:
        for dsn in ("seekdb://sender:CANARY@[db/test", "seekdb://sender@db:CANARY/history"):
            monkeypatch.setenv("ROSCLAW_SEEKDB_URL", dsn)
            for action in (["status", "--json"], ["doctor", "--json"], ["provision"]):
                assert _dispatch(["db", *action]) in (1, 2)
                capture = capsys.readouterr()
                assert "CANARY" not in capture.out + capture.err
        open_conn.assert_not_called()


def test_fact_views_fail_closed_before_ddl(tmp_path, monkeypatch, capsys):
    from unittest.mock import patch

    from rosclaw.entrypoint import _dispatch
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    command = ["db", "fact-views", "--scope"]
    with patch.object(SeekDBSQLStore, "_open_connection") as connect:
        for authority, database, scope in (
            ("owner@db/history", "history", "lab"),
            ("owner@db/history", "HISTORY", "lab"),
            ("owner@db/history", "foreign.views", "lab"),
            ("owner@db/history", "views", "lab'"),
            ("owner@db/history", "views", "x" * 129),
            ("owner@db/history", "views", ""),
            ("owner@db", "views", "lab"),
            ("owner@db/", "views", "lab"),
            ("root@db/history", "views", "lab"),
            ("db/history", "views", "lab"),
        ):
            monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://" + authority)
            assert _dispatch([*command, scope, "--database", database]) == 2
            assert not capsys.readouterr().out
        connect.assert_not_called()


def test_fact_views_report_no_success_or_secret_after_partial_ddl(tmp_path, monkeypatch, capsys):
    from unittest.mock import patch

    import pymysql

    from rosclaw.entrypoint import _dispatch
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://owner:private@db/history")
    with patch.object(SeekDBSQLStore, "_open_connection") as connect:
        cursor = connect.return_value.cursor.return_value.__enter__.return_value
        cursor.execute.side_effect = [0, 0, pymysql.Error(1142, "private server diagnostics")]
        assert _dispatch(["db", "fact-views", "--scope", "Lab", "--database", "visible"]) == 1
        output = capsys.readouterr()
        assert not output.out and "private" not in output.err and "1142" in output.err
        assert cursor.execute.call_count == 3
        assert all("DROP" not in str(call) for call in cursor.execute.call_args_list)
        connect.return_value.close.assert_called_once()
