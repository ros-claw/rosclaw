"""PR-DF-06: rosclaw memory migrate — legacy experience_graph -> memory_items."""

import json
import sys
from unittest.mock import MagicMock

from rosclaw.cli import main
from tests.legacy_archive import seed_archive


def _seed_legacy(db_path, rows=3):
    seed_archive(db_path, "experience_graph", [
            {
                "id": f"exp_{i}",
                "robot_id": "sim_test",
                "event_type": "praxis",
                "instruction": f"task {i}",
                "outcome": "failure" if i == 0 else "success",
                "error_details": "slip" if i == 0 else None,
                "timestamp": 1700000000.0 + i,
            } for i in range(rows)
    ])


def test_migrate_cli_and_idempotency(tmp_path, monkeypatch, capsys):
    home = tmp_path / ".rosclaw"
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
    db = home / "memory" / "seekdb.sqlite"
    db.parent.mkdir(parents=True)
    _seed_legacy(db)
    before = db.read_bytes()
    from rosclaw.memory.seekdb_client import InMemoryStructuredStore, SeekDBSQLStore

    # Exercise the CLI against a distinct test destination.
    store = MagicMock(spec=SeekDBSQLStore, wraps=InMemoryStructuredStore())
    monkeypatch.setattr("rosclaw.cli._practice_seekdb_client", lambda args: store)

    monkeypatch.setattr(sys, "argv", ["rosclaw", "memory", "migrate", "--limit", "1"])
    assert main() == 2
    assert "No records copied" in capsys.readouterr().err
    store.connect.assert_not_called()
    store.insert.assert_not_called()
    assert db.read_bytes() == before

    monkeypatch.setattr(sys, "argv", ["rosclaw", "memory", "migrate", "--json"])
    assert main() == 0
    first = json.loads(capsys.readouterr().out)
    assert first["from"] == "experience_graph"
    assert first["scanned"] == 3
    assert first["migrated"] == 3

    # failure outcome maps to failure memory; the rest episodic
    assert db.read_bytes() == before
    store.connect()
    assert store.count("memory_items", {"memory_type": "failure"}) == 1
    assert store.count("memory_items", {"memory_type": "episodic"}) == 2
    store.disconnect()

    # rerun: nothing duplicates
    monkeypatch.setattr(sys, "argv", ["rosclaw", "memory", "migrate", "--json"])
    assert main() == 0
    second = json.loads(capsys.readouterr().out)
    assert second["migrated"] == 0
    assert second["deduplicated"] == 3
    assert db.read_bytes() == before

    from rosclaw.memory.repository import MemoryRepository

    store.connect()
    repo = MemoryRepository(store)
    [failure] = repo.query({"memory_type": "failure"})
    assert repo.forget(failure.memory_id) == (True, False)
    store.disconnect()
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["suppressed"] == 1 and result["skipped"] == 0
    assert result["deduplicated"] == 2 and result["migrated"] == 0
    assert db.read_bytes() == before


def test_migrate_missing_db_is_clean_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / ".rosclaw"))
    monkeypatch.setattr(sys, "argv", ["rosclaw", "memory", "migrate"])
    assert main() == 1
    assert "not found" in capsys.readouterr().err


def test_migrate_requires_checkpoint_before_opening_destination(tmp_path, monkeypatch, capsys):
    import sqlite3
    from contextlib import closing

    from rosclaw.memory.seekdb_client import InMemoryStructuredStore, SeekDBSQLStore

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "home"))
    db = tmp_path / "memory.sqlite"
    _seed_legacy(db)
    store = MagicMock(spec=SeekDBSQLStore, wraps=InMemoryStructuredStore())
    monkeypatch.setattr("rosclaw.cli._practice_seekdb_client", lambda args: store)
    monkeypatch.setattr(
        sys, "argv", ["rosclaw", "memory", "migrate", "--source-sqlite", str(db), "--json"]
    )
    with closing(sqlite3.connect(db)) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute("UPDATE experience_graph SET instruction='recovered' WHERE id='exp_1'")
        writer.commit()
        assert main() != 0
        assert "checkpointed" in capsys.readouterr().err
        store.connect.assert_not_called()
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["migrated"] == 3
    assert list(tmp_path.glob("memory.sqlite*")) == [db]


def test_migrate_malformed_file_is_clean_error(tmp_path, monkeypatch, capsys):
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    db = tmp_path / "archive"
    db.write_bytes(b"not a database")
    store = MagicMock(spec=SeekDBSQLStore)
    monkeypatch.setattr("rosclaw.cli._practice_seekdb_client", lambda args: store)
    monkeypatch.setattr(
        sys, "argv", ["rosclaw", "memory", "migrate", "--source-sqlite", str(db), "--json"]
    )
    assert main() == 2
    assert "legacy memory archive" in capsys.readouterr().err
    store.connect.assert_not_called()
    assert db.read_bytes() == b"not a database"
