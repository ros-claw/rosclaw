"""Tests for rosclaw db reconcile."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import yaml

from rosclaw.storage.cli import cmd_db_reconcile, reconcile_practice


def _write_session(
    root: Path,
    practice_id: str,
    event_ids: list[str],
    *,
    session_id: str | None = None,
    episode_id: str | None = None,
) -> Path:
    session_id = session_id or f"sess_{practice_id}"
    episode_id = episode_id or f"ep_{practice_id}"
    session_dir = root / "sessions" / practice_id
    raw = session_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with (raw / "events.jsonl").open("w", encoding="utf-8") as f:
        for i, event_id in enumerate(event_ids):
            f.write(
                json.dumps(
                    {
                        "event_id": event_id,
                        "practice_id": practice_id,
                        "session_id": session_id,
                        "episode_id": episode_id,
                        "event_type": "skill.invoke",
                        "sequence_id": i + 1,
                    }
                )
                + "\n"
            )
    (session_dir / "episode.json").write_text(
        json.dumps({"event_count": len(event_ids)}), encoding="utf-8"
    )
    (session_dir / "manifest.yaml").write_text(
        yaml.safe_dump({"practice_id": practice_id, "event_count": len(event_ids)}),
        encoding="utf-8",
    )

    indexes = root / "indexes"
    indexes.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(indexes / "practice_catalog.sqlite"))
    conn.execute(
        "CREATE TABLE IF NOT EXISTS practices (practice_id TEXT PRIMARY KEY, session_id TEXT, episode_id TEXT)"
    )
    conn.execute("CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY, practice_id TEXT)")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS practice_event_index (event_id TEXT PRIMARY KEY, session_id TEXT, episode_id TEXT)"
    )
    conn.execute(
        "INSERT OR REPLACE INTO practices (practice_id, session_id, episode_id) VALUES (?, ?, ?)",
        (practice_id, session_id, episode_id),
    )
    for event_id in event_ids:
        conn.execute(
            "INSERT OR REPLACE INTO events (event_id, practice_id) VALUES (?, ?)",
            (event_id, practice_id),
        )
        conn.execute(
            "INSERT OR REPLACE INTO practice_event_index (event_id, session_id, episode_id) VALUES (?, ?, ?)",
            (event_id, session_id, episode_id),
        )
    conn.commit()
    conn.close()
    return session_dir


def test_reconcile_passes_for_consistent_session(tmp_path: Path) -> None:
    ids = [f"evt_{i:04d}" for i in range(50)]
    _write_session(tmp_path, "prac_ok", ids)
    report = reconcile_practice("prac_ok", str(tmp_path))
    assert report["passed"]
    assert report["raw_jsonl"] == 50
    assert report["catalog_events"] == 50
    assert report["event_index"] == 50
    assert report["manifest_event_count"] == 50
    assert report["episode_event_count"] == 50
    assert report["duplicates"] == 0
    hashes = report["hashes"]
    assert hashes["jsonl_event_ids"] == hashes["catalog_event_ids"] == hashes["event_index_ids"]


def test_reconcile_fails_when_catalog_missing_events(tmp_path: Path) -> None:
    ids = [f"evt_{i:04d}" for i in range(10)]
    _write_session(tmp_path, "prac_gap", ids)
    catalog = tmp_path / "indexes" / "practice_catalog.sqlite"
    conn = sqlite3.connect(str(catalog))
    conn.execute("DELETE FROM events WHERE event_id = 'evt_0003'")
    conn.commit()
    conn.close()
    report = reconcile_practice("prac_gap", str(tmp_path))
    assert not report["passed"]
    assert report["missing"] == ["evt_0003"]
    assert report["missing_count"] == 1


def test_reconcile_detects_duplicate_event_ids(tmp_path: Path) -> None:
    ids = [f"evt_{i:04d}" for i in range(5)]
    session_dir = _write_session(tmp_path, "prac_dup", ids)
    with (session_dir / "raw" / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event_id": "evt_0001", "practice_id": "prac_dup"}) + "\n")
    report = reconcile_practice("prac_dup", str(tmp_path))
    assert not report["passed"]
    assert report["duplicates"] == 1


def test_reconcile_missing_session_reports_error(tmp_path: Path) -> None:
    report = reconcile_practice("prac_missing", str(tmp_path))
    assert not report["passed"]
    assert report["error"] == "events.jsonl not found"


def test_reconcile_remote_counts(tmp_path: Path) -> None:
    from rosclaw.memory.seekdb_client import InMemoryStructuredStore
    from rosclaw.practice.seekdb_ingestor import PracticeFactIngestor
    from tests.test_practice_v2_evidence_bridge import _record_practice_v2_fixture

    pid = "practice_rh56_minimal_loop"
    _record_practice_v2_fixture(tmp_path)
    remote = InMemoryStructuredStore()
    with PracticeFactIngestor(tmp_path, seekdb_client=remote) as ingestor:
        imported = ingestor.ingest_practice(pid)
        assert imported.success
        report = reconcile_practice(pid, str(tmp_path), remote_client=remote)
        assert report["passed"]
        assert report["remote_verified"] == imported.table_counts
        assert report["remote_episode"] == report["remote_memories"] == 1
        remote.delete("failures", remote.query("failures")[0]["id"])
        missing = reconcile_practice(pid, str(tmp_path), remote_client=remote)
        assert not missing["passed"] and "failures" in missing["remote_error"]
        assert remote.count("failures") == 0
        from rosclaw.storage.reconciler import DataReconciler

        recovered = DataReconciler(structured_store=remote, data_root=tmp_path).reconcile_practice(
            pid
        )
        assert recovered["steps"]["fact_ingest"]["replayed"]
        assert reconcile_practice(pid, str(tmp_path), remote_client=remote)["passed"]


def test_cmd_db_reconcile_all_json(tmp_path: Path, capsys) -> None:
    _write_session(tmp_path, "prac_a", [f"evt_a{i}" for i in range(4)])
    _write_session(tmp_path, "prac_b", [f"evt_b{i}" for i in range(6)])
    args = argparse.Namespace(
        practice_id=None,
        all=True,
        data_root=str(tmp_path),
        remote=False,
        json=True,
        backend="memory",
        url=None,
        path=None,
        max_missing=20,
    )
    rc = cmd_db_reconcile(args)
    assert rc == 0
    output = json.loads(capsys.readouterr().out)
    assert output["passed"]
    assert {r["practice_id"] for r in output["sessions"]} == {"prac_a", "prac_b"}


def test_matching_last_ids_cannot_hide_duplicate_json_fields(tmp_path: Path):
    directory = _write_session(tmp_path, "prac_mixed", ["good"])
    path = directory / "raw" / "events.jsonl"
    path.write_text('{"event_id":"foreign",' + path.read_text()[1:])
    report = reconcile_practice("prac_mixed", str(tmp_path))
    assert not report["passed"]
    assert report["parse_errors"] == 1
