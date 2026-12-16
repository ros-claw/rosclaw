"""Fault injection: process restart — reconcile finds the gap, repair closes it."""

from __future__ import annotations

from pathlib import Path

from rosclaw.practice.storage.catalog import PracticeCatalog


def test_restart_reconcile_and_backfill(tmp_path: Path) -> None:
    db = tmp_path / "catalog.sqlite"

    # Abruptly exit a real child so no background thread can later drain
    # uncommitted events into the reopened catalog.
    import os
    import subprocess
    import sys

    expected_ids = {f"e{i:03d}" for i in range(50)}
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os, sys
from rosclaw.practice.storage.catalog import PracticeCatalog
catalog = PracticeCatalog(sys.argv[1], event_batch_size=500, event_flush_ms=60_000)
for i in range(50):
    catalog.insert_event({"event_id": f"e{i:03d}", "practice_id": "p1"}, index={"session_id": "s1"})
os._exit(0)
""",
            str(db),
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        check=True,
        timeout=30,
    )

    # Process B: reopen and reconcile — the unflushed events are missing.
    catalog_b = PracticeCatalog(db, event_batch_size=1)
    persisted = {
        row[0]
        for row in catalog_b._conn.execute("SELECT event_id FROM events WHERE practice_id = 'p1'")
    }
    assert catalog_b.list_event_index(session_id="s1") == []
    missing = expected_ids - persisted
    assert len(missing) == 50  # nothing was committed before the crash

    # Backfill from the raw JSONL (source of truth) and reconcile again.
    for event_id in sorted(missing):
        catalog_b.insert_event({"event_id": event_id, "practice_id": "p1"})
    persisted = {
        row[0]
        for row in catalog_b._conn.execute("SELECT event_id FROM events WHERE practice_id = 'p1'")
    }
    assert persisted == expected_ids
    catalog_b.close()
