"""PracticeRecorder and PracticeCoordinator captures from 311fe755, no live resources."""

import hashlib
import json
import os
import sqlite3
from pathlib import Path

import pytest
import yaml

from rosclaw.entrypoint import _dispatch
from rosclaw.practice.storage import recovery
from rosclaw.practice.storage.catalog import PracticeCatalog
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.practice.verifier import PracticeVerifier
from rosclaw.practice.writers.mcap_writer import McapWriter
from rosclaw.storage.outbox import OutboxStore
from rosclaw.storage.practice_recording_facts import stage_practice_recording

FIXTURES = Path(__file__).parents[1] / "fixtures/practice/recordings-1.3.json"
recording = pytest.mark.skipif(not McapWriter.is_available(), reason="MCAP is optional")


def _snapshot(root, kind="recorder"):
    # Byte-exact core files plus the original logical rows. No binary DB or
    # dependence on a git checkout. These captures intentionally predate seals.
    sample = json.loads(FIXTURES.read_bytes())[kind]
    layout = PracticeLayout(root)
    with PracticeCatalog(layout.catalog_db_path):
        pass
    with sqlite3.connect(layout.catalog_db_path) as conn:
        for table, rows in sample["catalog"].items():
            for row in rows:
                args = ",".join("?" for _ in row)
                conn.execute(
                    f"INSERT INTO {table} ({','.join(row)}) VALUES ({args})", tuple(row.values())
                )
        conn.execute("UPDATE practices SET seekdb_committed=1,reconcile_required=1")
    conn.close()
    for name, doc in sample["files"].items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(doc.encode())
    return layout, sample["catalog"]["practices"][0]["practice_id"]


def _run(capsys, layout, pid, *args, ok=True):
    status = _dispatch(
        [
            "db",
            "practice-migrate-1-3",
            "--data-root",
            str(layout.data_root),
            "--practice-id",
            pid,
            *map(str, args),
        ]
    )
    output = capsys.readouterr()
    assert status == (0 if ok else 1), output
    return json.loads(output.out)


def _tree(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }


def _reseal(layout, pid, kind, path):
    raw = path.read_bytes()
    with sqlite3.connect(layout.catalog_db_path) as conn:
        conn.execute(
            "UPDATE practice_artifacts SET sha256=?,size_bytes=? WHERE artifact_id=?",
            (hashlib.sha256(raw).hexdigest(), len(raw), pid + "_" + kind),
        )
    conn.close()


@pytest.mark.parametrize("kind", ["recorder", "coordinator"])
@recording
def test_migrate_closed_legacy_preserves_history_and_exact_bytes(tmp_path, capsys, kind):
    layout, pid = _snapshot(tmp_path / "original", kind)
    before = _tree(layout.data_root)
    plan = _run(capsys, layout, pid)
    assert plan["status"] == "INSPECTED"
    assert plan["evidence_domain"] == "UNKNOWN"
    assert plan["source"]["writer"] == kind
    assert plan["source"]["closed_at"]["manifest"] != plan["source"]["closed_at"]["episode_json"]
    paths = [layout.events_jsonl_path(pid)]
    if kind == "coordinator":
        paths.insert(0, paths[0].with_suffix(".jsonl.001"))
        assert plan["original_verify"]["passed"] is False
    raw = b"".join(part.read_bytes() for part in paths)
    assert plan["source"]["stream"]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert len(plan["source"]["stream"]["segments"]) == len(paths)
    queue = OutboxStore(str(tmp_path / "queue.sqlite"))
    records = []
    try:
        for target in [tmp_path / "one", tmp_path / "two"]:
            post = _run(
                capsys, layout, pid, "--source-sha256", plan["source_sha256"], "--out", target
            )
            assert post["status"] == "MIGRATED"
            copy = PracticeLayout(target)
            assert PracticeVerifier(target).verify(pid, strict=True).passed
            assert copy.events_jsonl_path(pid).read_bytes() == raw
            assert (
                hashlib.sha256((copy.session_dir(pid) / "recovery.json").read_bytes()).hexdigest()
                == post["recovery_sha256"]
            )
            out = yaml.safe_load(copy.manifest_path(pid).read_bytes())
            assert out["legacy_source"] == plan["source"]
            if kind == "coordinator":
                assert out["fact_verify"]["passed"] is False
                assert out["status"]["failure_labels"] == ["historical_timeout"]
            with PracticeCatalog(copy.catalog_db_path, read_only=True) as db:
                practice = db.get_practice(pid)
                assert not practice["seekdb_committed"] and not practice["reconcile_required"]
                assert db.count_events(pid) == plan["event_count"]
            fact = stage_practice_recording(
                target, pid, scope_id="site", outbox=queue, index_chunks=True
            )
            assert fact["evidence_domain"] == "UNKNOWN"
            assert fact["outcome"] == ("FAILED" if kind == "coordinator" else "success")
            records.append((post, fact))
        assert records[0] == records[1]
    finally:
        queue.close()
    assert _tree(layout.data_root) == before


@pytest.mark.parametrize(
    "case",
    [
        "open",
        "missing-index",
        "missing-event",
        "offset",
        "index-time",
        "other-task",
        "incomplete",
        "newer",
        "duplicate",
        "mcap-missing",
        "summary",
        "catalog-ref",
        "bad-time",
        "missing-segment",
        "gap",
        "empty",
        "segment-link",
        "hardlink",
        "wal",
        "journal",
        "shm",
        "other-body",
        "other-id",
        "bad-id",
        "nonfinite",
        "sequence",
        "duplicate-yaml",
        "episode-task",
        "episode-status",
        "source-count",
        "hidden-domain",
        "delivery",
        "metadata-scope",
        "metadata-duplicate",
        "non-binary-success",
        "non-integer-source-count",
        "anonymous-event",
        "anonymous-index",
        "mcap-foreign",
    ],
)
def test_inspection_fails_closed_on_unprovable_history(tmp_path, capsys, case):
    rotated = case in {
        "missing-segment",
        "gap",
        "segment-link",
        "other-body",
        "other-id",
        "bad-id",
        "nonfinite",
        "sequence",
        "source-count",
        "hidden-domain",
    }
    layout, pid = _snapshot(tmp_path / "source", "coordinator" if rotated else "recorder")
    path = layout.catalog_db_path
    events = layout.events_jsonl_path(pid)
    first = events.with_suffix(".jsonl.001")
    db_changes = {
        "open": "UPDATE practice_sessions SET status='open'",
        "missing-index": "DELETE FROM practice_event_index",
        "missing-event": "DELETE FROM events",
        "offset": "UPDATE practice_event_index SET byte_offset=1",
        "index-time": "UPDATE practice_event_index SET timestamp_ns=timestamp_ns+1",
        "other-task": "UPDATE events SET task_id='another'",
        "incomplete": "UPDATE practice_sessions SET metadata_json=json_set(metadata_json,'$.flush_barrier.target',0)",
        "newer": "UPDATE practice_sessions SET metadata_json=json_set(metadata_json,'$.flush_barrier.mcap_recording','disabled')",
        "mcap-missing": "UPDATE practice_sessions SET metadata_json=json_set(metadata_json,'$.flush_barrier.mcap_watermark',event_count)",
        "summary": "DELETE FROM practice_artifacts WHERE artifact_type='summary'",
        "catalog-ref": "UPDATE practices SET manifest_path='/other/manifest.yaml'",
        "bad-time": "UPDATE practices SET end_time='2000-01-01T00:00:00Z'",
        "source-count": "UPDATE practice_episodes SET metrics_json=json_set(metrics_json,'$.source_event_count',999)",
        "metadata-duplicate": """UPDATE practice_sessions SET metadata_json=
            '{"body_id":"other",'||substr(metadata_json, 2)""",
        "non-binary-success": "UPDATE practice_episodes SET success=2",
        "non-integer-source-count": """UPDATE practice_episodes SET metrics_json=json_set(
            metrics_json,'$.source_event_count',CAST(json_extract(metrics_json,
            '$.source_event_count') AS REAL))""",
        "anonymous-event": "INSERT INTO events(practice_id) SELECT practice_id FROM practices",
        "anonymous-index": """INSERT INTO practice_event_index(session_id,episode_id)
            SELECT session_id, episode_id FROM practices""",
        "metadata-scope": "UPDATE practice_sessions SET metadata_json=json_set(metadata_json,'$.task_id','foreign')",
    }
    if case in db_changes:
        with sqlite3.connect(path) as conn:
            conn.execute(db_changes[case])
        conn.close()
    elif case in ("wal", "journal", "shm"):
        path.with_name(path.name + "-" + case).touch()
    elif case == "empty":
        events.write_bytes(b"")
    elif case == "hardlink":
        os.link(events, tmp_path / "outside")
    elif case == "missing-segment":
        first.unlink()
    elif case == "gap":
        first.rename(events.with_suffix(".jsonl.002"))
    elif case == "segment-link":
        first.rename(tmp_path / "outside")
        first.symlink_to(tmp_path / "outside")
    elif case == "mcap-foreign":
        layout.mcap_path(pid).write_bytes(b"unregistered")
    elif case == "duplicate-yaml":
        p = layout.manifest_path(pid)
        p.write_text("event_count: 2\n" + p.read_text())
        _reseal(layout, pid, "manifest", p)
    elif case in ("episode-task", "episode-status"):
        p = layout.episode_json_path(pid)
        doc = json.loads(p.read_bytes())
        if case == "episode-task":
            doc["task"]["task_id"] = "different"
        else:
            doc["outcome"] = "FAILED"
        p.write_text(json.dumps(doc))
        _reseal(layout, pid, "episode_json", p)
    elif case == "delivery":
        (layout.session_dir(pid) / "recovery.json").write_text("{}")
    else:
        p = first if rotated else events
        docs = [json.loads(line) for line in p.read_bytes().splitlines()]
        if case == "duplicate":
            docs[1]["event_id"] = docs[0]["event_id"]
        elif case == "other-body":
            docs[1]["body_id"] = "different"
        elif case == "other-id":
            docs[0]["episode_id"] = "foreign"
        elif case == "bad-id":
            docs[1].pop("event_id")
        elif case == "sequence":
            docs[1]["sequence_id"] = 1
        elif case == "nonfinite":
            docs[0]["payload"]["value"] = float("nan")
        elif case == "hidden-domain":
            docs[1]["quality"]["evidence_domain"] = "REAL"
        else:
            raise AssertionError(case)
        p.write_text("".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in docs))
        if not rotated:
            _reseal(layout, pid, "events_jsonl", p)
    assert _run(capsys, layout, pid, ok=False)["status"] == "RECOVERY_FAILED"


@recording
@pytest.mark.parametrize(
    "fault",
    [
        "no-digest",
        "no-dest",
        "wrong",
        "earlier-segment",
        "late-catalog",
        "inside",
        "existing",
        "rename",
        "interrupted",
        "no-write",
    ],
)
def test_legacy_import_requires_exact_archive_and_atomic_output(
    tmp_path, capsys, monkeypatch, fault
):
    layout, pid = _snapshot(tmp_path / "subject", "coordinator")
    plan = _run(capsys, layout, pid)
    target = tmp_path / "migrated"
    digest = plan["source_sha256"]
    if fault == "wrong":
        digest = "1" * 64
    elif fault == "earlier-segment":
        p = layout.events_jsonl_path(pid).with_suffix(".jsonl.001")
        p.write_text(p.read_text().replace("历史观测0", "历史观测X"))
        assert _run(capsys, layout, pid)["source_sha256"] != digest
    elif fault == "late-catalog":
        with sqlite3.connect(layout.catalog_db_path) as db:
            db.execute("UPDATE practices SET reconcile_required=0")
        db.close()
    elif fault == "inside":
        target = layout.data_root / "dest"
    elif fault == "existing":
        target.mkdir()
    elif fault == "no-write":
        monkeypatch.setattr(McapWriter, "write", lambda *a: False)
    elif fault == "rename":

        def change(*a, **k):
            target.mkdir()
            (target / "unrelated").write_text("preserve")
            return original(*a, **k)

        original = recovery._rebuild
        monkeypatch.setattr(recovery, "_rebuild", change)
    elif fault == "interrupted":

        def fail(*a, **k):
            raise OSError("injected copy failure")

        monkeypatch.setattr(recovery, "_verify_events", fail)
    args = []
    if fault != "no-digest":
        args += ["--source-sha256", digest]
    if fault != "no-dest":
        args += ["--out", target]
    assert _run(capsys, layout, pid, *args, ok=False)["status"] == "RECOVERY_FAILED"
    if fault == "rename":
        assert (target / "unrelated").read_text() == "preserve"
    elif fault == "existing":
        assert list(target.iterdir()) == []
    else:
        assert not target.exists()
    assert not list(tmp_path.glob(".migrated-*"))


@recording
@pytest.mark.parametrize("diverged", [False, True])
def test_inspect_existing_mcap_before_authorizing_output(tmp_path, capsys, diverged):
    layout, pid = _snapshot(tmp_path / "source")
    with McapWriter(layout.mcap_path(pid)) as writer:
        for line in layout.events_jsonl_path(pid).read_bytes().splitlines():
            event = json.loads(line)
            if diverged and event["sequence_id"] == 2:
                event["payload"]["index"] = 20
            assert writer.write(event)
    with sqlite3.connect(layout.catalog_db_path) as conn:
        conn.execute(
            "UPDATE practice_sessions SET metadata_json=json_set("
            "metadata_json,'$.flush_barrier.mcap_watermark',event_count)"
        )
    conn.close()
    before = _tree(layout.data_root)
    report = _run(capsys, layout, pid, ok=not diverged)
    if diverged:
        assert report["status"] == "RECOVERY_FAILED"
    else:
        assert report["mcap_origin"] == "preserved"
        target = tmp_path / "copy"
        _run(capsys, layout, pid, "--source-sha256", report["source_sha256"], "--out", target)
        assert (
            PracticeLayout(target).mcap_path(pid).read_bytes() == layout.mcap_path(pid).read_bytes()
        )
    assert before == _tree(layout.data_root)


def test_cross_site_between_catalog_and_unsealed_segment(tmp_path, capsys):
    layout, pid = _snapshot(tmp_path / "source", "coordinator")
    with sqlite3.connect(layout.catalog_db_path) as conn:
        conn.execute(
            "UPDATE practice_sessions SET metadata_json=json_set(metadata_json,'$.site_id','Site')"
        )
    conn.close()
    part = layout.events_jsonl_path(pid).with_suffix(".jsonl.001")
    docs = [json.loads(line) for line in part.read_bytes().splitlines()]
    docs[1]["site_id"] = "site"
    part.write_text("".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in docs))
    assert _run(capsys, layout, pid, ok=False)["status"] == "RECOVERY_FAILED"


@recording
def test_archive_delivery_history_never_commits_migrated_copy(tmp_path, capsys):
    layout, pid = _snapshot(tmp_path / "source")
    p = layout.manifest_path(pid)
    doc = yaml.safe_load(p.read_bytes())
    doc["seekdb"].update(enabled=True, committed=True)
    p.write_text(yaml.safe_dump(doc))
    _reseal(layout, pid, "manifest", p)
    plan = _run(capsys, layout, pid)
    target = tmp_path / "converted"
    _run(capsys, layout, pid, "--out", target, "--source-sha256", plan["source_sha256"])
    migrated = yaml.safe_load(PracticeLayout(target).manifest_path(pid).read_bytes())
    assert migrated["legacy_source"]["seekdb"] == doc["seekdb"]
    assert migrated["seekdb"]["enabled"] is False
    assert migrated["seekdb"]["committed"] is None


@recording
@pytest.mark.integration
def test_legacy_practice_replay_keeps_scope_and_outcome(
    tmp_path, capsys, monkeypatch, disposable_seekdb_database
):
    """Replaying an old failure through two empty queues creates one physical fact."""
    import pymysql

    port, database = disposable_seekdb_database
    dsn = f"seekdb://root@127.0.0.1:{port}/{database}"
    for name in ("ROSCLAW_SEEKDB_URL", "ROSCLAW_MEMORY_SEEKDB_URL"):
        monkeypatch.setenv(name, dsn)

    def db(*args, ok=True):
        status = _dispatch(["db", *map(str, args)])
        result = capsys.readouterr()
        assert status == (0 if ok else 1), result
        return json.loads(result.out)

    db("practice-recordings", "--outbox", tmp_path / "schema", "--provision")
    layout, pid = _snapshot(tmp_path / "source", "coordinator")
    plan = _run(capsys, layout, pid)
    facts = []
    for n in (1, 2):
        target = tmp_path / f"converted-{n}"
        _run(capsys, layout, pid, "--source-sha256", plan["source_sha256"], "--out", target)
        sent = db(
            "practice-recordings",
            "--outbox",
            tmp_path / f"queue-{n}",
            "--data-root",
            target,
            "--practice-id",
            pid,
            "--scope",
            "Site",
            "--index-chunks",
        )
        queue = sent.pop("outbox")
        assert queue["total"] == queue["dead_letters"] == 0
        lookup = ("practice-recording", sent["id"], "--verify-data-root", target)
        monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "site")
        assert db(*lookup, ok=False) == {"status": "FACT_NOT_FOUND"}
        monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "Site")
        result = db(*lookup)
        assert result["verified_local_asset"] is True
        assert result["fact"] == sent
        assert sent["outcome"] == "FAILED" and sent["evidence_domain"] == "UNKNOWN"
        assert sent["event_count"] == 3
        facts.append(sent)
    assert facts[0] == facts[1]
    with (
        pymysql.connect(host="127.0.0.1", port=port, user="root", database=database) as conn,
        conn.cursor() as c,
    ):
        c.execute("SELECT id FROM practice_recording_facts")
        assert [row[0] for row in c.fetchall()] == [facts[0]["id"]]


def test_inspection_detects_late_journal(tmp_path, monkeypatch, capsys):
    from rosclaw.practice.storage import legacy

    layout, pid = _snapshot(tmp_path / "archive")
    original = legacy._stream
    wal = layout.catalog_db_path.with_name(layout.catalog_db_path.name + "-wal")

    def interrupted(*args, **kwargs):
        stream = original(*args, **kwargs)
        wal.touch()
        return stream

    monkeypatch.setattr(legacy, "_stream", interrupted)
    _run(capsys, layout, pid, ok=False)
    assert wal.exists()
