"""PR-SDB-140-2: StoreMigrator dump/restore/parity unit tests (ephemeral stores)."""

from __future__ import annotations

import json

import pytest

from rosclaw.memory.seekdb_client import InMemoryStructuredStore
from rosclaw.storage.migrate import MANIFEST, StoreMigrator, manifest_digest


@pytest.fixture
def pair():
    src = InMemoryStructuredStore()
    dst = InMemoryStructuredStore()
    src.connect()
    dst.connect()
    yield src, dst
    src.disconnect()
    dst.disconnect()


def test_dump_restore_parity_roundtrip(pair, tmp_path):
    src, dst = pair
    src.insert(
        "memory_items",
        {
            "id": "m1",
            "title": "故障 一",
            "document": "关节越界 sandbox 阻断",
            "outcome": "failure",
            "memory_type": "failure",
            "robot_id": "ur5e_00",
        },
    )
    src.insert(
        "memory_items",
        {
            "id": "m2",
            "title": "ok",
            "document": "recovery worked",
            "memory_type": "intervention",
            "robot_id": "ur5e_00",
        },
    )
    src.insert("heuristic_rules", {"id": "r1", "condition": "c", "action": "a", "success_count": 3})

    dump_dir = tmp_path / "dump"
    manifest = StoreMigrator(src).dump(dump_dir)
    assert (dump_dir / MANIFEST).exists()
    assert manifest["tables"]["memory_items"]["rows"] == 2

    restored = StoreMigrator(dst).restore(dump_dir, manifest_sha256=manifest_digest(manifest))
    assert restored["memory_items"] == 2

    report = StoreMigrator.parity(manifest, dst)
    assert report["ok"] is True
    assert report["tables"]["memory_items"]["checksum_match"] is True


def test_parity_detects_drift(pair, tmp_path):
    src, dst = pair
    src.insert(
        "memory_items",
        {"id": "m1", "title": "x", "document": "y", "memory_type": "episode", "robot_id": "r"},
    )
    manifest = StoreMigrator(src).dump(tmp_path / "dump")
    # never restored -> parity fails
    report = StoreMigrator.parity(manifest, dst)
    assert report["ok"] is False
    assert report["tables"]["memory_items"]["ok"] is False


def test_checksum_is_deterministic(pair, tmp_path):
    src, _ = pair
    for i in range(5):
        src.insert(
            "memory_items",
            {"id": f"m{i}", "document": f"doc {i}", "memory_type": "episode", "robot_id": "r"},
        )
    m1 = StoreMigrator(src).dump(tmp_path / "d1")
    m2 = StoreMigrator(src).dump(tmp_path / "d2")
    assert m1["tables"]["memory_items"]["checksum"] == m2["tables"]["memory_items"]["checksum"]
    # manifest timestamps differ; checksums must not
    assert json.dumps(m1["tables"], sort_keys=True) == json.dumps(m2["tables"], sort_keys=True)


def test_benchmark_score_contributes_to_parity(pair, tmp_path):
    src, dst = pair
    src.insert("benchmarks", {"id": "trial", "score": 0.031})
    dst.insert("benchmarks", {"id": "trial", "score": 0.999})
    manifest = StoreMigrator(src).dump(tmp_path / "dump")
    assert not StoreMigrator.parity(manifest, dst)["ok"]


def test_source_read_failure_cannot_publish_partial_dump(pair, tmp_path, monkeypatch):
    src, _ = pair
    query = src.query

    def missing(table, *args, **kwargs):
        if table == "artifacts":
            raise PermissionError("missing SELECT")
        return query(table, *args, **kwargs)

    monkeypatch.setattr(src, "query", missing)
    with pytest.raises(PermissionError):
        StoreMigrator(src).dump(tmp_path / "dump")
    assert not (tmp_path / "dump").exists()


def test_truncated_export_is_not_complete(pair, tmp_path, monkeypatch):
    src, _ = pair
    src.insert("robots", {"id": "base"})
    query = src.query

    def truncated(table, *args, **kwargs):
        return [] if table == "robots" else query(table, *args, **kwargs)

    monkeypatch.setattr(src, "query", truncated)
    with pytest.raises(ValueError):
        StoreMigrator(src).dump(tmp_path / "dump")
    assert not (tmp_path / "dump").exists()


def test_empty_inventory_is_not_success(pair):
    assert not StoreMigrator.parity({"tables": {}}, pair[1])["ok"]


def test_cannot_reuse_or_link_output_directory(pair, tmp_path):
    src, _ = pair
    directory = tmp_path / "dump"
    directory.mkdir()
    manifest = tmp_path / "previous"
    manifest.write_text("preserve me")
    (directory / MANIFEST).symlink_to(manifest)
    with pytest.raises((FileExistsError, ValueError)):
        StoreMigrator(src).dump(directory)
    assert manifest.read_text() == "preserve me"


def test_snapshot_is_private(pair, tmp_path):
    directory = tmp_path / "dump"
    StoreMigrator(pair[0]).dump(directory)
    assert directory.stat().st_mode & 0o077 == 0
    assert all(p.stat().st_mode & 0o077 == 0 for p in directory.iterdir())


@pytest.mark.parametrize("bad", [{"opaque": 1}, {"score": float("nan")}, {"id": 24}])
def test_domain_dump_rejects_destructive_conversion(pair, tmp_path, bad):
    src, _ = pair
    src.insert("benchmarks", {"id": "record", **bad})
    with pytest.raises(ValueError):
        StoreMigrator(src).dump(tmp_path / "dump")


def test_unverified_manifest_cannot_authorize_writes(pair, tmp_path):
    src, dst = pair
    src.insert("benchmarks", {"id": "record", "score": 0.1})
    dump = tmp_path / "dump"
    StoreMigrator(src).dump(dump)
    with pytest.raises((TypeError, ValueError)):
        StoreMigrator(dst).restore(dump)  # type: ignore[call-arg]
    assert dst.count("benchmarks") == 0


def test_migration_refuses_to_separate_sealed_facts_from_assets(pair, tmp_path):
    src, _ = pair
    src.insert("practice_recording_facts", {"id": "f", "asset": {}})
    with pytest.raises(ValueError, match="physical"):
        StoreMigrator(src).dump(tmp_path / "dump")


@pytest.mark.parametrize(
    "fault", ["file", "reordered", "link", "digest", "manifest", "missing", "extra"]
)
def test_archive_must_be_complete_before_first_write(pair, tmp_path, monkeypatch, fault):

    src, dst = pair
    for i in ("a", "b"):
        src.insert("robots", {"id": i})
    src.insert("benchmarks", {"id": "trial", "score": 0.343})
    dump = tmp_path / "dump"
    manifest = StoreMigrator(src).dump(dump)
    expected = manifest_digest(manifest)
    data = dump / "robots.jsonl"
    if fault == "file":
        data.write_bytes(data.read_bytes().replace(b'"b"', b'"c"'))
    elif fault == "reordered":
        data.write_bytes(b"".join(data.read_bytes().splitlines(keepends=True)[::-1]))
    elif fault == "link":
        moved = data.rename(tmp_path / "copy")
        data.symlink_to(moved)
    elif fault == "digest":
        expected = "0" * 64
    elif fault == "manifest":
        (dump / MANIFEST).write_text(json.dumps({"tables": {}}))
    elif fault == "missing":
        data.unlink()
    else:
        (dump / "leftovers").write_bytes(b"")
    monkeypatch.setattr(dst, "insert", lambda *a: pytest.fail("unverified write"))
    with pytest.raises((OSError, ValueError)):
        StoreMigrator(dst).restore(dump, manifest_sha256=expected)


def test_conflict_is_not_an_upsert_and_insert_failure_rolls_back(pair, tmp_path, monkeypatch):

    src, dst = pair
    src.insert("benchmarks", {"id": "original", "score": 2})
    src.insert("robots", {"id": "r"})
    dump = tmp_path / "dump"
    trusted = manifest_digest(StoreMigrator(src).dump(dump))
    dst.insert("benchmarks", {"id": "original", "score": 100})
    with pytest.raises(ValueError):
        StoreMigrator(dst).restore(dump, manifest_sha256=trusted)
    assert dst.query("benchmarks")[0]["score"] == 100 and dst.count("robots") == 0
    dst.delete("benchmarks", "original")
    insert = dst.insert

    def interrupted(table, row):
        if table == "robots":
            raise OSError("full")
        insert(table, row)

    with monkeypatch.context() as mp:
        mp.setattr(dst, "insert", interrupted)
        with pytest.raises(OSError):
            StoreMigrator(dst).restore(dump, manifest_sha256=trusted)
    assert not dst.count("benchmarks")
    result = StoreMigrator(dst).restore(dump, manifest_sha256=trusted)
    assert result["robots"] == 1
    assert result == StoreMigrator(dst).restore(dump, manifest_sha256=trusted)
    assert dst.count("benchmarks") == dst.count("robots") == 1


def test_midstream_change_keeps_destination_empty(pair, tmp_path, monkeypatch):

    src, dst = pair
    src.insert("benchmarks", {"id": "start", "score": 1})
    src.insert("robots", {"id": "r"})
    dump = tmp_path / "dump"
    trusted = manifest_digest(StoreMigrator(src).dump(dump))
    insert = dst.insert

    def swapped(table, row):
        if table == "benchmarks":
            (dump / "robots.jsonl").write_text('{"id":"x"}\n')
        insert(table, row)

    monkeypatch.setattr(dst, "insert", swapped)
    with pytest.raises(ValueError):
        StoreMigrator(dst).restore(dump, manifest_sha256=trusted)
    assert not dst.count("benchmarks") and not dst.count("robots")


def test_read_only_legacy_export_keeps_encoded_cells_and_reports_exclusions(tmp_path):
    import sqlite3
    from contextlib import closing

    from rosclaw.storage.legacy_archive import LegacyArchive

    path = tmp_path / "local.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE benchmarks (id TEXT PRIMARY KEY, metadata TEXT, score REAL)")
        db.execute("INSERT INTO benchmarks VALUES ('b', '[1,  2]', 0.2)")
        db.execute("CREATE TABLE other (id TEXT PRIMARY KEY)")
    frozen = path.read_bytes()
    store = LegacyArchive(str(path))
    try:
        manifest = StoreMigrator(store).dump(tmp_path / "dump")
    finally:
        store.disconnect()
    assert frozen == path.read_bytes()
    assert set(manifest["tables"]) == {"benchmarks"}
    assert manifest["excluded"] == ["other"]
    assert json.loads((tmp_path / "dump/benchmarks.jsonl").read_text())["metadata"] == "[1,  2]"


def test_legacy_columns_cannot_hide_extra_target_information(pair, tmp_path):
    import sqlite3
    from contextlib import closing

    from rosclaw.storage.legacy_archive import LegacyArchive

    path = tmp_path / "old"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE benchmarks (id TEXT PRIMARY KEY, score REAL)")
        db.execute("INSERT INTO benchmarks VALUES ('r', 0.5)")
    src = LegacyArchive(str(path))
    try:
        manifest = StoreMigrator(src).dump(tmp_path / "dump")
    finally:
        src.disconnect()
    dst = pair[1]
    dst.insert("benchmarks", {"id": "r", "score": 0.5, "robot_id": "other"})
    assert not StoreMigrator.parity(manifest, dst)["ok"]
    with pytest.raises(ValueError):
        StoreMigrator(dst).restore(tmp_path / "dump", manifest_sha256=manifest_digest(manifest))


def test_collection_migration_reads_bounded_pages_and_verifies_real_ids(tmp_path):
    from rosclaw.storage.seekdb_native import SeekDBServerRetrievalStore

    class Collection:
        def __init__(self):
            self.rows = {}
            self.batch = []

        def count(self):
            return len(self.rows)

        def get(self, **query):
            keys = list(self.rows)
            if query.get("ids") is not None:
                keys = query["ids"]
            else:
                limit = query.get("limit")
                assert limit and limit <= 512
                start = query.get("offset", 0)
                keys = keys[start : start + limit]
            return {"ids": keys, "metadatas": [self.rows[k] for k in keys]}

        def upsert(self, ids, metadatas, **kw):
            assert 0 < len(ids) <= 512
            self.batch.append(len(ids))
            self.rows.update(zip(ids, metadatas, strict=True))

        def refresh_index(self):
            pass

    def stub(c):
        store = SeekDBServerRetrievalStore(user="migrator")
        store._collections["benchmarks"] = c
        store.list_collections = lambda: ["benchmarks"] if c.rows else []
        return store

    source, dest = Collection(), Collection()
    source.rows = {str(k): {"id": str(k), "score": k / 800} for k in reversed(range(1301))}
    src, dst = stub(source), stub(dest)
    m = StoreMigrator(src).dump(tmp_path / "dump")
    StoreMigrator(dst).restore(tmp_path / "dump", manifest_sha256=manifest_digest(m))
    assert len(dest.batch) >= 3 and dest.rows == source.rows
    source.rows["44"]["id"] = "shadow"
    with pytest.raises(ValueError):
        StoreMigrator(src).dump(tmp_path / "mismatch")


def test_domain_v5_requires_suppressions_but_v2_remains_readable(pair, tmp_path):
    src, dst = pair
    src.insert("experience_graph", {"id": "first", "robot_id": "old"})
    dump = tmp_path / "backup"
    manifest = StoreMigrator(src).dump(dump)
    assert manifest["format"] == "rosclaw.store.dump.v5"
    table = "forgotten_experience_sources"
    del manifest["tables"][table]
    (dump / f"{table}.jsonl").unlink()

    def restore():
        (dump / MANIFEST).write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
        return StoreMigrator(dst).restore(dump, manifest_sha256=manifest_digest(manifest))

    with pytest.raises(ValueError, match="manifest"):
        restore()
    assert dst.count("experience_graph") == 0
    for name in ("evidence_domain", "source_ref", "decision_hash", "conflict"):
        manifest["tables"]["selective_intervention_ledger"]["columns"].remove(name)
    manifest["tables"]["regime_history"]["columns"].remove("policy_id")
    manifest["tables"]["knowledge_usage_events"]["columns"].remove("evidence_sha256")
    manifest["format"] = "rosclaw.store.dump.v2"
    assert restore()["experience_graph"] == 1
    assert not dst.count(table)
    dst.insert(table, {"id": "a" * 64})
    assert not StoreMigrator.parity(manifest, dst)["ok"]
    with pytest.raises(ValueError, match="different"):
        restore()
    assert dst.count(table) == 1


@pytest.mark.parametrize("version", [2, 3])
def test_attribution_free_dump_cannot_gain_or_conceal_a_domain(pair, tmp_path, version):
    from hashlib import sha256

    from rosclaw.how.selective import LEDGER_TABLE, SelectiveRiskLedger

    src, dst = pair
    src.insert(LEDGER_TABLE, {"id": "prior", "action": "APPLY", "outcome": "helpful"})
    dump = tmp_path / "backup"
    manifest = StoreMigrator(src).dump(dump)
    spec = manifest["tables"][LEDGER_TABLE]
    path = dump / f"{LEDGER_TABLE}.jsonl"
    prior = json.loads(path.read_text())
    for key in ("evidence_domain", "source_ref", "decision_hash", "conflict"):
        del prior[key]
        spec["columns"].remove(key)
    raw = json.dumps(prior, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    path.write_bytes(raw)
    spec["checksum"] = sha256(raw).hexdigest()
    if version == 2:
        del manifest["tables"]["forgotten_experience_sources"]
        (dump / "forgotten_experience_sources.jsonl").unlink()
    manifest["tables"]["regime_history"]["columns"].remove("policy_id")
    manifest["tables"]["knowledge_usage_events"]["columns"].remove("evidence_sha256")
    manifest["format"] = f"rosclaw.store.dump.v{version}"
    (dump / MANIFEST).write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
    restored = StoreMigrator(dst)
    restored.restore(dump, manifest_sha256=manifest_digest(manifest))
    assert StoreMigrator.parity(manifest, dst)["ok"]
    ledger = SelectiveRiskLedger(dst, domain="HARDWARE")
    assert ledger.metrics()["unattributed"] == 1 and ledger.metrics()["eligible"] == 0
    assert not ledger.record_outcome("prior", "harmful")
    dst.update(LEDGER_TABLE, "prior", {"evidence_domain": "HARDWARE"})
    report = StoreMigrator.parity(manifest, dst)
    assert not report["ok"] and not report["tables"][LEDGER_TABLE]["ok"]
    with pytest.raises(ValueError, match="different"):
        restored.restore(dump, manifest_sha256=manifest_digest(manifest))


@pytest.mark.parametrize("version", [2, 3, 4])
def test_legacy_usage_restore_cannot_infer_or_hide_a_contribution(pair, tmp_path, version):
    from hashlib import sha256

    from rosclaw.knowledge.usage_ledger import TABLE, KnowledgeUsageLedger

    src, dst = pair
    ledger = KnowledgeUsageLedger(src)
    fields = {
        "usage_id": "usage_" + "a" * 32,
        "reference_pack_id": "pack",
        "knowledge_unit_id": "unit",
        "trace_id": "1" * 64,
        "task_id": "task",
    }
    ledger.record("presented", **fields)
    fields["episode_id"] = "ep"
    ledger.record("used", **fields)
    fields["receipt_id"] = "outcome"
    ledger.record("outcome_success", **fields)
    ledger.record("useful", **fields)
    dump = tmp_path / "dump"
    manifest = StoreMigrator(src).dump(dump)
    spec = manifest["tables"][TABLE]
    path = dump / f"{TABLE}.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    for row in rows:
        assert row.pop("evidence_sha256") is None
    spec["columns"].remove("evidence_sha256")
    raw = b"".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n" for row in rows
    )
    path.write_bytes(raw)
    spec["checksum"] = sha256(raw).hexdigest()
    if version == 2:
        del manifest["tables"]["forgotten_experience_sources"]
        (dump / "forgotten_experience_sources.jsonl").unlink()
    if version < 4:
        for name in ("evidence_domain", "source_ref", "decision_hash", "conflict"):
            manifest["tables"]["selective_intervention_ledger"]["columns"].remove(name)
        manifest["tables"]["regime_history"]["columns"].remove("policy_id")
    manifest["format"] = f"rosclaw.store.dump.v{version}"
    (dump / MANIFEST).write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
    target = StoreMigrator(dst)
    assert target.restore(dump, manifest_sha256=manifest_digest(manifest))[TABLE] == 4
    summary = KnowledgeUsageLedger(dst).aggregate()["unit"]
    assert summary["outcome_success_count"] == 1 and not summary["verified_success_count"]
    assert target.restore(dump, manifest_sha256=manifest_digest(manifest))[TABLE] == 4
    (useful,) = dst.query(TABLE, {"verdict": "useful"})
    dst.insert(TABLE, {**useful, "evidence_sha256": "a" * 64})
    assert not target.parity(manifest, dst)["ok"]
    with pytest.raises(ValueError, match="different"):
        target.restore(dump, manifest_sha256=manifest_digest(manifest))


def test_cli_legacy_bundle_reports_exclusions_and_requires_external_digest(
    tmp_path, monkeypatch, capsys
):
    import sqlite3
    from contextlib import closing

    from rosclaw.entrypoint import _dispatch
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    source = tmp_path / "old.db"
    with closing(sqlite3.connect(source)) as db, db:
        db.execute("CREATE TABLE benchmarks (id TEXT PRIMARY KEY, metadata TEXT, score REAL)")
        db.execute("INSERT INTO benchmarks VALUES ('b', '[1,  2]', 0.2)")
        db.execute("CREATE TABLE agent_events (id TEXT PRIMARY KEY)")
    monkeypatch.delenv("ROSCLAW_SEEKDB_URL", raising=False)
    monkeypatch.delenv("ROSCLAW_LEGACY_SEEKDB_URL", raising=False)
    monkeypatch.setattr(SeekDBSQLStore, "connect", lambda *_: pytest.fail("opened SQL"))
    source_bytes = source.read_bytes()
    bundle = tmp_path / "bundle"
    dest = ["--bundle", str(bundle)]
    export = ["db", "legacy-export", *dest, "--source-sqlite", str(source)]
    assert _dispatch(export) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["kind"] == "legacy"
    assert report["rows"] == {"benchmarks": 1}
    assert report["excluded"] == ["agent_events"]
    assert report["assets_included"] is False
    assert report["manifest_sha256"] == manifest_digest(json.loads((bundle / MANIFEST).read_bytes()))
    assert _dispatch(export) == 1
    capsys.readouterr()
    digest = ["--manifest-sha256", report["manifest_sha256"]]
    check = ["db", "legacy-verify", *dest]
    restore = ["db", "legacy-restore", *dest]
    for cmd in (check, restore):
        with pytest.raises(SystemExit) as error:
            _dispatch(cmd)
        assert error.value.code == 2
        assert "--manifest-sha256" in capsys.readouterr().err
    assert _dispatch([*check, *digest]) == 0
    assert json.loads(capsys.readouterr().out) == report
    assert _dispatch([*check, "--manifest-sha256", "0" * 64]) == 1
    assert "digest mismatch" in capsys.readouterr().err
    assert _dispatch([*restore, *digest]) == 1
    assert "ROSCLAW_SEEKDB_URL" in capsys.readouterr().err
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://u:secret@localhost/current")
    assert _dispatch(["db", "legacy-export", *dest, "--source-seekdb-1-3"]) == 1
    assert "ROSCLAW_LEGACY_SEEKDB_URL" in capsys.readouterr().err
    (bundle / "benchmarks.jsonl").write_bytes(b"dirty\n")
    for cmd in (check, restore):
        assert _dispatch([*cmd, *digest]) == 1
        assert "secret" not in capsys.readouterr().err
    assert source.read_bytes() == source_bytes


def test_legacy_cli_rejects_wrong_bundle_and_unrecognized_sqlite(pair, tmp_path, capsys):
    import sqlite3
    from contextlib import closing

    from rosclaw.entrypoint import _dispatch

    bundle = tmp_path / "domain"
    digest = manifest_digest(StoreMigrator(pair[0]).dump(bundle))
    for op in ("legacy-verify", "legacy-restore"):
        assert _dispatch(["db", op, "--bundle", str(bundle), "--manifest-sha256", digest]) == 1
        assert "legacy domain" in capsys.readouterr().err
    old = tmp_path / "other.sqlite"
    with closing(sqlite3.connect(old)) as db, db:
        db.execute("CREATE TABLE unrelated (id TEXT PRIMARY KEY)")
    export = ["db", "legacy-export", "--source-sqlite", str(old), "--bundle", str(tmp_path / "out")]
    assert _dispatch(export) == 1
    assert not (tmp_path / "out").exists()
    old.unlink()
    assert _dispatch(export) == 1
    assert not old.exists()


@pytest.fixture
def checkpointed_archive(tmp_path):
    import sqlite3
    from contextlib import closing

    path = tmp_path / "recovery" / "old #?.db"
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        db.execute("CREATE TABLE benchmarks (id TEXT PRIMARY KEY, score REAL)")
        db.execute("INSERT INTO benchmarks VALUES ('r', 0.5)")
    assert list(path.parent.iterdir()) == [path]
    return path


def _export_snapshot(source, bundle):
    from rosclaw.entrypoint import _dispatch

    return _dispatch(
        ["db", "legacy-export", "--source-sqlite", str(source), "--bundle", str(bundle)]
    )


def test_checkpointed_export_leaves_source_directory_unchanged(checkpointed_archive, tmp_path):
    source = checkpointed_archive
    before = source.read_bytes()
    for seq in range(2):
        out = tmp_path / f"out-{seq}"
        assert _export_snapshot(source, out) == 0
        assert json.loads((out / "benchmarks.jsonl").read_bytes())["score"] == 0.5
        assert source.read_bytes() == before
        assert list(source.parent.iterdir()) == [source]


@pytest.mark.parametrize("suffix", ["-wal", "-journal", "-shm"])
@pytest.mark.parametrize("symlink", [False, True])
def test_export_refuses_journal_without_touching_it(
    checkpointed_archive, tmp_path, capsys, suffix, symlink
):
    source = checkpointed_archive
    journal = source.with_name(source.name + suffix)
    if symlink:
        journal.symlink_to("absent")
    else:
        journal.touch()
    out = tmp_path / "out"
    assert _export_snapshot(source, out) == 1
    assert "checkpointed" in capsys.readouterr().err
    assert not out.exists()
    assert journal.is_symlink() if symlink else journal.read_bytes() == b""
    assert set(source.parent.iterdir()) == {source, journal}


def test_export_never_skips_committed_wal_rows(checkpointed_archive, tmp_path, capsys):
    import sqlite3
    from contextlib import closing

    source = checkpointed_archive
    before = source.read_bytes()
    out = tmp_path / "out"
    with closing(sqlite3.connect(source)) as writer:
        writer.execute("INSERT INTO benchmarks VALUES ('pending', 0.25)")
        writer.commit()
        assert source.read_bytes() == before
        assert _export_snapshot(source, out) == 1
        assert "checkpointed" in capsys.readouterr().err
        assert not out.exists()
    assert _export_snapshot(source, out) == 0
    assert json.loads(capsys.readouterr().out)["rows"] == {"benchmarks": 2}


@pytest.mark.parametrize("change", ["wal", "edit", "replace"])
def test_export_does_not_publish_if_frozen_source_changes(
    checkpointed_archive, tmp_path, capsys, monkeypatch, change
):
    from rosclaw.storage.legacy_archive import LegacyArchive

    source = checkpointed_archive
    original = LegacyArchive.snapshot_rows

    def interrupted(archive, table):
        yield from original(archive, table)
        if change == "wal":
            source.with_name(source.name + "-wal").touch()
        elif change == "edit":
            with source.open("ab") as output:
                output.write(b"changed")
        else:
            clone = tmp_path / "new.db"
            clone.write_bytes(source.read_bytes())
            clone.replace(source)

    monkeypatch.setattr(LegacyArchive, "snapshot_rows", interrupted)
    out = tmp_path / "out"
    assert _export_snapshot(source, out) == 1
    assert "legacy-export failed" in capsys.readouterr().err
    assert not out.exists()
    assert list(tmp_path.iterdir()) == [source.parent]


@pytest.mark.parametrize("alias", ["hardlink", "symlink", "ancestor"])
def test_export_refuses_aliased_archive(tmp_path, checkpointed_archive, alias, capsys):
    source = checkpointed_archive
    other = tmp_path / "alias"
    if alias == "hardlink":
        other.hardlink_to(source)
        exposed = source
    elif alias == "symlink":
        other.symlink_to(source)
        exposed = other
    else:
        other.symlink_to(source.parent, target_is_directory=True)
        exposed = other / source.name
    original = source.read_bytes()
    out = tmp_path / "out"
    assert _export_snapshot(exposed, out) == 1
    assert "recovery copy" in capsys.readouterr().err
    assert not out.exists()
    assert source.read_bytes() == original
    assert list(source.parent.iterdir()) == [source]
