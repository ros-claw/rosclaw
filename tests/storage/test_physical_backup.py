"""A portable restore must verify linked bytes and survive a failed commit."""

import hashlib
import json
import os
import stat

import pytest

from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.storage.outbox import _canonical_sha256
from rosclaw.storage.practice_recording_facts import read_verified_recording


def _sealed(value, identity):
    value = {**value, "id": _canonical_sha256(identity)}
    return {**value, "content_hash": _canonical_sha256(value)}


class FactStore:
    def __init__(self, rows):
        self.rows = rows
        self.fail_commit = False

    def iter_physical_facts(self):
        for table, facts in self.rows.items():
            for fact in facts:
                yield table, fact

    def restore_physical_facts(self, rows, verify_and_publish):
        staged = FactStore({"daemon_receipt_facts": [], "practice_recording_facts": []})
        for table, fact in rows():
            staged.rows[table].append(fact)
        verify_and_publish(staged.iter_physical_facts())
        if self.fail_commit:
            raise RuntimeError("lost DB connection before commit")
        self.rows = staged.rows


@pytest.fixture
def source(tmp_path):
    layout = PracticeLayout(tmp_path / "source")
    layout.raw_dir("practice-a").mkdir(parents=True)
    mcap = layout.mcap_path("practice-a")
    mcap.write_bytes(b"sealed MCAP asset")
    layout.manifest_path("practice-a").write_bytes(b"sealed Practice manifest")
    recording_identity = {"scope_id": "site-a", "practice_id": "practice-a", "episode_id": "ep-a"}
    identity = {"scope_id": "site-b", "source_id": "b" * 64, "source_sequence": 5}
    recording = _sealed(
        {
            **recording_identity,
            "session_id": "session-a",
            "robot_id": "robot-a",
            "body_id": "body-a",
            "outcome": "SUCCESS",
            "event_count": 1,
            "evidence_domain": "UNKNOWN",
            "recorded_at": "2026-12-11T01:00:00Z",
            "manifest_sha256": hashlib.sha256(b"sealed Practice manifest").hexdigest(),
            "asset": {
                "path": "sessions/practice-a/raw/events.mcap",
                "sha256": hashlib.sha256(mcap.read_bytes()).hexdigest(),
                "size_bytes": mcap.stat().st_size,
                "media_type": "application/mcap",
            },
        },
        recording_identity,
    )
    receipt = _sealed(
        {
            **identity,
            "action_id": "a-1",
            "body_id": "body-b",
            "evidence_domain": "SIMULATION",
            "recorded_at": "2026-12-11T01:00:00Z",
            "receipt": {"action_id": "a-1", "body_id": "body-b", "evidence_domain": "SIMULATION"},
        },
        identity,
    )
    return layout.data_root, FactStore(
        {"daemon_receipt_facts": [receipt], "practice_recording_facts": [recording]}
    )


def test_retry_restores_same_scoped_rows_and_assets(source, tmp_path):
    from rosclaw.storage.physical_backup import backup_physical_facts, restore_physical_facts

    source_data, store = source
    bundle = tmp_path / "bundle"
    target_data = tmp_path / "restored"
    backup = backup_physical_facts(store, source_data, bundle)
    destination = FactStore({})
    destination.fail_commit = True
    with pytest.raises(RuntimeError, match="lost DB connection"):
        restore_physical_facts(
            destination, bundle, target_data, manifest_sha256=backup["manifest_sha256"]
        )
    assert destination.rows == {}

    destination.fail_commit = False
    assert (
        restore_physical_facts(
            destination, bundle, target_data, manifest_sha256=backup["manifest_sha256"]
        )
        == backup
    )
    assert destination.rows == store.rows
    assert stat.S_IMODE(target_data.stat().st_mode) == 0o700
    (recording,) = destination.rows["practice_recording_facts"]
    assert read_verified_recording(target_data, recording, byte_limit=64) == b"sealed MCAP asset"
    assert not (target_data / "ledger.sqlite").exists()


def test_backup_streams_one_canonical_snapshot_without_materializing_tables(source, tmp_path):
    from rosclaw.storage.physical_backup import backup_physical_facts, restore_physical_facts
    from rosclaw.storage.snapshot_files import _json_bytes

    root, original = source
    rows = original.rows
    receipt = rows["daemon_receipt_facts"][0]
    payload = '世界🌎\\\n},{"data":[1,2]}'
    items = []
    for sequence in range(1, 37):
        identity = {
            **{k: receipt[k] for k in ("scope_id", "source_id")},
            "source_sequence": sequence,
        }
        item = {**receipt, **identity, "receipt": {**receipt["receipt"], "message": payload * 5000}}
        del item["content_hash"]
        items.append(_sealed(item, identity))
    rows["daemon_receipt_facts"] = sorted(items, key=lambda item: item["id"])

    class StreamingStore:
        calls = 0

        def iter_physical_facts(self):
            self.calls += 1
            for table, facts in rows.items():
                for fact in facts:
                    yield table, fact

        def snapshot_physical_facts(self):
            pytest.fail("backup must not collect all fact rows in memory")

    store = StreamingStore()
    bundle = tmp_path / "bundle"
    report = backup_physical_facts(store, root, bundle)
    assert store.calls == 1
    assert (bundle / "facts.json").read_bytes() == _json_bytes(rows)
    assert report["tables"] == {k: len(v) for k, v in rows.items()}
    destination = FactStore({})
    assert (
        restore_physical_facts(
            destination, bundle, tmp_path / "recovered", manifest_sha256=report["manifest_sha256"]
        )
        == report
    )
    assert destination.rows == rows


@pytest.mark.parametrize(
    "stamp",
    [
        "2026-12-01T00:00:00+00:60",
        "2026-12-01T00:00:00+00:00:10",
        "2026-12-01T00:00:00.1111111111Z",
        "9999-12-31T20:00:00-08:00",
        "20261201T120559Z",
        "2026-12-01x00:00:00Z",
    ],
)
def test_backup_rejects_time_outside_sql_fact_profile(source, tmp_path, stamp):
    from rosclaw.storage.physical_backup import backup_physical_facts

    root, store = source
    row = store.rows["daemon_receipt_facts"][0]
    row.pop("content_hash")
    row["recorded_at"] = stamp
    row["content_hash"] = _canonical_sha256(row)
    with pytest.raises(ValueError):
        backup_physical_facts(store, root, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("sequence", [0, -1, True, 2**63])
def test_backup_rejects_nonledger_sequence_even_with_new_id_and_hash(source, tmp_path, sequence):
    from rosclaw.storage.physical_backup import backup_physical_facts

    root, store = source
    row = store.rows["daemon_receipt_facts"][0]
    row["source_sequence"] = sequence
    identity = {k: row[k] for k in ("scope_id", "source_id", "source_sequence")}
    row.pop("content_hash")
    store.rows["daemon_receipt_facts"] = [_sealed(row, identity)]
    with pytest.raises(ValueError):
        backup_physical_facts(store, root, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("change", ["mode", "body", "manifest_type"])
def test_backup_rejects_resealed_incompatible_content(source, tmp_path, change):
    from rosclaw.storage.physical_backup import backup_physical_facts

    root, store = source
    if change == "manifest_type":
        row = store.rows["practice_recording_facts"][0]
        row["manifest_sha256"] = 1
    else:
        row = store.rows["daemon_receipt_facts"][0]
        if change == "mode":
            row["receipt"]["mode"] = "REAL"
        else:
            row["receipt"]["body_id"] = row["body_id"] = 123
    row.pop("content_hash")
    row["content_hash"] = _canonical_sha256(row)
    with pytest.raises(ValueError):
        backup_physical_facts(store, root, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_restore_never_loads_facts_json_as_one_value(source, tmp_path, monkeypatch):
    from rosclaw.storage import physical_backup as backup

    root, store = source
    bundle = tmp_path / "bundle"
    report = backup.backup_physical_facts(store, root, bundle)
    read = backup._read

    def bounded(path, name, *, limit):
        assert name != "facts.json"
        return read(path, name, limit=limit)

    monkeypatch.setattr(backup, "_read", bounded)
    destination = FactStore({})
    backup.restore_physical_facts(
        destination, bundle, tmp_path / "recovered", manifest_sha256=report["manifest_sha256"]
    )
    assert destination.rows == store.rows


@pytest.mark.parametrize("fault", ["extra_file", "extra_directory", "late_link", "damaged_file"])
def test_restore_does_not_adopt_changed_asset_tree(source, tmp_path, fault):
    from rosclaw.storage import physical_backup as backup

    root, store = source
    bundle, target = tmp_path / "bundle", tmp_path / "recovered"
    digest = backup.backup_physical_facts(store, root, bundle)["manifest_sha256"]
    backup.restore_physical_facts(FactStore({}), bundle, target, manifest_sha256=digest)
    if fault == "extra_file":
        (target / "sessions" / "foreign.mcap").write_bytes(b"unexpected")
    elif fault == "extra_directory":
        (target / "other").mkdir()
    elif fault == "late_link":
        (target / "other").symlink_to(root, target_is_directory=True)
    else:
        next(target.rglob("*.mcap")).write_bytes(b"changed")
    destination = FactStore({})
    with pytest.raises(ValueError):
        backup.restore_physical_facts(destination, bundle, target, manifest_sha256=digest)
    assert destination.rows == {}


@pytest.mark.parametrize("empty", ["daemon_receipt_facts", "practice_recording_facts", "both"])
def test_empty_fact_tables_roundtrip_in_v1_order(source, tmp_path, empty):
    from rosclaw.storage import physical_backup as backup
    from rosclaw.storage.snapshot_files import _json_bytes

    root, store = source
    for table, facts in store.rows.items():
        if table == empty or empty == "both":
            facts.clear()
    bundle = tmp_path / "bundle"
    report = backup.backup_physical_facts(store, root, bundle)
    assert (bundle / "facts.json").read_bytes() == _json_bytes(store.rows)
    destination = FactStore({})
    backup.restore_physical_facts(
        destination, bundle, tmp_path / "restored", manifest_sha256=report["manifest_sha256"]
    )
    assert destination.rows == store.rows


def test_noncanonical_manifest_cannot_shadow_an_asset_or_table(source, tmp_path):
    from rosclaw.storage import physical_backup as backup

    root, store = source
    bundle = tmp_path / "bundle"
    backup.backup_physical_facts(store, root, bundle)
    manifest = bundle / "manifest.json"
    data = b'{"assets":{},' + manifest.read_bytes()[1:]
    manifest.write_bytes(data)
    with pytest.raises(ValueError):
        backup.restore_physical_facts(
            FactStore({}),
            bundle,
            tmp_path / "restored",
            manifest_sha256=hashlib.sha256(data).hexdigest(),
        )
    assert not (tmp_path / "restored").exists()


def test_over_budget_entry_never_publishes_assets_or_metadata(source, tmp_path, monkeypatch):
    from rosclaw.storage import physical_backup as backup

    root, store = source
    bundle = tmp_path / "valid"
    digest = backup.backup_physical_facts(store, root, bundle)["manifest_sha256"]
    for name in ("_ROW_LIMIT", "_MANIFEST_LIMIT"):
        with monkeypatch.context() as patch:
            patch.setattr(backup, name, 32)
            with pytest.raises(ValueError):
                backup.backup_physical_facts(store, root, tmp_path / "oversized")
            with pytest.raises(ValueError):
                backup.restore_physical_facts(
                    FactStore({}), bundle, tmp_path / "restored", manifest_sha256=digest
                )
        assert not (tmp_path / "oversized").exists()
        assert not (tmp_path / "restored").exists()


@pytest.mark.parametrize("flags", [[], ["--include-domain"]])
def test_sql_error_does_not_expose_deployment_details(tmp_path, capsys, monkeypatch, flags):
    from pymysql.err import OperationalError

    from rosclaw.entrypoint import _dispatch
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://operator@127.0.0.1:2881/records")
    (tmp_path / "src").mkdir()

    def offline(*_):
        raise OperationalError(2003, "private diagnostic text")

    monkeypatch.setattr(SeekDBSQLStore, "_create_raw_connection", offline)
    result = _dispatch(
        [
            "db",
            "physical-backup",
            *flags,
            "--bundle",
            str(tmp_path / "archive"),
            "--data-root",
            str(tmp_path / "src"),
        ]
    )
    assert result == 1
    error = capsys.readouterr().err
    assert "private diagnostic" not in error
    assert "2003" in error


def test_combined_backup_requires_a_transactional_source(source, tmp_path):
    from rosclaw.storage.physical_backup import backup_physical_facts

    data, store = source
    with pytest.raises(ValueError, match="requires SeekDB SQL"):
        backup_physical_facts(store, data, tmp_path / "bundle", include_domain=True)
    assert not (tmp_path / "bundle").exists()


def test_snapshot_does_not_follow_a_swapped_parent(tmp_path, monkeypatch):
    from rosclaw.storage.snapshot_files import _file_at

    parent, outside = tmp_path / "files", tmp_path / "outside"
    parent.mkdir()
    outside.mkdir()
    path = parent / "frame"
    path.write_bytes(b"recording")
    (outside / "frame").write_bytes(b"other file")
    original = os.open

    def swap(name, *args, **kwargs):
        if os.path.basename(name) == "frame":
            parent.rename(tmp_path / "previous")
            parent.symlink_to(outside, target_is_directory=True)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap)
    with _file_at(tmp_path, path) as data:
        assert data.read() == b"recording"


@pytest.mark.parametrize("fault", ["swapped", "missing", "trailing", "truncated", "duplicate"])
def test_recovery_rejects_malformed_framing_even_with_matching_digest(source, tmp_path, fault):
    from rosclaw.storage import physical_backup as backup
    from rosclaw.storage.snapshot_files import _json_bytes

    root, store = source
    bundle = tmp_path / "bundle"
    backup.backup_physical_facts(store, root, bundle)
    facts = (bundle / "facts.json").read_bytes()
    rows = store.rows
    altered = {
        "swapped": json.dumps(dict(reversed(list(rows.items()))), separators=(",", ":")).encode(),
        "missing": facts.split(b',"practice_recording_facts"')[0] + b"}",
        "trailing": facts + b"{}",
        "truncated": facts[:-1],
        "duplicate": facts[:-1]
        + b',"practice_recording_facts":'
        + _json_bytes(rows["practice_recording_facts"])
        + b"}",
    }[fault]
    (bundle / "facts.json").write_bytes(altered)
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    manifest["facts_sha256"] = hashlib.sha256(altered).hexdigest()
    payload = _json_bytes(manifest)
    (bundle / "manifest.json").write_bytes(payload)
    destination = FactStore({})
    with pytest.raises(ValueError):
        backup.restore_physical_facts(
            destination,
            bundle,
            tmp_path / "recovered",
            manifest_sha256=hashlib.sha256(payload).hexdigest(),
        )
    assert destination.rows == {}
    assert not (tmp_path / "recovered").exists()


@pytest.mark.parametrize("filename", ["facts.json", "assets/sessions/practice-a/raw/events.mcap"])
def test_corrupt_bundle_leaves_no_facts_or_assets(source, tmp_path, filename):
    from rosclaw.storage.physical_backup import backup_physical_facts, restore_physical_facts

    source_data, store = source
    bundle = tmp_path / "bundle"
    destination = FactStore({})
    target_data = tmp_path / "restored"
    backup = backup_physical_facts(store, source_data, bundle)
    (bundle / filename).write_bytes(b"modified")
    with pytest.raises(ValueError, match="digest or size mismatch"):
        restore_physical_facts(
            destination, bundle, target_data, manifest_sha256=backup["manifest_sha256"]
        )
    assert destination.rows == {}
    assert not target_data.exists()


def test_restore_rejects_links_created_during_restore(source, tmp_path):
    from rosclaw.storage.physical_backup import backup_physical_facts, restore_physical_facts

    source_data, store = source
    bundle = tmp_path / "bundle"
    linked_target = tmp_path / "would-be-restored"
    actual_target = tmp_path / "actual"
    backup = backup_physical_facts(store, source_data, bundle)
    digest = backup["manifest_sha256"]
    restore_physical_facts(FactStore({}), bundle, actual_target, manifest_sha256=digest)

    class LateLinkStore(FactStore):
        def restore_physical_facts(self, rows, verify_and_publish):
            linked_target.symlink_to(actual_target, target_is_directory=True)
            super().restore_physical_facts(rows, verify_and_publish)

    destination = LateLinkStore({})
    with pytest.raises(ValueError, match="outside the private restore"):
        restore_physical_facts(destination, bundle, linked_target, manifest_sha256=digest)
    assert destination.rows == {}
    assert linked_target.is_symlink()


def test_restore_rejects_bundle_with_untrusted_manifest_digest(source, tmp_path):
    from rosclaw.storage.physical_backup import backup_physical_facts, restore_physical_facts

    source_data, store = source
    bundle = tmp_path / "bundle"
    target_data = tmp_path / "restored"
    backup_physical_facts(store, source_data, bundle)
    destination = FactStore({})
    with pytest.raises(ValueError, match="backup manifest digest mismatch"):
        restore_physical_facts(destination, bundle, target_data, manifest_sha256="0" * 64)
    assert destination.rows == {}
    assert not target_data.exists()


def test_offline_verify_needs_no_database_or_writable_destination(
    source, tmp_path, monkeypatch, capsys
):
    from rosclaw.entrypoint import _dispatch
    from rosclaw.storage import physical_backup as backup

    data, store = source
    bundle = tmp_path / "bundle"
    report = backup.backup_physical_facts(store, data, bundle)
    monkeypatch.delenv("ROSCLAW_SEEKDB_URL", raising=False)
    monkeypatch.setattr(backup, "SeekDBSQLStore", lambda *_: pytest.fail("opened SQL"))
    monkeypatch.setattr(backup, "_private_stage", lambda *_: pytest.fail("staged files"))
    args = ["db", "physical-verify", "--bundle", str(bundle), "--manifest-sha256"]
    assert _dispatch([*args, report["manifest_sha256"]]) == 0
    assert json.loads(capsys.readouterr().out) == report
    assert _dispatch([*args, "0" * 64]) == 1
    assert "manifest digest mismatch" in capsys.readouterr().err
    asset = next(bundle.rglob("*.mcap"))
    asset.write_bytes(b"x" * asset.stat().st_size)
    assert _dispatch([*args, report["manifest_sha256"]]) == 1
    assert "asset digest" in capsys.readouterr().err


def test_cli_restore_requires_an_external_manifest_digest(tmp_path, capsys):
    from rosclaw.entrypoint import _dispatch

    with pytest.raises(SystemExit) as error:
        _dispatch(
            [
                "db",
                "physical-restore",
                "--bundle",
                str(tmp_path / "bundle"),
                "--data-root",
                str(tmp_path / "restore"),
            ]
        )
    assert error.value.code == 2
    assert "--manifest-sha256" in capsys.readouterr().err


def test_resealed_bundle_cannot_replace_the_trusted_manifest(source, tmp_path):
    from rosclaw.storage.physical_backup import backup_physical_facts, restore_physical_facts

    source_data, store = source
    bundle = tmp_path / "bundle"
    target = tmp_path / "restore"
    expected = backup_physical_facts(store, source_data, bundle)["manifest_sha256"]
    facts_file = bundle / "facts.json"
    facts = json.loads(facts_file.read_bytes())
    facts["daemon_receipt_facts"].clear()
    facts_file.write_text(json.dumps(facts))
    manifest_file = bundle / "manifest.json"
    updated = json.loads(manifest_file.read_bytes())
    updated["facts_sha256"] = hashlib.sha256(facts_file.read_bytes()).hexdigest()
    manifest_file.write_text(json.dumps(updated))

    destination = FactStore({})
    with pytest.raises(ValueError, match="backup manifest digest mismatch"):
        restore_physical_facts(destination, bundle, target, manifest_sha256=expected)
    assert destination.rows == {}
    assert not target.exists()


@pytest.fixture
def target_db(disposable_seekdb_database, create_seekdb_database):
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    port, database = disposable_seekdb_database
    dsn = f"seekdb://root@127.0.0.1:{port}/{database}"
    _, source_name = create_seekdb_database()
    source_dsn = f"seekdb://root@127.0.0.1:{port}/{source_name}"
    destination = SeekDBSQLStore(dsn, initialize_schema=True)
    destination.connect()
    try:
        yield destination, source_dsn, dsn
    finally:
        destination.disconnect()


@pytest.mark.integration
def test_recovery_rolls_back_if_facts_change_while_loading(
    source, tmp_path, monkeypatch, target_db
):
    from rosclaw.storage import physical_backup as backup

    destination, _, _ = target_db
    data, store = source
    bundle, target = tmp_path / "bundle", tmp_path / "target"
    digest = backup.backup_physical_facts(store, data, bundle)["manifest_sha256"]
    original = destination.restore_physical_facts

    def substitute(rows, verify_and_publish):
        path = bundle / "facts.json"
        path.write_bytes(path.read_bytes().replace(b"2026-12-11", b"2026-12-12"))
        original(rows, verify_and_publish)

    monkeypatch.setattr(destination, "restore_physical_facts", substitute)
    with pytest.raises(ValueError):
        backup.restore_physical_facts(destination, bundle, target, manifest_sha256=digest)
    assert not target.exists()
    assert not any(destination.snapshot_physical_facts().values())


@pytest.mark.integration
def test_recovery_aborts_on_destination_mismatch_and_after_full_disk(
    source, tmp_path, monkeypatch, target_db
):
    import errno

    from rosclaw.storage import physical_backup as backup

    destination, _, _ = target_db
    data, store = source
    bundle, target = tmp_path / "bundle", tmp_path / "target"
    digest = backup.backup_physical_facts(store, data, bundle)["manifest_sha256"]

    def full_disk(*args):
        raise OSError(errno.ENOSPC, "out of space")

    with monkeypatch.context() as patch:
        patch.setattr(backup, "_publish", full_disk)
        with pytest.raises(OSError) as error:
            backup.restore_physical_facts(destination, bundle, target, manifest_sha256=digest)
        assert error.value.errno == errno.ENOSPC
    assert not target.exists()
    assert not any(destination.snapshot_physical_facts().values())

    receipt = store.rows["daemon_receipt_facts"][0].copy()
    receipt.pop("content_hash")
    receipt["recorded_at"] = "2026-12-12T00:00:00Z"
    receipt["content_hash"] = _canonical_sha256(receipt)
    destination.write_receipt_fact(receipt)
    with pytest.raises(ValueError, match="different data"):
        backup.restore_physical_facts(destination, bundle, target, manifest_sha256=digest)
    assert not target.exists()
    assert destination.snapshot_physical_facts() == {
        "daemon_receipt_facts": [receipt],
        "practice_recording_facts": [],
    }


def _add_artifact(store):
    with store._connection as conn, conn.cursor() as cursor:
        cursor.execute(
            "INSERT INTO artifacts (id, uri, artifact_type, revision, producer) "
            "VALUES ('calibration', 'archive/data', 'depth', 7, 'stream')"
        )
        conn.commit()


def _combined_backup(data, original, source_dsn, bundle, monkeypatch=None):
    from rosclaw.memory.seekdb_client import SeekDBSQLStore
    from rosclaw.storage.migrate import StoreMigrator
    from rosclaw.storage.physical_backup import backup_physical_facts

    writer = SeekDBSQLStore(source_dsn, initialize_schema=True)
    writer.connect()
    try:
        _add_artifact(writer)
        writer.write_receipt_fact(original.rows["daemon_receipt_facts"][0])
        if monkeypatch is None:
            writer.write_practice_recording_fact(original.rows["practice_recording_facts"][0])
        else:
            dump = StoreMigrator._dump

            def concurrent(*args, **kwargs):
                manifest = dump(*args, **kwargs)
                writer.write_practice_recording_fact(original.rows["practice_recording_facts"][0])
                return manifest

            monkeypatch.setattr(StoreMigrator, "_dump", concurrent)
        report = backup_physical_facts(writer, data, bundle, include_domain=True)
        assert writer.snapshot_physical_facts() == original.rows
        return report
    finally:
        writer.disconnect()


@pytest.mark.integration
def test_domain_assets_must_follow_their_sql_references(source, tmp_path, target_db):
    from rosclaw.memory.models import practice_source_uri
    from rosclaw.memory.seekdb_client import SeekDBSQLStore
    from rosclaw.storage import physical_backup as backup

    destination, source_dsn, _ = target_db
    data, _ = source
    bundle, target, objects = tmp_path / "bundle", tmp_path / "target", tmp_path / "media"
    objects.mkdir()
    (objects / "unrelated").write_bytes(b"private")
    (objects / "rgb").mkdir()
    (objects / "rgb/frame.png").write_bytes(b"frame")
    depth = hashlib.sha256(b"depth").hexdigest()
    (objects / depth).write_bytes(b"depth")
    (objects / "calib").write_bytes(b"calibration")
    (objects / "trajectory").write_bytes(b"path")
    writer = SeekDBSQLStore(source_dsn, initialize_schema=True)
    writer.connect()
    try:
        uri = "artifact://rgb/frame.png"
        writer.insert(
            "artifacts", {"id": "a", "artifact_type": "camera", "uri": uri, "size_bytes": 5}
        )
        writer.insert(
            "memory_evidence",
            {
                "id": "b",
                "artifact_uri": uri,
                "memory_id": "m",
                "evidence_type": "frame",
                "sha256": hashlib.sha256(b"frame").hexdigest(),
            },
        )
        writer.insert(
            "memory_evidence",
            {
                "id": "scoped",
                "artifact_uri": practice_source_uri("p", "s"),
                "memory_id": "m",
                "evidence_type": "practice_event",
                "source_event_id": "evt_0010",
            },
        )
        writer.insert(
            "memory_items",
            {
                "id": "m",
                "memory_type": "episodic",
                "robot_id": "robot",
                "artifact_refs": [uri, "artifact://" + depth],
            },
        )
        writer.insert("episodes", {"id": "ep", "robot_id": "r", "artifact_uri": "artifact://calib"})
        writer.insert("execution_receipts", {"id": "r", "artifact_refs": ["artifact://trajectory"]})
        with pytest.raises(ValueError, match="artifact-root"):
            backup.backup_physical_facts(writer, data, bundle, include_domain=True)
        report = backup.backup_physical_facts(
            writer, data, bundle, include_domain=True, artifact_root=objects
        )
        assert report["external_references"] == 0
        assert report["assets"] == 4
    finally:
        writer.disconnect()
    assert not (bundle / "assets/artifacts/unrelated").exists()
    expected = report["manifest_sha256"]
    assert backup.verify_physical_backup(bundle, manifest_sha256=expected) == report
    frame = bundle / "assets/artifacts/rgb/frame.png"
    frame.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="asset digest"):
        backup.verify_physical_backup(bundle, manifest_sha256=expected)
    with pytest.raises(ValueError, match="digest"):
        backup.restore_physical_facts(destination, bundle, target, manifest_sha256=expected)
    assert not target.exists()
    assert destination.count("artifacts") == 0
    frame.write_bytes(b"frame")
    assert (
        backup.restore_physical_facts(destination, bundle, target, manifest_sha256=expected)
        == report
    )
    (restored,) = destination.query("memory_evidence", {"id": "scoped"})
    assert restored["artifact_uri"] == practice_source_uri("p", "s")
    assert restored["source_event_id"] == "evt_0010"
    for name in ("rgb/frame.png", depth, "calib", "trajectory"):
        assert (target / "artifacts" / name).read_bytes() == (objects / name).read_bytes()
    assert not (target / "artifacts/unrelated").exists()
    (target / "artifacts" / depth).unlink()
    with pytest.raises(FileNotFoundError):
        backup.restore_physical_facts(destination, bundle, target, manifest_sha256=expected)


@pytest.mark.integration
def test_domain_assets_reject_unsafe_or_inconsistent_files(source, tmp_path, target_db):
    from rosclaw.storage.physical_backup import backup_physical_facts

    writer, _, _ = target_db
    bundle, objects = tmp_path / "bundle", tmp_path / "media"
    objects.mkdir()
    (tmp_path / "outside").write_bytes(b"no")
    (objects / "link").symlink_to(tmp_path / "outside")
    (objects / "hard").hardlink_to(tmp_path / "outside")
    (objects / "frame").write_bytes(b"frame")
    (objects / ("a" * 64)).write_bytes(b"false identity")
    for name, size, meta in (
        ("../outside", None, {}),
        ("/absolute", None, {}),
        ("link", None, {}),
        ("hard", None, {}),
        ("a" * 64, None, {}),
        ("missing", None, {}),
        ("frame", 100, {}),
        ("frame", 5, {"sha256": "b" * 64}),
        ("frame", -1, {}),
    ):
        writer.insert(
            "artifacts",
            {
                "id": "a",
                "artifact_type": "camera",
                "uri": "artifact://" + name,
                "size_bytes": size,
                "metadata": meta,
            },
        )
        with pytest.raises((ValueError, FileNotFoundError)):
            backup_physical_facts(
                writer, source[0], bundle, include_domain=True, artifact_root=objects
            )
        assert not bundle.exists()


@pytest.mark.integration
def test_physical_json_has_stable_sql_bytes_across_restore(source, tmp_path, target_db):
    from rosclaw.memory.seekdb_client import SeekDBSQLStore
    from rosclaw.storage.physical_backup import backup_physical_facts, restore_physical_facts

    def raw(store):
        with store.read_snapshot() as conn, conn.cursor() as cursor:
            cursor.execute("SELECT receipt FROM daemon_receipt_facts")
            receipt = cursor.fetchone()["receipt"]
            cursor.execute("SELECT asset FROM practice_recording_facts")
            return receipt, cursor.fetchone()["asset"]

    data, original = source
    destination, source_dsn, _ = target_db
    bundle, target = tmp_path / "bundle", tmp_path / "target"
    writer = SeekDBSQLStore(source_dsn, initialize_schema=True)
    writer.connect()
    try:
        receipt = original.rows["daemon_receipt_facts"][0]
        receipt["receipt"]["labels"] = {"中文": 1, "alpha": "2"}
        receipt.pop("content_hash")
        receipt["content_hash"] = _canonical_sha256(receipt)
        writer.write_receipt_fact(receipt)
        writer.write_practice_recording_fact(original.rows["practice_recording_facts"][0])
        before = raw(writer)
        digest = backup_physical_facts(writer, data, bundle)["manifest_sha256"]
    finally:
        writer.disconnect()
    restore_physical_facts(destination, bundle, target, manifest_sha256=digest)
    assert destination.snapshot_physical_facts() == original.rows
    assert before == raw(destination)
    for text in before:
        assert text == json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"))


@pytest.mark.integration
def test_combined_backup_uses_one_read_snapshot(source, tmp_path, target_db, monkeypatch):
    from rosclaw.memory.seekdb_client import DOMAIN_COLUMNS
    from rosclaw.storage.physical_backup import restore_physical_facts

    destination, source_dsn, _ = target_db
    bundle, target = tmp_path / "bundle", tmp_path / "target"
    report = _combined_backup(*source, source_dsn, bundle, monkeypatch)
    assert report["domain_tables"].keys() == DOMAIN_COLUMNS.keys()
    assert report["domain_tables"]["artifacts"] == 1
    assert report["tables"] == {"daemon_receipt_facts": 1, "practice_recording_facts": 0}
    assert report["assets"] == 0
    assert (
        restore_physical_facts(
            destination, bundle, target, manifest_sha256=report["manifest_sha256"]
        )
        == report
    )
    assert destination.snapshot_physical_facts()["practice_recording_facts"] == []
    assert destination.query("artifacts")[0]["revision"] == 7


@pytest.mark.integration
@pytest.mark.parametrize("fault", ["domain_only", "facts_only", "tamper", "during_load"])
def test_combined_backup_rejects_partial_destinations_and_drift(
    source, tmp_path, target_db, fault, monkeypatch
):
    from rosclaw.storage import physical_backup as backup

    destination, source_dsn, _ = target_db
    bundle, target = tmp_path / "bundle", tmp_path / "target"
    digest = _combined_backup(*source, source_dsn, bundle)["manifest_sha256"]
    path = bundle / "domain" / "artifacts.jsonl"
    if fault == "domain_only":
        _add_artifact(destination)
    elif fault == "facts_only":
        destination.write_receipt_fact(source[1].rows["daemon_receipt_facts"][0])
        destination.write_practice_recording_fact(source[1].rows["practice_recording_facts"][0])
    elif fault == "tamper":
        path.write_bytes(path.read_bytes().replace(b"stream", b"edited"))
    else:
        copy = backup._copy_asset

        def substitute(*args):
            path.write_bytes(path.read_bytes().replace(b"stream", b"edited"))
            return copy(*args)

        monkeypatch.setattr(backup, "_copy_asset", substitute)
    with pytest.raises(ValueError):
        backup.restore_physical_facts(destination, bundle, target, manifest_sha256=digest)
    assert not target.exists()
    assert destination.count("artifacts") == int(fault == "domain_only")
    assert any(destination.snapshot_physical_facts().values()) == (fault == "facts_only")


@pytest.mark.integration
@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("phase", ["before_commit", "before_ack", "after_commit"])
def test_seekdb_restore_lock_dies_with_transaction(
    source, tmp_path, phase, target_db, combined, record_property
):
    """Kill the restorer before COMMIT, with its reply unread or after receiving it."""
    import selectors
    import signal
    import subprocess
    import sys
    import time

    from rosclaw.memory.seekdb_client import RestoreBusyError
    from rosclaw.storage.physical_backup import backup_physical_facts, restore_physical_facts

    destination, source_dsn, dsn = target_db
    data, original = source
    bundle, target = tmp_path / "bundle", tmp_path / "target"
    if combined:
        digest = _combined_backup(data, original, source_dsn, bundle)["manifest_sha256"]
    else:
        digest = backup_physical_facts(original, data, bundle)["manifest_sha256"]
    inventory = json.loads((bundle / "manifest.json").read_bytes())["assets"]
    expected_assets = {name: spec["sha256"] for name, spec in inventory.items()}

    def asset_digests():
        return {
            name: hashlib.sha256((target / name).read_bytes()).hexdigest() for name in inventory
        }

    child = """
import select
import sys
from pathlib import Path
from rosclaw.memory.seekdb_client import SeekDBSQLStore
from rosclaw.storage.physical_backup import restore_physical_facts
store = SeekDBSQLStore(sys.argv[1])
connect = store._create_raw_connection
def pause():
    connection = connect()
    commit = connection.commit
    def pause_at_commit():
        print(sys.argv[5], flush=True)
        sys.stdin.readline()
        raise AssertionError("unexpected resume")
    def unread_reply():
        # The socket has received the COMMIT reply. PyMySQL has not consumed it.
        if not select.select([connection._sock], [], [], 15)[0]:
            raise TimeoutError("no COMMIT reply")
        pause_at_commit()
    def interrupt():
        if sys.argv[5] == "before_ack":
            connection._read_ok_packet = unread_reply
            commit()
            raise AssertionError("missed the acknowledgement barrier")
        if sys.argv[5] == "after_commit":
            commit()
        pause_at_commit()
    connection.commit = interrupt
    return connection
store._create_raw_connection = pause
restore_physical_facts(store, Path(sys.argv[2]), Path(sys.argv[3]), manifest_sha256=sys.argv[4])
"""
    with subprocess.Popen(
        [sys.executable, "-c", child, dsn, str(bundle), str(target), digest, phase],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as process:
        try:
            with selectors.DefaultSelector() as ready:
                ready.register(process.stdout, selectors.EVENT_READ)
                assert ready.select(30)
                assert process.stdout.readline() == phase.encode() + b"\n"
            assert target.is_dir()
            assert asset_digests() == expected_assets
            visible = destination.snapshot_physical_facts()
            assert destination.count("artifacts") == int(combined and phase != "before_commit")
            if phase == "before_commit":
                assert not any(visible.values())
                with pytest.raises(RestoreBusyError, match="destination database lock"):
                    restore_physical_facts(destination, bundle, target, manifest_sha256=digest)
            else:
                assert visible == original.rows
        finally:
            process.kill()
            process.wait(timeout=10)
        assert process.returncode == -signal.SIGKILL
    # Process exit and server-side rollback are independent. Probe only the
    # transactional guard after SIGKILL. Never retry the restore or its assertions.
    started = time.monotonic_ns()
    conflicts = 0
    while True:
        try:
            with destination._physical_restore_connection() as (connection, _):
                connection.rollback()
            break
        except RestoreBusyError:
            conflicts += 1
            if time.monotonic_ns() - started >= 30_000_000_000:
                pytest.fail("SeekDB did not release the restore guard after SIGKILL")
            time.sleep(0.025)
    elapsed_ms = (time.monotonic_ns() - started + 999_999) // 1_000_000
    assert elapsed_ms <= 30_000
    record_property("guard_released_ms", elapsed_ms)
    record_property("guard_conflicts_after_kill", conflicts)
    if phase == "before_commit":
        recording = next(target.rglob("*.mcap"))
        verified = recording.read_bytes()
        recording.write_bytes(b"tampered after crash")
        with pytest.raises(ValueError, match="restored asset digest"):
            restore_physical_facts(destination, bundle, target, manifest_sha256=digest)
        assert not any(destination.snapshot_physical_facts().values())
        assert not destination.count("artifacts")
        recording.write_bytes(verified)
    restore_physical_facts(destination, bundle, target, manifest_sha256=digest)
    recovered = destination.snapshot_physical_facts()
    assert recovered == original.rows
    assert destination.count("artifacts") == int(combined)
    restored_assets = asset_digests()
    assert restored_assets == expected_assets
    record_property("phase", phase)
    record_property("exit_signal", -process.returncode)
    record_property("visible_at_cut", sum(map(len, visible.values())))
    record_property("rows", sum(map(len, recovered.values())))
    record_property("assets", len(restored_assets))
    record_property("source_sha256", _canonical_sha256(original.rows))
    record_property("sql_sha256", _canonical_sha256(recovered))
    record_property("expected_assets_sha256", _canonical_sha256(expected_assets))
    record_property("restored_assets_sha256", _canonical_sha256(restored_assets))


@pytest.mark.parametrize("fault", ["bytes", "marker", "extra_file", "file_mode", "dir_mode"])
@pytest.mark.parametrize("phase", ["initial", "retry"])
def test_restore_checks_published_tree_before_sql_ack(source, tmp_path, monkeypatch, fault, phase):
    from rosclaw.storage import physical_backup as backup

    root, store = source
    bundle, target = tmp_path / "bundle", tmp_path / "recovered"
    digest = backup.backup_physical_facts(store, root, bundle)["manifest_sha256"]
    destination = FactStore({})

    def alter():
        recording = next(target.rglob("*.mcap"))
        if fault == "bytes":
            recording.write_bytes(b"not the verified bytes")
        elif fault == "marker":
            (target / backup._MARKER).write_bytes(b"a" * 64)
        elif fault == "extra_file":
            (target / "extra").touch()
        elif fault == "file_mode":
            recording.chmod(0o644)
        else:
            recording.parent.chmod(0o750)

    if phase == "retry":
        destination.fail_commit = True
        with pytest.raises(RuntimeError, match="lost DB"):
            backup.restore_physical_facts(destination, bundle, target, manifest_sha256=digest)
        destination.fail_commit = False
        alter()
    else:
        publish = backup._publish

        def publish_then_change(stage, path):
            publish(stage, path)
            alter()

        monkeypatch.setattr(backup, "_publish", publish_then_change)

    with pytest.raises(ValueError):
        backup.restore_physical_facts(destination, bundle, target, manifest_sha256=digest)
    assert destination.rows == {}


def test_nested_asset_directories_stay_private_under_standard_umask(source, tmp_path):
    from rosclaw.storage import physical_backup as backup

    root, store = source
    bundle, target = tmp_path / "bundle", tmp_path / "recovered"
    original = os.umask(0o022)
    try:
        digest = backup.backup_physical_facts(store, root, bundle)["manifest_sha256"]
        backup.restore_physical_facts(FactStore({}), bundle, target, manifest_sha256=digest)
    finally:
        os.umask(original)
    for directory in (target, bundle):
        for entry in directory.rglob("*"):
            assert stat.S_IMODE(entry.stat().st_mode) == (0o700 if entry.is_dir() else 0o600), entry
