"""A portable restore must verify linked bytes and survive a failed commit."""

import hashlib
import json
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

    def snapshot_physical_facts(self):
        return self.rows

    def restore_physical_facts(self, rows, prepare_assets):
        prepare_assets()
        if self.fail_commit:
            raise RuntimeError("lost DB connection before commit")
        self.rows = rows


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
        restore_physical_facts(destination, bundle, target_data, manifest_sha256=backup["manifest_sha256"])
    assert destination.rows == {}

    destination.fail_commit = False
    assert restore_physical_facts(destination, bundle, target_data, manifest_sha256=backup["manifest_sha256"]) == backup
    assert destination.rows == store.rows
    assert stat.S_IMODE(target_data.stat().st_mode) == 0o700
    (recording,) = destination.rows["practice_recording_facts"]
    assert read_verified_recording(target_data, recording, byte_limit=64) == b"sealed MCAP asset"
    assert not (target_data / "ledger.sqlite").exists()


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
        restore_physical_facts(destination, bundle, target_data, manifest_sha256=backup["manifest_sha256"])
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
        def restore_physical_facts(self, rows, prepare_assets):
            linked_target.symlink_to(actual_target, target_is_directory=True)
            super().restore_physical_facts(rows, prepare_assets)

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


def test_cli_restore_requires_an_external_manifest_digest(tmp_path, capsys):
    from rosclaw.storage.physical_backup import dispatch_physical_backup_argv

    with pytest.raises(SystemExit) as error:
        dispatch_physical_backup_argv(
            ["physical-restore", "--bundle", str(tmp_path / "bundle"),
             "--data-root", str(tmp_path / "restore")]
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


@pytest.mark.integration
@pytest.mark.parametrize("phase", ["before_commit", "after_commit"])
def test_seekdb_restore_lock_dies_with_transaction(source, tmp_path, phase):
    """Stop the restorer before SQL commit or after commit with a lost reply."""
    import os
    import selectors
    import signal
    import subprocess
    import sys
    import uuid

    from rosclaw.memory.seekdb_client import SeekDBSQLStore
    from rosclaw.storage.physical_backup import backup_physical_facts, restore_physical_facts

    port = os.environ.get("ROSCLAW_TEST_SEEKDB_RESTORE_PORT")
    if not port:
        pytest.skip("requires a disposable local SeekDB server")
    dsn = f"seekdb://root@127.0.0.1:{int(port)}/restore_{uuid.uuid4().hex}"
    data, original = source
    bundle, target = tmp_path / "bundle", tmp_path / "target"
    digest = backup_physical_facts(original, data, bundle)["manifest_sha256"]
    destination = SeekDBSQLStore(dsn, initialize_schema=True)
    destination.connect()
    child = """
import sys
from pathlib import Path
from rosclaw.memory.seekdb_client import SeekDBSQLStore
from rosclaw.storage.physical_backup import restore_physical_facts
store = SeekDBSQLStore(sys.argv[1])
connect = store._create_raw_connection
def pause():
    connection = connect()
    commit = connection.commit
    def interrupt():
        if sys.argv[5] == "after_commit":
            commit()
        print("published", flush=True)
        sys.stdin.readline()
        raise AssertionError("unexpected resume")
    connection.commit = interrupt
    return connection
store._create_raw_connection = pause
restore_physical_facts(store, Path(sys.argv[2]), Path(sys.argv[3]), manifest_sha256=sys.argv[4])
"""
    try:
        with subprocess.Popen(
            [sys.executable, "-c", child, dsn, str(bundle), str(target), digest, phase],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        ) as process:
            try:
                with selectors.DefaultSelector() as ready:
                    ready.register(process.stdout, selectors.EVENT_READ)
                    assert ready.select(30)
                    assert process.stdout.readline() == b"published\n"
                assert target.is_dir()
                visible = destination.snapshot_physical_facts()
                if phase == "before_commit":
                    assert not any(visible.values())
                    with pytest.raises(ValueError, match="destination database lock"):
                        restore_physical_facts(destination, bundle, target, manifest_sha256=digest)
                else:
                    assert visible == original.rows
            finally:
                process.kill()
                process.wait(timeout=10)
            assert process.returncode == -signal.SIGKILL
        restore_physical_facts(destination, bundle, target, manifest_sha256=digest)
        assert destination.snapshot_physical_facts() == original.rows
    finally:
        destination.disconnect()
