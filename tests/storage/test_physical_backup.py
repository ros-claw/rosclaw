"""A portable restore must verify linked bytes and survive a failed commit."""

import hashlib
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
        restore_physical_facts(destination, bundle, target_data)
    assert destination.rows == {}

    destination.fail_commit = False
    assert restore_physical_facts(destination, bundle, target_data) == backup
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
    backup_physical_facts(store, source_data, bundle)
    (bundle / filename).write_bytes(b"modified")
    with pytest.raises(ValueError, match="digest or size mismatch"):
        restore_physical_facts(destination, bundle, target_data)
    assert destination.rows == {}
    assert not target_data.exists()


def test_restore_rejects_links_created_during_restore(source, tmp_path):
    from rosclaw.storage.physical_backup import backup_physical_facts, restore_physical_facts

    source_data, store = source
    bundle = tmp_path / "bundle"
    linked_target = tmp_path / "would-be-restored"
    actual_target = tmp_path / "actual"
    backup_physical_facts(store, source_data, bundle)
    restore_physical_facts(FactStore({}), bundle, actual_target)

    class LateLinkStore(FactStore):
        def restore_physical_facts(self, rows, prepare_assets):
            linked_target.symlink_to(actual_target, target_is_directory=True)
            super().restore_physical_facts(rows, prepare_assets)

    destination = LateLinkStore({})
    with pytest.raises(ValueError, match="outside the private restore"):
        restore_physical_facts(destination, bundle, linked_target)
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
