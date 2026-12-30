"""A pinned historical export has no route to the live fact store or to execution."""

import hashlib
import json

import pytest

from rosclaw.contracts.common import canonical_json, fact_digest
from rosclaw.contracts.physical_memory import PhysicalMemoryQuery
from rosclaw.memory.runtime_retrieval.archive import PhysicalArchive
from rosclaw.memory.seekdb_client import validate_physical_fact


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def seal(**fields):
    return {**fields, "content_hash": sha(canonical_json(fields).encode())}


def receipt(**overrides):
    values = {
        "id": "old-5",
        "scope_id": "lab",
        "action_id": "run",
        "body_id": "bot",
        "evidence_domain": "FIXTURE",
        "source_sequence": 5,
        "recorded_at": "2026-03-05T21:00:09Z",
        "receipt": {
            "action_id": "run",
            "body_id": "bot",
            "evidence_domain": "FIXTURE",
            "body_snapshot_hash": "rev",
            "final_state": "FAILED",
            "errors": ["private 测试"],
        },
    }
    return seal(**{**values, **overrides})


def archive(**facts):
    raw = json.dumps(facts).encode()
    return PhysicalArchive(raw, expected_sha256=sha(raw))


def query(**updates):
    return PhysicalMemoryQuery.model_validate(
        {
            "action_id": "run",
            "body_id": "bot",
            "allowed_domains": ["FIXTURE"],
            **updates,
        }
    )


def test_requires_exact_bytes_and_duplicate_free_input():
    raw = b'{"a": {}, "a": {}}'
    with pytest.raises(ValueError, match="digest"):
        PhysicalArchive(raw, expected_sha256=sha(b"{}"))
    with pytest.raises(ValueError, match="Duplicate"):
        PhysicalArchive(raw, expected_sha256=sha(raw))
    raw = b" " * (2 * 1024 * 1024) + b"{}"
    with pytest.raises(ValueError):
        PhysicalArchive(raw, expected_sha256=sha(raw))


@pytest.mark.parametrize("state", ["live", "replay"])
def test_archived_revision_does_not_imply_current_observation(state):
    row = receipt()
    with pytest.raises(ValueError):
        validate_physical_fact("daemon_receipt_facts", row)
    data = archive(old=row)
    body = {
        "body_id": "bot",
        "body_snapshot_hash": "rev",
        "observation_state": state,
        "evidence_domain": "FIXTURE",
        "source": "mock:archive",
        "is_stale": False,
        "age_ms": 1,
        "binding_current": True,
        "observation_comparable": True,
        "private": "private",
    }
    result = data.retrieve(query(compare_current_body=True), trusted_scope_id="lab", snapshot=body)
    assert (
        result["current_body"] is None
        and result["snapshot_body"]["observation_comparable"] is False
    )
    assert "binding_current" not in result["snapshot_body"]
    assert "private" not in json.dumps(result) and body["binding_current"]
    assert not result["authorization_granted"]
    (hit,) = result["hits"]
    assert hit["compatibility"] == "CURRENT_OBSERVATION_UNAVAILABLE"
    assert hit["snapshot_compatibility"] == "MATCH"
    assert hit["evidence"]["evidence_id"] == row["id"]
    assert hit["evidence"]["digest_sha256"] == row["content_hash"]
    assert hit["evidence"]["ref"] == "archive:" + sha(json.dumps({"old": row}).encode()) + ":old-5"
    assert "get_execution_receipt" not in hit
    assert hit["historical"] and not hit["usable_for_real_execution"]


@pytest.mark.parametrize(
    "bad",
    [
        {**receipt(), "content_hash": "0" * 64},
        receipt(source_sequence=True),
        receipt(id="../escape"),
        receipt(source_id="0" * 64),
        receipt(recorded_at="yesterday"),
        receipt(receipt={**receipt()["receipt"], "body_id": "other"}),
        receipt(receipt={**receipt()["receipt"], "execution_mode": "REAL"}),
        receipt(receipt={**receipt()["receipt"], "final_state": "RUNNING"}),
        receipt(
            evidence_domain="HARDWARE",
            receipt={**receipt()["receipt"], "evidence_domain": "HARDWARE"},
        ),
    ],
)
def test_changed_or_unbound_rows_are_never_imported(bad):
    data = archive(row=bad)
    result = data.retrieve(query(allowed_domains=[bad["evidence_domain"]]), trusted_scope_id="lab")
    assert not result["hits"]
    assert result["expert_status"]["task-episodic"] == "FACT_INTEGRITY_ERROR"


def test_exact_filters_and_ambiguous_archive_rows():
    data = archive(old=receipt(), other=receipt(id="old-6", source_sequence=6))
    for changes, status in [
        ({}, "FACT_AMBIGUOUS"),
        ({"body_id": "other"}, "FACT_SCOPE_MISMATCH"),
        ({"action_id": "missing"}, "FACT_NOT_FOUND"),
        ({"allowed_domains": ["HARDWARE"]}, "FACT_SCOPE_MISMATCH"),
    ]:
        result = data.retrieve(query(**changes), trusted_scope_id="lab")
        assert not result["hits"] and result["expert_status"]["task-episodic"] == status
    subset = ("old",)
    result = data.retrieve(query(), trusted_scope_id="different", entries=subset)
    assert result["expert_status"]["task-episodic"] == "FACT_SCOPE_MISMATCH"
    for q in (
        query(include_powercontext=True),
        query(purpose="PLAN"),
        query(action_id=None, episode_search={"final_state": "FAILED"}),
    ):
        with pytest.raises(ValueError):
            data.retrieve(q, trusted_scope_id="lab")
    result = data.retrieve(
        query(expected_fact_sha256="a" * 64), trusted_scope_id="lab", entries=subset
    )
    assert result["expert_status"]["task-episodic"] == "FACT_DIGEST_MISMATCH"
    result = data.retrieve(query(max_bytes=1024), trusted_scope_id="lab", entries=subset)
    assert len(json.dumps(result).encode()) <= 1024


def test_archived_window_requires_original_practice_location_and_bytes(tmp_path):
    identity = {"scope_id": "lab", "practice_id": "p", "episode_id": "ep"}
    key = fact_digest(identity)
    raw = b"changed"
    asset = {
        "media_type": "application/mcap",
        "sha256": sha(b"initial"),
        "size_bytes": len(raw),
        "path": "sessions/p/raw/events.mcap",
    }
    row = seal(
        **identity,
        id=key,
        evidence_domain="UNKNOWN",
        asset=asset,
        body_id="bot",
        robot_id="robot",
        recorded_at="2026-03-05T21:00:09Z",
    )
    with pytest.raises(ValueError):
        validate_physical_fact("practice_recording_facts", row)
    path = tmp_path / asset["path"]
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    q = query(
        action_id=None,
        allowed_domains=["UNKNOWN"],
        recording_id=key,
        recording_window={
            "start_ns": 0,
            "end_ns": 3,
            "stream_id": "cam",
            "clock_id": "clock",
            "clock_epoch": 0,
            "frame_id": "camera",
            "tf_revision": "tf",
            "calibration_revision": "cal",
        },
    )
    pinned = q.model_copy(update={"expected_recording_fact_sha256": "a" * 64})
    result = archive(rec=row).retrieve(pinned, trusted_scope_id="lab", recordings_root=tmp_path)
    assert not result["hits"] and result["omissions"] == {"recording": "FACT_DIGEST_MISMATCH"}
    for sample, status in [
        (row, "RECORDING_INTEGRITY_ERROR"),
        ({**row, "content_hash": "1" * 64}, "FACT_INTEGRITY_ERROR"),
        (
            seal(**{k: v for k, v in row.items() if k != "content_hash"}, manifest_sha256="f" * 64),
            "FACT_INTEGRITY_ERROR",
        ),
    ]:
        result = archive(rec=sample).retrieve(q, trusted_scope_id="lab", recordings_root=tmp_path)
        assert not result["hits"] and result["expert_status"]["recording"] == status


@pytest.mark.parametrize(
    "collision", [{"id": "old-5", "source_sequence": 9}, {"id": "other", "source_sequence": 5}]
)
def test_reused_archive_identity_cannot_attest_another_action(collision):
    other = receipt(
        action_id="different",
        receipt={**receipt()["receipt"], "action_id": "different"},
        **collision,
    )
    result = archive(first=receipt(), second=other).retrieve(query(), trusted_scope_id="lab")
    assert not result["hits"]
    assert result["expert_status"]["task-episodic"] == "FACT_IDENTITY_CONFLICT"


def test_unselected_archive_name_and_oversized_batch_fail_closed():
    data = archive(row=receipt())
    for names in [("absent",), ("row",) * 4097]:
        with pytest.raises(ValueError):
            data.retrieve(query(), trusted_scope_id="lab", entries=names)
