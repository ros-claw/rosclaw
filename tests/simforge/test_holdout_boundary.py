"""Failure and filesystem boundaries shared by the two local holdout scorers."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os

import pytest

from rosclaw.simforge import contact_push_evaluation as contact
from rosclaw.simforge import holdout
from rosclaw.simforge.candidates import CandidateCompiler, CandidateGenerator, ParameterBound
from rosclaw.simforge.contact_push_learning import (
    ContactPushCandidate,
    ContactPushCandidateType,
    ContactPushTaskKnowledge,
)
from rosclaw.simforge.tasks.contact_push_v3 import CONTACT_PUSH_TASK_ID, ContactPushPolicy


def _digest(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _threshold():
    path = "/shield/risk_threshold"
    return CandidateCompiler(
        parent_policy={path: 0.8}, allowed_bounds={path: ParameterBound(0.1, 0.9)}
    ).compile(
        {path: 0.5},
        failure_signature_id="UNSAFE_ALLOW",
        generator=CandidateGenerator(type="search", algorithm="random"),
    )


def _contact():
    policy = ContactPushPolicy.baseline()
    return ContactPushCandidate(
        candidate_id="candidate_private_boundary",
        candidate_type=ContactPushCandidateType.PARAMETER,
        parent_policy_hash=policy.policy_hash,
        failure_signature_id="failure_hidden_contract",
        task_card_hash=ContactPushTaskKnowledge.default().card_hash,
        dataset_snapshot_hash=_digest(b"snapshot"),
        static_policy=policy,
        learned_policy=None,
        lineage_refs=("dataset://contact_push",),
    )


@pytest.fixture
def inputs(tmp_path):
    bundle = tmp_path / "private.json"
    payload = json.dumps(
        {
            "task_id": "hidden_threshold_test",
            "runner": "threshold_shield_test_v1",
            "baseline_threshold": 0.8,
            "seed_ledger_manifest_hash": _digest(b"manifest"),
            "cases": [
                {
                    "case_id": "hidden-1",
                    "scenario_commitment": _digest(b"scenario"),
                    "seed_commitment": _digest(b"seed"),
                    "risk": 0.7,
                    "should_allow": False,
                }
            ],
        }
    ).encode()
    bundle.write_bytes(payload)
    bundle.chmod(0o600)
    key = tmp_path / "holdout.key"
    public = holdout.create_holdout_signing_key(key)
    return {
        "expected_public_key": public,
        "expected_bundle_hash": _digest(payload),
        "private_bundle_path": bundle,
        "signing_key_path": key,
        "source_checkout": tmp_path / "src",
    }


def test_invalid_runner_does_not_disclose_private_field(inputs):
    inputs["private_bundle_path"].write_text('{"runner": "case-secret-101"}')
    inputs["expected_bundle_hash"] = _digest(inputs["private_bundle_path"].read_bytes())
    with pytest.raises(RuntimeError) as error:
        holdout.HiddenHoldoutService(**inputs).evaluate(_threshold())
    assert "case-secret-101" not in str(error.value)
    assert "failed" in str(error.value)


def test_contact_invalid_partition_does_not_disclose_private_field(inputs):
    payload = json.dumps(
        {
            "task_id": CONTACT_PUSH_TASK_ID,
            "source_checkout": str(inputs["source_checkout"]),
            "schema_version": "rosclaw.contact_push_private_holdout.v1",
            "dataset_snapshot_hash": _digest(b"snapshot"),
            "bootstrap_seed": 7,
            "scenarios": [{"partition": "case-secret-202"}],
        }
    ).encode()
    inputs["private_bundle_path"].write_bytes(payload)
    inputs["expected_bundle_hash"] = _digest(inputs["private_bundle_path"].read_bytes())
    with pytest.raises(RuntimeError) as error:
        contact.HiddenContactPushEvaluator(**inputs).evaluate(_contact())
    assert "case-secret-202" not in str(error.value)
    assert "failed" in str(error.value)


@pytest.mark.parametrize("name", ["private_bundle_path", "signing_key_path"])
@pytest.mark.parametrize("change", ["replace", "expose", "alias", "rewrite"])
def test_private_input_cannot_change_after_registration(inputs, name, change):
    service = holdout.HiddenHoldoutService(**inputs)
    path = inputs[name]
    if change == "replace":
        new = path.with_suffix(".new")
        new.write_bytes(path.read_bytes())
        new.chmod(0o600)
        new.replace(path)
    elif change == "expose":
        path.chmod(0o644)
    elif change == "alias":
        os.link(path, path.with_suffix(".alias"))
    else:
        path.write_bytes(
            bytes(reversed(path.read_bytes()))
            if name == "signing_key_path"
            else path.read_bytes().replace(b"0.7", b"0.3")
        )
    with pytest.raises(RuntimeError, match="changed"):
        service.evaluate(_threshold())


@pytest.mark.parametrize("name", ["private_bundle_path", "signing_key_path"])
@pytest.mark.parametrize("change", ["symlink", "link", "oversized", "empty"])
def test_both_scorers_check_files_before_launch(inputs, name, change):
    path = inputs[name]
    if change == "symlink":
        real = path.rename(path.with_suffix(".real"))
        path.symlink_to(real)
    elif change == "link":
        os.link(path, path.with_suffix(".alias"))
    else:
        limit = 32 if name == "signing_key_path" else 32 * 1024 * 1024
        os.truncate(path, limit + 1 if change == "oversized" else 0)
    with pytest.raises((ValueError, PermissionError)):
        contact.HiddenContactPushEvaluator(**inputs)
    with pytest.raises((ValueError, PermissionError)):
        holdout.HiddenHoldoutService(**inputs)


def test_threshold_checks_creator_digest_inside_worker(inputs):
    inputs["expected_bundle_hash"] = _digest(b"other bundle")
    service = holdout.HiddenHoldoutService(**inputs)
    with pytest.raises(RuntimeError, match="bundle changed"):
        service.evaluate(_threshold())


@pytest.mark.parametrize("bad", [True, "3", 0, float("nan")])
def test_contact_requires_finite_numeric_timeout(inputs, bad):
    with pytest.raises(ValueError, match="timeout"):
        contact.HiddenContactPushEvaluator(**inputs, timeout_sec=bad)


def test_contact_key_handles_short_writes(tmp_path, monkeypatch):
    path = tmp_path / "signing.key"
    write = os.write
    monkeypatch.setattr(os, "write", lambda fd, payload: write(fd, payload[:3]))
    contact.create_contact_push_signing_key(path)
    assert path.stat().st_size == 32
    with pytest.raises(FileExistsError):
        contact.create_contact_push_signing_key(path)


def test_contact_timeout_does_not_leave_children(inputs):
    before = multiprocessing.active_children()
    with pytest.raises(TimeoutError):
        contact.HiddenContactPushEvaluator(**inputs, timeout_sec=0.00001).evaluate(_contact())
    assert multiprocessing.active_children() == before


@pytest.mark.parametrize(
    "entry", [holdout.HiddenHoldoutService, contact.HiddenContactPushEvaluator]
)
@pytest.mark.parametrize("field", ["expected_bundle_hash", "expected_public_key"])
def test_scoring_requires_creator_identity(inputs, entry, field):
    inputs[field] = None
    with pytest.raises(ValueError):
        entry(**inputs)


def test_worker_requires_creator_key_even_for_unchanged_files(inputs):
    inputs["expected_public_key"] = holdout.create_holdout_signing_key(
        inputs["signing_key_path"].with_suffix(".other")
    )
    with pytest.raises(RuntimeError, match="changed"):
        holdout.HiddenHoldoutService(**inputs).evaluate(_threshold())


def test_partial_key_is_never_accepted_on_retry(tmp_path, monkeypatch):
    dest = tmp_path / "signing.key"
    with monkeypatch.context() as patch:
        patch.setattr(os, "write", lambda fd, payload: 0)
        with pytest.raises(OSError, match="short write"):
            holdout.create_holdout_signing_key(dest)
    assert not dest.exists()
    holdout.create_holdout_signing_key(dest)
    assert dest.stat().st_size == 32


def test_private_dataset_handles_short_writes(tmp_path, monkeypatch):
    from rosclaw.simforge import dataset_snapshot

    path = tmp_path / "private.json"
    write = os.write
    monkeypatch.setattr(os, "write", lambda fd, payload: write(fd, payload[:3]))
    dataset_snapshot._write_private(path, b"private holdout content")
    assert path.read_bytes() == b"private holdout content"


def test_self_identified_result_is_not_authoritative(inputs):
    result = holdout.HiddenHoldoutService(**inputs).evaluate(_threshold())
    assert result.verify()
    with pytest.raises(ValueError, match="signature"):
        result.to_evaluation_bundle(expected_public_key=None)


def test_unexpected_unsigned_private_fields_are_not_part_of_the_wire_contract(inputs):
    result = holdout.HiddenHoldoutService(**inputs).evaluate(_threshold())
    with pytest.raises(ValueError):
        holdout.SignedHoldoutResult.from_dict({**result.to_dict(), "private_cases": ["secret"]})


@pytest.mark.parametrize("failure", ["start", "poll"])
def test_interrupted_holdout_cleans_up_both_ends(inputs, monkeypatch, failure):
    context = multiprocessing.get_context("spawn")
    original = context.Pipe
    connections = []
    children = multiprocessing.active_children()

    def interrupt(*args, **kwargs):
        raise OSError("interrupted")

    def pipe(*args, **kwargs):
        receiver, sender = original(*args, **kwargs)
        connections.extend([receiver, sender])
        if failure == "poll":
            monkeypatch.setattr(receiver, "poll", interrupt)
        return receiver, sender

    monkeypatch.setattr(context, "Pipe", pipe)
    if failure == "start":
        monkeypatch.setattr(context.Process, "start", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        holdout.HiddenHoldoutService(**inputs).evaluate(_threshold())
    assert len(connections) == 2 and all(conn.closed for conn in connections)
    assert multiprocessing.active_children() == children


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("constraints", {"hardware_authority": True}),
        ("constraints", {"safety_limits_immutable": 1, "hardware_authority": False,
                         "candidate_whitelist_only": True}),
        ("human_involvement", None),
        ("schema_version", "rosclaw.contact_push_candidate.v9"),
        ("claimed_success", True),
    ],
)
def test_holdout_rejects_lossy_contact_proposals_before_evaluation(monkeypatch, field, bad):
    candidate = _contact()
    private = {
        "task_id": CONTACT_PUSH_TASK_ID,
        "schema_version": "rosclaw.contact_push_private_holdout.v1",
        "dataset_snapshot_hash": candidate.dataset_snapshot_hash,
        "scenarios": [],
    }
    value = {**candidate.to_dict(), field: bad}
    monkeypatch.setattr(contact, "evaluate_contact_push_candidate",
                        lambda **kwargs: pytest.fail("invalid proposal reached evaluation"))
    with pytest.raises(ValueError):
        contact._score_contact(private, value, candidate.candidate_hash)


def test_contact_candidate_rejects_unbound_policy_fields():
    candidate = _contact()
    value = candidate.to_dict()
    assert ContactPushCandidate.from_dict(json.loads(json.dumps(value))) == candidate
    value["static_policy"]["force_limit_n"] = 1000
    with pytest.raises(ValueError):
        ContactPushCandidate.from_dict(value)


def test_stress_hash_is_envelope_metadata_only():
    from rosclaw.simforge.contact_push_stress import stress_candidate

    candidate = _contact()
    value = {**candidate.to_dict(), "candidate_hash": candidate.candidate_hash}
    assert stress_candidate(value) == candidate
    assert stress_candidate(candidate.to_dict()) == candidate
    with pytest.raises(ValueError):
        stress_candidate({**value, "candidate_hash": _digest(b"other")})
    with pytest.raises(ValueError):
        stress_candidate({**value, "force_limit_n": 1000})
