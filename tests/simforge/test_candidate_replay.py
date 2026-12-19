"""A trial must evaluate the complete, exact candidate under the verifier's policy."""

from dataclasses import asdict, replace

import pytest

from rosclaw.simforge.candidates import (
    CandidateChange,
    CandidateCompiler,
    CandidateGenerator,
    ParameterBound,
)
from rosclaw.simforge.contact_push_learning import (
    ContactPushTaskKnowledge,
    _policy_from_dict,
    apply_candidate_patch,
)
from rosclaw.simforge.holdout import _run_private_bundle
from rosclaw.simforge.tasks.contact_push_v3 import ContactPushPolicy
from rosclaw.simforge.tasks.shield_reach import RISK_THRESHOLD_PATH, _candidate_threshold

PATH = RISK_THRESHOLD_PATH
GEN = CandidateGenerator(type="search", algorithm="random")


def threshold():
    compiler = CandidateCompiler(
        parent_policy={PATH: 0.82}, allowed_bounds={PATH: ParameterBound(0.1, 0.9)}
    )
    return compiler.compile({PATH: 0.5}, failure_signature_id="overshoot", generator=GEN)


def bundle():
    return {
        "task_id": "threshold",
        "runner": "threshold_shield_test_v1",
        "baseline_threshold": 0.82,
        "cases": [
            {
                "case_id": "a",
                "scenario_commitment": "sha256:" + "1" * 64,
                "seed_commitment": "sha256:" + "2" * 64,
                "risk": 0.6,
                "should_allow": False,
            }
        ],
    }


def test_each_arm_is_scored_against_its_own_threshold():
    patch = threshold()
    metrics = _run_private_bundle(bundle(), patch.to_dict(), patch.candidate_hash).metrics
    assert metrics.baseline_p05_robustness == pytest.approx(-0.22)
    assert metrics.candidate_p05_robustness == pytest.approx(0.1)


def test_synthetic_flags_do_not_attest_to_a_physics_run():
    private = bundle()
    private["cases"][0].update(
        physics_executed=True,
        independently_verified=True,
        strict_replay=True,
        artifact_hash_valid=True,
        data_quality_valid=True,
    )
    patch = threshold()
    evidence = _run_private_bundle(private, patch.to_dict(), patch.candidate_hash).attestation
    assert not evidence.physics_complete
    assert not evidence.independently_verified
    assert not evidence.strict_replay
    assert not evidence.artifact_hashes_valid
    assert not evidence.data_quality_valid


@pytest.mark.parametrize("change", ["old", "extra", "parent", "id", "wire", "hash", "baseline"])
def test_test_runner_refuses_to_evaluate_unbound_changes(change):
    private = bundle()
    patch = threshold()
    if change == "old":
        patch = replace(patch, changes=(replace(patch.changes[0], old=0.8200000001),))
    if change == "extra":
        patch = replace(patch, changes=(*patch.changes, CandidateChange("/unexpected", 0, 1)))
    if change == "parent":
        patch = replace(patch, parent_policy_hash="sha256:" + "0" * 64)
    if change == "id":
        patch = replace(patch, patch_id="patch_different")
    if change == "baseline":
        private["baseline_threshold"] = 0.6
    data = patch.to_dict()
    if change == "wire":
        data["constraints"]["gateway_bypass"] = 0  # compares equal to False in Python
    sha = "sha256:" + "f" * 64 if change == "hash" else patch.candidate_hash
    with pytest.raises(ValueError):
        _run_private_bundle(private, data, sha)


def test_shield_reach_recompiles_exact_old_value_and_id():
    patch = threshold()
    assert _candidate_threshold(patch) == 0.5
    for bad in (
        replace(patch, changes=(replace(patch.changes[0], old=0.8200000001),)),
        replace(patch, patch_id="patch_relabelled"),
    ):
        with pytest.raises(ValueError):
            _candidate_threshold(bad)


@pytest.mark.parametrize("change", ["baseline", "unlisted", "untyped", "old"])
def test_contact_push_does_not_silently_apply_or_ignore_changes(change):
    parent = ContactPushPolicy.baseline()
    compiler = ContactPushTaskKnowledge.default().compiler(parent)
    patch = compiler.compile(
        {"/controller/push_velocity_mps": 0.3}, failure_signature_id="slip", generator=GEN
    )
    assert apply_candidate_patch(parent, patch, policy_type="parameter").push_velocity_mps == 0.3
    if change == "baseline":
        parent = replace(parent, contact_duration_sec=1.1)
    if change == "unlisted":
        patch = replace(patch, changes=(*patch.changes, CandidateChange("/safety/force", 5, 7)))
    if change == "untyped":
        patch = replace(
            patch, changes=(CandidateChange("/skill_graph/micro_push", False, "false"),)
        )
    if change == "old":
        patch = replace(patch, changes=(replace(patch.changes[0], old=0.45),))
    with pytest.raises(ValueError):
        apply_candidate_patch(parent, patch, policy_type="parameter")


@pytest.mark.parametrize(
    ("field", "value"),
    [("micro_push", "false"), ("micro_push", 1), ("contact_duration_sec", True)],
)
def test_policy_requires_typed_wire_values(field, value):
    parent = ContactPushPolicy.baseline()
    raw = {**asdict(parent), field: value}
    with pytest.raises(ValueError):
        _policy_from_dict(raw, policy_type="parameter")
    with pytest.raises(ValueError):
        replace(parent, **{field: value})


def test_choice_bounds_distinguish_json_booleans_from_numbers():
    assert not ParameterBound(choices=(True,)).validate(1)
    assert not ParameterBound(choices=(0,)).validate(False)
    assert ParameterBound(choices=(1,)).validate(1.0)
