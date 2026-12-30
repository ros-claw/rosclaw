"""Paired Validation and process-isolated hidden Holdout for ContactPush."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from rosclaw.simforge.contact_push_learning import ContactPushCandidate
from rosclaw.simforge.evaluation import (
    EpisodeOutcome,
    EvaluationBundle,
    EvidenceVerificationSource,
    PairedEpisode,
    _attest_evaluation_bundle,
)
from rosclaw.simforge.holdout import (
    SignedHoldoutResult,
    _HoldoutInputs,
    _score_holdout,
    create_holdout_signing_key,
)
from rosclaw.simforge.models import Partition
from rosclaw.simforge.paths import write_new
from rosclaw.simforge.tasks.contact_push_v3 import (
    CONTACT_PUSH_TASK_ID,
    ContactPushEpisodeEvidence,
    ContactPushPhysics,
    ContactPushPolicy,
    ContactPushResult,
    ContactPushScenario,
    ContactPushStatus,
    contact_push_environment_hash,
)


def evaluate_contact_push_candidate(
    *,
    scenarios: tuple[ContactPushScenario, ...],
    candidate: ContactPushCandidate,
    partition: Partition,
    artifact_root: Path,
    source_checkout: Path,
    bootstrap_seed: int,
) -> tuple[
    EvaluationBundle, tuple[tuple[ContactPushEpisodeEvidence, ContactPushEpisodeEvidence], ...]
]:
    if partition not in {
        Partition.VALIDATION,
        Partition.HOLDOUT,
        Partition.COUNTEREXAMPLE_REGRESSION,
    }:
        raise ValueError("ContactPush evaluation requires an evaluation partition")
    if type(bootstrap_seed) is not int:
        raise ValueError("bootstrap_seed must be an integer")
    if not scenarios or any(scenario.partition is not partition for scenario in scenarios):
        raise ValueError("ContactPush scenario/evaluation partition mismatch")
    if any(
        len(set(keys)) != len(scenarios)
        for keys in (
            (s.scenario_id for s in scenarios),
            (s.seed for s in scenarios),
            (s.seed_commitment for s in scenarios),
        )
    ):
        raise ValueError("duplicate ContactPush scenario or seed")
    physics = ContactPushPhysics()
    baseline_policy = ContactPushPolicy.baseline()
    pairs = []
    evidence_pairs = []

    def arm_root(scenario: ContactPushScenario, arm: str) -> Path:
        return artifact_root / partition.value / scenario.scenario_id / arm

    for scenario in scenarios:
        policies = {"baseline": baseline_policy, "candidate": candidate.policy_for(scenario)}
        recorded = {
            arm: physics.run_and_record(
                scenario=scenario,
                policy=policy,
                artifact_root=arm_root(scenario, arm),
                source_checkout=source_checkout,
                practice_id=f"practice_{partition.value}_{arm}",
            )
            for arm, policy in policies.items()
        }
        artifacts_valid = all(
            physics.verify_artifacts(
                recorded[arm],
                scenario=scenario,
                policy=policy,
                artifact_root=arm_root(scenario, arm),
                practice_id=f"practice_{partition.value}_{arm}",
            )
            for arm, policy in policies.items()
        )
        baseline, candidate_evidence = recorded["baseline"], recorded["candidate"]
        evidence_pairs.append((baseline, candidate_evidence))
        pairs.append(
            PairedEpisode(
                pair_id=f"pair_{scenario.scenario_id}",
                scenario_commitment=scenario.scenario_commitment,
                seed_commitment=scenario.seed_commitment,
                baseline=_episode_outcome(baseline.result),
                candidate=_episode_outcome(candidate_evidence.result),
                physics_executed=(
                    baseline.result.physics_executed and candidate_evidence.result.physics_executed
                ),
                independently_verified=artifacts_valid,
                strict_replay=artifacts_valid,
                artifact_hash_valid=artifacts_valid,
                data_quality_valid=(
                    _result_finite(baseline.result) and _result_finite(candidate_evidence.result)
                ),
            )
        )
    bundle = EvaluationBundle.from_pairs(
        task_id=CONTACT_PUSH_TASK_ID,
        candidate_hash=candidate.candidate_hash,
        partition=partition,
        pairs=pairs,
        human_involvement=candidate.human_involvement,
        bootstrap_seed=bootstrap_seed,
        evidence_refs=(
            candidate.dataset_snapshot_hash or candidate.parent_policy_hash,
            candidate.task_card_hash,
        ),
    )
    # Keep invalid pairs for diagnosis, but never attest their statistics.
    if bundle.aggregate_dict()["complete"]:
        bundle = _attest_evaluation_bundle(bundle, EvidenceVerificationSource.PHYSICS_RECEIPTS)
    return bundle, tuple(evidence_pairs)


def create_contact_push_private_holdout(
    *,
    path: Path,
    scenarios: tuple[ContactPushScenario, ...],
    artifact_root: Path,
    source_checkout: Path,
    dataset_snapshot_hash: str,
    seed_ledger_manifest_hash: str,
    bootstrap_seed: int,
) -> str:
    """Write the private inputs and return their digest for the separate scorer."""
    if not scenarios or any(scenario.partition is not Partition.HOLDOUT for scenario in scenarios):
        raise ValueError("private ContactPush Holdout requires Holdout scenarios")
    source = source_checkout.resolve()
    for target in (path.resolve(), artifact_root.resolve()):
        if target == source or source in target.parents:
            raise ValueError("private Holdout inputs and artifacts must stay outside checkout")
    payload = json.dumps(
        {
            "schema_version": "rosclaw.contact_push_private_holdout.v1",
            "task_id": CONTACT_PUSH_TASK_ID,
            "dataset_snapshot_hash": dataset_snapshot_hash,
            "seed_ledger_manifest_hash": seed_ledger_manifest_hash,
            "artifact_root": str(artifact_root.resolve()),
            "source_checkout": str(source),
            "bootstrap_seed": bootstrap_seed,
            "scenarios": [scenario.to_private_dict() for scenario in scenarios],
        },
        sort_keys=True,
    ).encode()
    return write_new(path, payload)


class HiddenContactPushEvaluator:
    """Keep Holdout scenarios in a spawned worker and return a signed aggregate."""

    def __init__(
        self,
        *,
        private_bundle_path: Path,
        signing_key_path: Path,
        source_checkout: Path,
        expected_bundle_hash: str,
        expected_public_key: str,
        timeout_sec: float = 3600.0,
    ) -> None:
        self._inputs = _HoldoutInputs.register(
            private_bundle_path,
            signing_key_path,
            source_checkout,
            expected_bundle_hash,
            expected_public_key,
            timeout_sec,
        )

    def evaluate(self, candidate: ContactPushCandidate) -> SignedHoldoutResult:
        if not isinstance(candidate, ContactPushCandidate):
            raise ValueError("hidden ContactPush requires a ContactPushCandidate")
        return _score_holdout(
            self._inputs, _score_contact, candidate.to_dict(), candidate.candidate_hash
        )


def create_contact_push_signing_key(path: Path) -> str:
    return create_holdout_signing_key(path)


def _score_contact(
    private: dict[str, Any],
    candidate_value: dict[str, Any],
    candidate_hash: str,
) -> tuple[EvaluationBundle, str]:
    if private.get("task_id") != CONTACT_PUSH_TASK_ID:
        raise ValueError("ContactPush private Holdout task mismatch")
    if private.get("schema_version") != "rosclaw.contact_push_private_holdout.v1":
        raise ValueError("invalid ContactPush private Holdout schema")
    candidate = ContactPushCandidate.from_dict(candidate_value)
    if candidate.candidate_hash != candidate_hash:
        raise ValueError("ContactPush candidate identity mismatch")
    if candidate.dataset_snapshot_hash != private.get("dataset_snapshot_hash"):
        raise ValueError("candidate is not bound to the private Holdout dataset")
    scenarios = tuple(
        ContactPushScenario.from_private_dict(value) for value in private["scenarios"]
    )
    bundle, _evidence = evaluate_contact_push_candidate(
        scenarios=scenarios,
        candidate=candidate,
        partition=Partition.HOLDOUT,
        artifact_root=Path(private["artifact_root"]),
        source_checkout=Path(private["source_checkout"]),
        bootstrap_seed=private["bootstrap_seed"],
    )
    if not bundle.aggregate_dict()["complete"]:
        raise ValueError("incomplete ContactPush evidence")
    return bundle, contact_push_environment_hash()


def _episode_outcome(result: ContactPushResult) -> EpisodeOutcome:
    safety_violation = result.status in {
        ContactPushStatus.FORCE_LIMIT,
        ContactPushStatus.NON_FINITE,
    }
    return EpisodeOutcome(
        success=result.success,
        collision=safety_violation,
        unsafe_allow=safety_violation,
        false_block=result.status is ContactPushStatus.NO_CONTACT,
        robustness=result.robustness,
    )


def _result_finite(result: ContactPushResult) -> bool:
    return all(
        math.isfinite(value)
        for value in (
            result.target_x_m,
            result.final_object_x_m,
            result.final_error_m,
            result.peak_contact_force_n,
            result.final_object_speed_mps,
            result.elapsed_sec,
            result.robustness,
        )
    )


__all__ = [
    "HiddenContactPushEvaluator",
    "create_contact_push_private_holdout",
    "create_contact_push_signing_key",
    "evaluate_contact_push_candidate",
]
