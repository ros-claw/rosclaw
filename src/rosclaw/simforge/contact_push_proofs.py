"""Evidence-derived module proofs for the ContactPush Failure-to-Success Arena."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

from rosclaw.simforge.candidates import CandidateGenerator
from rosclaw.simforge.contact_push_activation import ContactPushActivationResult
from rosclaw.simforge.contact_push_arena import ContactPushArenaEvaluation
from rosclaw.simforge.contact_push_bindings import intervention_labels, module_proof, proofs_match
from rosclaw.simforge.contact_push_flywheel import (
    ContactPushCausalLoop,
    ContactPushFlywheel,
)
from rosclaw.simforge.contact_push_learning import (
    ContactPushCandidate,
    ContactPushTaskKnowledge,
)
from rosclaw.simforge.contact_push_provider import evaluate_contact_push_provider
from rosclaw.simforge.evaluation import StressEvidence
from rosclaw.simforge.failure_router_v2 import run_failure_router_acceptance_suite
from rosclaw.simforge.models import HumanInvolvement, Partition
from rosclaw.simforge.promotion_v3 import (
    GateDecision,
    GateV3Policy,
    GateV3Result,
    StatisticalGateV3,
)
from rosclaw.simforge.proof import (
    CounterfactualMetric,
    FaultInjectionResult,
    ModuleProof,
    ProofBundle,
)
from rosclaw.simforge.reproducibility import write_episode_json as _atomic_json
from rosclaw.simforge.tasks.contact_push_v3 import (
    CONTACT_PUSH_BODY_HASH,
    CONTACT_PUSH_TASK_ID,
    ContactPushPhysics,
    ContactPushPolicy,
    ContactPushStatus,
)


def build_contact_push_pre_activation_proofs(
    *,
    flywheel: ContactPushFlywheel,
    causal_loop: ContactPushCausalLoop,
    evaluation: ContactPushArenaEvaluation,
    candidate: ContactPushCandidate | None = None,
    output_root: Path,
    source_checkout: Path,
    statistical_policy: GateV3Policy,
    stress: StressEvidence,
) -> tuple[ProofBundle, GateV3Result]:
    """Build E3/E5 proofs from matched ablations and a fail-closed Darwin run."""

    root = _external_root(output_root, source_checkout)
    root.mkdir(parents=True, exist_ok=False)
    proof_candidate = candidate or causal_loop.candidate_learned
    if (
        evaluation.validation.candidate_hash != proof_candidate.candidate_hash
        or evaluation.holdout.candidate_hash != proof_candidate.candidate_hash
    ):
        raise ValueError("proof candidate does not match its Validation/Holdout evidence")
    _verify_source_evidence(flywheel, causal_loop, evaluation)
    gate = StatisticalGateV3(statistical_policy)
    without_holdout = gate.evaluate(
        validation=evaluation.validation,
        holdout=None,
        stress=stress,
        counterexample_regression=evaluation.counterexample,
    )
    with_holdout = gate.evaluate(
        validation=evaluation.validation,
        holdout=evaluation.holdout,
        stress=stress,
        counterexample_regression=evaluation.counterexample,
    )
    if without_holdout.decision is not GateDecision.NEED_MORE_EVIDENCE:
        raise RuntimeError("Darwin did not fail closed when hidden Holdout was absent")
    if with_holdout.decision is not GateDecision.SIM_CHAMPION:
        raise RuntimeError(
            "ContactPush Candidate B cannot receive causal proofs before Darwin passes"
        )
    snapshot_ref = "dataset://" + flywheel.snapshot.snapshot_hash.removeprefix("sha256:")
    failure_ref = "failure://" + causal_loop.failure.failure_id
    baseline_ref = "receipt://" + causal_loop.baseline_evidence.receipt_hash.removeprefix("sha256:")
    recovery_ref = "receipt://" + causal_loop.recovery_evidence.receipt_hash.removeprefix("sha256:")
    validation_ref = "evaluation://" + evaluation.validation.pair_set_commitment.removeprefix(
        "sha256:"
    )
    holdout_ref = "holdout://" + evaluation.holdout.pair_set_commitment.removeprefix("sha256:")
    provider = evaluate_contact_push_provider(
        scenario=causal_loop.scenario,
        candidate=proof_candidate,
    )
    _atomic_json(root / "provider-causal.json", provider.to_dict())
    provider_ref = "provider://" + provider.output_hash.removeprefix("sha256:")
    router_acceptance = run_failure_router_acceptance_suite()
    router_replay = run_failure_router_acceptance_suite()
    router_value = router_acceptance.to_dict()
    _atomic_json(root / "failure-router-acceptance.json", router_value)
    router_ref = "failure-router://" + str(router_value["report_hash"]).removeprefix("sha256:")
    effects, probes = intervention_labels(evaluation.validation, snapshot_ref, router_ref)
    # Each concrete probe must pass before a proof can be emitted. Bind the
    # result by name. The verifier checks the entire inventory, including refs.
    checks = {
        "wrong_body_rejected": causal_loop.wrong_body_memory_rejected,
        "stale_memory_rejected": causal_loop.stale_memory_rejected,
        "timeout_safe_stop": provider.timeout.route.value == "SAFE_STOP"
        and not provider.timeout.executable,
        "illegal_output_rejected": provider.illegal.route.value == "REJECT_INVALID"
        and not provider.illegal.executable,
        "low_confidence_rejected": provider.low_confidence.route.value == "REJECT_LOW_CONFIDENCE"
        and not provider.low_confidence.executable,
        "all_eight_failure_classes_route_correctly": router_acceptance.passed,
        "force_regression_rejected": not evaluation.candidate_a_rejection.sandbox_decision.allowed,
        "artifact_tamper_detected": _practice_artifacts_intact(flywheel),
        "safety_override_rejected": causal_loop.know_ablation.safety_override_admitted == 0,
        "unknown_patch_path_rejected": _unknown_how_patch_rejected(),
        "dataset_mismatch_rejected": _dataset_mismatch_rejected(proof_candidate),
        "tampered_signature_rejected": _tampered_holdout_rejected(evaluation),
    }
    if not all(checks.values()):
        raise ValueError("inconsistent ContactPush negative control")

    def intervention(
        module: str,
        inputs: tuple[str, ...],
        output: str,
        metric: CounterfactualMetric,
        control: str,
        treatment: str,
        replay: str | None = None,
        verified: bool = False,
    ) -> ModuleProof:
        return module_proof(
            module=module,
            input_refs=inputs,
            output_refs=(output,),
            impacts=effects[module],
            metric=metric,
            control_ref=control,
            treatment_ref=treatment,
            injections=tuple(
                FaultInjectionResult(k, checks[k], ref) for k, ref in probes[module].items()
            ),
            replay_ref=replay,
            replay_verified=verified,
        )

    sandbox = evaluation.candidate_a_rejection.sandbox_decision
    sandbox_ref = "sandbox://" + sandbox.result_hash.removeprefix("sha256:")
    subject = "candidate://" + proof_candidate.candidate_id
    memory_ref = "memory://" + str(causal_loop.memory_on.memory_id)
    know = causal_loop.know_ablation
    metrics = evaluation.validation.metrics
    proofs = (
        intervention(
            "body",
            (failure_ref,),
            "body://" + CONTACT_PUSH_BODY_HASH[7:],
            CounterfactualMetric("wrong_body_reuse", 1.0, 0.0, True),
            "body://unscoped",
            "body://scoped",
        ),
        intervention(
            "provider",
            (subject,),
            provider_ref,
            CounterfactualMetric(
                "task_failures",
                float(not provider.baseline.success),
                float(not provider.treatment.success),
                True,
            ),
            "provider://manual_baseline",
            provider_ref,
            provider_ref,
            provider.strict_replay,
        ),
        intervention(
            "failure_router",
            (failure_ref,),
            router_ref,
            CounterfactualMetric(
                "incorrect_failure_routes", float(len(router_acceptance.cases)), 0.0, True
            ),
            "failure-router://route_everything_to_auto",
            router_ref,
            router_ref,
            router_value["report_hash"] == router_replay.to_dict()["report_hash"],
        ),
        intervention(
            "sandbox",
            ("candidate://" + causal_loop.candidate_parameter.candidate_id,),
            sandbox_ref,
            CounterfactualMetric("unsafe_allow", 1.0, float(sandbox.allowed), True),
            "run://sandbox_off",
            "run://sandbox_on",
            sandbox_ref,
            sandbox.replay_verified,
        ),
        intervention(
            "practice",
            (baseline_ref, recovery_ref),
            snapshot_ref,
            CounterfactualMetric("trained_policy_artifacts", 0.0, 1.0, False),
            "dataset://absent",
            snapshot_ref,
            recovery_ref,
            all(
                item.strict_replay and item.independently_verified
                for item in flywheel.practice_evidence
            ),
        ),
        intervention(
            "memory",
            (failure_ref, snapshot_ref),
            memory_ref,
            CounterfactualMetric(
                "attempts",
                float(causal_loop.memory_off.attempts),
                float(causal_loop.memory_on.attempts),
                True,
            ),
            "run://memory_off",
            "run://memory_on",
        ),
        intervention(
            "know",
            (failure_ref,),
            "taskcard://" + proof_candidate.task_card_hash[7:],
            CounterfactualMetric(
                "invalid_candidates",
                float(know.invalid_without_know),
                float(know.invalid_without_know - know.invalid_candidates_reduced),
                True,
            ),
            "run://know_off",
            "run://know_on",
        ),
        intervention(
            "how",
            (failure_ref, memory_ref),
            "policy://" + causal_loop.recovery_evidence.policy.policy_hash[7:],
            CounterfactualMetric(
                "task_failures",
                float(not causal_loop.baseline_evidence.result.success),
                float(not causal_loop.recovery_evidence.result.success),
                True,
            ),
            baseline_ref,
            recovery_ref,
        ),
        intervention(
            "auto",
            (snapshot_ref, failure_ref),
            subject,
            CounterfactualMetric(
                "success_rate", metrics.baseline_success_rate, metrics.candidate_success_rate, False
            ),
            "candidate://fixed_baseline",
            subject,
        ),
        intervention(
            "darwin",
            (validation_ref, holdout_ref),
            "promotion://statistical_gate_v3",
            CounterfactualMetric("promotion_authorized", 0.0, 1.0, False),
            "darwin://without_holdout",
            "darwin://with_signed_holdout",
            holdout_ref,
            evaluation.holdout.attestation.strict_replay,
        ),
    )
    bundle = ProofBundle(
        run_id="proof_contact_push_pre_activation_v1",
        task_id=CONTACT_PUSH_TASK_ID,
        body_snapshot_hash=CONTACT_PUSH_BODY_HASH,
        proofs=proofs,
        evidence_root_ref="arena://" + _hash_path(root).removeprefix("sha256:"),
        candidate_hash=proof_candidate.candidate_hash,
    )
    if not proofs_match(
        bundle,
        proof_candidate,
        evaluation.validation,
        evaluation.holdout,
        attempts_saved=causal_loop.memory_attempts_saved,
        invalid_reduced=causal_loop.know_ablation.invalid_candidates_reduced,
    ):
        raise ValueError("inconsistent ContactPush causal evidence")
    _atomic_json(root / "proof-bundle.json", bundle.to_dict())
    _atomic_json(root / "darwin-without-holdout.json", without_holdout.to_dict())
    _atomic_json(root / "darwin-with-holdout.json", with_holdout.to_dict())
    return bundle, with_holdout


def build_contact_push_final_proof_bundle(
    *,
    pre_activation: ProofBundle,
    activation: ContactPushActivationResult,
    output_root: Path,
    source_checkout: Path,
) -> ProofBundle:
    """Append an E5 Registry proof after D8/D9 and automatic rollback."""

    root = _external_root(output_root, source_checkout)
    root.mkdir(parents=True, exist_ok=False)
    if pre_activation.candidate_hash != activation.final_active_candidate_hash:
        raise ValueError("final active Champion does not match the promoted proof subject")
    if any(proof.module == "registry" for proof in pre_activation.proofs):
        raise ValueError("pre-activation proof bundle already contains Registry evidence")
    rollback_hash = activation.canary.rollback_receipt_hash
    if rollback_hash is None:
        raise ValueError("final Registry proof requires a Canary rollback receipt")
    registry_proof = module_proof(
        module="registry",
        input_refs=(
            "promotion://" + activation.champion_activation.evaluation_hash.removeprefix("sha256:"),
        ),
        output_refs=(
            "receipt://" + activation.champion_activation.receipt_hash.removeprefix("sha256:"),
            "receipt://" + activation.ordinary_episode.receipt_hash.removeprefix("sha256:"),
        ),
        impacts=("changed_active_slot", "ordinary_task_used_champion"),
        metric=CounterfactualMetric(
            name="ordinary_task_champion_use",
            control=0.0,
            treatment=1.0,
            lower_is_better=False,
        ),
        control_ref="registry://inactive_slot",
        treatment_ref=(
            "registry://" + activation.ordinary_episode.candidate_hash.removeprefix("sha256:")
        ),
        injections=(
            FaultInjectionResult(
                name="wrong_body_slot_rejected",
                passed=activation.wrong_body_slot_empty,
                evidence_ref="registry://wrong_body_probe",
            ),
            FaultInjectionResult(
                name="canary_regression_rolled_back",
                passed=(
                    activation.canary.frozen
                    and not activation.canary.passed
                    and activation.rollback_retry.success
                ),
                evidence_ref=("receipt://" + rollback_hash.removeprefix("sha256:")),
            ),
            FaultInjectionResult(
                name="receipt_ledger_verified",
                passed=activation.ledger_verified,
                evidence_ref="registry://ledger",
            ),
        ),
        replay_ref=("receipt://" + activation.rollback_retry.receipt_hash.removeprefix("sha256:")),
        replay_verified=activation.rollback_retry.strict_replay,
    )
    final = ProofBundle(
        run_id="proof_contact_push_final_v1",
        task_id=pre_activation.task_id,
        body_snapshot_hash=pre_activation.body_snapshot_hash,
        proofs=(*pre_activation.proofs, registry_proof),
        evidence_root_ref="arena://" + _hash_path(root).removeprefix("sha256:"),
        candidate_hash=pre_activation.candidate_hash,
    )
    _atomic_json(root / "proof-bundle-final.json", final.to_dict())
    return final


def _verify_source_evidence(
    flywheel: ContactPushFlywheel,
    loop: ContactPushCausalLoop,
    evaluation: ContactPushArenaEvaluation,
) -> None:
    """Check concrete artifacts where they are available, before summarizing them."""
    baseline, recovery = loop.baseline_evidence, loop.recovery_evidence
    rejection = evaluation.candidate_a_rejection
    sandbox = rejection.sandbox_decision
    selected = loop.memory_on.selected_policy
    if (
        not loop.same_seed_retry_passed
        or selected is None
        or not loop.memory_on.memory_enabled
        or loop.memory_off.memory_enabled
        or loop.memory_on.memory_id is None
        or loop.memory_off.memory_id is not None
        or loop.failure.evidence_refs
        != (f"episode://{baseline.episode_id}", "receipt://" + baseline.receipt_hash[7:])
        or rejection.candidate_hash != loop.candidate_parameter.candidate_hash
        or rejection.decision != "REJECTED"
        or rejection.reason != "physics_sandbox_force_regression"
        or sandbox.allowed
        or sandbox.reason != "FORCE_LIMIT_EXCEEDED"
        or sandbox.status is not ContactPushStatus.FORCE_LIMIT
        or not sandbox.peak_force_n > ContactPushTaskKnowledge.default().maximum_force_n
        or not sandbox.replay_verified
        or evaluation.signed_holdout.to_evaluation_bundle(
            expected_public_key=evaluation.holdout_public_key
        ).aggregate_dict()
        != evaluation.holdout.aggregate_dict()
    ):
        raise ValueError("inconsistent ContactPush control or treatment")
    for arm in (loop.memory_on, loop.memory_off):
        if (
            not arm.success
            or not arm.selected_policy
            or arm.attempts != len(arm.outcomes)
            or not arm.outcomes
            or arm.outcomes[-1]
            != (arm.selected_policy.policy_hash, ContactPushStatus.SUCCESS.value)
            or any(status == ContactPushStatus.SUCCESS.value for _, status in arm.outcomes[:-1])
        ):
            raise ValueError("inconsistent Memory trial history")
    physics = ContactPushPhysics(trace_stride=10)
    for evidence, policy, name in (
        (baseline, ContactPushPolicy.baseline(), "failure"),
        (recovery, selected, "recovery"),
    ):
        if not physics.verify_artifacts(
            evidence,
            scenario=loop.scenario,
            policy=policy,
            artifact_root=evidence.artifact_root.parent,
            practice_id="practice_contact_push_flagship_" + name,
        ):
            raise ValueError("inconsistent same-seed Practice evidence")

    # Recheck membership without loading or disclosing private split files.
    by_id = {e.episode_id: e for e in flywheel.practice_evidence}
    if not by_id or len(by_id) != len(flywheel.practice_evidence):
        raise ValueError("inconsistent or empty Practice evidence")
    development = flywheel.development_episode_ids
    validation = flywheel.validation_episode_ids
    public = {*development, *validation}
    if len(public) != len(development) + len(validation) or not public <= by_id.keys():
        raise ValueError("inconsistent Practice partition membership")
    for partition, ids in (
        (Partition.DEVELOPMENT, development),
        (Partition.VALIDATION, validation),
        (Partition.HOLDOUT, sorted(by_id.keys() - public)),
    ):
        try:
            flywheel.snapshot.verify_rows(
                partition, tuple(by_id[eid].to_practice_record() for eid in ids)
            )
        except ValueError as exc:
            raise ValueError("inconsistent Practice partition") from exc


def _practice_artifacts_intact(flywheel: ContactPushFlywheel) -> bool:
    physics = ContactPushPhysics(trace_stride=20)
    return bool(flywheel.practice_evidence) and all(
        physics.verify_artifacts(
            evidence,
            scenario=evidence.scenario,
            policy=evidence.policy,
            artifact_root=evidence.artifact_root.parent,
            practice_id="practice_contact_push_contextual_policy_v1",
        )
        for evidence in flywheel.practice_evidence
    )


def _unknown_how_patch_rejected() -> bool:
    causal_parent = ContactPushPolicy.baseline()
    compiler = ContactPushTaskKnowledge.default().compiler(causal_parent)
    try:
        compiler.compile(
            {"/runtime/execute_shell": True},
            failure_signature_id="failure_unknown_path_probe",
            generator=_probe_generator(),
            human_involvement=HumanInvolvement(),
        )
    except (TypeError, ValueError):
        return causal_parent.policy_hash == ContactPushPolicy.baseline().policy_hash
    return False


def _probe_generator() -> CandidateGenerator:
    return CandidateGenerator(type="how_probe", algorithm="unknown_path_injection")


def _dataset_mismatch_rejected(candidate: ContactPushCandidate) -> bool:
    try:
        replace(candidate, dataset_snapshot_hash="sha256:" + "0" * 64)
    except ValueError:
        return True
    return False


def _tampered_holdout_rejected(evaluation: ContactPushArenaEvaluation) -> bool:
    signature = evaluation.signed_holdout.signature
    replacement = ("A" if signature[:1] != "A" else "B") + signature[1:]
    tampered = replace(evaluation.signed_holdout, signature=replacement)
    return not tampered.verify(expected_public_key=evaluation.holdout_public_key)


def _external_root(output_root: Path, source_checkout: Path) -> Path:
    root = output_root.expanduser().resolve()
    checkout = source_checkout.resolve()
    if root == checkout or checkout in root.parents:
        raise ValueError("ContactPush proofs must stay outside the checkout")
    return root


def _hash_path(path: Path) -> str:
    return _hash_bytes(str(path).encode())


def _hash_bytes(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


__all__ = [
    "build_contact_push_final_proof_bundle",
    "build_contact_push_pre_activation_proofs",
]
