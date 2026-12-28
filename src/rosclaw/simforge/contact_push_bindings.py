"""ContactPush V3 references and intervention checks shared by promotion and release."""

from __future__ import annotations

import re

from rosclaw.simforge.contact_push_learning import (
    CausalContactPushSearch,
    ContactPushCandidate,
    ContactPushTaskKnowledge,
)
from rosclaw.simforge.evaluation import EvaluationBundle
from rosclaw.simforge.models import Partition
from rosclaw.simforge.proof import (
    CounterfactualMetric,
    CounterfactualRun,
    FaultInjectionResult,
    ModuleProof,
    ProofBundle,
)
from rosclaw.simforge.tasks.contact_push_v3 import (
    CONTACT_PUSH_BODY_HASH,
    CONTACT_PUSH_TASK_ID,
    ContactPushPolicy,
)

CORE_CAUSAL_MODULES = (
    "body",
    "provider",
    "failure_router",
    "sandbox",
    "practice",
    "memory",
    "know",
    "how",
    "auto",
    "darwin",
)


def validation_effects(validation: EvaluationBundle) -> tuple[str, str]:
    """Only a positive measured difference warrants the improvement label."""
    metrics = validation.metrics
    improved = metrics.candidate_success_rate > metrics.baseline_success_rate
    return (
        "generated_learned_policy_candidate",
        "improved_validation_success" if improved else "noninferior_validation_success",
    )


def intervention_labels(
    validation: EvaluationBundle,
    snapshot: str,
    router: str,
) -> tuple[dict[str, tuple[str, ...]], dict[str, dict[str, str]]]:
    """The fixed effects and negative controls for this version of the arena."""
    effects: dict[str, tuple[str, ...]] = {
        "body": ("changed_memory_eligibility",),
        "provider": ("changed_planner_policy", "changed_failure_to_success"),
        "failure_router": ("changed_failure_specific_route", "blocked_unbounded_retry"),
        "sandbox": ("changed_unsafe_activation_to_rejection",),
        "practice": ("enabled_contextual_policy_training",),
        "memory": ("changed_candidate_order", "reduced_retry_attempts"),
        "know": ("removed_invalid_candidates", "blocked_safety_override"),
        "how": ("changed_retry_policy", "changed_failure_to_success"),
        "auto": validation_effects(validation),
        "darwin": ("changed_need_more_evidence_to_sim_champion",),
    }
    probes = {
        "body": {"wrong_body_rejected": "body://wrong_hash_probe"},
        "provider": {
            "timeout_safe_stop": "provider://timeout_probe",
            "illegal_output_rejected": "provider://illegal_probe",
            "low_confidence_rejected": "provider://low_confidence_probe",
        },
        "failure_router": {"all_eight_failure_classes_route_correctly": router},
        "sandbox": {"force_regression_rejected": "sandbox://force_regression"},
        "practice": {"artifact_tamper_detected": snapshot},
        "memory": {
            "wrong_body_rejected": "memory://wrong_body_probe",
            "stale_memory_rejected": "memory://stale_probe",
        },
        "know": {"safety_override_rejected": "taskcard://immutable_safety_probe"},
        "how": {"unknown_patch_path_rejected": "how://unknown_path_probe"},
        "auto": {"dataset_mismatch_rejected": "candidate://dataset_mismatch_probe"},
        "darwin": {"tampered_signature_rejected": "holdout://tampered_signature_probe"},
    }
    return effects, probes


def _digest_ref(kind: str, digest: str) -> str:
    return f"{kind}://{digest.removeprefix('sha256:')}"


def proofs_match(
    bundle: ProofBundle,
    candidate: ContactPushCandidate,
    validation: EvaluationBundle,
    holdout: EvaluationBundle,
    *,
    attempts_saved: int | None = None,
    invalid_reduced: int | None = None,
) -> bool:
    """Check the ContactPush intervention graph against its public evidence.

    A replay level describes one module. It cannot by itself show that the
    module consumed the same failure, receipts or paired sets as its peers.
    Keep private scenarios out of the verifier.
    """
    from rosclaw.simforge.contact_push_flywheel import (
        force_regression_candidate,
        run_know_ablation,
    )
    from rosclaw.simforge.failure_router_v2 import run_failure_router_acceptance_suite

    modules = {p.module: p for p in bundle.proofs}
    dataset = candidate.dataset_snapshot_hash
    card = ContactPushTaskKnowledge.default()
    if (
        not dataset
        or candidate.learned_policy is None
        or candidate.learned_policy.schema_version != "rosclaw.contact_push_contextual_policy.v1"
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", dataset)
        or bundle.run_id != "proof_contact_push_pre_activation_v1"
        or not re.fullmatch(r"arena://[0-9a-f]{64}", bundle.evidence_root_ref)
        or candidate.task_card_hash != card.card_hash
        or candidate.parent_policy_hash != ContactPushPolicy.baseline().policy_hash
        or bundle.task_id != CONTACT_PUSH_TASK_ID
        or bundle.candidate_hash != candidate.candidate_hash
        or bundle.body_snapshot_hash != CONTACT_PUSH_BODY_HASH
        or validation.task_id != bundle.task_id
        or holdout.task_id != bundle.task_id
        or validation.candidate_hash != bundle.candidate_hash
        or holdout.candidate_hash != bundle.candidate_hash
        or validation.evidence_refs != (dataset, card.card_hash)
        or validation.partition is not Partition.VALIDATION
        or holdout.partition is not Partition.HOLDOUT
        or validation.pair_set_commitment == holdout.pair_set_commitment
        or set(modules) != set(CORE_CAUSAL_MODULES)
        or any(len(m.output_refs) != 1 or not m.counterfactual for m in modules.values())
    ):
        return False
    generated = ContactPushCandidate.learned(
        model=candidate.learned_policy,
        parent=ContactPushPolicy.baseline(),
        failure_signature_id=candidate.failure_signature_id,
        task_card_hash=card.card_hash,
        lineage_refs=candidate.lineage_refs,
    )
    failure = "failure://" + candidate.failure_signature_id
    snapshot = _digest_ref("dataset", dataset)
    receipts = modules["practice"].input_refs
    if (
        candidate != generated
        or not re.fullmatch(r"failure_[0-9a-f]{24}", candidate.failure_signature_id)
        or len(receipts) != 2
        or receipts[0] == receipts[1]
        or not all(re.fullmatch(r"receipt://[0-9a-f]{64}", r) for r in receipts)
        or candidate.lineage_refs[:3] != (failure, snapshot, receipts[1])
        or any(not ref.startswith("canary://") for ref in candidate.lineage_refs[3:])
    ):
        return False

    subject = "candidate://" + candidate.candidate_id
    memory = modules["memory"].output_refs[0]
    provider = modules["provider"].output_refs[0]
    sandbox = modules["sandbox"].output_refs[0]
    hidden = _digest_ref("holdout", holdout.pair_set_commitment)
    regression = force_regression_candidate(
        candidate.failure_signature_id, dataset, card.card_hash, candidate.lineage_refs[:3]
    )
    routes = run_failure_router_acceptance_suite()
    router = _digest_ref("failure-router", routes.to_dict()["report_hash"])
    know = run_know_ablation(card)
    if (
        not re.fullmatch(r"memory://mem_[a-zA-Z0-9_-]+", memory)
        or not re.fullmatch(r"provider://[0-9a-f]{64}", provider)
        or not re.fullmatch(r"sandbox://[0-9a-f]{64}", sandbox)
        or not re.fullmatch(r"policy://[0-9a-f]{64}", modules["how"].output_refs[0])
        or know.safety_override_admitted
        or know.invalid_candidates_reduced != know.invalid_without_know
        or (invalid_reduced is not None and invalid_reduced != know.invalid_candidates_reduced)
    ):
        return False
    memory_run = modules["memory"].counterfactual
    assert memory_run is not None
    off = memory_run.metrics[0].control
    if (
        not 1 < off <= len(CausalContactPushSearch.BLIND_VELOCITIES)
        or not float(off).is_integer()
        or (attempts_saved is not None and off - 1 != attempts_saved)
    ):
        return False

    # Each row pins the inputs, output, control/treatment and measured change.
    metrics = validation.metrics
    expected: dict[str, tuple[tuple[str, ...], str, str, str, CounterfactualMetric]] = {
        "body": (
            (failure,),
            _digest_ref("body", CONTACT_PUSH_BODY_HASH),
            "body://unscoped",
            "body://scoped",
            CounterfactualMetric("wrong_body_reuse", 1, 0, True),
        ),
        "provider": (
            (subject,),
            provider,
            "provider://manual_baseline",
            provider,
            CounterfactualMetric("task_failures", 1, 0, True),
        ),
        "failure_router": (
            (failure,),
            router,
            "failure-router://route_everything_to_auto",
            router,
            CounterfactualMetric("incorrect_failure_routes", len(routes.cases), 0, True),
        ),
        "sandbox": (
            ("candidate://" + regression.candidate_id,),
            sandbox,
            "run://sandbox_off",
            "run://sandbox_on",
            CounterfactualMetric("unsafe_allow", 1, 0, True),
        ),
        "practice": (
            receipts,
            snapshot,
            "dataset://absent",
            snapshot,
            CounterfactualMetric("trained_policy_artifacts", 0, 1, False),
        ),
        "memory": (
            (failure, snapshot),
            memory,
            "run://memory_off",
            "run://memory_on",
            CounterfactualMetric("attempts", off, 1, True),
        ),
        "know": (
            (failure,),
            _digest_ref("taskcard", card.card_hash),
            "run://know_off",
            "run://know_on",
            CounterfactualMetric(
                "invalid_candidates",
                know.invalid_without_know,
                know.invalid_without_know - know.invalid_candidates_reduced,
                True,
            ),
        ),
        "how": (
            (failure, memory),
            modules["how"].output_refs[0],
            *receipts,
            CounterfactualMetric("task_failures", 1, 0, True),
        ),
        "auto": (
            (snapshot, failure),
            subject,
            "candidate://fixed_baseline",
            subject,
            CounterfactualMetric(
                "success_rate", metrics.baseline_success_rate, metrics.candidate_success_rate, False
            ),
        ),
        "darwin": (
            (_digest_ref("evaluation", validation.pair_set_commitment), hidden),
            "promotion://statistical_gate_v3",
            "darwin://without_holdout",
            "darwin://with_signed_holdout",
            CounterfactualMetric("promotion_authorized", 0, 1, False),
        ),
    }
    effects, probes = intervention_labels(validation, snapshot, router)
    replays = {
        "sandbox": sandbox,
        "practice": receipts[1],
        "darwin": hidden,
        "provider": provider,
        "failure_router": router,
    }
    for name, (inputs, output, control, treatment, metric) in expected.items():
        proof = modules[name]
        run = proof.counterfactual
        if (
            run is None
            or proof.decision_impacts != effects[name]
            or len(proof.fault_injections) != len(probes[name])
            or {p.name: p.evidence_ref for p in proof.fault_injections if p.passed} != probes[name]
            or proof.input_refs != inputs
            or proof.output_refs != (output,)
            or proof.replay_ref != replays.get(name)
            or proof.replay_verified != (name in replays)
            or run.control_ref != control
            or run.treatment_ref != treatment
            or run.control_run_id != f"run_{name}_control"
            or run.treatment_run_id != f"run_{name}_treatment"
            or run.metrics != (metric,)
            or run.outcome_changed != (metric.control != metric.treatment)
        ):
            return False
    return True


def module_proof(
    *,
    module: str,
    input_refs: tuple[str, ...],
    output_refs: tuple[str, ...],
    impacts: tuple[str, ...],
    metric: CounterfactualMetric,
    control_ref: str,
    treatment_ref: str,
    injections: tuple[FaultInjectionResult, ...],
    replay_ref: str | None = None,
    replay_verified: bool = False,
) -> ModuleProof:
    return ModuleProof(
        module=module,
        invoked=True,
        input_refs=input_refs,
        output_refs=output_refs,
        output_valid=True,
        decision_impacts=impacts,
        counterfactual=CounterfactualRun(
            control_run_id=f"run_{module}_control",
            treatment_run_id=f"run_{module}_treatment",
            same_seed=True,
            same_scenario=True,
            same_body_hash=True,
            decision_changed=True,
            outcome_changed=metric.control != metric.treatment,
            metrics=(metric,),
            control_ref=control_ref,
            treatment_ref=treatment_ref,
        ),
        fault_injections=injections,
        replay_verified=replay_verified,
        replay_ref=replay_ref,
    )
