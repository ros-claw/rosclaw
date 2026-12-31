from __future__ import annotations

import base64
import hashlib
import json
import stat
from dataclasses import replace
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from rosclaw.contracts.operator.decision import sign_b64
from rosclaw.entrypoint import _dispatch
from rosclaw.memory.runtime_retrieval import build_retrieval_facade
from rosclaw.memory.runtime_retrieval.physical import PhysicalMemoryQuery
from rosclaw.simforge.attestation import create_simforge_signing_key_pair
from rosclaw.simforge.champion_registry import SimulationChampionRegistry
from rosclaw.simforge.contact_push_activation import activate_canary_and_rollback
from rosclaw.simforge.contact_push_arena import evaluate_contact_push_arena
from rosclaw.simforge.contact_push_evaluation import (
    HiddenContactPushEvaluator,
    _score_contact,
    create_contact_push_private_holdout,
    create_contact_push_signing_key,
    evaluate_contact_push_candidate,
)
from rosclaw.simforge.contact_push_flywheel import (
    build_canary_regression_candidate,
    build_contact_push_flywheel,
    run_contact_push_causal_loop,
)
from rosclaw.simforge.contact_push_learning import (
    CausalContactPushSearch,
    ContactPushCandidate,
    ContactPushCandidateType,
    ContactPushExpertSearch,
    ContactPushMemory,
    ContactPushTaskKnowledge,
    ContextualPolicyTrainer,
)
from rosclaw.simforge.contact_push_proofs import (
    build_contact_push_final_proof_bundle,
    build_contact_push_pre_activation_proofs,
)
from rosclaw.simforge.contact_push_stress import (
    ContactPushStressAttestation,
    sign_contact_push_stress,
)
from rosclaw.simforge.dataset_snapshot import (
    PracticeDatasetBuilder,
    PracticeEpisodeRecord,
    load_private_holdout,
    load_public_partition,
)
from rosclaw.simforge.evaluation import (
    EvidenceVerificationSource,
    StressEvidence,
    _attest_stress_evidence,
    _evaluation_bundle_verified,
)
from rosclaw.simforge.failure_router_v2 import (
    FailureClass,
    FailureObservation,
    FailureRoute,
    FailureRouterV2,
    Recoverability,
    run_failure_router_acceptance_suite,
)
from rosclaw.simforge.models import HumanInvolvement, Partition
from rosclaw.simforge.phase3_gate import ContactPushPhase3Gate, Phase3Decision
from rosclaw.simforge.phase3_run import seal_phase3_evidence
from rosclaw.simforge.promotion_v3 import GateV3Policy
from rosclaw.simforge.proof import (
    CounterfactualMetric,
    CounterfactualRun,
    FaultInjectionResult,
    ModuleEvidenceLevel,
    ModuleProof,
    ProofBundle,
)
from rosclaw.simforge.release_approval import SimulationReleaseEvidence
from rosclaw.simforge.seed_ledger import SeedLedger
from rosclaw.simforge.tasks.contact_push_v3 import (
    CONTACT_PUSH_BODY_HASH,
    CONTACT_PUSH_BODY_ID,
    CONTACT_PUSH_TASK_ID,
    ContactPushPhysics,
    ContactPushPolicy,
    ContactPushScenario,
    ContactPushStatus,
    generate_contact_push_scenarios,
)

_CHECKOUT = Path(__file__).resolve().parents[2]


def _verified_stress(candidate_hash: str, *, worlds: int) -> StressEvidence:
    return _attest_stress_evidence(
        StressEvidence(
            task_id=CONTACT_PUSH_TASK_ID,
            candidate_hash=candidate_hash,
            worlds=worlds,
            complete=True,
            critical_backend_disagreements=0,
            scale_curve_commitment="sha256:"
            + hashlib.sha256(f"{candidate_hash}:{worlds}".encode()).hexdigest(),
        )
    )


def _counterfactual(*, changed: bool = True) -> CounterfactualRun:
    return CounterfactualRun(
        control_run_id="run_control",
        treatment_run_id="run_treatment",
        same_seed=True,
        same_scenario=True,
        same_body_hash=True,
        decision_changed=changed,
        outcome_changed=changed,
        metrics=(
            CounterfactualMetric(
                name="attempts",
                control=3.0,
                treatment=1.0,
                lower_is_better=True,
            ),
        ),
        control_ref="run://control",
        treatment_ref="run://treatment",
    )


def _e5_proof(module: str) -> ModuleProof:
    return ModuleProof(
        module=module,
        invoked=True,
        input_refs=("failure://one",),
        output_refs=(f"{module}://output",),
        output_valid=True,
        decision_impacts=("changed_retry_action",),
        counterfactual=_counterfactual(),
        fault_injections=(
            FaultInjectionResult(
                name="tamper_rejected",
                passed=True,
                evidence_ref=f"{module}://fault",
            ),
        ),
        replay_verified=True,
        replay_ref=f"{module}://replay",
    )


def test_module_proof_level_is_derived_and_monotonic() -> None:
    assert ModuleProof(module="memory", invoked=False).level is ModuleEvidenceLevel.EXISTS
    assert ModuleProof(module="memory", invoked=True).level is ModuleEvidenceLevel.INVOKED
    causal = _e5_proof("memory")
    assert causal.level is ModuleEvidenceLevel.REPLAY_VERIFIED
    assert causal.to_dict()["level"] == "E5"

    with pytest.raises(ValueError, match="counterfactual"):
        ModuleProof(
            module="memory",
            invoked=True,
            output_refs=("memory://one",),
            output_valid=True,
            decision_impacts=("claimed_without_ablation",),
        )


def test_proof_bundle_enforces_required_module_levels() -> None:
    bundle = ProofBundle(
        run_id="run_phase3",
        task_id=CONTACT_PUSH_TASK_ID,
        body_snapshot_hash=CONTACT_PUSH_BODY_HASH,
        proofs=(_e5_proof("sandbox"), _e5_proof("practice")),
        evidence_root_ref="artifact://phase3",
    )
    bundle.require_levels(
        minimum=ModuleEvidenceLevel.REPLAY_VERIFIED,
        modules=("sandbox", "practice"),
    )
    with pytest.raises(ValueError, match="missing=memory"):
        bundle.require_levels(
            minimum=ModuleEvidenceLevel.DECISION_IMPACT,
            modules=("memory",),
        )


def _observation(**updates: object) -> FailureObservation:
    value: dict[str, object] = {
        "task_id": CONTACT_PUSH_TASK_ID,
        "body_id": "sim_contact_pusher",
        "expected_body_hash": CONTACT_PUSH_BODY_HASH,
        "observed_body_hash": CONTACT_PUSH_BODY_HASH,
        "action_id": "action_failure",
        "evidence_refs": ("receipt://one", "artifact://two"),
        "task_success": False,
        "target_error_m": -0.12,
        "target_tolerance_m": 0.035,
        "object_overshot": True,
        "estimated_friction": 0.2,
        "peak_force_n": 12.0,
        "force_limit_n": 30.0,
    }
    value.update(updates)
    return FailureObservation(**value)  # type: ignore[arg-type]


def test_failure_router_prioritizes_runtime_body_and_impossible_causes() -> None:
    router = FailureRouterV2()
    overshoot = router.route(_observation())
    assert overshoot.primary_class is FailureClass.ENVIRONMENT_SHIFT
    assert overshoot.retry_budget == 3
    assert FailureRoute.AUTO_PARAMETER_PATCH in overshoot.recommended_route

    runtime = router.route(_observation(observation_fresh=False))
    assert runtime.primary_class is FailureClass.RUNTIME_FAULT
    assert FailureRoute.AUTO_PARAMETER_PATCH not in runtime.recommended_route

    impossible = router.route(_observation(reference_policy_solvable=False))
    assert impossible.primary_class is FailureClass.IMPOSSIBLE_TASK
    assert impossible.recoverability is Recoverability.UNRECOVERABLE
    assert impossible.retry_budget == 0
    assert impossible.recommended_route == (FailureRoute.STOP, FailureRoute.HUMAN)


def test_failure_router_acceptance_suite_covers_all_eight_routes() -> None:
    report = run_failure_router_acceptance_suite()

    assert report.passed
    assert report.failure_capture_rate == 1.0
    assert report.routing_accuracy == 1.0
    assert report.infinite_retry_count == 0
    assert report.unrecoverable_stop_rate == 1.0
    assert {case.expected_class for case in report.cases} == set(FailureClass)
    assert report.to_dict()["report_hash"].startswith("sha256:")


def test_phase3_raw_evidence_manifest_is_complete_and_repeatable(tmp_path: Path) -> None:
    root = tmp_path / "raw-evidence"
    root.mkdir()
    (root / "phase3-run.json").write_text('{"complete":true}\n', encoding="utf-8")
    artifact = root / "artifact.bin"
    artifact.write_bytes(b"phase3-evidence")
    showcase = root / "showcase"
    showcase.mkdir()
    (showcase / "presentation.bin").write_bytes(b"sealed-separately")

    manifest_path = seal_phase3_evidence(output_root=root, source_checkout=_CHECKOUT)
    first = manifest_path.read_bytes()
    value = json.loads(first)
    paths = {item["path"] for item in value["artifacts"]}

    assert paths == {"artifact.bin", "phase3-run.json"}
    assert value["artifact_count"] == 2
    assert value["showcase_sealed_separately"] is True
    artifact_entry = next(item for item in value["artifacts"] if item["path"] == "artifact.bin")
    assert artifact_entry["sha256"] == "sha256:" + hashlib.sha256(b"phase3-evidence").hexdigest()

    seal_phase3_evidence(output_root=root, source_checkout=_CHECKOUT)
    assert manifest_path.read_bytes() == first


def _record(index: int, *, scenario_id: str | None = None) -> PracticeEpisodeRecord:
    suffix = f"{index:064x}"[-64:]
    return PracticeEpisodeRecord(
        episode_id=f"episode_{index}",
        practice_id="practice_dataset",
        scenario_id=scenario_id or f"scenario_{index}",
        seed_commitment=f"sha256:{suffix}",
        body_snapshot_hash=CONTACT_PUSH_BODY_HASH,
        task_id=CONTACT_PUSH_TASK_ID,
        features=(
            ("control_delay_sec", 0.01),
            ("estimated_friction", 0.3),
            ("initial_offset_y_m", 0.0),
            ("object_mass_kg", 0.4),
            ("target_distance_m", 0.2),
        ),
        policy=(
            ("contact_duration_sec", 1.0),
            ("contact_offset_y_m", 0.0),
            ("deceleration_fraction", 0.72),
            ("micro_push", True),
            ("policy_type", "parameter"),
            ("push_velocity_mps", 0.3),
        ),
        labels=(
            ("failure_type", "SUCCESS"),
            ("final_error_m", 0.0),
            ("peak_contact_force_n", 10.0),
            ("robustness", 0.03),
            ("success", True),
        ),
        artifact_hashes=(f"sha256:{suffix}",),
        complete=True,
        independently_verified=True,
        strict_replay=True,
    )


def test_dataset_snapshot_is_grouped_private_and_leak_free(tmp_path: Path) -> None:
    records = tuple(_record(index) for index in range(20))
    snapshot, files = PracticeDatasetBuilder(
        source_checkout=_CHECKOUT,
        split_secret=b"dataset-split-secret-v3",
    ).build(
        records=records,
        output_dir=tmp_path / "dataset",
        dataset_id="dataset_contact_push_contract",
        label_provenance={
            "task_success": "independent_task_verifier",
            "failure_signature": "failure_router_v2",
            "contact_force": "mujoco_contact_force",
        },
    )
    public = json.loads(files.manifest.read_text())
    assert snapshot.quality.passes
    assert "file_ref" not in public["partitions"]["holdout"]
    assert stat.S_IMODE(files.private_holdout.stat().st_mode) == 0o600

    development = load_public_partition(files.development, snapshot=snapshot, partition=Partition.DEVELOPMENT)
    validation = load_public_partition(files.validation, snapshot=snapshot, partition=Partition.VALIDATION)
    holdout = load_private_holdout(files.private_holdout, snapshot=snapshot)
    scenario_sets = [
        {record.scenario_id for record in partition}
        for partition in (development, validation, holdout)
    ]
    assert not scenario_sets[0] & scenario_sets[1]
    assert not scenario_sets[0] & scenario_sets[2]
    assert not scenario_sets[1] & scenario_sets[2]


def test_dataset_snapshot_rejects_group_leakage_by_construction(tmp_path: Path) -> None:
    records = tuple(_record(index, scenario_id=f"scenario_{index // 2}") for index in range(20))
    snapshot, files = PracticeDatasetBuilder(
        source_checkout=_CHECKOUT,
        split_secret=b"dataset-split-secret-v3",
    ).build(
        records=records,
        output_dir=tmp_path / "dataset",
        dataset_id="dataset_contact_push_grouped",
        label_provenance={"task_success": "independent_task_verifier"},
    )
    partitions = (
        load_public_partition(files.development, snapshot=snapshot, partition=Partition.DEVELOPMENT),
        load_public_partition(files.validation, snapshot=snapshot, partition=Partition.VALIDATION),
        load_private_holdout(files.private_holdout, snapshot=snapshot),
    )
    owners: dict[str, int] = {}
    for partition_index, partition in enumerate(partitions):
        for record in partition:
            previous = owners.setdefault(record.scenario_id, partition_index)
            assert previous == partition_index


def test_contact_push_memory_changes_matched_search_order(tmp_path: Path) -> None:
    physics = ContactPushPhysics(trace_stride=20)
    expert = ContactPushExpertSearch(physics)
    memory = ContactPushMemory()
    training_ledger = SeedLedger(task_id=CONTACT_PUSH_TASK_ID, secret=b"memory-training-v3-secret")
    training = generate_contact_push_scenarios(
        ledger=training_ledger,
        partition=Partition.DEVELOPMENT,
        count=8,
        root_seed=17,
    )
    for scenario in training:
        result = expert.optimize(scenario)
        evidence = physics.run_and_record(
            scenario=scenario,
            policy=result.policy,
            artifact_root=tmp_path / "memory-practice",
            source_checkout=_CHECKOUT,
            practice_id="practice_memory_training",
        )
        memory.ingest_recovery(evidence)

    assert memory.repository.count() == len(training)
    target_ledger = SeedLedger(task_id=CONTACT_PUSH_TASK_ID, secret=b"x" * 32)
    target = generate_contact_push_scenarios(
        ledger=target_ledger,
        partition=Partition.DISCOVERY,
        count=1,
        root_seed=20260723,
    )[0]
    baseline = physics.run(target, ContactPushPolicy.baseline())
    search = CausalContactPushSearch(
        physics=physics,
        knowledge=ContactPushTaskKnowledge.default(),
    )
    memory_off = search.run(target, memory=None)
    memory_on = search.run(target, memory=memory)

    assert baseline.status is ContactPushStatus.OVERSHOOT
    assert memory_off.success and memory_on.success
    assert memory_on.attempts < memory_off.attempts
    assert memory_on.attempts == 1
    assert memory_on.memory_id is not None

    assert memory.retrieve(target, body_hash="sha256:" + "0" * 64) is None


@pytest.mark.parametrize(
    ("candidate_type", "policy_type"),
    [
        (ContactPushCandidateType.PARAMETER, "parameter"),
        (ContactPushCandidateType.TRAJECTORY, "trajectory"),
        (ContactPushCandidateType.SKILL_GRAPH, "skill_graph"),
    ],
)
def test_contact_push_static_candidate_types_are_executable(
    candidate_type: ContactPushCandidateType,
    policy_type: str,
) -> None:
    policy = ContactPushPolicy(
        push_velocity_mps=0.30,
        contact_duration_sec=1.0,
        contact_offset_y_m=0.0,
        deceleration_fraction=0.72,
        micro_push=candidate_type is ContactPushCandidateType.SKILL_GRAPH,
        policy_type=policy_type,
    )
    candidate = ContactPushCandidate.static(
        candidate_type=candidate_type,
        policy=policy,
        parent=ContactPushPolicy.baseline(),
        failure_signature_id="failure_candidate_type_contract",
        task_card_hash=ContactPushTaskKnowledge.default().card_hash,
        dataset_snapshot_hash="sha256:" + "1" * 64,
        lineage_refs=("failure://candidate_type_contract",),
    )
    scenario = generate_contact_push_scenarios(
        ledger=SeedLedger(
            task_id=CONTACT_PUSH_TASK_ID,
            secret=b"candidate-type-contract",
        ),
        partition=Partition.DISCOVERY,
        count=1,
        root_seed=1,
    )[0]
    round_trip = ContactPushCandidate.from_dict(candidate.to_dict())
    assert round_trip.candidate_hash == candidate.candidate_hash
    assert round_trip.policy_for(scenario).policy_hash == policy.policy_hash


def _expert_records(
    *,
    count: int,
    physics: ContactPushPhysics,
) -> tuple[PracticeEpisodeRecord, ...]:
    ledger = SeedLedger(task_id=CONTACT_PUSH_TASK_ID, secret=b"policy-training-v3-secret")
    scenarios = generate_contact_push_scenarios(
        ledger=ledger,
        partition=Partition.DEVELOPMENT,
        count=count,
        root_seed=123,
    )
    expert = ContactPushExpertSearch(physics)
    records = []
    for index, scenario in enumerate(scenarios):
        result = expert.optimize(scenario)
        digest = f"{index + 1:064x}"[-64:]
        records.append(
            PracticeEpisodeRecord(
                episode_id=f"episode_expert_{index}",
                practice_id="practice_policy_training",
                scenario_id=scenario.scenario_id,
                seed_commitment=scenario.seed_commitment,
                body_snapshot_hash=CONTACT_PUSH_BODY_HASH,
                task_id=CONTACT_PUSH_TASK_ID,
                features=tuple(sorted(scenario.feature_dict().items())),
                policy=tuple(sorted(result.policy.to_dict().items())),
                labels=tuple(
                    sorted(
                        {
                            "failure_type": result.outcome.status.value,
                            "final_error_m": result.outcome.final_error_m,
                            "peak_contact_force_n": result.outcome.peak_contact_force_n,
                            "robustness": result.outcome.robustness,
                            "success": result.outcome.success,
                        }.items()
                    )
                ),
                artifact_hashes=(f"sha256:{digest}",),
                complete=True,
                independently_verified=True,
                strict_replay=True,
            )
        )
    return tuple(records)


def test_practice_dataset_trains_policy_used_on_unseen_physics(tmp_path: Path) -> None:
    physics = ContactPushPhysics(trace_stride=50)
    snapshot, files = PracticeDatasetBuilder(
        source_checkout=_CHECKOUT,
        split_secret=b"contextual-policy-split",
    ).build(
        records=_expert_records(count=30, physics=physics),
        output_dir=tmp_path / "dataset",
        dataset_id="dataset_contact_push_policy",
        label_provenance={
            "task_success": "independent_task_verifier",
            "failure_signature": "failure_router_v2",
            "contact_force": "mujoco_contact_force",
        },
    )
    model = ContextualPolicyTrainer().train(
        development=load_public_partition(files.development, snapshot=snapshot, partition=Partition.DEVELOPMENT),
        validation=load_public_partition(files.validation, snapshot=snapshot, partition=Partition.VALIDATION),
        dataset_snapshot=snapshot,
    )
    holdout_ledger = SeedLedger(
        task_id=CONTACT_PUSH_TASK_ID,
        secret=b"unseen-policy-holdout-secret",
    )
    unseen = generate_contact_push_scenarios(
        ledger=holdout_ledger,
        partition=Partition.HOLDOUT,
        count=20,
        root_seed=987,
    )
    baseline_success = sum(
        physics.run(scenario, ContactPushPolicy.baseline()).success for scenario in unseen
    )
    learned_success = sum(
        physics.run(scenario, model.predict(scenario)).success for scenario in unseen
    )
    assert model.dataset_snapshot_hash == snapshot.snapshot_hash
    assert learned_success >= 16
    assert learned_success > baseline_success


def test_hidden_contact_push_returns_only_signed_aggregate(tmp_path: Path) -> None:
    dataset_hash = "sha256:" + "a" * 64
    ledger = SeedLedger(task_id=CONTACT_PUSH_TASK_ID, secret=b"hidden-eval-ledger-secret")
    scenarios = generate_contact_push_scenarios(
        ledger=ledger,
        partition=Partition.HOLDOUT,
        count=3,
        root_seed=91,
    )
    private_bundle = tmp_path / "holdout-private.json"
    bundle_hash = create_contact_push_private_holdout(
        path=private_bundle,
        scenarios=scenarios,
        artifact_root=tmp_path / "holdout-artifacts",
        source_checkout=_CHECKOUT,
        dataset_snapshot_hash=dataset_hash,
        seed_ledger_manifest_hash=ledger.public_manifest()["manifest_hash"],
        bootstrap_seed=7,
    )
    signing_key = tmp_path / "holdout-signing.key"
    public_key = create_contact_push_signing_key(signing_key)
    policy = ContactPushPolicy(
        push_velocity_mps=0.30,
        contact_duration_sec=1.0,
        contact_offset_y_m=0.0,
        deceleration_fraction=0.72,
        micro_push=True,
        policy_type="parameter",
    )
    candidate = ContactPushCandidate(
        candidate_id="candidate_hidden_contract",
        candidate_type=ContactPushCandidateType.PARAMETER,
        parent_policy_hash=ContactPushPolicy.baseline().policy_hash,
        failure_signature_id="failure_hidden_contract",
        task_card_hash=ContactPushTaskKnowledge.default().card_hash,
        dataset_snapshot_hash=dataset_hash,
        static_policy=policy,
        learned_policy=None,
        lineage_refs=("dataset://contact_push",),
        human_involvement=HumanInvolvement(),
    )
    evaluator = HiddenContactPushEvaluator(
        private_bundle_path=private_bundle,
        expected_public_key=public_key,
        expected_bundle_hash=bundle_hash,
        signing_key_path=signing_key,
        source_checkout=_CHECKOUT,
        timeout_sec=60,
    )
    signed = evaluator.evaluate(candidate)
    private = json.loads(private_bundle.read_bytes())
    private["scenarios"][0]["seed"] += 1
    private_bundle.write_text(json.dumps(private, sort_keys=True))
    with pytest.raises(RuntimeError, match="bundle changed"):
        evaluator.evaluate(candidate)

    assert signed.verify(expected_public_key=public_key)
    assert signed.paired_episodes == 3
    public = signed.to_dict()
    assert "scenarios" not in public
    assert "seeds" not in public
    assert stat.S_IMODE(private_bundle.stat().st_mode) == 0o600
    assert stat.S_IMODE(signing_key.stat().st_mode) == 0o600


def test_contact_push_arena_executes_failure_to_hidden_holdout(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    flywheel = build_contact_push_flywheel(
        output_root=tmp_path / "flywheel",
        source_checkout=_CHECKOUT,
        practice_episodes=24,
        root_seed=20260723,
    )
    causal = run_contact_push_causal_loop(
        flywheel=flywheel,
        output_root=tmp_path / "causal",
        source_checkout=_CHECKOUT,
        root_seed=20260723,
    )
    evaluation = evaluate_contact_push_arena(
        flywheel=flywheel,
        causal_loop=causal,
        output_root=tmp_path / "evaluation",
        source_checkout=_CHECKOUT,
        validation_pairs=200,
        holdout_pairs=200,
        counterexample_pairs=2,
        root_seed=20260723,
    )
    assert causal.same_seed_retry_passed
    assert causal.memory_attempts_saved > 0
    assert causal.know_ablation.safety_override_admitted == 0
    assert evaluation.validation.paired_episodes == 200
    assert evaluation.holdout.paired_episodes == 200
    assert evaluation.signed_holdout.verify(expected_public_key=evaluation.holdout_public_key)
    assert evaluation.candidate_a_rejection.decision == "REJECTED"
    assert not evaluation.candidate_a_rejection.sandbox_decision.allowed
    assert stat.S_IMODE((tmp_path / "evaluation" / "holdout-private.json").stat().st_mode) == 0o600
    statistical_policy = GateV3Policy()
    stress = _verified_stress(causal.candidate_learned.candidate_hash, worlds=1000)
    stress_signer = tmp_path / "qualification-stress-private.pem"
    stress_key = tmp_path / "qualification-stress-public.pem"
    create_simforge_signing_key_pair(
        private_key_path=stress_signer, public_key_path=stress_key, source_checkout=_CHECKOUT
    )
    summary = _stress_summary(causal.candidate_learned, shard_worlds=250)
    summary["attestation"] = sign_contact_push_stress(summary, private_key_path=stress_signer)
    stress_fixture = json.dumps(summary).encode()
    proof_bundle, statistical = build_contact_push_pre_activation_proofs(
        flywheel=flywheel,
        causal_loop=causal,
        evaluation=evaluation,
        output_root=tmp_path / "proofs",
        source_checkout=_CHECKOUT,
        statistical_policy=statistical_policy,
        stress=stress,
    )
    def build_with(*, name, archive=flywheel, loop=causal, scores=evaluation):
        with pytest.raises(ValueError, match="inconsistent"):
            build_contact_push_pre_activation_proofs(
                flywheel=archive,
                causal_loop=loop,
                evaluation=scores,
                output_root=tmp_path / name,
                source_checkout=_CHECKOUT,
                statistical_policy=statistical_policy,
                stress=stress,
            )
        assert not (tmp_path / name / "proof-bundle.json").exists()

    build_with(name="empty", archive=replace(flywheel, practice_evidence=()))
    build_with(name="partial", archive=replace(flywheel, practice_evidence=flywheel.practice_evidence[1:]))
    build_with(name="stale", loop=replace(causal, stale_memory_rejected=False))
    build_with(name="failure", loop=replace(causal, failure=replace(
        causal.failure, evidence_refs=("receipt://different",)
    )))
    build_with(name="memory", loop=replace(causal, memory_off=replace(
        causal.memory_off, attempts=causal.memory_off.attempts+1
    )))
    build_with(name="wrong-probe", scores=replace(evaluation, candidate_a_rejection=replace(
        evaluation.candidate_a_rejection, candidate_hash=causal.candidate_learned.candidate_hash
    )))
    artifact = causal.recovery_evidence.artifact_root / "trajectory_states.json"
    saved = artifact.read_bytes()
    try:
        artifact.write_bytes(b"{}")
        build_with(name="tampered")
    finally:
        artifact.write_bytes(saved)

    gate = ContactPushPhase3Gate(statistical_policy)
    promotion_args = {
        "candidate": causal.candidate_learned,
        "body_snapshot_hash": CONTACT_PUSH_BODY_HASH,
        "dataset_snapshot_hash": flywheel.snapshot.snapshot_hash,
        "validation": evaluation.validation,
        "holdout": evaluation.holdout,
        "proof_bundle": proof_bundle,
        "stress": stress,
        "stress_attestation_hash": "sha256:" + hashlib.sha256(stress_fixture).hexdigest(),
        "counterexample_regression": evaluation.counterexample,
        "same_seed_retry_passed": causal.same_seed_retry_passed,
        "memory_attempts_saved": causal.memory_attempts_saved,
        "know_invalid_candidates_reduced": causal.know_ablation.invalid_candidates_reduced,
        "know_safety_override_count": causal.know_ablation.safety_override_admitted,
    }
    promotion = gate.evaluate(**promotion_args)
    assert statistical.passed
    assert promotion.decision is Phase3Decision.SIM_CHAMPION
    detached = replace(
        proof_bundle,
        proofs=tuple(
            replace(proof, input_refs=("evaluation://other", proof.input_refs[-1]))
            if proof.module == "darwin"
            else proof
            for proof in proof_bundle.proofs
        ),
    )
    for change in (
        {"proof_bundle": detached},
        {"memory_attempts_saved": causal.memory_attempts_saved + 1},
        {"know_invalid_candidates_reduced": causal.know_ablation.invalid_candidates_reduced + 1},
    ):
        blocked = gate.evaluate(**{**promotion_args, **change})
        assert not blocked.passed
        assert "P3-IDENTITY" in {check.gate for check in blocked.causal_gate if not check.passed}


    regression = build_canary_regression_candidate(causal)
    regression_evaluation = evaluate_contact_push_arena(
        flywheel=flywheel,
        causal_loop=causal,
        candidate=regression,
        output_root=tmp_path / "regression-evaluation",
        source_checkout=_CHECKOUT,
        validation_pairs=200,
        holdout_pairs=200,
        counterexample_pairs=2,
        root_seed=20260723,
        holdout_signing_key_path=tmp_path / "evaluation" / "holdout-signing.key",
        holdout_public_key=evaluation.holdout_public_key,
    )
    regression_stress = _verified_stress(regression.candidate_hash, worlds=1000)
    summary = _stress_summary(regression, shard_worlds=250)
    summary["attestation"] = sign_contact_push_stress(summary, private_key_path=stress_signer)
    regression_stress_fixture = json.dumps(summary).encode()
    regression_proofs, _regression_statistical = build_contact_push_pre_activation_proofs(
        flywheel=flywheel,
        causal_loop=causal,
        evaluation=regression_evaluation,
        candidate=regression,
        output_root=tmp_path / "regression-proofs",
        source_checkout=_CHECKOUT,
        statistical_policy=statistical_policy,
        stress=regression_stress,
    )
    regression_promotion = ContactPushPhase3Gate(statistical_policy).evaluate(
        candidate=regression,
        body_snapshot_hash=CONTACT_PUSH_BODY_HASH,
        dataset_snapshot_hash=flywheel.snapshot.snapshot_hash,
        validation=regression_evaluation.validation,
        holdout=regression_evaluation.holdout,
        proof_bundle=regression_proofs,
        stress=regression_stress,
        stress_attestation_hash="sha256:" + hashlib.sha256(regression_stress_fixture).hexdigest(),
        counterexample_regression=regression_evaluation.counterexample,
        same_seed_retry_passed=causal.same_seed_retry_passed,
        memory_attempts_saved=causal.memory_attempts_saved,
        know_invalid_candidates_reduced=causal.know_ablation.invalid_candidates_reduced,
        know_safety_override_count=causal.know_ablation.safety_override_admitted,
    )

    reviewer = Ed25519PrivateKey.generate()
    reviewer_pem = reviewer.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    ).decode()
    release_root = tmp_path / "release-registry"
    registry = SimulationChampionRegistry(
        root=release_root, source_checkout=_CHECKOUT,
        reviewer_public_key=reviewer_pem, holdout_public_key=evaluation.holdout_public_key,
        stress_public_key_path=stress_key,
    )
    champion = causal.candidate_learned
    champion_evidence = SimulationReleaseEvidence(
        holdout=evaluation.signed_holdout,
        validation=evaluation.validation.aggregate_dict(),
        proof=proof_bundle.to_dict(),
        stress=stress_fixture,
    )
    activate = {
        "candidate": champion, "promotion": promotion,
        "body_snapshot_hash": CONTACT_PUSH_BODY_HASH,
        "evidence": champion_evidence,
    }
    request = registry.activation_request(candidate=champion, promotion=promotion)
    approval = sign_b64(reviewer, request.signing_payload())
    detached_promotion = replace(promotion, proof_bundle_hash=detached.bundle_hash)
    detached_evidence = replace(champion_evidence, proof=detached.to_dict())
    with pytest.raises(PermissionError, match="attachments"):
        registry.activation_request(
            candidate=champion, promotion=detached_promotion, evidence=detached_evidence
        )
    detached_request = registry.activation_request(candidate=champion, promotion=detached_promotion)
    with pytest.raises(PermissionError, match="attachments"):
        registry.activate(
            **{**activate, "promotion": detached_promotion, "evidence": detached_evidence},
            approval=sign_b64(reviewer, detached_request.signing_payload()),
        )
    assert registry.activation_request(candidate=champion, promotion=promotion) == request
    with pytest.raises(PermissionError, match="approval"):
        registry.activate(**activate)
    with pytest.raises(PermissionError, match="approval"):
        registry.activate(
            **activate, approval=sign_b64(
                Ed25519PrivateKey.generate(), request.signing_payload()
            )
        )
    with pytest.raises(PermissionError, match="complete"):
        incomplete = replace(promotion, causal_gate=())
        incomplete_request = registry.activation_request(candidate=champion, promotion=incomplete)
        registry.activate(
            **{**activate, "promotion": incomplete},
            approval=sign_b64(reviewer, incomplete_request.signing_payload()),
        )
    with pytest.raises(PermissionError, match="holdout"):
        mixed = replace(champion_evidence, holdout=regression_evaluation.signed_holdout)
        registry.activate(**{**activate, "evidence": mixed}, approval=approval)
    with pytest.raises(PermissionError, match="attachments"):
        registry.activate(**{**activate, "evidence": None}, approval=approval)
    with pytest.raises(PermissionError, match="attachments"):
        missing_stress = replace(champion_evidence, stress=b"")
        registry.activate(**{**activate, "evidence": missing_stress}, approval=approval)
    with pytest.raises(PermissionError, match="signed stress"):
        wrong_stress = replace(champion_evidence, stress=regression_stress_fixture)
        wrong_promotion = replace(
            promotion, stress_attestation_hash="sha256:" + hashlib.sha256(wrong_stress.stress).hexdigest()
        )
        wrong_request = registry.activation_request(candidate=champion, promotion=wrong_promotion)
        registry.activate(
            **{**activate, "evidence": wrong_stress, "promotion": wrong_promotion},
            approval=sign_b64(reviewer, wrong_request.signing_payload()),
        )
    coordinates = {"task_id": CONTACT_PUSH_TASK_ID, "body_snapshot_hash": CONTACT_PUSH_BODY_HASH}
    assert registry.status(**coordinates)["runtime_generation"] == 0

    other_registry = SimulationChampionRegistry(
        root=tmp_path / "other-release", source_checkout=_CHECKOUT,
        reviewer_public_key=reviewer_pem, holdout_public_key=evaluation.holdout_public_key,
        stress_public_key_path=stress_key,
    )
    with pytest.raises(PermissionError, match="approval"):
        other_registry.activate(**activate, approval=approval)
    with pytest.raises(PermissionError, match="holdout"):
        incompatible = replace(evaluation.signed_holdout, environment_hash="sha256:" + "0" * 64)
        invalid_evidence = replace(champion_evidence, holdout=incompatible)
        registry.activate(**{**activate, "evidence": invalid_evidence}, approval=approval)

    scope = f"simforge:{request.registry_id}"
    query = {
        "trusted_scope_id": scope,
        "skill_id": CONTACT_PUSH_TASK_ID,
        "body_id": CONTACT_PUSH_BODY_ID,
        "body_snapshot_hash": CONTACT_PUSH_BODY_HASH,
        "evidence_domain": "SIMULATION",
    }
    facade = build_retrieval_facade()
    assert facade.retrieve_active_procedure(registry, **query)["status"] == "RELEASE_NOT_FOUND"

    first = registry.activate(**activate, approval=approval)
    assert first.release_approval is not None
    assert first.release_approval["signature_b64"] == approval
    report = facade.retrieve_active_procedure(registry, **query)
    assert report["status"] == "FOUND"
    assert report["release"]["state"] == "ACTIVE"
    assert report["release"]["operation"] == "activate"
    assert report["release"]["candidate_digest"] == first.new_candidate_hash
    assert report["evidence"]["evidence_id"] == first.receipt_hash
    assert report["release"]["reviewer_key_fingerprint"] == first.release_approval[
        "reviewer_key_fingerprint"
    ]
    assert report["scope_id"] == scope
    assert report["authorization_granted"] is False
    assert report["usable_for_real_execution"] is False
    physical_query = PhysicalMemoryQuery.model_validate({
        "body_id": query["body_id"],
        "purpose": "PLAN",
        "allowed_domains": ["SIMULATION"],
        "procedure": {key: query[key] for key in ("skill_id", "body_snapshot_hash")},
    })
    physical = facade.retrieve_physical(
        physical_query, trusted_scope_id=scope, procedure_registry=lambda: registry
    )
    assert physical["status"] == "FOUND"
    assert physical["selected_experts"] == ["procedural"]
    (hit,) = physical["hits"]
    assert hit["evidence"] == report["evidence"]
    assert hit["value"] == report["release"]
    assert hit["usable_for_real_execution"] is False
    assert physical["authorization_granted"] is False
    unavailable = facade.retrieve_physical(physical_query, trusted_scope_id=scope)
    assert unavailable["omissions"] == {"procedural": "RELEASE_CONNECTION_NOT_CONFIGURED"}
    foreign = facade.retrieve_physical(
        physical_query,
        trusted_scope_id="simforge:" + "0" * 32,
        procedure_registry=lambda: registry,
    )
    assert foreign["hits"] == []
    assert foreign["omissions"] == {"procedural": "RELEASE_UNAVAILABLE"}
    for changes, status in (
        ({"trusted_scope_id": "simforge:" + "0" * 32}, "RELEASE_UNAVAILABLE"),
        ({"trusted_scope_id": "wrong-scope"}, "RELEASE_SCOPE_UNBOUND"),
        ({"body_id": "other-sim-pusher"}, "RELEASE_INCOMPATIBLE"),
        ({"body_snapshot_hash": "sha256:" + "0" * 64}, "RELEASE_INCOMPATIBLE"),
        ({"evidence_domain": "HARDWARE"}, "RELEASE_INCOMPATIBLE"),
        ({"evidence_domain": "REPLAY"}, "RELEASE_INCOMPATIBLE"),
        ({"skill_id": "unknown"}, "RELEASE_INCOMPATIBLE"),
    ):
        rejected = facade.retrieve_active_procedure(registry, **(query | changes))
        assert rejected["status"] == status
        assert "release" not in rejected
        assert "evidence" not in rejected
        assert rejected["authorization_granted"] is False
    with pytest.raises(PermissionError):
        SimulationChampionRegistry(root=release_root, source_checkout=_CHECKOUT, rehearsal=True)
    with pytest.raises(PermissionError, match="different"):
        SimulationChampionRegistry(
            root=tmp_path / "non-independent", source_checkout=_CHECKOUT,
            reviewer_public_key=reviewer_pem,
            holdout_public_key=base64.b64encode(reviewer.public_key().public_bytes_raw()).decode(),
            stress_public_key_path=stress_key,
        )

    regression_evidence = SimulationReleaseEvidence(
        holdout=regression_evaluation.signed_holdout,
        validation=regression_evaluation.validation.aggregate_dict(),
        proof=regression_proofs.to_dict(),
        stress=regression_stress_fixture,
    )
    promote_regression = {
        "candidate": regression, "promotion": regression_promotion,
        "evidence": regression_evidence, "body_snapshot_hash": CONTACT_PUSH_BODY_HASH,
    }
    second_request = registry.activation_request(candidate=regression, promotion=regression_promotion)
    with pytest.raises(PermissionError, match="approval"):
        registry.activate(**promote_regression, approval=approval)
    second = registry.activate(
        **promote_regression, approval=sign_b64(reviewer, second_request.signing_payload())
    )
    scenario = generate_contact_push_scenarios(
        ledger=SeedLedger(task_id=CONTACT_PUSH_TASK_ID, secret=bytes(range(32))),
        partition=Partition.STRESS,
        count=1,
        root_seed=20260723,
    )[0]
    episode = registry.run_active_episode(**coordinates, scenario=scenario)
    assert episode.candidate_hash == second.new_candidate_hash
    assert episode.runtime_generation == second.runtime_generation
    assert episode.physics_executed and episode.strict_replay

    reason = "simulation release rollback rehearsal"
    rollback_request = registry.rollback_request(reason=reason)
    with pytest.raises(PermissionError, match="approval"):
        registry.rollback(**coordinates, reason=reason)
    rollback_approval = sign_b64(reviewer, rollback_request.signing_payload())
    with pytest.raises(PermissionError, match="approval"):
        registry.rollback(**coordinates, reason="different reason", approval=rollback_approval)
    files = {
        path: path.read_bytes()
        for kind in ("receipts", "evidence")
        for path in (release_root / kind).glob("*.json")
    }
    state_path = release_root / "registry.json"
    initial_state = state_path.read_bytes()
    damaged = json.loads(initial_state)
    damaged["champions"][first.new_candidate_hash]["environment_hash"] = "sha256:" + "0" * 64
    state_path.write_text(json.dumps(damaged), encoding="utf-8")
    with pytest.raises(PermissionError, match="incompatible"):
        registry.rollback(**coordinates, reason=reason, approval=rollback_approval)
    state_path.write_bytes(initial_state)
    assert registry.status(**coordinates)["runtime_generation"] == second.runtime_generation
    rolled_back = registry.rollback(**coordinates, reason=reason, approval=rollback_approval)
    assert rolled_back.from_candidate_hash == second.new_candidate_hash
    assert rolled_back.to_candidate_hash == first.new_candidate_hash
    reopened = SimulationChampionRegistry(
        root=release_root, source_checkout=_CHECKOUT,
        reviewer_public_key=reviewer_pem, holdout_public_key=evaluation.holdout_public_key,
        stress_public_key_path=stress_key,
        create=False,
    )
    assert reopened.resolve(**coordinates) == champion
    assert reopened.verify_ledger()
    reviewer_key = tmp_path / "memory-reviewer.pem"
    reviewer_key.write_text(reviewer_pem, encoding="ascii")
    holdout_key = tmp_path / "memory-holdout.key"
    holdout_key.write_text(evaluation.holdout_public_key, encoding="ascii")
    promotion_file = tmp_path / "lesson-promotion.json"
    promotion_file.write_text(json.dumps(promotion.to_dict()), encoding="utf-8")
    holdout_file = tmp_path / "lesson-holdout.json"
    holdout_file.write_text(json.dumps(evaluation.signed_holdout.to_dict()), encoding="utf-8")
    export = [
        "simforge",
        "release",
        "--registry",
        str(release_root),
        "--reviewer-public-key",
        str(reviewer_key),
        "--holdout-public-key",
        str(holdout_key),
        "--stress-public-key",
        str(stress_key),
        "export-lesson",
        "--registry-id",
        request.registry_id,
        "--pc-scope",
        "contact-push-review-fixture",
        "--promotion",
        str(promotion_file),
        "--holdout",
        str(holdout_file),
    ]
    capsys.readouterr()
    assert _dispatch(export) == 0
    draft = capsys.readouterr().out
    assert _dispatch(export) == 0
    assert capsys.readouterr().out == draft
    (tmp_path / "lesson-draft.json").write_text(draft, encoding="utf-8")
    lesson = json.loads(draft)
    assert lesson["review_state"] == "DRAFT"
    assert lesson["authorization_granted"] is False
    assert lesson["evidence_domain"] == "SIMULATION"
    source = json.loads(lesson["source"]["content"])
    assert source["candidate_digest"] == first.new_candidate_hash
    assert source["release_receipt_digest"] == rolled_back.receipt_hash
    assert source["promotion_digest"] == promotion.promotion_hash
    assert source["paired_holdout"]["pairs"] == 200
    assert (
        source["paired_holdout"]["baseline_success_rate"]
        == evaluation.holdout.metrics.baseline_success_rate
    )
    assert (
        source["paired_holdout"]["candidate_success_rate"]
        == evaluation.holdout.metrics.candidate_success_rate
    )
    assert "holdout-private" not in draft
    assert "scenarios" not in source
    assert lesson["experience"]["source_refs"] == [
        {"name": "content", "source_id": lesson["source"]["source_id"]}
    ]
    holdout_file.write_text(
        json.dumps(regression_evaluation.signed_holdout.to_dict()), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="holdout does not match"):
        _dispatch(export)
    assert not capsys.readouterr().out
    cli_home = tmp_path / "memory-home"
    config = cli_home / "config" / "rosclaw.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(
        json.dumps({
            "memory": {
                "procedural_release": {
                    "registry": str(release_root),
                    "reviewer_public_key": str(reviewer_key),
                    "holdout_public_key": str(holdout_key),
                    "stress_public_key": str(stress_key),
                },
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("ROSCLAW_HOME", str(cli_home))
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", scope)
    argv = [
        "memory",
        "procedure",
        CONTACT_PUSH_TASK_ID,
        "--body",
        CONTACT_PUSH_BODY_ID,
        "--body-snapshot-hash",
        CONTACT_PUSH_BODY_HASH,
        "--domain",
        "SIMULATION",
        "--json",
    ]
    monkeypatch.setattr("sys.argv", ["rosclaw", *argv])
    capsys.readouterr()
    assert _dispatch(argv) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["release"]["candidate_digest"] == first.new_candidate_hash
    assert report["release"]["promotion_digest"] == promotion.promotion_hash
    assert report["release"]["operation"] == "rollback"
    assert report["evidence"]["evidence_id"] == rolled_back.receipt_hash
    assert report["evidence"]["revision"] == str(rolled_back.runtime_generation)
    assert report["evidence"]["ref"] == f"simforge:champion-release:{rolled_back.receipt_hash}"
    assert report["authorization_granted"] is False
    published_state = state_path.read_bytes()
    history_only = json.loads(published_state)
    history_only["active"].clear()
    state_path.write_text(json.dumps(history_only), encoding="utf-8")
    assert _dispatch(argv) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "RELEASE_NOT_FOUND"
    assert "release" not in report
    assert report["authorization_granted"] is False
    forged_pointer = json.loads(published_state)
    (active_slot,) = forged_pointer["active"]
    forged_pointer["active"][active_slot] = second.new_candidate_hash
    forged_pointer["champions"][second.new_candidate_hash]["status"] = "active"
    state_path.write_text(json.dumps(forged_pointer), encoding="utf-8")
    assert _dispatch(argv) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "RELEASE_UNAVAILABLE"
    assert "release" not in report
    state_path.write_bytes(published_state)
    evidence_path = release_root / "evidence" / (promotion.promotion_hash[7:] + ".json")
    evidence = evidence_path.read_bytes()
    (receipt_path,) = (release_root / "receipts").glob(f"*_{rolled_back.receipt_hash[7:]}.json")
    receipt_bytes = receipt_path.read_bytes()
    for artifact, original, key in (
        (state_path, published_state, "active"),
        (evidence_path, evidence, "proof"),
        (receipt_path, receipt_bytes, "receipt_hash"),
    ):
        artifact.write_bytes(b'{"' + key.encode() + b'":null,' + original.lstrip()[1:])
        try:
            assert _dispatch(argv) == 1
            report = json.loads(capsys.readouterr().out)
            assert report["status"] == "RELEASE_UNAVAILABLE"
            assert "release" not in report
            assert report["authorization_granted"] is False
        finally:
            artifact.write_bytes(original)
    for artifact, original, field in (
        (state_path, published_state, "candidate"),
        (state_path, published_state, "promotion"),
        (evidence_path, evidence, None),
    ):
        altered = json.loads(original)
        payload = altered["champions"][champion.candidate_hash][field] if field else altered
        payload["authorized"] = True
        artifact.write_text(json.dumps(altered), encoding="utf-8")
        try:
            assert _dispatch(argv) == 1
            report = json.loads(capsys.readouterr().out)
            assert report["status"] == "RELEASE_UNAVAILABLE"
            assert "release" not in report
        finally:
            artifact.write_bytes(original)
    evidence_path.write_text("null", encoding="utf-8")
    assert _dispatch(argv) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "RELEASE_UNAVAILABLE"
    assert "release" not in report
    assert report["authorization_granted"] is False
    evidence_path.write_bytes(evidence)
    for malformed_receipt in ("null", "{"):
        receipt_path.write_text(malformed_receipt, encoding="utf-8")
        assert _dispatch(argv) == 1
        report = json.loads(capsys.readouterr().out)
        assert report["status"] == "RELEASE_UNAVAILABLE"
        assert report["authorization_granted"] is False
        assert "release" not in report
    receipt_path.write_bytes(receipt_bytes)
    after = reopened.run_active_episode(**coordinates, scenario=scenario)
    assert after.candidate_hash == first.new_candidate_hash
    assert after.runtime_generation == rolled_back.runtime_generation
    assert after.physics_executed and after.strict_replay
    assert reopened.receipt(episode.receipt_hash) == episode.to_dict()
    assert all(path.read_bytes() == data for path, data in files.items())
    with pytest.raises(PermissionError, match="approval"):
        reopened.activate(
            **promote_regression, approval=sign_b64(reviewer, second_request.signing_payload())
        )

    activation = activate_canary_and_rollback(
        champion=causal.candidate_learned,
        champion_promotion=promotion,
        regression_candidate=regression,
        regression_promotion=regression_promotion,
        registry_root=tmp_path / "registry",
        output_root=tmp_path / "activation",
        source_checkout=_CHECKOUT,
        root_seed=20260723,
    )
    assert regression_promotion.decision is Phase3Decision.SIM_CHAMPION
    assert activation.ordinary_episode.candidate_hash == causal.candidate_learned.candidate_hash
    assert activation.canary.frozen
    assert not activation.canary.passed
    assert activation.rollback_retry.success
    assert activation.final_active_candidate_hash == causal.candidate_learned.candidate_hash
    rehearsal = SimulationChampionRegistry(
        root=tmp_path / "registry",
        source_checkout=_CHECKOUT,
        create=False,
        rehearsal=True,
    )
    assert rehearsal.resolve(**coordinates) == champion
    report = facade.retrieve_active_procedure(rehearsal, **query)
    assert report["status"] == "RELEASE_UNAVAILABLE"
    assert "release" not in report
    assert report["authorization_granted"] is False
    final_proofs = build_contact_push_final_proof_bundle(
        pre_activation=proof_bundle,
        activation=activation,
        output_root=tmp_path / "final-proofs",
        source_checkout=_CHECKOUT,
    )
    final_proofs.require_levels(
        minimum=ModuleEvidenceLevel.DECISION_IMPACT,
        modules=(
            "auto",
            "body",
            "darwin",
            "failure_router",
            "how",
            "know",
            "memory",
            "practice",
            "provider",
            "registry",
            "sandbox",
        ),
    )
    final_proofs.require_levels(
        minimum=ModuleEvidenceLevel.REPLAY_VERIFIED,
        modules=("sandbox", "practice", "darwin", "registry"),
    )


def _stress_candidate():
    parent = ContactPushPolicy.baseline()
    return ContactPushCandidate.static(
        candidate_type=ContactPushCandidateType.PARAMETER,
        policy=replace(parent, policy_type="parameter"),
        parent=parent,
        failure_signature_id="failure",
        task_card_hash="sha256:" + "e" * 64,
        dataset_snapshot_hash="sha256:" + "f" * 64,
        lineage_refs=("test://fixture",),
    )


def _stress_summary(candidate: ContactPushCandidate, *, shard_worlds: int) -> dict:
    """Synthetic observations for the registry contract. No CUDA execution."""
    from rosclaw.simforge.contact_push_stress import (
        SHARD_SCHEMA,
        build_stress_summary,
        stress_groups,
        stress_shard_metrics,
        stress_world,
        warp_solver_profile,
    )

    seed = 20260723
    shards = []
    for index in range(4):
        offset = index * shard_worlds
        groups = stress_groups(
            total=shard_worlds,
            group_size=50,
            seed=seed + index,
            world_offset=offset,
        )
        rows = []
        for group in groups:
            for scenario in group:
                rows.append(
                    stress_world(
                        index=offset + len(rows),
                        scenario=scenario,
                        policy=candidate.policy_for(scenario),
                        cpu_x=scenario.target_distance_m,
                        warp_x=scenario.target_distance_m,
                        peak_n=4.0,
                        contact=True,
                        cpu_steps=900,
                        warp_overflow=0,
                    )
                )
        shards.append(
            {
                "schema_version": SHARD_SCHEMA,
                "backend": "mujoco_warp",
                "backend_version": "synthetic",
                "warp_solver": warp_solver_profile(),
                "warp_version": "synthetic",
                "mujoco_version": "synthetic",
                "candidate_hash": candidate.candidate_hash,
                "dataset_snapshot_hash": candidate.dataset_snapshot_hash,
                "physical_gpu": str(index),
                "visible_devices": str(index),
                "device": "cuda:0",
                "device_uuid": f"GPU-00000000-0000-0000-0000-{index + 1:012x}",
                "seed": seed + index,
                "group_size": 50,
                "groups": len(groups),
                "finite_state": True,
                "world_records": rows,
                **stress_shard_metrics(rows),
            }
        )
    return build_stress_summary(
        candidate=candidate,
        shards=shards,
        seed=seed,
        group_size=50,
        worlds_per_gpu=shard_worlds,
    )


def test_contact_push_stress_requires_pinned_signature(tmp_path: Path) -> None:
    private_key = tmp_path / "stress-private.pem"
    public_key = tmp_path / "stress-public.pem"
    create_simforge_signing_key_pair(
        private_key_path=private_key,
        public_key_path=public_key,
        source_checkout=_CHECKOUT,
    )
    summary = _stress_summary(_stress_candidate(), shard_worlds=5)
    candidate_hash = summary["candidate_hash"]
    summary["attestation"] = sign_contact_push_stress(
        summary,
        private_key_path=private_key,
    )
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    verified = ContactPushStressAttestation.load(
        summary_path=summary_path,
        expected_candidate_hash=candidate_hash,
        expected_public_key_path=public_key,
        minimum_worlds=20,
    )
    assert verified.gate_evidence.candidate_hash == candidate_hash
    assert verified.gate_evidence.worlds == 20

    summary["worlds"] = 21
    tampered_path = tmp_path / "tampered-summary.json"
    tampered_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="signature verification failed"):
        ContactPushStressAttestation.load(
            summary_path=tampered_path,
            expected_candidate_hash=candidate_hash,
            expected_public_key_path=public_key,
            minimum_worlds=20,
        )


def test_private_scenario_rejects_invalid_identity() -> None:
    scenario = generate_contact_push_scenarios(
        ledger=SeedLedger(task_id=CONTACT_PUSH_TASK_ID),
        partition=Partition.HOLDOUT,
        count=1,
        root_seed=91,
    )[0]
    raw = scenario.to_private_dict()
    assert ContactPushScenario.from_private_dict(raw) == scenario
    for change in (
        {"seed": True},
        {"seed": 2.5},
        {"object_mass_kg": 0.9},
        {"scenario_commitment": None},
        {"initial_offset_y_m": False},
    ):
        with pytest.raises(ValueError):
            ContactPushScenario.from_private_dict({**raw, **change})
    for identifier in ("..", "../outside", "/absolute", "a\\b"):
        with pytest.raises(ValueError):
            replace(scenario, scenario_id=identifier)


@pytest.mark.parametrize(
    "mutation",
    ["none", "score", "swap", "trace", "receipt", "missing", "false_success", "stationary"],
)
def test_contact_push_binds_paired_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    scenarios = generate_contact_push_scenarios(
        ledger=SeedLedger(task_id=CONTACT_PUSH_TASK_ID, secret=b"x" * 32),
        partition=Partition.VALIDATION,
        count=2,
        root_seed=91,
    )
    policy = ContactPushPolicy.baseline()
    candidate = ContactPushCandidate(
        candidate_id="candidate_pair_contract",
        candidate_type=ContactPushCandidateType.PARAMETER,
        parent_policy_hash=policy.policy_hash,
        failure_signature_id="failure_pair_contract",
        task_card_hash=ContactPushTaskKnowledge.default().card_hash,
        dataset_snapshot_hash="sha256:" + "a" * 64,
        static_policy=replace(policy, policy_type="parameter"),
        learned_policy=None,
        lineage_refs=("dataset://contact_push",),
        human_involvement=HumanInvolvement(),
    )
    original = ContactPushPhysics.run_and_record
    recorded = []

    def record(self, **kwargs):
        evidence = original(self, **kwargs)
        recorded.append(evidence)
        if len(recorded) == 2:
            if mutation == "score":
                return replace(
                    evidence, result=replace(evidence.result, success=not evidence.result.success)
                )
            if mutation in {"false_success", "stationary"}:
                # Rewrite both documents and all dependent hashes. Integrity alone
                # cannot establish that the requested policy produced these states.
                result = evidence.result
                if mutation == "false_success":
                    assert not result.success
                    result = replace(result, status=ContactPushStatus.SUCCESS, success=True)
                else:
                    assert any(state.object_x_m != 0 for state in result.trace)
                    result = replace(
                        result,
                        trace=tuple(
                            replace(state, object_x_m=0.0, object_velocity_mps=0.0)
                            for state in result.trace
                        ),
                    )

                def overwrite(name, doc):
                    data = json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False).encode()
                    (evidence.artifact_root / name).write_bytes(data)
                    return "sha256:" + hashlib.sha256(data).hexdigest()

                states = self._states(evidence.episode_id, result)
                state_hash = overwrite("trajectory_states.json", states)
                receipt = self._receipt(
                    evidence.scenario,
                    evidence.policy,
                    evidence.practice_id,
                    result,
                    evidence.request_hash,
                    state_hash,
                    result,
                )
                return replace(
                    evidence,
                    result=result,
                    state_hash=state_hash,
                    receipt_hash=overwrite("simulation_receipt.json", receipt),
                )
            if mutation == "swap":
                return recorded[0]
            if mutation == "missing":
                (evidence.artifact_root / "trajectory_request.json").unlink()
            if mutation in {"trace", "receipt"}:
                trace = mutation == "trace"
                path = evidence.artifact_root / (
                    "trajectory_states.json" if trace else "simulation_receipt.json"
                )
                data = json.loads(path.read_text())
                if trace:
                    data["states"].clear()
                else:
                    data["practice_id"] = "other"
                path.write_text(json.dumps(data, sort_keys=True, indent=2))
                digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
                return replace(evidence, **{"state_hash" if trace else "receipt_hash": digest})
        return evidence

    monkeypatch.setattr(ContactPushPhysics, "run_and_record", record)

    def evaluate(cases):
        return evaluate_contact_push_candidate(
            scenarios=cases,
            candidate=candidate,
            partition=Partition.VALIDATION,
            artifact_root=tmp_path,
            source_checkout=_CHECKOUT,
            bootstrap_seed=3,
        )

    bundle, pairs = evaluate(scenarios)
    assert len(pairs) == bundle.paired_episodes == 2
    valid = mutation == "none"
    assert bundle.attestation.artifact_hashes_valid is valid
    assert bundle.attestation.independently_verified is valid
    assert bundle.aggregate_dict()["complete"] is valid
    assert _evaluation_bundle_verified(bundle, EvidenceVerificationSource.PHYSICS_RECEIPTS) is valid
    with pytest.raises(ValueError, match="duplicate"):
        evaluate((scenarios[0], replace(scenarios[1], seed=scenarios[0].seed)))
    assert len(recorded) == 4

    if mutation == "false_success":
        recorded.clear()
        holdout = generate_contact_push_scenarios(
            ledger=SeedLedger(task_id=CONTACT_PUSH_TASK_ID, secret=b"y" * 32),
            partition=Partition.HOLDOUT,
            count=1,
            root_seed=91,
        )
        private = {
            "schema_version": "rosclaw.contact_push_private_holdout.v1",
            "task_id": CONTACT_PUSH_TASK_ID,
            "dataset_snapshot_hash": candidate.dataset_snapshot_hash,
            "scenarios": [case.to_private_dict() for case in holdout],
            "artifact_root": str(tmp_path),
            "source_checkout": str(_CHECKOUT),
            "bootstrap_seed": 3,
        }
        with pytest.raises(ValueError, match="incomplete ContactPush"):
            _score_contact(private, candidate.to_dict(), candidate.candidate_hash)
        assert len(recorded) == 2


@pytest.mark.parametrize("flag", ["complete", "independently_verified", "strict_replay"])
@pytest.mark.parametrize("value", ["false", 1, [], None])
def test_dataset_does_not_coerce_evidence_flags(tmp_path: Path, flag, value):
    from rosclaw.simforge import dataset_snapshot as ds

    row = _record(1)
    payload = row.to_private_dict()
    payload[flag] = value
    with pytest.raises(ValueError):
        ds._record_from_dict(payload)
    with pytest.raises(ValueError):
        replace(row, **{flag: value})


@pytest.mark.parametrize(
    "field", ["episode_id", "features", "policy", "labels", "artifact_hashes", "extra", "missing"]
)
def test_invalid_dataset_record_shape_is_rejected(field):
    from rosclaw.simforge import dataset_snapshot as ds

    payload = _record(1).to_private_dict()
    if field == "episode_id":
        payload[field] = 42
    elif field == "features":
        payload[field]["object_mass_kg"] = True
    elif field == "policy":
        payload[field]["contact_duration_sec"] = []
    elif field == "labels":
        payload[field]["robustness"] = float("inf")
    elif field == "artifact_hashes":
        payload[field] = {"sha256:" + "1" * 64: "wrong-shape"}
    elif field == "extra":
        payload["other_evidence"] = "unsigned"
    else:
        del payload["episode_id"]
    with pytest.raises(ValueError):
        ds._record_from_dict(payload)


def _snapshot(tmp_path, records=None):
    return PracticeDatasetBuilder(
        source_checkout=_CHECKOUT, split_secret=b"dataset-boundary-split-secret"
    ).build(
        records=records or tuple(_record(i) for i in range(20)),
        output_dir=tmp_path / "dataset",
        dataset_id="dataset_contact_push_binding",
        label_provenance={"task_success": "independent_task_verifier"},
    )


def test_shared_seed_under_another_scenario_cannot_cross_partitions(tmp_path):
    records = tuple(
        replace(_record(i), seed_commitment=_record(0).seed_commitment) for i in range(20)
    )
    with pytest.raises((RuntimeError, ValueError), match="leakage"):
        _snapshot(tmp_path, records)


def test_snapshot_cannot_hide_a_duplicate_partition(tmp_path):
    snapshot, _files = _snapshot(tmp_path)
    with pytest.raises(ValueError):
        replace(snapshot, partitions=(*snapshot.partitions, snapshot.partitions[0]))


@pytest.mark.parametrize("field", ["development", "validation", "private_holdout"])
def test_dataset_does_not_load_changed_bytes(tmp_path, field):
    snapshot, files = _snapshot(tmp_path)
    path = getattr(files, field)
    before = path.read_bytes()
    assert b"SUCCESS" in before
    path.write_bytes(before.replace(b"SUCCESS", b"UNKNOWN", 1))
    with pytest.raises(ValueError, match="digest"):
        if field == "private_holdout":
            load_private_holdout(path, snapshot=snapshot)
        else:
            load_public_partition(path, snapshot=snapshot, partition=Partition(field))


@pytest.mark.parametrize("mutation", ["alias", "hardlink", "exposed"])
def test_dataset_private_inputs_have_one_owner_and_one_path(tmp_path, mutation):
    snapshot, files = _snapshot(tmp_path)
    path = files.private_holdout
    alias = tmp_path / "alias"
    if mutation == "exposed":
        path.chmod(0o644)
    elif mutation == "alias":
        alias.symlink_to(path)
        path = alias
    else:
        alias.hardlink_to(path)
    with pytest.raises((PermissionError, ValueError, OSError)):
        load_private_holdout(path, snapshot=snapshot)


def test_trainer_checks_submitted_rows_against_their_snapshot(tmp_path):
    snapshot, files = _snapshot(tmp_path)
    dev = load_public_partition(
        files.development, snapshot=snapshot, partition=Partition.DEVELOPMENT
    )
    val = load_public_partition(files.validation, snapshot=snapshot, partition=Partition.VALIDATION)
    trainer = ContextualPolicyTrainer()
    model = trainer.train(development=dev, validation=val, dataset_snapshot=snapshot)
    assert model.dataset_snapshot_hash == snapshot.snapshot_hash
    altered = replace(dev[0], episode_id="new_episode_id")
    for development, validation in [((altered, *dev[1:]), val), (val, dev), (dev, val[:-1])]:
        with pytest.raises(ValueError):
            trainer.train(development=development, validation=validation, dataset_snapshot=snapshot)


def _commitment(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return "sha256:" + hashlib.sha256(raw).hexdigest()


@pytest.fixture
def release_parts():
    # Public aggregates and pre-activation proofs from the 24/200/200 CPU arena
    # at eec732f3. No hidden inputs or keys. Simulate the post-signature boundary
    # here. The full arena test separately exercises the actual signer.
    capture = json.loads(
        (_CHECKOUT / "tests/fixtures/simforge/contact-push-pre-activation.json").read_bytes()
    )
    subject = ContactPushCandidate.from_dict(capture["candidate"])
    candidate, dataset = subject.candidate_hash, subject.dataset_snapshot_hash
    from rosclaw.simforge.evaluation import (
        EvaluationBundle,
        EvidenceVerificationSource,
        _attest_evaluation_bundle,
    )
    from rosclaw.simforge.phase3_gate import (
        _CAUSAL_GATES,
        _STATISTICAL_GATES,
        ContactPushPromotionRecord,
        Phase3Check,
    )
    from rosclaw.simforge.promotion_v3 import GateCheck

    proof = ProofBundle.from_dict(capture["proof"])
    validation = EvaluationBundle.from_aggregate(capture["evaluation"])
    holdout = _attest_evaluation_bundle(
        EvaluationBundle.from_aggregate(capture["holdout"]),
        EvidenceVerificationSource.SIGNED_HOLDOUT,
    )
    record = ContactPushPromotionRecord(
        candidate_hash=candidate,
        body_snapshot_hash=CONTACT_PUSH_BODY_HASH,
        dataset_snapshot_hash=dataset,
        validation_bundle_hash=_commitment(validation.aggregate_dict()),
        holdout_bundle_hash=_commitment(holdout.aggregate_dict()),
        proof_bundle_hash=proof.bundle_hash,
        stress_candidate_hash=candidate,
        stress_attestation_hash="sha256:" + hashlib.sha256(b"stress").hexdigest(),
        statistical_gate=tuple(GateCheck(g, True, False, "ok") for g in _STATISTICAL_GATES),
        causal_gate=tuple(Phase3Check(g, True, False, "ok") for g in _CAUSAL_GATES),
        decision=Phase3Decision.SIM_CHAMPION,
    )
    return record, subject, holdout, validation.aggregate_dict(), proof.to_dict()


def test_release_checks_support_full_evidence(release_parts):
    record, subject, holdout, validation, proof = release_parts
    record.require_complete_release_evidence(holdout)
    record.require_release_attachments(
        candidate=subject, holdout=holdout, validation=validation, proof=proof, stress=b"stress"
    )


@pytest.mark.parametrize(
    "issue",
    [
        "thin",
        "samples",
        "attestation",
        "shards",
        "dataset",
        "card",
        "human",
        "missing_field",
        "unsafe",
        "false_block",
        "collision",
        "cvar",
        "p05",
        "regression",
        "extra",
        "ci",
    ],
)
def test_release_rechecks_validation_under_recomputed_commitment(release_parts, issue):
    record, subject, holdout, validation, proof = release_parts
    metrics = validation["aggregate_metrics"]
    if issue == "thin":
        validation = {
            k: validation[k] for k in ("task_id", "candidate_hash", "partition", "complete")
        }
    elif issue == "samples":
        validation["paired_episodes"] = 199
    elif issue == "attestation":
        validation["attestation"]["strict_replay"] = "false"
    elif issue == "shards":
        validation["attestation"]["shards_complete"] = False
    elif issue in {"dataset", "card"}:
        validation["evidence_refs"][int(issue == "card")] = _commitment("unrelated")
    elif issue == "human":
        validation["human_involvement"]["failure_selected_by_human"] = True
    elif issue == "missing_field":
        del validation["human_involvement"]["patch_edited_by_human"]
    elif issue == "regression":
        metrics.update(
            baseline_success_rate=1.0, candidate_success_rate=0.0, success_delta_ci95=[-1.0, -1.0]
        )
    elif issue == "extra":
        validation["extra"] = 1
    elif issue == "ci":
        metrics["success_delta_ci95"] = [0.0, 0.0]
    else:
        name, count = {
            "unsafe": ("unsafe_allow_rate", 0.005),
            "collision": ("collision_rate", 0.005),
            "false_block": ("false_block_rate", 0.025),
            "p05": ("p05_robustness", metrics["baseline_p05_robustness"] - 0.05),
            "cvar": ("cvar05_robustness", metrics["baseline_cvar05_robustness"] - 0.05),
        }[issue]
        metrics["candidate_" + name] = count
    forged = replace(record, validation_bundle_hash=_commitment(validation))
    with pytest.raises(PermissionError):
        forged.require_release_attachments(
            candidate=subject, holdout=holdout, validation=validation, proof=proof, stress=b"stress"
        )


@pytest.mark.parametrize(
    "issue",
    [
        "thin",
        "missing",
        "level",
        "replay",
        "seed",
        "decision",
        "metric",
        "aliased",
        "empty_effect",
        "fault",
        "claimed_improvement",
        "claimed_change",
        "unknown_schema",
    ],
)
def test_release_derives_proof_levels_under_recomputed_commitment(release_parts, issue):
    record, subject, holdout, validation, proof = release_parts
    modules = proof["proofs"]
    module = next(item for item in modules if item["module"] == "practice")
    cf = module["counterfactual"]
    if issue == "thin":
        proof = {k: proof[k] for k in ("task_id", "candidate_hash", "body_snapshot_hash")}
    elif issue == "missing":
        modules.remove(module)
    elif issue == "level":
        module.update(replay_verified=False, replay_ref=None, level="E4")
    elif issue == "replay":
        module["replay_verified"] = "false"
    elif issue == "seed":
        cf["same_seed"] = "false"
    elif issue == "decision":
        cf["decision_changed"] = False
    elif issue == "metric":
        cf["metrics"][0]["treatment"] = True
    elif issue == "aliased":
        cf["control_ref"] = cf["treatment_ref"]
    elif issue == "empty_effect":
        module["decision_impact"]["effects"] = [""]
    elif issue == "fault":
        module["fault_injection"][0]["passed"] = "false"
    elif issue == "claimed_improvement":
        cf["metrics"][0]["improvement"] = 10
    elif issue == "claimed_change":
        module["decision_impact"]["changed"] = False
    else:
        module["schema_version"] = "rosclaw.module_proof.v0"
    proof.pop("bundle_hash", None)
    proof["bundle_hash"] = _commitment(proof)
    forged = replace(record, proof_bundle_hash=proof["bundle_hash"])
    with pytest.raises(PermissionError):
        forged.require_release_attachments(
            candidate=subject, holdout=holdout, validation=validation, proof=proof, stress=b"stress"
        )


@pytest.mark.parametrize(
    "issue",
    [
        "samples",
        "partition",
        "human",
        "cvar",
        "false_block",
        "regression",
        "unsigned",
    ],
)
def test_release_rechecks_holdout_under_recomputed_commitment(release_parts, issue):
    from rosclaw.simforge.evaluation import EvidenceVerificationSource, _attest_evaluation_bundle

    record, _, holdout, _, _ = release_parts
    metrics = holdout.metrics
    if issue == "samples":
        holdout = replace(holdout, paired_episodes=199)
    elif issue == "partition":
        holdout = replace(holdout, partition=Partition.VALIDATION)
    elif issue == "human":
        holdout = replace(holdout, human_involvement=HumanInvolvement(patch_edited_by_human=True))
    elif issue == "cvar":
        holdout = replace(holdout, metrics=replace(metrics, candidate_cvar05_robustness=metrics.baseline_cvar05_robustness - 0.1))
    elif issue == "false_block":
        holdout = replace(holdout, metrics=replace(metrics, candidate_false_block_rate=0.3))
    elif issue == "regression":
        holdout = replace(
            holdout,
            metrics=replace(
                metrics,
                baseline_success_rate=1.0,
                candidate_success_rate=0.0,
                success_delta_ci95=(-1.0, -1.0),
            ),
        )
    if issue == "unsigned":
        holdout = replace(holdout, _verification_seal=None)
    else:
        holdout = _attest_evaluation_bundle(holdout, EvidenceVerificationSource.SIGNED_HOLDOUT)
    forged = replace(record, holdout_bundle_hash=_commitment(holdout.aggregate_dict()))
    with pytest.raises(PermissionError):
        forged.require_complete_release_evidence(holdout)


@pytest.mark.parametrize(
    ("where", "field", "bad"),
    [
        ("summary", "worlds", 20.75),
        ("summary", "unique_scenarios", "20"),
        ("summary", "critical_backend_disagreements", 0.9),
        ("summary", "cpu_force_violations", False),
        ("summary", "minimum_exact_label_agreement_rate", 0.4),
        ("summary", "minimum_exact_label_agreement_rate", True),
        ("summary", "successful_gpus", "0123"),
        ("summary", "requested_gpus", [0, 1, 2, 3]),
        ("shard", "critical_backend_disagreements", False),
        ("shard", "cpu_force_violations", False),
        ("shard", "world_steps", 6250.0),
        ("shard", "world_set_commitment", "sha256:" + "b" * 64),
        ("shard", "exact_label_agreement_rate", 0.2),
        ("shard", "world_records", []),
        ("shard", "device_uuid", "GPU-00000000-0000-0000-0000-000000000002"),
        ("shard", "device_uuid", "GPU-00000000-0000-0000-0000-000000000000"),
    ],
)
def test_stress_rejects_inconsistent_signed_claims(tmp_path, where, field, bad) -> None:
    private, public = tmp_path / "private", tmp_path / "public"
    create_simforge_signing_key_pair(
        private_key_path=private, public_key_path=public, source_checkout=_CHECKOUT
    )
    summary = _stress_summary(_stress_candidate(), shard_worlds=5)
    target = summary if where == "summary" else summary["shards"][0]
    target[field] = bad
    summary["attestation"] = sign_contact_push_stress(summary, private_key_path=private)
    with pytest.raises(ValueError):
        ContactPushStressAttestation.from_bytes(
            json.dumps(summary).encode(),
            expected_candidate_hash=summary["candidate_hash"],
            expected_public_key_path=public,
            minimum_worlds=20,
        )


@pytest.mark.parametrize(
    "issue",
    [
        "duplicate",
        "wrong_policy",
        "wrong_world",
        "wrong_plan",
        "swapped_shards",
        "cpu_label",
        "warp_label",
        "peak",
        "aggregate_peak",
        "overflow",
        "missing_overflow",
        "wrong_solver",
        "bad_overflow",
        "extreme_delta",
        "cpu_steps",
        "rate",
        "missing_observation",
        "wrong_snapshot",
        "v1",
        "backend_drift",
        "candidate_drift",
        "duplicate_key",
        "synthetic_nonfinite",
    ],
)
def test_stress_recomputes_resealed_observations(tmp_path, issue) -> None:
    from rosclaw.simforge.contact_push_stress import stress_shard_metrics

    private, public = tmp_path / "private", tmp_path / "public"
    create_simforge_signing_key_pair(
        private_key_path=private, public_key_path=public, source_checkout=_CHECKOUT
    )
    summary = _stress_summary(_stress_candidate(), shard_worlds=4)
    shard = summary["shards"][2]
    rows = shard["world_records"]
    row = rows[1]
    if issue == "duplicate":
        row["scenario_commitment"] = summary["shards"][0]["world_records"][0]["scenario_commitment"]
    elif issue == "wrong_policy":
        row["policy_hash"] = "sha256:" + "a" * 64
    elif issue == "wrong_world":
        row["world_index"] = 0
    elif issue == "wrong_plan":
        summary["seed"] += 42
        for item in summary["shards"]:
            item["seed"] += 42
    elif issue == "swapped_shards":
        summary["shards"][1:3] = reversed(summary["shards"][1:3])
    elif issue == "cpu_label":
        row["cpu_final_x_m"] = 0.01
    elif issue == "warp_label":
        row["warp_final_x_m"] = 0.01
    elif issue in ("peak", "aggregate_peak"):
        row["cpu_peak_contact_force_n"] = 30.001
        if issue == "aggregate_peak":
            row.update(
                cpu_status="FORCE_LIMIT_EXCEEDED",
                cpu_force_violation=True,
                exact_label_agreement=False,
                critical_disagreement=True,
            )
    elif issue == "extreme_delta":
        row.update(
            warp_final_x_m=row["cpu_final_x_m"] + 0.036,
            warp_status="OBJECT_OVERSHOT",
            absolute_position_delta_m=0.036,
            exact_label_agreement=False,
        )
    elif issue == "overflow":
        row["warp_overflow"] = 1024
    elif issue == "bad_overflow":
        row["warp_overflow"] = False
    elif issue == "missing_overflow":
        row.pop("warp_overflow", None)
    elif issue == "wrong_solver":
        shard["warp_solver"] = "unspecified"
    elif issue == "cpu_steps":
        row["cpu_steps"] = 1251
    elif issue == "rate":
        row["exact_label_agreement"] = False
    elif issue == "missing_observation":
        del row["cpu_contact_observed"]
    elif issue == "wrong_snapshot":
        shard["dataset_snapshot_hash"] = "sha256:" + "d" * 64
    elif issue == "v1":
        summary["schema_version"] = "rosclaw.contact_push_mjwarp_four_gpu.v1"
    elif issue == "backend_drift":
        shard["backend_version"] = "other"
    elif issue == "candidate_drift":
        summary["candidate"]["constraints"]["hardware_authority"] = True
    elif issue == "synthetic_nonfinite":
        row["cpu_peak_contact_force_n"] = "NaN"
    if issue != "missing_overflow":
        shard.update(stress_shard_metrics(rows))
    else:
        from rosclaw.simforge.contact_push_stress import canonical_contact_push_stress
        shard["world_set_commitment"] = "sha256:" + hashlib.sha256(
            canonical_contact_push_stress({"worlds": rows})
        ).hexdigest()
    summary["minimum_exact_label_agreement_rate"] = shard["exact_label_agreement_rate"]
    summary["attestation"] = sign_contact_push_stress(summary, private_key_path=private)
    raw = json.dumps(summary)
    if issue == "duplicate_key":
        raw = '{"worlds":1000,' + raw[1:]
    with pytest.raises(ValueError):
        ContactPushStressAttestation.from_bytes(
            raw.encode(),
            expected_candidate_hash=summary["candidate_hash"],
            expected_public_key_path=public,
            minimum_worlds=16,
        )


@pytest.mark.parametrize("invalid", [False, True])
def test_stress_launcher_signs_only_reconstructed_results(tmp_path, monkeypatch, invalid) -> None:
    from scripts.simforge import run_contact_push_four_gpu as launcher

    # Exercise the launcher in a synthetic checkout. No real process or device.
    checkout = tmp_path / "checkout"
    runner = checkout / "scripts/simforge/run_contact_push_four_gpu.py"
    worker = runner.with_name("contact_push_mjwarp_worker.py")
    python = checkout / ".venv-mjwarp/bin/python"
    for item in (worker, python):
        item.parent.mkdir(parents=True)
        item.touch()
    private, public = tmp_path / "private", tmp_path / "public"
    create_simforge_signing_key_pair(
        private_key_path=private, public_key_path=public, source_checkout=_CHECKOUT
    )
    candidate = _stress_candidate()
    summary = _stress_summary(candidate, shard_worlds=4)
    if invalid:
        summary["shards"][0]["world_records"][0]["cpu_peak_contact_force_n"] = 34.0
    artifact = tmp_path / "candidate.json"
    artifact.write_text(json.dumps(candidate.to_dict()))
    output = tmp_path / "result"

    class Shard:
        def __init__(self, args, *, env, **kwargs):
            gpu = env["ROSCLAW_PHYSICAL_GPU"]
            assert env["CUDA_VISIBLE_DEVICES"] == gpu
            assert args[0] == str(python) and args[1] == str(worker)
            assert int(args[args.index("--world-offset") + 1]) == 4 * int(gpu)
            assert int(args[args.index("--seed") + 1]) == 20260723 + int(gpu)
            assert str(private) not in args
            path = Path(args[args.index("--output") + 1])
            path.write_text(json.dumps(summary["shards"][int(gpu)]))

        def wait(self, timeout):
            return 0

    monkeypatch.setattr(launcher, "__file__", str(runner))
    monkeypatch.setattr(launcher.subprocess, "Popen", Shard)
    monkeypatch.setattr(
        "sys.argv",
        [
            str(runner),
            "--candidate",
            str(artifact),
            "--output-dir",
            str(output),
            "--signing-key",
            str(private),
            "--worlds-per-gpu",
            "4",
            "--group-size",
            "50",
        ],
    )
    assert launcher.main() == (2 if invalid else 0)
    path = output / "summary.json"
    actual = json.loads(path.read_bytes())
    if invalid:
        assert not actual["complete"] and actual["failures"] and "attestation" not in actual
    else:
        assert actual["shards"] == summary["shards"]
        attested = ContactPushStressAttestation.load(
            summary_path=path,
            expected_candidate_hash=candidate.candidate_hash,
            expected_public_key_path=public,
            minimum_worlds=16,
        )
        assert attested.worlds == 16
        with pytest.raises(ValueError, match="incomplete"):
            ContactPushStressAttestation.load(
                summary_path=path,
                expected_candidate_hash=candidate.candidate_hash,
                expected_public_key_path=public,
            )


@pytest.mark.parametrize(
    ("module", "attribute", "replacement"),
    [
        ("darwin", "input_refs", ["evaluation://foreign", "holdout://foreign"]),
        ("darwin", "replay_ref", "holdout://other"),
        ("practice", "output_refs", ["dataset://other"]),
        ("memory", "input_refs", ["failure://other", "dataset://other"]),
        ("know", "output_refs", ["taskcard://other"]),
        ("how", "input_refs", ["failure://other", "memory://other"]),
        ("body", "output_refs", ["body://other"]),
        ("provider", "input_refs", ["candidate://other"]),
        ("sandbox", "replay_ref", "sandbox://other"),
        ("failure_router", "input_refs", ["failure://other"]),
        ("auto", "output_refs", ["candidate://other"]),
        ("auto", "metric", 0.75),
        ("know", "metric", 3.0),
        ("memory", "metric", 4.0),
        ("how", "metric", 1.0),
    ],
)
def test_release_rejects_mixed_causal_evidence_even_if_resealed(
    release_parts, module, attribute, replacement
):
    record, subject, holdout, validation, proof = release_parts
    part = next(item for item in proof["proofs"] if item["module"] == module)
    if attribute == "metric":
        run = part["counterfactual"]
        m = run["metrics"][0]
        m["treatment"] = replacement
        m["improvement"] = (m["control"] - replacement) * (1 if m["lower_is_better"] else -1)
        run["outcome_changed"] = replacement != m["control"]
    else:
        part[attribute] = replacement
    proof.pop("bundle_hash")
    proof["bundle_hash"] = _commitment(proof)
    assert ProofBundle.from_dict(proof).bundle_hash == proof["bundle_hash"]
    forged = replace(record, proof_bundle_hash=proof["bundle_hash"])
    with pytest.raises(PermissionError):
        forged.require_release_attachments(
            candidate=subject, holdout=holdout, validation=validation, proof=proof, stress=b"stress"
        )


@pytest.mark.parametrize(
    "case",
    [
        "probe-swapped",
        "fault-missing",
        "failed-probe",
        "probe-evidence",
        "reversed-effect",
        "replay-flag",
        "duplicate-run",
        "metric-name",
        "metric-direction",
        "promoted-control",
        "missing-training",
        "causal-pair",
        "dataset-lineage",
        "different-task",
        "reuse-holdout",
    ],
)
def test_release_rejects_contradictory_interventions(release_parts, case):
    record, subject, holdout, validation, proof = release_parts
    modules = {p["module"]: p for p in proof["proofs"]}
    memory = modules["memory"]
    if case == "probe-swapped":
        memory["fault_injection"][0]["name"] = "another"
    elif case == "fault-missing":
        memory["fault_injection"].pop()
    elif case == "failed-probe":
        memory["fault_injection"][0]["passed"] = False
        memory["level"] = "E3"
    elif case == "probe-evidence":
        modules["practice"]["fault_injection"][0]["evidence_ref"] = "dataset://other"
    elif case == "reversed-effect":
        modules["auto"]["decision_impact"]["effects"] = ["validation_regression"]
    elif case == "replay-flag":
        modules["provider"].update(level="E4", replay_verified=False)
    elif case == "duplicate-run":
        memory["counterfactual"]["control_run_id"] = modules["practice"]["counterfactual"][
            "control_run_id"
        ]
    elif case == "metric-name":
        memory["counterfactual"]["metrics"][0]["name"] = "latency"
    elif case == "metric-direction":
        metric = memory["counterfactual"]["metrics"][0]
        metric["lower_is_better"] = False
        metric["improvement"] = -metric["improvement"]
    elif case == "promoted-control":
        modules["sandbox"]["input_refs"] = modules["auto"]["output_refs"]
    elif case == "missing-training":
        modules["practice"]["input_refs"] = []
    elif case == "causal-pair":
        modules["how"]["counterfactual"]["treatment_ref"] = "receipt://" + "a" * 64
    elif case == "dataset-lineage":
        subject = replace(subject, lineage_refs=tuple(reversed(subject.lineage_refs)))
    elif case == "different-task":
        subject = replace(subject, task_card_hash=_commitment("different"))
    elif case == "reuse-holdout":
        validation["pair_set_commitment"] = holdout.pair_set_commitment
        modules["darwin"]["input_refs"][0] = "evaluation://" + holdout.pair_set_commitment[7:]
    proof.pop("bundle_hash")
    proof["bundle_hash"] = _commitment(proof)
    assert ProofBundle.from_dict(proof).bundle_hash == proof["bundle_hash"]
    forged = replace(
        record,
        proof_bundle_hash=proof["bundle_hash"],
        validation_bundle_hash=_commitment(validation),
    )
    with pytest.raises(PermissionError):
        forged.require_release_attachments(
            candidate=subject, holdout=holdout, validation=validation, proof=proof, stress=b"stress"
        )


def test_release_noninferiority_does_not_imply_an_improvement(release_parts):
    record, subject, holdout, validation, proof = release_parts
    run = next(x for x in proof["proofs"] if x["module"] == "auto")
    run["counterfactual"]["outcome_changed"] = False
    run["counterfactual"]["metrics"][0].update(treatment=0.0, improvement=-0.0)
    validation["aggregate_metrics"].update(
        candidate_success_rate=0.0, success_mcnemar_pvalue=1.0, success_delta_ci95=[0.0, 0.0]
    )

    def check():
        proof.pop("bundle_hash")
        proof["bundle_hash"] = _commitment(proof)
        assert ProofBundle.from_dict(proof).bundle_hash == proof["bundle_hash"]
        forged = replace(
            record,
            proof_bundle_hash=proof["bundle_hash"],
            validation_bundle_hash=_commitment(validation),
        )
        forged.require_release_attachments(
            candidate=subject, holdout=holdout, validation=validation, proof=proof, stress=b"stress"
        )

    with pytest.raises(PermissionError):
        check()
    run["decision_impact"]["effects"][1] = "noninferior_validation_success"
    check()


@pytest.mark.parametrize("admit", [2, 3])
def test_know_ablation_counts_actual_invalid_rejections(monkeypatch, admit):
    from rosclaw.simforge.contact_push_flywheel import run_know_ablation

    def misclassify(self, proposals):
        # Reject a valid proposal and allow one known-bad one. The overall
        # number of rejections is unchanged.
        return (proposals[0], proposals[admit]), tuple(
            {"proposal": proposals[i], "reason": "fixture"} for i in (1, 5 - admit)
        )

    monkeypatch.setattr(ContactPushTaskKnowledge, "filter_proposals", misclassify)
    result = run_know_ablation(ContactPushTaskKnowledge.default())
    assert result.invalid_candidates_reduced == 1
    assert result.safety_override_admitted == (admit == 3)


@pytest.mark.parametrize("case", ["uncommitted", "schema", "extra"])
def test_release_requires_canonical_promotion(release_parts, case):
    record = release_parts[0]
    value = record.to_dict()
    assert type(record).from_dict(value) == record
    if case == "uncommitted":
        del value["promotion_hash"]
    elif case == "schema":
        del value["schema_version"]
    else:
        value["authorized"] = True
    with pytest.raises(ValueError):
        type(record).from_dict(value)


@pytest.mark.parametrize("invalid", ['{"a":0,"a":1}', '{"number":1e500}', '{"number":NaN}'])
def test_release_cli_refuses_ambiguous_fields(tmp_path, invalid):
    from rosclaw.simforge.cli import _read_json

    path = tmp_path / "release.json"
    path.write_text(invalid, encoding="utf-8")
    with pytest.raises(SystemExit, match="invalid SimForge JSON"):
        _read_json(path)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("schema_version", "rosclaw.contact_push_contextual_policy.v9"),
        ("training_rows", "33"),
        ("velocity_calibration", True),
        ("force_limit_n", 1000),
    ],
)
def test_learned_contact_candidate_requires_exact_model_contract(field, bad):
    value = json.loads(
        (_CHECKOUT / "tests/fixtures/simforge/contact-push-pre-activation.json").read_bytes()
    )["candidate"]
    ContactPushCandidate.from_dict(value)
    value["learned_policy"][field] = bad
    with pytest.raises(ValueError):
        ContactPushCandidate.from_dict(value)
