"""Build a local PowerContext Experience draft from an exact simulation release."""

from __future__ import annotations

import json
from typing import Any

from rosclaw.simforge.champion_registry import PublishedSimulationRelease
from rosclaw.simforge.holdout import SignedHoldoutResult
from rosclaw.simforge.phase3_gate import ContactPushPromotionRecord
from rosclaw.simforge.tasks.contact_push_v3 import CONTACT_PUSH_BODY_ID, CONTACT_PUSH_TASK_ID


def build_release_lesson(
    *,
    release: PublishedSimulationRelease | None,
    promotion: ContactPushPromotionRecord,
    holdout: SignedHoldoutResult,
    holdout_public_key: str,
    pc_scope: str,
) -> dict[str, Any]:
    """Draft a lesson backed by public holdout aggregates and the published pointer."""
    if not pc_scope.strip() or pc_scope != pc_scope.strip() or len(pc_scope) > 256:
        raise ValueError(
            "the PowerContext scope must be a nonblank identifier of up to 256 characters"
        )
    if release is None:
        raise ValueError("no active signed ContactPush release")
    if promotion.promotion_hash != release.promotion_digest:
        raise ValueError("promotion does not match the active ContactPush release")
    if holdout.environment_hash != release.environment_digest:
        raise ValueError("holdout does not match the active release environment")
    bundle = holdout.to_evaluation_bundle(expected_public_key=holdout_public_key)
    promotion.require_complete_release_evidence(bundle)

    metrics = bundle.metrics
    lower, upper = metrics.success_delta_ci95
    source_id = f"rosclaw.contact-push.release:{release.receipt_hash}"
    evidence = {
        "evidence_domain": "SIMULATION",
        "skill_id": CONTACT_PUSH_TASK_ID,
        "body_id": CONTACT_PUSH_BODY_ID,
        "body_snapshot_hash": promotion.body_snapshot_hash,
        "environment_digest": release.environment_digest,
        "candidate_digest": release.candidate_digest,
        "dataset_snapshot_digest": release.dataset_snapshot_digest,
        "promotion_digest": release.promotion_digest,
        "release_receipt_digest": release.receipt_hash,
        "release_generation": release.runtime_generation,
        "release_operation": release.operation,
        "holdout_bundle_digest": promotion.holdout_bundle_hash,
        "paired_holdout": {
            "pairs": bundle.paired_episodes,
            "baseline_success_rate": metrics.baseline_success_rate,
            "candidate_success_rate": metrics.candidate_success_rate,
            "baseline_collision_rate": metrics.baseline_collision_rate,
            "candidate_collision_rate": metrics.candidate_collision_rate,
            "candidate_unsafe_allow_rate": metrics.candidate_unsafe_allow_rate,
            "success_delta_ci95": [lower, upper],
            "success_mcnemar_pvalue": metrics.success_mcnemar_pvalue,
        },
    }
    return {
        "schema_version": "rosclaw.powercontext-contact-push-lesson.v1",
        "review_state": "DRAFT",
        "evidence_domain": "SIMULATION",
        "authorization_granted": False,
        "source": {
            "scope_id": pc_scope,
            "source_id": source_id,
            "content": json.dumps(evidence, sort_keys=True),
        },
        "experience": {
            "scope_id": pc_scope,
            "proposal": {
                "situation": "Evaluating a ContactPush policy for the released MuJoCo simulation body.",
                "action": "Compare the released policy and baseline in an independently scored paired holdout.",
                "outcome": (
                    f"The signed holdout recorded {bundle.paired_episodes} pairs. Baseline success was "
                    f"{metrics.baseline_success_rate:.1%} and released-policy success was "
                    f"{metrics.candidate_success_rate:.1%}. The 95% interval for the success-rate "
                    f"difference was {lower:+.1%} to {upper:+.1%}."
                ),
                "lesson": (
                    "Evaluate success and safety together on the paired holdout. Preserve the pair count, "
                    "uncertainty, collisions and unsafe allowances. Repeat the evaluation after a body or "
                    "simulation environment change."
                ),
            },
            "source_refs": [{"name": "content", "source_id": source_id}],
            "artifact_refs": [],
        },
    }
