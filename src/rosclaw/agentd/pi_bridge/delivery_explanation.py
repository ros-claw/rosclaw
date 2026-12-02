"""Project the coordinator's outcome into a bounded Native tool explanation."""

from __future__ import annotations

import re
from typing import Any

from rosclaw.contracts.agent.task_spec import DELIVERABLE_KINDS

_OUTCOME_VALUES = {
    "lifecycle": ("ACTIVE", "COMPLETED"),
    "verification": ("PASS", "PASS_NEAR_LIMIT", "PARTIAL", "FAIL", "CANCELLED"),
    "delivery": ("DELIVERED", "PARTIAL", "MISSING", "NEEDS_REPAIR", "NONE"),
    "verification_scope": (
        "artifact_integrity_only",
        "summary_nonempty_only",
        "configured_criteria",
        "configured_acceptance",
        "configured_acceptance_and_deliverables",
        "declared_deliverables",
    ),
    "task_semantic_verification": ("VERIFIED", "CONFIGURED_CHECKS_ONLY", "UNVERIFIED"),
}

# Legacy failures may start with filenames or user-provided reason codes. Only
# known verifier codes are safe to expose, even when a prefix looks machine-readable.
_VISIBLE_FAILURE_CODES = frozenset(
    {
        "ACCEPTANCE_MISSING",
        "DELIVERABLE_MISSING",
        "MEDIA_DELIVERABLE_MISSING",
        "REQUIRED_FILE_MISSING",
        "TRUSTED_EVIDENCE_MISSING",
        "PLAN_AUTHORITY_MISSING",
        "RESOURCE_PROVENANCE_FAILED",
        "RESOURCE_PROVENANCE_MISSING",
        "RESOURCE_ID_MISMATCH",
        "NON_CANONICAL_RESOURCE",
        "RESOURCE_DIGEST_MISMATCH",
        "REVISION_SPLICE",
        "LINEAGE_MISSING",
        "LINEAGE_TRACE_MISSING",
        "LINEAGE_DIGEST_MISMATCH",
        "TRACKING_MISSING",
        "TRACKING_EXCEEDED",
        "RENDER_RECEIPT_MISSING",
    }
)
_MISSING_KIND = re.compile(r"DELIVERABLE_MISSING: required 交付物 ([a-z0-9_]{1,48}) ")
_ARTIFACT_ID = re.compile(r"art_[A-Za-z0-9_]{1,64}")


def _failure_notes(outcome: dict[str, Any]) -> list[str]:
    directive = outcome.get("repair_directive")
    failures = directive.get("failures") if isinstance(directive, dict) else None
    if not isinstance(failures, list):
        return []

    labels: list[str] = []
    unknown = 0
    for failure in failures[:8]:
        prefix = failure[:160] if isinstance(failure, str) else ""
        code = prefix.partition(":")[0]
        if code not in _VISIBLE_FAILURE_CODES:
            unknown += 1
            continue
        match = _MISSING_KIND.match(prefix)
        label = code
        if match and match[1] in (*DELIVERABLE_KINDS, "data"):
            label += f"（缺 required kind={match[1]} 的交付证据）"
        if label not in labels:
            labels.append(label)

    notes = ["当前验收缺项或失败包括 " + "、".join(labels)] if labels else []
    if unknown:
        notes.append(f"未分类失败诊断={unknown} 项（原因未确认）")
    if len(failures) > 8:
        notes.append("仅展示前 8 项诊断")
    return notes


def _artifact_notes(outcome: dict[str, Any]) -> list[str]:
    refs = outcome.get("artifact_refs")
    if not isinstance(refs, list):
        return []
    visible = []
    for ref in refs[:6]:
        artifact_id = ref.get("artifact_id") if isinstance(ref, dict) else None
        if not isinstance(artifact_id, str) or _ARTIFACT_ID.fullmatch(artifact_id) is None:
            continue
        command = f"rosclaw artifact open {artifact_id}"
        visible.append(command if ref.get("open_command") == command else artifact_id)
    notes = ["当前修订已登记的产物 " + "、".join(visible)] if visible else []
    if len(refs) > 6:
        notes.append("仅展示前 6 项产物")
    return notes


def delivery_outcome_details(outcome: dict[str, Any]) -> dict[str, str]:
    """Explain a stored verdict using its known fields and opaque refs."""
    details: dict[str, str] = {}
    for key, allowed in _OUTCOME_VALUES.items():
        value = outcome.get(key)
        details[key] = value if value in allowed else "UNKNOWN"

    scope = details["verification_scope"]
    if details["verification"] not in ("PASS", "PASS_NEAR_LIMIT"):
        scope_note = "验收未过，未确认目标达成"
    elif scope == "artifact_integrity_only":
        scope_note = "已检查交付文件完整性，任务语义未验证"
    elif scope == "summary_nonempty_only":
        scope_note = "已记录回复，任务语义未验证"
    elif scope != "UNKNOWN" and details["task_semantic_verification"] in (
        "VERIFIED",
        "CONFIGURED_CHECKS_ONLY",
    ):
        scope_note = "验收限于已配置或声明的条件，未确认整体目标达成"
    else:
        scope_note = "验收范围未知，未确认目标达成"

    states = ", ".join(f"{key}={value}" for key, value in details.items())
    notes = [f"任务验收（{states}）", scope_note]
    notes.extend(_failure_notes(outcome))
    notes.extend(_artifact_notes(outcome))
    details["explanation"] = "。".join(notes)
    return details
