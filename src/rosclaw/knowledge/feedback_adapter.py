"""Convert receipts into governance feedback without copying execution data."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Literal

from .contracts import KnowledgeUsageFeedbackV1


class FeedbackRejectedError(RuntimeError):
    """The receiver explicitly denied the write. Never replay this usage."""


def feedback_ack(created: object) -> bool:
    if type(created) is not bool:
        raise ValueError("invalid feedback acknowledgement")
    return created


def build_usage_feedback(
    *,
    reference_pack_id: str,
    knowledge_unit_id: str,
    context_hash: str,
    verdict: Literal["useful", "irrelevant", "stale", "incompatible", "misleading", "unknown"],
    usage_ref: str | None = None,
    advice_id: str | None = None,
    presented: bool = True,
    opened: bool = False,
    used_by_agent: bool = False,
    reason: str | None = None,
    receipt_ref: str | None = None,
    practice_ref: str | None = None,
    origin: Literal["user", "agent", "verifier"] = "agent",
) -> KnowledgeUsageFeedbackV1:
    # These are opaque identifiers. Separate fields structurally so that e.g.
    # a colon inside a pack ID can never move part of it into a unit ID. A
    # retry may update its timestamp or explanation without earning new credit.
    stable = json.dumps(
        [
            "usage-v3",
            usage_ref,
            context_hash,
            reference_pack_id,
            knowledge_unit_id,
            advice_id,
            receipt_ref,
            practice_ref,
            origin,
            verdict,
        ],
        separators=(",", ":"),
    )
    return KnowledgeUsageFeedbackV1(
        feedback_id=f"feedback_{hashlib.sha256(stable.encode()).hexdigest()[:24]}",
        reference_pack_id=reference_pack_id,
        advice_id=advice_id,
        knowledge_unit_id=knowledge_unit_id,
        presented=presented,
        opened=opened,
        used_by_agent=used_by_agent,
        verdict=verdict,
        reason=reason[:1000] if reason else None,
        context_hash=context_hash,
        receipt_ref=receipt_ref,
        practice_ref=practice_ref,
        origin=origin,
        created_at=datetime.now(UTC),
    )
