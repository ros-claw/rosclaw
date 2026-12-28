"""Process-local host attribution. Public events never authorize usage or feedback."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from .contracts import (
    HowAdviceBundleV2,
    HowAdviceRequestV2,
    KnowledgeUsageFeedbackV1,
    ReferencePackV2,
)
from .feedback_adapter import FeedbackRejectedError, build_usage_feedback
from .usage_ledger import usage_identifier


def _digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, allow_nan=False).encode()).hexdigest()


def pack_snapshot(pack: ReferencePackV2) -> str:
    # Rank belongs to the item. List order of citations and unit IDs has no meaning.
    items = []
    for item in pack.items:
        data = item.model_dump()
        data["evidence_refs"] = sorted(_digest(e) for e in data["evidence_refs"])
        data["knowledge_unit_ids"] = sorted(set(data["knowledge_unit_ids"]))
        items.append(_digest(data))
    return _digest(
        pack.reference_pack_id,
        pack.index_version,
        pack.query,
        # The evidence budget constrains what the checker could consider.
        # Cache age and fetch time do not change the evidence.
        pack.token_budget,
        pack.truncated,
        pack.continuation_cursor,
        pack.context.model_dump(),
        sorted(items),
        pack.comparison.model_dump(),
        pack.warnings,
        pack.open_questions,
        pack.suggested_next_checks,
        pack.recommended_reading_order,
    )


_T = TypeVar("_T")


def recheck_order(dependencies: Sequence[_T]) -> Iterator[_T]:
    """Revisit earlier dependencies after the last provider read.

    A separate client can change the provider without notifying the workspace.
    Compare the same frozen versions on both passes. This bounded check is
    not an atomic snapshot and leaves single-pack reads unchanged.
    """
    yield from dependencies
    for index in range(len(dependencies) - 2, -1, -1):
        yield dependencies[index]


def _dependencies(
    primary: ReferencePackV2, required: tuple[ReferencePackV2, ...]
) -> tuple[tuple[str, str], ...]:
    """Freeze source identities separately from the bounded display workspace."""
    versions: dict[str, str] = {}
    for pack in (primary, *required):
        key = pack.reference_pack_id
        if not usage_identifier(key) or pack.stale or pack.truncated or not pack.items:
            return ()
        version = pack_snapshot(pack)
        if versions.setdefault(key, version) != version:
            return ()
    return tuple(sorted(versions.items()))


@dataclass(frozen=True)
class UsageRef:
    key: str
    scope: str
    attempt: str
    role: str
    snapshot: str


@dataclass
class _Usage:
    ref: UsageRef
    pack: str
    units: frozenset[str]
    expires: float
    sequence: int
    dependencies: tuple[tuple[str, str], ...]
    advice: dict[str, str] = field(default_factory=dict)
    advice_digest: str = ""
    episode: str = ""
    adopted: frozenset[str] = frozenset()
    # None until settlement. An empty outbox still needs a final dependency read.
    pending: dict[str, KnowledgeUsageFeedbackV1] | None = None
    busy: bool = False


# A trusted host verifier returns an independently recorded contribution digest, or None.
Verifier = Callable[[UsageRef, str, str, str], str | None]


class KnowledgeUsageTracker:
    """Bind one presentation to a host attempt. No task inference from bus traffic.

    Use only on the host data path. Revalidation and opt-in delivery can call
    external services. No callback runs on the critic or action supervision bus.
    """

    def __init__(
        self,
        event_bus: Any,
        facade: Any,
        *,
        ttl_s: float = 3600.0,
        max_tracked: int = 1000,
        usage_ledger: Any = None,
        send_feedback: bool = False,
        verifier: Verifier | None = None,
        dependency_issue: Callable[[UsageRef, str, str], None] | None = None,
    ) -> None:
        if not 0 <= ttl_s < float("inf") or max_tracked < 1:
            raise ValueError("invalid usage retention")
        self._facade = facade
        self._ledger = usage_ledger
        self._ttl = ttl_s
        self._limit = max_tracked
        self._send = send_feedback
        self._verify = verifier
        self._dependency_issue = dependency_issue
        self._pid = os.getpid()
        self._lock = threading.RLock()
        self._open: dict[str, _Usage] = {}
        self._sequence = 0
        self.stats: Counter[str] = Counter()

    def subscribe(self) -> None:
        self._facade.attach_usage_tracker(self)

    def unsubscribe(self) -> None:
        self._facade.detach_usage_tracker(self)
        with self._lock:
            self._open.clear()

    def _expire(self) -> None:
        now = time.monotonic()
        while self._open:
            key = next(iter(self._open))
            if self._open[key].expires > now:
                break
            del self._open[key]
            self.stats["expired"] += 1

    @property
    def tracked_count(self) -> int:
        with self._lock:
            self._expire()
            return len(self._open)

    def _get(self, ref: UsageRef) -> _Usage | None:
        self._expire()
        use = self._open.get(ref.key)
        if use and use.ref == ref and os.getpid() == self._pid:
            return use
        self.stats["unmatched"] += 1
        return None

    def _record(
        self,
        use: _Usage,
        events: list[tuple[str, str]],
        receipt: str | None = None,
        proofs: dict[str, str] | None = None,
    ) -> bool:
        """Fail only this attribution if a configured ledger cannot confirm it."""
        if self._ledger is not None:
            try:
                committed = self._ledger.record_batch(
                    events,
                    usage_id=use.ref.key,
                    reference_pack_id=use.pack,
                    advice=use.advice,
                    proofs=proofs,
                    trace_id=_digest(use.ref.scope, use.ref.role, use.ref.snapshot),
                    task_id=use.ref.attempt,
                    episode_id=use.episode or None,
                    receipt_id=receipt,
                )
            except Exception:
                committed = False
            if committed is not True:
                # A commit reply may have been lost. Replaying with new row
                # IDs would count this attempt twice.
                self._open.pop(use.ref.key, None)
                self.stats["ledger_failed"] += 1
                return False
        self.stats.update(verdict for _, verdict in events)
        return True

    def present(
        self,
        pack: ReferencePackV2,
        *,
        scope: str = "",
        attempt: str = "",
        role: str = "",
        required_packs: tuple[ReferencePackV2, ...] = (),
    ) -> UsageRef | None:
        units = frozenset(u for item in pack.items for u in item.knowledge_unit_ids)
        if (
            not usage_identifier(pack.reference_pack_id)
            or not units
            or len(units) > 512
            or not all(map(usage_identifier, units))
        ):
            self.stats["invalid_pack"] += 1
            return None
        dependencies = _dependencies(pack, required_packs)
        # Include the primary identity so swapping it with a supporting pack cannot
        # authorize attribution to the supporting pack's units.
        snapshot = _digest(pack.reference_pack_id, dependencies)
        ref = UsageRef("usage_" + uuid.uuid4().hex, scope, attempt, role, snapshot)
        with self._lock:
            if self._facade.usage_tracker is not self or self._pid != os.getpid():
                return None
            eligible = bool(dependencies) and all(map(usage_identifier, (scope, attempt, role)))
            if not eligible:
                ref = UsageRef(ref.key, "", "", "", ref.snapshot)
            self._sequence += 1
            use = _Usage(
                ref,
                pack.reference_pack_id,
                units,
                time.monotonic() + self._ttl,
                self._sequence,
                dependencies,
            )
            if not self._record(use, [(unit, "presented") for unit in sorted(units)]):
                return None
            if not eligible:
                self.stats["unattributed"] += 1
                return None
            self._expire()
            if len(self._open) >= self._limit:
                self.stats["capacity"] += 1
                return None
            self._open[ref.key] = use
            return ref

    def cancel(self, ref: UsageRef) -> bool:
        with self._lock:
            if not self._get(ref):
                return False
            del self._open[ref.key]
            self.stats["cancelled"] += 1
            return True

    def checkpoint(self) -> int:
        """Only uses already open at the start of a read can be revoked by it."""
        with self._lock:
            return self._sequence

    def observe_source(self, key: str, current: str | None, *, through: int, stale: bool) -> None:
        """Apply an authoritative source read to all earlier dependent uses."""
        reason = "dependency_changed"
        if current is None:
            reason = "dependency_stale" if stale else "dependency_missing"
        with self._lock:
            self._expire()
            affected = [
                use.ref
                for use in self._open.values()
                if use.sequence <= through
                and any(k == key and version != current for k, version in use.dependencies)
            ]
            for ref in affected:
                del self._open[ref.key]
            self.stats["invalidated"] += len(affected)
        # Diagnostic callbacks may perform I/O or re-enter the tracker.
        for ref in affected:
            self._report(ref, key, reason)

    def _current(self, ref: UsageRef) -> bool:
        with self._lock:
            use = self._get(ref)
            if not use or self._facade.usage_tracker is not self:
                return False
        for key, version in recheck_order(use.dependencies):
            try:
                pack = self._facade.get_reference_pack(key)
                # A custom reader may not notify the tracker. Always check
                # the returned evidence against this use's frozen dependency.
                if pack is None:
                    reason = "dependency_missing"
                elif pack.stale:
                    reason = "dependency_stale"
                elif pack_snapshot(pack) != version:
                    reason = "dependency_changed"
                else:
                    reason = ""
            except Exception:
                reason = "read_failed"
            with self._lock:
                if self._facade.usage_tracker is not self or self._open.get(ref.key) is not use:
                    return False
                if reason and reason != "read_failed":
                    del self._open[ref.key]
                    self.stats["invalidated"] += 1
            if reason:
                self._report(ref, key, reason)
                return False
        return True

    def _report(self, ref: UsageRef, key: str, reason: str) -> None:
        self.stats[reason] += 1
        if self._dependency_issue:
            try:
                self._dependency_issue(ref, key, reason)
            except Exception:
                self.stats["diagnostic_failed"] += 1

    def advised(
        self, ref: UsageRef, advice: HowAdviceBundleV2, *, request: HowAdviceRequestV2
    ) -> bool:
        """Accept an in-scope response, recording only the first recommendation."""
        if advice.reference_pack_stale or not self._current(ref):
            return False
        # The same ID may be reused for another question or recommendation.
        # Retain no private text. Cache metadata and generation time can vary.
        digest = _digest(
            request.model_dump(mode="json"),
            advice.model_dump(
                mode="json",
                exclude={"created_at", "reference_pack_cached", "reference_pack_age_seconds"},
            ),
        )
        with self._lock:
            use = self._get(ref)
            if not use or use.episode or advice.reference_pack_id != use.pack:
                return False
            units = {
                u
                for r in advice.recommendations
                if r.action_type != "abstain"
                for u in r.knowledge_unit_ids
            }
            if not units <= use.units:
                return False
            if use.advice:
                return use.advice_digest == digest
            if advice.abstained or not units:
                return True
            use.advice_digest = digest
            use.advice = dict.fromkeys(units, advice.advice_id)
            return self._record(use, [(unit, "advised") for unit in sorted(units)])

    def adopt(self, ref: UsageRef, *, episode: str, units: Iterable[str]) -> bool:
        if not usage_identifier(episode) or isinstance(units, str):
            return False
        with self._lock:
            use = self._get(ref)
            if not use or use.episode:
                return False
        # A lazy selection can wait on another service. Resolve it outside the
        # lock, then check the source versions before recording any use.
        selected = frozenset(units)
        if not self._current(ref):
            return False
        with self._lock:
            use = self._get(ref)
            if not use or use.episode or not selected or not selected <= use.units:
                return False
            use.episode = episode
            use.adopted = selected
            return self._record(use, [(unit, "used") for unit in sorted(selected)])

    def settle(self, ref: UsageRef, *, episode: str, receipt: str, success: bool) -> bool:
        """Trusted host supplies the audited episode-to-receipt mapping, once."""
        if (
            not usage_identifier(episode)
            or not usage_identifier(receipt)
            or receipt == episode
            or type(success) is not bool
        ):
            return False
        if not self._current(ref):
            return False
        with self._lock:
            use = self._get(ref)
            if not use or use.episode != episode or use.pending is not None or use.busy:
                return False
            use.busy = True
        proofs = {}
        if success and self._verify:
            for unit in sorted(use.adopted):
                try:
                    proof = self._verify(ref, episode, receipt, unit)
                    if proof and len(proof) == 64 and bytes.fromhex(proof).hex() == proof:
                        proofs[unit] = proof
                except Exception:
                    self.stats["verification_failed"] += 1
        # A verifier may have waited on another service while a source was withdrawn.
        if success and self._verify and not self._current(ref):
            with self._lock:
                use.busy = False
            return False
        with self._lock:
            if self._get(ref) is not use:
                return False
            events = []
            if self._send:
                use.pending = {}
            for unit in sorted(use.adopted):
                proof = proofs.get(unit)
                verdict = "useful" if proof else "unknown"
                events.append((unit, "outcome_success" if success else "outcome_failure"))
                events.append((unit, verdict))
                if use.pending is not None:
                    use.pending[unit] = build_usage_feedback(
                        reference_pack_id=use.pack,
                        knowledge_unit_id=unit,
                        advice_id=use.advice.get(unit),
                        context_hash=_digest(
                            ref.key,
                            ref.scope,
                            ref.attempt,
                            ref.role,
                            ref.snapshot,
                            episode,
                            receipt,
                            unit,
                            proof,
                        ),
                        usage_ref=ref.key,
                        verdict="useful" if proof else "unknown",
                        used_by_agent=True,
                        receipt_ref=receipt,
                        origin="verifier" if proof else "agent",
                        reason=f"evidence_sha256={proof}" if proof else "contribution unverified",
                    )
            if not self._record(use, events, receipt, proofs):
                return False
            if use.pending is None:
                del self._open[ref.key]
                return True
        return self._deliver(use)

    def retry(self, ref: UsageRef) -> bool:
        """Resume the unacknowledged suffix or only recheck a completed write."""
        if not self._current(ref):
            return False
        with self._lock:
            use = self._get(ref)
            if not use or use.busy or use.pending is None:
                return False
            use.busy = True
        return self._deliver(use)

    def _deliver(self, use: _Usage) -> bool:
        assert use.pending is not None
        for unit, feedback in list(use.pending.items()):
            # The previous send may have blocked while any source was withdrawn.
            if not self._current(use.ref):
                with self._lock:
                    use.busy = False
                return False
            with self._lock:
                if self._get(use.ref) is not use:
                    return False
            try:
                created = self._facade._submit_feedback(feedback.model_copy(deep=True))
            except FeedbackRejectedError:
                if self.cancel(use.ref):
                    self.stats["invalidated"] += 1
                    self._report(use.ref, use.pack, "feedback_rejected")
                return False
            except Exception:
                # Preserve this payload and the entire unsent suffix. A later
                # unit must not overtake an unacknowledged write.
                with self._lock:
                    self.stats["send_failed"] += 1
                    use.busy = False
                return False
            with self._lock:
                self.stats["created" if created else "duplicate"] += 1
                del use.pending[unit]
        # The final ACK only confirms the write. A required source may have
        # disappeared in flight. Never replay an acknowledged unit on timeout.
        current = self._current(use.ref)
        with self._lock:
            use.busy = False
            if not current or self._get(use.ref) is not use:
                return False
            del self._open[use.ref.key]
            return True
