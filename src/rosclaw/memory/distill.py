"""Memory 2.0 practice distillation pipeline (§5.6).

    Practice Session
        ↓ EpisodeExtractor
        ↓ FailureSegmenter
        ↓ BodyStateSummarizer
        ↓ InterventionExtractor
        ↓ SkillEvidenceExtractor
        ↓ MemoryCandidateBuilder
        ↓ MemoryWriteGate
        ↓ MemoryRepository

Every extractor is a pure function over the session's event list so it can be
unit-tested and replayed without side effects.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rosclaw.memory.gate import MemoryWriteGate
from rosclaw.memory.models import MemoryItem, MemoryStatus, MemoryType
from rosclaw.memory.repository import MemoryRepository
from rosclaw.memory.types import recording_time
from rosclaw.practice.storage.events import (
    RECORDING_FIELDS,
    RecordingIdentityError,
    read_session,
    recording_identity,
)

logger = logging.getLogger("rosclaw.memory.v2.distill")


@dataclass
class SessionContext:
    """Identity context shared by all extractors."""

    practice_id: str
    session_id: str | None = None
    episode_id: str | None = None
    robot_id: str = "unknown"
    body_id: str | None = None
    task_id: str | None = None
    skill_id: str | None = None
    manifest_hash: str = ""
    tenant_id: str | None = None
    project_id: str | None = None
    site_id: str | None = None
    policy_id: str | None = None
    fact_verify: dict[str, Any] | None = None


@dataclass
class DistillResult:
    """Outcome of one distillation run."""

    practice_id: str
    candidates: int = 0
    stored: list[str] = field(default_factory=list)
    merged: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    ignored: int = 0
    quarantined: int = 0
    decisions: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Event loading
# ---------------------------------------------------------------------------


def load_session_events(session_dir: str | Path) -> tuple[SessionContext, list[dict[str, Any]]]:
    """Bind each candidate to the recording, including sparse legacy event headers."""
    identity, events = read_session(session_dir)
    if not identity["practice_id"] or not identity["robot_id"]:
        raise RecordingIdentityError("missing practice_id or robot_id in recording")
    return SessionContext(**identity), events


def _event_time(event: dict[str, Any]) -> float:
    """Evidence time of an event in epoch seconds (fallback: now)."""
    return recording_time(event) or time.time()


def _gesture_failed(payload: dict[str, Any]) -> bool:
    """Only explicit negative status is failure evidence."""
    return payload.get("verified") is False or payload.get("command_success") is False


# ---------------------------------------------------------------------------
# Extractors (pure functions)
# ---------------------------------------------------------------------------


def extract_episode_memory(
    context: SessionContext, events: list[dict[str, Any]]
) -> list[MemoryItem]:
    """One episodic memory per session: what happened, outcome, scale."""
    stop_events = [e for e in events if e.get("event_type") == "practice.session_stopped"]
    summary_events = [e for e in events if e.get("event_type", "").endswith("session.summary")]
    outcome = None
    if stop_events:
        outcome = (stop_events[-1].get("payload") or {}).get("outcome")
    gesture_events = [e for e in events if e.get("event_type", "").endswith("gesture.executed")]
    rounds = [e for e in events if e.get("event_type", "").endswith("round.resolved")]
    first_ts = events[0].get("timestamp_utc", "")
    last_ts = events[-1].get("timestamp_utc", "")

    doc_parts = [
        f"Session {context.practice_id} on robot {context.robot_id}: "
        f"{len(events)} events, {len(gesture_events)} gestures, {len(rounds)} rounds."
    ]
    if summary_events:
        payload = summary_events[-1].get("payload") or {}
        summary_text = payload.get("summary") or payload.get("text")
        if summary_text:
            doc_parts.append(str(summary_text))
    evidence = [e.get("event_id") for e in (stop_events or events[-1:]) if e.get("event_id")]
    return [
        MemoryItem(
            memory_type=MemoryType.EPISODIC.value,
            robot_id=context.robot_id,
            body_id=context.body_id,
            practice_id=context.practice_id,
            session_id=context.session_id,
            episode_id=context.episode_id,
            task_id=context.task_id,
            skill_id=context.skill_id,
            title=f"Episode {context.practice_id}",
            document="\n".join(doc_parts),
            outcome=(outcome or "unknown").lower() if outcome else None,
            evidence_refs=[eid for eid in evidence if eid],
            tags=["episode", "distilled"],
            metadata={"window": [first_ts, last_ts], "event_count": len(events)},
            event_time=_event_time(events[-1]),
        )
    ]


def extract_failure_memories(
    context: SessionContext, events: list[dict[str, Any]]
) -> list[MemoryItem]:
    """Failure memory for every verified-failed gesture and explicit error."""
    memories: list[MemoryItem] = []
    for event in events:
        event_type = event.get("event_type", "")
        payload = event.get("payload") or {}
        event_id = event.get("event_id")
        if event_type.endswith("gesture.executed"):
            if not _gesture_failed(payload):
                continue
            reason = payload.get("failure_reason") or "unverified"
            hand = payload.get("hand", "unknown")
            gesture = payload.get("gesture_name", "unknown")
            telemetry = payload.get("telemetry_summary") or {}
            memories.append(
                MemoryItem(
                    memory_type=MemoryType.FAILURE.value,
                    robot_id=context.robot_id,
                    body_id=context.body_id or hand,
                    practice_id=context.practice_id,
                    session_id=context.session_id,
                    episode_id=context.episode_id,
                    task_id=context.task_id,
                    skill_id=gesture,
                    title=f"{hand} {gesture} failed: {reason}",
                    document=(
                        f"Gesture {gesture} on {hand} hand failed ({reason}). "
                        f"telemetry: peak_current={telemetry.get('current_peak')}mA "
                        f"peak_force={telemetry.get('force_peak')} "
                        f"max_temp={telemetry.get('temperature_max')}°C."
                    ),
                    outcome="failure",
                    confidence=0.9,
                    importance=0.7,
                    evidence_refs=[event_id] if event_id else [],
                    tags=["failure", "gesture", hand, gesture],
                    event_time=_event_time(event),
                )
            )
        elif event_type in {"runtime.error", "serial.fault", "camera.wedge"}:
            memories.append(
                MemoryItem(
                    memory_type=MemoryType.FAILURE.value,
                    robot_id=context.robot_id,
                    body_id=context.body_id,
                    practice_id=context.practice_id,
                    session_id=context.session_id,
                    episode_id=context.episode_id,
                    task_id=context.task_id,
                    title=f"{event_type}: {str(payload)[:80]}",
                    document=f"{event_type} occurred: {json.dumps(payload, default=str)[:400]}",
                    outcome="failure",
                    confidence=0.85,
                    importance=0.8,
                    evidence_refs=[event_id] if event_id else [],
                    tags=["failure", event_type],
                    event_time=_event_time(event),
                )
            )
    return memories


def extract_body_memories(
    context: SessionContext, events: list[dict[str, Any]]
) -> list[MemoryItem]:
    """Body memory from telemetry trends (thermal drift, error states)."""
    telemetry = [e for e in events if e.get("event_type") == "health_check"]
    if len(telemetry) < 2:
        return []
    memories: list[MemoryItem] = []
    for side in ("left", "right"):
        temps = []
        error_events = []
        for event in telemetry:
            payload = event.get("payload") or {}
            side_payload = payload.get(side) or {}
            summary = side_payload.get("summary") or {}
            temp_max = summary.get("temperature_max")
            if temp_max:
                temps.append((payload.get("runtime_s", 0.0), temp_max, event.get("event_id")))
            errors = side_payload.get("error") or {}
            if any(v for v in errors.values() if isinstance(v, int)):
                error_events.append(event.get("event_id"))
        if len(temps) >= 2:
            (t0, temp0, first_id), (t1, temp1, last_id) = temps[0], temps[-1]
            rise = temp1 - temp0
            if abs(rise) >= 3 and t1 > t0:
                rate = rise / max((t1 - t0) / 60.0, 1e-6)  # °C per minute
                memories.append(
                    MemoryItem(
                        memory_type=MemoryType.BODY.value,
                        robot_id=context.robot_id,
                        body_id=context.body_id or side,
                        practice_id=context.practice_id,
                        session_id=context.session_id,
                        episode_id=context.episode_id,
                        task_id=context.task_id,
                        title=f"{side} hand thermal drift {temp0}→{temp1}°C over {(t1 - t0) / 60:.0f}min",
                        document=(
                            f"{side} hand max temperature moved from {temp0}°C to {temp1}°C "
                            f"over {(t1 - t0) / 60:.1f} minutes ({rate:+.2f}°C/min)."
                        ),
                        confidence=0.8,
                        importance=min(0.5 + abs(rise) / 50.0, 0.9),
                        evidence_refs=[eid for eid in (first_id, last_id) if eid],
                        tags=["body", "thermal", side],
                        event_time=_event_time(telemetry[-1]),
                    )
                )
        if error_events:
            memories.append(
                MemoryItem(
                    memory_type=MemoryType.BODY.value,
                    robot_id=context.robot_id,
                    body_id=context.body_id or side,
                    practice_id=context.practice_id,
                    session_id=context.session_id,
                    episode_id=context.episode_id,
                    task_id=context.task_id,
                    title=f"{side} hand reported {len(error_events)} error-state health checks",
                    document=(
                        f"{side} hand error register was non-zero in "
                        f"{len(error_events)} health checks during {context.practice_id}."
                    ),
                    confidence=0.85,
                    importance=0.7,
                    evidence_refs=[eid for eid in error_events[:5] if eid],
                    tags=["body", "error_register", side],
                    event_time=_event_time(telemetry[-1]),
                )
            )
    return memories


def extract_intervention_memories(
    context: SessionContext, events: list[dict[str, Any]]
) -> list[MemoryItem]:
    """Intervention memory from HOW recovery events."""
    memories: list[MemoryItem] = []
    for event in events:
        event_type = event.get("event_type", "")
        if not any(token in event_type for token in ("recovery", "intervention", "heuristic")):
            continue
        payload = event.get("payload") or {}
        event_id = event.get("event_id")
        success = payload.get("success", payload.get("command_success"))
        outcome = "unknown" if success is None else ("success" if success else "failure")
        memories.append(
            MemoryItem(
                memory_type=MemoryType.INTERVENTION.value,
                robot_id=context.robot_id,
                body_id=context.body_id,
                practice_id=context.practice_id,
                session_id=context.session_id,
                episode_id=context.episode_id,
                task_id=context.task_id,
                title=f"{event_type} ({outcome})",
                document=(
                    f"Intervention {event_type} executed with outcome "
                    f"{outcome}: "
                    f"{json.dumps(payload, default=str)[:300]}"
                ),
                outcome=outcome,
                confidence=0.85,
                importance=0.8 if success is not False else 0.9,
                evidence_refs=[event_id] if event_id else [],
                tags=["intervention", event_type],
                event_time=_event_time(event),
            )
        )
    return memories


def extract_skill_memories(
    context: SessionContext, events: list[dict[str, Any]]
) -> list[MemoryItem]:
    """Skill memory: per-gesture success rates across the session."""
    stats: dict[str, dict[str, int]] = {}
    evidence: dict[str, list[str]] = {}
    for event in events:
        if not event.get("event_type", "").endswith("gesture.executed"):
            continue
        payload = event.get("payload") or {}
        gesture = payload.get("gesture_name")
        if not gesture:
            continue
        ok = bool(payload.get("command_success") and payload.get("verified") is not False)
        bucket = stats.setdefault(gesture, {"success": 0, "failure": 0})
        bucket["success" if ok else "failure"] += 1
        if event.get("event_id"):
            evidence.setdefault(gesture, []).append(event["event_id"])
    memories: list[MemoryItem] = []
    for gesture, counts in stats.items():
        total = counts["success"] + counts["failure"]
        if total < 3:
            continue
        rate = counts["success"] / total
        memories.append(
            MemoryItem(
                memory_type=MemoryType.SKILL.value,
                robot_id=context.robot_id,
                body_id=context.body_id,
                practice_id=context.practice_id,
                session_id=context.session_id,
                episode_id=context.episode_id,
                task_id=context.task_id,
                skill_id=gesture,
                title=f"{gesture}: {counts['success']}/{total} ({rate:.0%}) verified",
                document=(
                    f"Gesture {gesture} succeeded {counts['success']}/{total} "
                    f"({rate:.1%}) in session {context.practice_id}."
                ),
                outcome="success" if rate >= 0.8 else "partial",
                confidence=min(0.5 + total / 50.0, 0.95),
                importance=0.5 + abs(rate - 0.5),
                evidence_refs=evidence.get(gesture, [])[:5],
                tags=["skill", gesture],
                event_time=max(
                    (
                        _event_time(e)
                        for e in events
                        if (e.get("payload") or {}).get("gesture_name") == gesture
                    ),
                    default=time.time(),
                ),
            )
        )
    return memories


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def build_candidates(context: SessionContext, events: list[dict[str, Any]]) -> list[MemoryItem]:
    """Run every extractor and collect candidates (MemoryCandidateBuilder).

    When a task adapter matches (数据库优化v3 §4), it OWNS failure and
    body-pattern semantics for its task (implicit failures, observed
    correlations) and decorates the episode memory with a quality
    distribution (verified-rate, not a blanket SUCCESS).  Generic
    extractors still cover episode, intervention, and skill evidence.
    """
    from rosclaw.memory.adapters import adapter_for

    identity = recording_identity(vars(context), events)
    for key, value in identity.items():
        if value != getattr(context, key):
            raise RecordingIdentityError(f"missing {key} in session context")
    adapter = adapter_for(context, events)
    episode_items = extract_episode_memory(context, events)
    if adapter is not None:
        quality = adapter.build_episode_quality(context, events)
        if quality and episode_items:
            episode_items[0].outcome = quality.get("outcome", episode_items[0].outcome)
            episode_items[0].metadata = {
                **episode_items[0].metadata,
                "quality": quality.get("quality", {}),
            }
        failures = adapter.extract_failures(context, events)
        body = adapter.extract_body_patterns(context, events)
    else:
        failures = extract_failure_memories(context, events)
        body = extract_body_memories(context, events)

    candidates: list[MemoryItem] = []
    candidates.extend(episode_items)
    candidates.extend(failures)
    candidates.extend(body)
    candidates.extend(extract_intervention_memories(context, events))
    candidates.extend(extract_skill_memories(context, events))
    for candidate in candidates:
        for key in RECORDING_FIELDS:
            # A gesture-specific memory may name a subskill within this task.
            if key == "skill_id" and candidate.skill_id:
                continue
            if getattr(candidate, key) not in (None, identity[key]):
                raise RecordingIdentityError(f"candidate {key} conflicts with recording")
            setattr(candidate, key, identity[key])
        candidate.content_hash = candidate.compute_content_hash()
    return candidates


def distill_events(
    context: SessionContext,
    events: list[dict[str, Any]],
    *,
    gate: MemoryWriteGate,
    repository: MemoryRepository,
) -> DistillResult:
    """Distill one session's events through the gate into the repository.

    Idempotent: re-distilling the same session produces the same content
    hashes, which dedup at the gate (IGNORE/UPDATE) and repository layers.
    """
    return write_candidates(
        context.practice_id, build_candidates(context, events), gate=gate, repository=repository
    )


def write_candidates(
    practice_id: str,
    candidates: list[MemoryItem],
    *,
    gate: MemoryWriteGate,
    repository: MemoryRepository,
) -> DistillResult:
    """Apply the same evidence, gate and persistence rules for CLI and background runs."""
    if any(c.practice_id not in (None, practice_id) for c in candidates):
        raise RecordingIdentityError("candidate practice_id does not match the write batch")
    result = DistillResult(practice_id=practice_id, candidates=len(candidates))
    for candidate in candidates:
        if not candidate.evidence_refs and not candidate.artifact_refs:
            session_ref = candidate.metadata.get("session_evidence_ref")
            if session_ref:
                candidate.evidence_refs = [session_ref]
        decision = gate.evaluate(candidate)
        result.decisions.append(
            {
                "title": candidate.title,
                "memory_type": candidate.memory_type,
                "decision": decision.decision,
                "reason": decision.reason,
            }
        )
        memory_id = repository.apply_decision(candidate, decision)
        if memory_id is None:
            # Replaying after a lineage failure must repair links even when
            # the memory and its evidence were already committed.
            if decision.target_memory_id:
                result.decisions[-1]["memory_id"] = decision.target_memory_id
            result.ignored += 1
            continue
        result.decisions[-1]["memory_id"] = memory_id
        if decision.decision == "STORE":
            result.stored.append(memory_id)
        elif decision.decision == "MERGE":
            result.merged.append(memory_id)
        elif decision.decision == "UPDATE":
            result.updated.append(memory_id)
        else:
            result.quarantined += 1
    return result


_SAFETY_CRITICAL = ("collision", "overcurrent", "overtemperature", "estop", "e-stop", "emergency")


def verify_candidates(
    session_dir: str | Path,
    context: SessionContext,
    candidates: list[MemoryItem],
    notice: dict[str, Any] | None = None,
) -> None:
    """A later notification or recovery must never upgrade failed evidence."""
    from rosclaw.practice.verifier import PracticeVerifier

    directory = Path(session_dir)
    passed = warned = False
    if directory.parent.name == "sessions":
        if directory.name != context.practice_id:
            raise RecordingIdentityError("session_dir does not match practice_id")
        report = PracticeVerifier(directory.parent.parent).verify(context.practice_id)
        passed = report.passed
        warned = any(issue.level == "warning" for issue in report.issues)
    for source in (context.fact_verify, notice):
        if source is None:
            continue
        if not isinstance(source, dict) or source.get("passed") is not True or source.get("errors"):
            passed = False
        elif source.get("warnings"):
            warned = True
    for candidate in candidates:
        if passed:
            if warned:
                candidate.quality_score = round(candidate.quality_score * 0.7, 4)
        elif any(
            term in f"{candidate.title} {candidate.document}".lower() for term in _SAFETY_CRITICAL
        ):
            candidate.metadata = {**candidate.metadata, "evidence_quality": "degraded"}
        else:
            candidate.status = MemoryStatus.QUARANTINED.value


def distill_session_dir(
    session_dir: str | Path,
    *,
    gate: MemoryWriteGate,
    repository: MemoryRepository,
) -> DistillResult:
    """Load a practice session directory and distill it."""
    context, events = load_session_events(session_dir)
    candidates = build_candidates(context, events)
    verify_candidates(session_dir, context, candidates)
    return write_candidates(context.practice_id, candidates, gate=gate, repository=repository)


def iter_session_dirs(data_root: str | Path) -> Iterable[Path]:
    """Yield prac_* session directories under a practice data root."""
    sessions_root = Path(data_root) / "sessions"
    if not sessions_root.exists():
        return
    for entry in sorted(sessions_root.iterdir()):
        if entry.is_dir() and entry.name.startswith("prac_"):
            yield entry
