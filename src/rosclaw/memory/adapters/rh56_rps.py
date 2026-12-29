"""RH56 RPS stress-protocol distillation adapter (数据库优化v3 §4.2).

Handles the event shapes the generic distiller cannot:

* ``rps.stress.round.resolved`` with ``result=invalid`` — an IMPLICIT
  failure (no explicit failure_event is emitted for these rounds);
* gesture-level verification failures inside rounds that still resolved
  VALID — invisible at round granularity, real at gesture granularity;
* episode quality as a verified-rate distribution with a configurable
  threshold (PARTIAL_SUCCESS, not a blanket SUCCESS);
* temperature rise as observed statistics with an explicit
  ``causal_status`` — correlation, never a claimed thermal limit.

Linkage keys, in priority order: round_id -> time window.  Joint-level
attribution is only filled when the session actually recorded it;
current RPS sessions never log the failing joint, and the adapter
leaves ``joint_name=None`` rather than inventing one.
"""

from __future__ import annotations

from typing import Any

from rosclaw.memory.document import MultilingualMemoryDocumentBuilder
from rosclaw.memory.models import MemoryItem, MemoryType
from rosclaw.memory.rh56_telemetry import (
    HandTemperatures,
    RoundLinks,
    event_hand,
    finite_number,
    temperature,
)
from rosclaw.memory.rh56_telemetry import payload_of as _payload
from rosclaw.memory.rh56_telemetry import round_key as _round_key
from rosclaw.memory.types import recording_time as _event_time
from rosclaw.memory.types import recording_time_ns

from .base import TaskDistillationAdapter

_RPS_EVENT_PREFIXES = ("rps.stress.", "rps.gesture.", "rps.telemetry")


class Rh56RpsAdapter(TaskDistillationAdapter):
    """Adapter for the RH56 rock-paper-scissors stress protocol."""

    task_ids = {"rh56_rps"}

    def __init__(
        self,
        *,
        success_min_verified_rate: float = 0.98,
        partial_min_verified_rate: float = 0.80,
    ) -> None:
        # Task-declared thresholds (数据库优化v3 §5.1 — core never
        # hardcodes them; the adapter owns the task's quality bar).
        self.success_min = success_min_verified_rate
        self.partial_min = partial_min_verified_rate
        self._docs = MultilingualMemoryDocumentBuilder()

    # ------------------------------------------------------------------
    def matches_events(self, events: list[dict[str, Any]]) -> bool:
        return any(str(e.get("event_type", "")).startswith(_RPS_EVENT_PREFIXES) for e in events)

    # ------------------------------------------------------------------
    def extract_failures(self, context: Any, events: list[dict[str, Any]]) -> list[MemoryItem]:
        links = RoundLinks(events, context.body_id)
        gestures_by_round = links.gestures
        temperatures = HandTemperatures(events)

        memories: list[MemoryItem] = []
        invalid_rounds: set[str] = set()
        for event in events:
            if event.get("event_type") != "rps.stress.round.resolved":
                continue
            payload = _payload(event)
            rnd = payload.get("round") if isinstance(payload.get("round"), dict) else payload
            if rnd.get("result") != "invalid":
                continue
            key = _round_key(event)
            round_id = key or "unknown"
            if key is not None:
                invalid_rounds.add(key)
            linked = gestures_by_round.get(key, []) if key is not None else []
            failing = [
                e
                for e in linked
                if _payload(e).get("verified") is False
                or _payload(e).get("command_success") is False
            ]
            if failing:
                # One failure item per failing gesture in the invalid
                # round — every one of them is a real failure (数据库
                # 优化v3 §18: all joint_not_reached must form memory).
                for gesture_event in failing:
                    gp = _payload(gesture_event)
                    hand = event_hand(gesture_event, body_id=context.body_id)
                    memories.append(
                        self._failure_item(
                            context,
                            hand=hand,
                            gesture_name=gp.get("gesture_name"),
                            joint_name=gp.get("joint_name"),
                            failure_reason=(
                                gp.get("failure_reason")
                                or rnd.get("robot_gesture_failure_reason")
                                or rnd.get("failure_reason")
                                or "unverified"
                            ),
                            round_id=round_id,
                            round_index=_round_index(round_id),
                            temperature=temperatures.at_event(hand, gesture_event),
                            evidence=[event.get("event_id"), gesture_event.get("event_id")],
                            source_event=gesture_event,
                        )
                    )
            else:
                hand = links.hand(event)
                gesture_name = rnd.get("robot_choice") or rnd.get("gesture_name")
                joint_name = rnd.get("joint_name")
                memories.append(
                    self._failure_item(
                        context,
                        hand=hand,
                        gesture_name=gesture_name,
                        joint_name=joint_name,
                        failure_reason=(
                            rnd.get("robot_gesture_failure_reason")
                            or rnd.get("failure_reason")
                            or "unverified"
                        ),
                        round_id=round_id,
                        round_index=_round_index(round_id),
                        temperature=temperatures.at_event(hand, event),
                        evidence=[event.get("event_id")],
                        source_event=event,
                    )
                )

        # Gesture-level failures NOT already covered by an invalid-round
        # item — including rounds that still resolved VALID and gestures
        # executed BETWEEN rounds (e.g. the inter-round ready pose,
        # which has no round window at all).
        covered_ids = {eid for item in memories for eid in item.evidence_refs}
        for key, gesture_events in gestures_by_round.items():
            round_id = key or "unattributed"
            if key in invalid_rounds:
                continue  # already covered by the round-level failure
            for event in gesture_events:
                payload = _payload(event)
                if not _gesture_failed(payload):
                    continue
                if event.get("event_id") in covered_ids:
                    continue
                hand = event_hand(event, body_id=context.body_id)
                memories.append(
                    self._failure_item(
                        context,
                        hand=hand,
                        gesture_name=payload.get("gesture_name"),
                        joint_name=payload.get("joint_name"),
                        failure_reason=payload.get("failure_reason") or "unverified",
                        round_id=round_id,
                        round_index=_round_index(round_id),
                        temperature=temperatures.at_event(hand, event),
                        evidence=[event.get("event_id")],
                        source_event=event,
                    )
                )
        return memories

    def _failure_item(
        self,
        context: Any,
        *,
        hand: str | None,
        gesture_name: str | None,
        joint_name: str | None,
        failure_reason: str,
        round_id: str,
        round_index: int | None,
        temperature: float | None,
        evidence: list[Any],
        source_event: dict[str, Any],
    ) -> MemoryItem:
        doc = self._docs.build_failure(
            hand=hand or "unknown",
            joint=joint_name,
            gesture=gesture_name,
            failure_type=failure_reason,
            round_index=round_index,
            temperature_c=temperature,
        )
        return MemoryItem(
            memory_type=MemoryType.FAILURE.value,
            robot_id=context.robot_id,
            body_id=_body_for_hand(context, hand),
            practice_id=context.practice_id,
            session_id=context.session_id,
            episode_id=context.episode_id,
            task_id=context.task_id,
            skill_id=context.skill_id,
            failure_type=failure_reason,
            joint_name=joint_name,
            gesture_name=gesture_name,
            outcome="failure",
            title=(f"{hand or '?'} {gesture_name or '?'} failed at {round_id}: {failure_reason}"),
            document=doc.combined,
            confidence=0.9,
            importance=0.75,
            evidence_refs=[eid for eid in evidence if eid],
            tags=["failure", "rps", hand or "unknown", gesture_name or "unknown"],
            metadata={
                "round_id": round_id,
                "round_index": round_index,
                "temperature_c": temperature,
                "joint_attribution": ("recorded" if joint_name else "not_recorded_in_session"),
                "aliases": doc.aliases,
                "exact_terms": doc.exact_terms,
            },
            event_time=_event_time(source_event),
        )

    # ------------------------------------------------------------------
    def extract_body_patterns(self, context: Any, events: list[dict[str, Any]]) -> list[MemoryItem]:
        health = [e for e in events if e.get("event_type") == "health_check"]
        if len(health) < 2:
            return []
        invalid_temps = _invalid_temperatures(events, context.body_id)
        memories: list[MemoryItem] = []
        for side in ("left", "right"):
            series = []
            for event in health:
                payload = _payload(event)
                temp = temperature(payload, side)
                if temp is not None:
                    series.append((event, temp, payload.get("runtime_s")))
            if len(series) < 2:
                continue
            # Never mix relative runtime and epoch clocks. A reset or zero
            # duration cannot establish a rate.
            times = [t for _, _, t in series if finite_number(t) and t >= 0]
            unit = 1
            if len(times) != len(series):
                times = [
                    t for e, _, _ in series if (t := recording_time_ns(e)) is not None
                ]
                if len(times) != len(series):
                    continue
                unit = 1_000_000_000
            if times[-1] <= times[0] or any(b < a for a, b in zip(times, times[1:], strict=False)):
                continue
            temps = [temp for _, temp, _ in series]
            temp0, temp1 = temps[0], temps[-1]
            first_id, last_id = series[0][0].get("event_id"), series[-1][0].get("event_id")
            delta = temp1 - temp0
            minutes = (times[-1] - times[0]) / (60.0 * unit)
            first_fail_temp = invalid_temps.get(side)
            correlation = (
                "observed_correlation"
                if first_fail_temp is not None and abs(delta) >= 3.0
                else "insufficient_data"
            )
            zh = (
                f"{side} 手在 {minutes:.0f} 分钟内由 {temp0:.0f}°C 变为 {temp1:.0f}°C"
                f"（观测区间 {min(temps):.0f}–{max(temps):.0f}°C，速率 {delta / minutes:+.2f}°C/min）。"
            )
            en = (
                f"{side} hand moved from {temp0:.0f}°C to {temp1:.0f}°C over "
                f"{minutes:.0f} min (observed range {min(temps):.0f}-{max(temps):.0f}°C, "
                f"rate {delta / minutes:+.2f}°C/min)."
            )
            if first_fail_temp is not None:
                zh += f" 首次 invalid 出现在 {first_fail_temp:.0f}°C。"
                en += f" First invalid round at {first_fail_temp:.0f}°C."
            zh += " 这是观测相关性，不是温度阈值结论。"
            en += " This is an observed correlation, NOT a thermal limit."
            memories.append(
                MemoryItem(
                    memory_type=MemoryType.BODY.value,
                    robot_id=context.robot_id,
                    body_id=_body_for_hand(context, side),
                    practice_id=context.practice_id,
                    session_id=context.session_id,
                    episode_id=context.episode_id,
                    task_id=context.task_id,
                    title=f"{side} hand thermal observation {temp0:.0f}→{temp1:.0f}°C over {minutes:.0f}min",
                    document=f"[ZH]\n{zh}\n\n[EN]\n{en}",
                    confidence=0.8,
                    importance=min(0.5 + abs(delta) / 50.0, 0.9),
                    evidence_refs=[eid for eid in (first_id, last_id) if eid],
                    tags=["body", "thermal", side],
                    metadata={
                        # 数据库优化v3 §5.2: observation statistics, never
                        # a "thermal_limits" claim.
                        "observed_temperature_min": min(temps),
                        "observed_temperature_max": max(temps),
                        "temperature_delta": delta,
                        "temperature_rise_rate_per_min": delta / minutes,
                        "first_failure_temperature": first_fail_temp,
                        "causal_status": correlation,
                    },
                    event_time=_event_time(series[-1][0]),
                )
            )
        return memories

    # ------------------------------------------------------------------
    def extract_skill_evidence(
        self, context: Any, events: list[dict[str, Any]]
    ) -> list[MemoryItem]:
        # The generic per-gesture verified-rate extractor already covers
        # RPS gestures; the adapter adds nothing here.
        return []

    # ------------------------------------------------------------------
    def build_episode_quality(self, context: Any, events: list[dict[str, Any]]) -> dict[str, Any]:
        rounds = [e for e in events if e.get("event_type") == "rps.stress.round.resolved"]
        if not rounds:
            return {}
        total = len(rounds)
        distribution: dict[str, int] = {}
        invalid = 0
        first_degradation: int | None = None
        for event in rounds:
            payload = _payload(event)
            rnd = payload.get("round") if isinstance(payload.get("round"), dict) else payload
            if rnd.get("result") == "invalid":
                invalid += 1
                reason = (
                    rnd.get("robot_gesture_failure_reason")
                    or rnd.get("failure_reason")
                    or "unverified"
                )
                distribution[reason] = distribution.get(reason, 0) + 1
                idx = _round_index(_round_key(event) or "")
                if idx is not None and (first_degradation is None or idx < first_degradation):
                    first_degradation = idx
        verified = total - invalid
        rate = verified / total if total else 0.0
        if rate >= self.success_min:
            outcome = "success"
        elif rate >= self.partial_min:
            outcome = "partial_success"
        else:
            outcome = "failure"
        return {
            "outcome": outcome,
            "quality": {
                "total_rounds": total,
                "verified_rounds": verified,
                "invalid_rounds": invalid,
                "verified_rate": round(rate, 4),
                "failure_distribution": distribution,
                "first_degradation_round": first_degradation,
                "thresholds": {
                    "success_min_verified_rate": self.success_min,
                    "partial_min_verified_rate": self.partial_min,
                },
            },
        }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _round_index(round_id: str) -> int | None:
    digits = "".join(ch for ch in round_id if ch.isdigit())
    return int(digits) if digits else None


def _gesture_failed(payload: dict[str, Any]) -> bool:
    """A missing status is unknown, not evidence of a failure."""
    return payload.get("verified") is False or payload.get("command_success") is False


def _invalid_temperatures(events: list[dict[str, Any]], body_id: str | None) -> dict[str, float]:
    """First invalid-round temperature per side (observation only)."""
    out: dict[str, float] = {}
    temperatures = HandTemperatures(events)
    links = RoundLinks(events, body_id)
    for event in events:
        if event.get("event_type") != "rps.stress.round.resolved":
            continue
        payload = _payload(event)
        rnd = payload.get("round") if isinstance(payload.get("round"), dict) else payload
        if rnd.get("result") != "invalid":
            continue
        key = _round_key(event)
        failed = (
            [g for g in links.gestures.get(key, []) if _gesture_failed(_payload(g))]
            if key is not None
            else []
        )
        for source in failed or [event]:
            hand = event_hand(source, body_id=body_id) if failed else links.hand(event)
            if not hand or hand in out:
                continue
            temp = temperatures.at_event(hand, source)
            if temp is not None:
                out[hand] = temp
    return out


def _body_for_hand(context: Any, hand: str | None) -> str | None:
    if hand == "left":
        return "rh56_left_01"
    if hand == "right":
        return "rh56_right_01"
    return context.body_id
