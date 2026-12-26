"""Extract regime telemetry samples from practice session events (v4 §4.4).

Reads a session's ``raw/events.jsonl`` and builds the round-level
:class:`TelemetrySample` stream the regime builder consumes.  Features the
session never recorded stay ``None`` — the extractor never invents
position-error or time-to-reach values the hardware did not report
(unknown is not wildcard).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rosclaw.memory.rh56_telemetry import (
    CaptureTrack,
    HandTemperatures,
    RoundLinks,
    VerificationFrames,
    available_ns,
    event_hand,
    finite_number,
    health_hands,
    payload_of,
    seconds_ns,
)
from rosclaw.practice.storage.events import read_session

from .features import TelemetrySample

ROUND_RESOLVED = "rps.stress.round.resolved"
HEALTH_CHECK = "health_check"


def load_session_events(session_dir: str | Path) -> list[dict[str, Any]]:
    """Compatibility entry point used by offline evolution experiments."""
    return read_session(session_dir)[1]


def observed_rounds(events: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Use the same measured round starts for regime and choreography."""
    rows = []
    track = CaptureTrack()
    for event in events:
        if event.get("event_type") == ROUND_RESOLVED:
            track.observe(event)
            info = payload_of(event).get("round")
            if isinstance(info, dict) and finite_number(info.get("started_at")):
                if rows and info["started_at"] <= rows[-1][1]["started_at"]:
                    raise ValueError("non-increasing recorded round start")
                rows.append((event, info))
    return rows


def read_hand_session(
    session_dir: str | Path, hand: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Bind the requested hand to a recording before deriving any features."""
    if hand not in {"left", "right"}:
        raise ValueError("invalid hand")
    identity, events = read_session(session_dir)
    fields = (
        "practice_id",
        "session_id",
        "robot_id",
        "task_id",
        "skill_id",
        "tenant_id",
        "project_id",
        "site_id",
        "policy_id",
    )
    scope = {key: identity.get(key) for key in fields}
    for key, value in scope.items():
        if value is None and key not in {"practice_id", "robot_id"}:
            continue
        if not isinstance(value, str) or not value.strip() or value == "unknown":
            raise ValueError(f"missing or invalid {key}")
    body = f"rh56_{hand}_01"
    if identity.get("body_id") not in (None, body, "rh56_rps_robot"):
        raise ValueError("recording body does not match requested hand")
    return {**scope, "body_id": body}, _hand_events(
        events, hand, identity.get("body_id"), strict=True
    )


def _hand_events(
    events: list[dict[str, Any]], hand: str, header: str | None, *, strict: bool
) -> list[dict[str, Any]]:
    if hand not in ("left", "right"):
        raise ValueError("invalid hand")
    links = RoundLinks(events, header)
    selected = []
    for event in events:
        kind = event.get("event_type")
        if kind == "physical_feedback_event" and event_hand(event) != hand:
            continue
        if kind in (
            HEALTH_CHECK,
            ROUND_RESOLVED,
            "rps.stress.round.started",
            "rps.gesture.executed",
        ):
            if event.get("body_id") not in (
                None,
                "rh56_left_01",
                "rh56_right_01",
                "rh56_rps_robot",
            ):
                raise ValueError("unrecognized telemetry body")
            if kind == ROUND_RESOLVED:
                info = payload_of(event).get("round")
                if strict and (
                    not isinstance(info, dict)
                    or not finite_number(info.get("started_at"))
                    or info["started_at"] < 0
                ):
                    raise ValueError("invalid recorded round start")
                owner = links.hand(event)
                if strict and owner is None:
                    raise ValueError("missing recorded round hand")
            else:
                owner = event_hand(event, body_id=header)
            if kind == HEALTH_CHECK and hand not in health_hands(event):
                continue
            if owner and owner != hand:
                continue
        selected.append(event)
    return selected


def extract_samples(
    events: list[dict[str, Any]],
    *,
    hand: str = "right",
) -> list[TelemetrySample]:
    """Round-level samples for one hand from RPS practice events."""
    # Bare event fragments are useful for offline diagnostics. Full
    # recordings require explicit ownership for every resolved round.
    header = next((e for e in events if e.get("event_type") == "practice.session_started"), None)
    selected = _hand_events(events, hand, (header or {}).get("body_id"), strict=header is not None)
    return samples_for_hand(selected, hand)


def samples_for_hand(
    events: list[dict[str, Any]], hand: str, *, joint: str | None = None
) -> list[TelemetrySample]:
    """Measure events already bound by read_hand_session or extract_samples."""
    temperatures = HandTemperatures(events)
    verification = VerificationFrames(events, hand)
    # Matching wall times do not align distinct capture epochs. Streams may
    # have different sequence numbers, but a fused RH56 observation requires
    # one declared UTC clock. Legacy, unlabelled captures do not attest an epoch.
    clock = None
    for item in events:
        kind = item.get("event_type")
        if kind == "physical_feedback_event":
            meta = payload_of(item).get("metadata")
            if (
                item.get("source") != "runtime"
                or not isinstance(meta, dict)
                or meta.get("phase") != "verification"
            ):
                continue
        elif kind not in (HEALTH_CHECK, ROUND_RESOLVED):
            continue
        if item.get("clock_id") is not None:
            current = item["clock_id"], item.get("clock_epoch")
            if clock is not None and clock != current:
                raise ValueError("mixed RH56 clock_id or clock_epoch")
            clock = current

    samples: list[TelemetrySample] = []
    previous_started: float | None = None
    previous_available_ns = 0
    for event, row in observed_rounds(events):
        started = float(row["started_at"])
        start_ns = seconds_ns(started)
        if previous_available_ns > start_ns:
            raise ValueError("resolved round overlaps the next recorded round")
        position, report = verification.measure(event, row, joint)
        if event.get("timestamp_ns") is not None:
            resolved_ns = available_ns(event)
            if event["timestamp_ns"] / 1_000_000_000 < started:
                raise ValueError("round logged before its start")
        else:
            resolved_ns = start_ns
        end = row.get("ended_at")
        if end is not None:
            if not finite_number(end) or end < started:
                raise ValueError("invalid recorded round end")
            resolved_ns = max(resolved_ns, seconds_ns(end))
        previous_available_ns = resolved_ns
        result = str(row.get("result") or "").lower()
        failure = (
            bool(row.get("robot_gesture_failure_reason"))
            or row.get("robot_gesture_verified") is False
        )
        interval = started - previous_started if previous_started is not None else None
        samples.append(
            TelemetrySample(
                timestamp=started,
                temperature_c=temperatures.at(hand, started, before=event),
                position_error=position,
                position_ref=report["event_id"] if position is not None else None,
                position_recorded_at=report["available_ns"] / 1_000_000_000
                if position is not None
                else None,
                verification=report,
                resolved_at=resolved_ns / 1_000_000_000,
                invalid=(result == "invalid"),
                failure=failure,
                action_count=1,
                gesture_interval_sec=interval,
                evidence_ref=event.get("event_id"),
            )
        )
        previous_started = started
    return samples


def latest_session_dir(data_root: str | Path) -> Path:
    root = Path(data_root).expanduser()
    sessions = root / "sessions"
    if not sessions.is_dir():
        raise FileNotFoundError(f"no sessions/ under data root: {root}")
    candidates = sorted(
        path
        for path in sessions.iterdir()
        if path.is_dir() and (path / "raw" / "events.jsonl").is_file()
    )
    if not candidates:
        raise FileNotFoundError(f"no session with raw/events.jsonl under {sessions}")
    return resolve_session_dir(root, candidates[-1].name)


def resolve_session_dir(data_root: str | Path, practice_id: str) -> Path:
    root = Path(data_root).expanduser()
    if not practice_id or practice_id in {".", ".."} or Path(practice_id).name != practice_id:
        raise ValueError("expected a single practice ID")
    sessions = root / "sessions"
    candidate = sessions / practice_id
    if candidate.is_symlink() or sessions.is_symlink():
        raise ValueError("recording directory cannot be a symlink")
    if not candidate.is_dir():
        raise FileNotFoundError(f"practice session not found: {candidate}")
    return candidate


def recorded_regime_inputs(
    directory: Path,
    *,
    hand: str,
    robot_id: str | None = None,
    body_id: str | None = None,
    task_id: str | None = None,
    joint: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[TelemetrySample]]:
    """Bind a single recording before any timing reconstruction or retrieval."""
    scope, events = read_hand_session(directory, hand)
    for key, value in (
        ("practice_id", directory.name),
        ("robot_id", robot_id),
        ("body_id", body_id),
        ("task_id", task_id),
    ):
        if value is not None and scope[key] != value:
            raise ValueError(f"recording does not match requested {key}")
    samples = samples_for_hand(events, hand, joint=joint)
    if not samples:
        raise ValueError("no measured rounds in recording")
    return scope, events, samples


def builder_identity(scope: dict[str, Any], samples: list[TelemetrySample]) -> dict[str, Any]:
    return {
        **{k: v for k, v in scope.items() if k not in ("practice_id", "session_id")},
        "session_started_at": samples[0].timestamp,
    }
