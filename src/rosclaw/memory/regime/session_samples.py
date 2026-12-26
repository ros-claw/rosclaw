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

from rosclaw.memory.rh56_telemetry import HandTemperatures, finite_number, payload_of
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
    for event in events:
        if event.get("event_type") == ROUND_RESOLVED:
            info = payload_of(event).get("round")
            if isinstance(info, dict) and finite_number(info.get("started_at")):
                rows.append((event, info))
    return sorted(rows, key=lambda row: row[1]["started_at"])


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
    for event in events:
        if event.get("event_type") in {HEALTH_CHECK, ROUND_RESOLVED} and event.get(
            "body_id"
        ) not in (None, body, "rh56_rps_robot"):
            raise ValueError("telemetry body does not match requested hand")
    return {**scope, "body_id": body}, events


def extract_samples(
    events: list[dict[str, Any]],
    *,
    hand: str = "right",
) -> list[TelemetrySample]:
    """Round-level samples for one hand from RPS practice events."""
    temperatures = HandTemperatures(events)

    samples: list[TelemetrySample] = []
    previous_started: float | None = None
    for event, row in observed_rounds(events):
        started = float(row["started_at"])
        result = str(row.get("result") or "").lower()
        failure = (
            bool(row.get("robot_gesture_failure_reason"))
            or row.get("robot_gesture_verified") is False
        )
        interval = started - previous_started if previous_started is not None else None
        samples.append(
            TelemetrySample(
                timestamp=started,
                temperature_c=temperatures.at(hand, started),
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
    samples = extract_samples(events, hand=hand)
    if not samples:
        raise ValueError("no measured rounds in recording")
    return scope, events, samples


def builder_identity(scope: dict[str, Any], samples: list[TelemetrySample]) -> dict[str, Any]:
    return {
        **{k: v for k, v in scope.items() if k not in ("practice_id", "session_id")},
        "session_started_at": samples[0].timestamp,
    }
