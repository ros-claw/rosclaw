"""Bridge from LeRobot shadow/proposal rollouts to the full Practice lifecycle."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from rosclaw.contracts.common import canonical_json, fact_time_key
from rosclaw.integrations.lerobot.rollout.state import RolloutStopReason
from rosclaw.practice.config import PracticeSession, PracticeSummary, resolve_data_root
from rosclaw.practice.schemas import SCHEMA_VERSION, PracticeEventEnvelope, utc_from_ns
from rosclaw.practice.storage.catalog import CatalogReadError, PracticeCatalog
from rosclaw.practice.storage.events import RecordingStream, check_event_id, recording_identity
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.storage.snapshot_files import _token
from rosclaw.utils.files import open_directory, parse_json_object, publish_bytes, read_regular_file


@contextmanager
def _import_session(
    layout: PracticeLayout, catalog: PracticeCatalog, practice_id: str,
) -> Iterator[None]:
    """Roll back only our freshly reserved offline projection if indexing fails."""
    with open_directory(layout.sessions_dir.absolute(), create=True) as parent:
        directory = layout.session_dir(practice_id).name
        os.mkdir(directory, mode=0o700, dir_fd=parent)
        reserved = os.stat(directory, dir_fd=parent, follow_symlinks=False)
        try:
            layout.create_session_dirs(practice_id)
            with catalog.import_recording():
                yield
        except BaseException:
            current = os.stat(directory, dir_fd=parent, follow_symlinks=False)
            if os.path.samestat(reserved, current):
                shutil.rmtree(directory, dir_fd=parent)
            raise


def _verify_steps(events: list[dict[str, Any]]) -> None:
    """A proposal must refer to one earlier observation in the same worker session."""
    worker = None
    observations: dict[str, str] = {}
    proposals: dict[str, str] = {}
    completed: set[str] = set()
    actions: set[str] = set()
    for row in events:
        kind, payload = row["event_type"], row.get("payload", {})
        if kind == "rollout.session.created":
            if worker is not None:
                raise ValueError("Multiple worker sessions in one rollout")
            worker = payload.get("session_id")
        if kind in {"execution.feedback.verified", "execution.step.completed"}:
            ref = payload.get("proposal_id")
            if (
                not isinstance(ref, str)
                or ref not in proposals
                or row.get("frame_id") not in (None, proposals[ref])
                or ref in completed
            ):
                raise ValueError("Unbound rollout feedback")
            if kind == "execution.step.completed":
                if not isinstance(payload.get("result"), dict):
                    raise ValueError("Missing fixture result")
                completed.add(ref)
        if kind not in {"rollout.observation.validated", "rollout.policy.inference"}:
            continue
        frame = row.get("frame_id")
        if not isinstance(frame, str) or not frame.isdecimal() or str(int(frame)) != frame:
            raise ValueError("Missing or ambiguous rollout frame")
        if not isinstance(worker, str) or not worker.strip():
            raise ValueError("Missing worker session in rollout")
        if kind == "rollout.observation.validated":
            snapshot = payload.get("snapshot")
            if (
                not isinstance(snapshot, dict)
                or snapshot.get("session_id") != worker
                or frame in observations
            ):
                raise ValueError("Ambiguous rollout observation")
            observations[frame] = row["event_id"]
            continue
        proposal = payload.get("inference")
        if not isinstance(proposal, dict):
            raise ValueError("Missing rollout proposal")
        ref = proposal.get("proposal_id")
        policy = proposal.get("policy")
        if (
            not isinstance(ref, str)
            or not ref.strip()
            or ref in proposals
            or row.get("action_id") != ref
            or frame not in observations
            or frame in actions
            or row.get("parent_event_id") != observations[frame]
            or proposal.get("session_id") != worker
            or type(proposal.get("step_index")) is not int
            or proposal["step_index"] != int(frame)
            or not isinstance(policy, dict)
            or policy.get("path") != row.get("policy_id")
        ):
            raise ValueError("Rollout proposal does not match the observation")
        proposals[ref] = frame
        actions.add(frame)


def _verified_events(
    raw: bytes, result: dict[str, Any], requested_id: str | None
) -> list[dict[str, Any]]:
    """Read the completed proposal trace, including its terminal outcome."""
    rows = [parse_json_object(line) for line in raw.splitlines() if line.strip()]
    if not rows or rows[-1].get("event_type") != "episode.summary":
        raise ValueError("Incomplete rollout trace")
    recording_identity({"practice_id": requested_id}, [result, *rows])
    first = rows[0]
    seen: set[str] = set()
    previous_source = None
    required = {
        "event_id",
        "timestamp_ns",
        "timestamp_utc",
        "schema_version",
        "session_id",
        "episode_id",
    }
    for sequence, row in enumerate(rows, 1):
        event = PracticeEventEnvelope.model_validate(row, strict=True)
        if (
            not required <= row.keys()
            or event.schema_version != SCHEMA_VERSION
            or event.sequence_id != sequence
            or event.session_id is None
            or event.episode_id is None
            or any(
                row.get(k) != first.get(k)
                for k in (
                    "body_id",
                    "task_id",
                    "policy_id",
                    "skill_id",
                    "clock_id",
                    "stream_id",
                    "clock_epoch",
                )
            )
            or (
                previous_source is not None
                and event.source_timestamp_ns is not None
                and event.source_timestamp_ns < previous_source
            )
            or event.quality.get("evidence_domain", "FIXTURE") != "FIXTURE"
            or (event.parent_event_id is not None and event.parent_event_id not in seen)
            or (event.event_type == "episode.summary" and sequence != len(rows))
            or fact_time_key(event.timestamp_utc) != fact_time_key(utc_from_ns(event.timestamp_ns))
        ):
            raise ValueError(f"Inconsistent rollout event {sequence}")
        check_event_id(event.event_id, seen)
        if event.source_timestamp_ns is not None:
            previous_source = event.source_timestamp_ns
    _verify_steps(rows)
    if result.get("body_id") not in (None, first.get("body_id")):
        raise ValueError("Rollout body mismatch")
    reason = RolloutStopReason(result.get("stop_reason"))
    expected = {
        "outcome": reason.value,
        "success": reason == RolloutStopReason.COMPLETED,
        "event_count": len(rows) - 1,
        "metrics": result.get("metrics", {}),
        "hardware_actions_executed": 0,
    }
    payload = rows[-1].get("payload") or {}
    if (
        canonical_json({k: payload.get(k) for k in expected}) != canonical_json(expected)
        or canonical_json(result.get("hardware_actions_executed", 0)) != "0"
        or (reason == RolloutStopReason.COMPLETED and len(rows) == 1)
    ):
        raise ValueError("Rollout result does not match its terminal summary")
    return rows


def finalize_rollout_practice_session(
    trace_path: str | Path,
    rollout_result: dict[str, Any],
    *,
    data_root: str | Path | None = None,
    practice_id: str | None = None,
) -> str:
    """Import a rollout JSONL trace into the Practice lifecycle.

    Returns the generated ``practice_id``.
    """
    raw = read_regular_file(Path(trace_path).absolute())
    events = _verified_events(raw, rollout_result, practice_id)
    first, last = events[0], events[-1]
    practice_id = _token(first["practice_id"], "practice ID")
    session_id = _token(first["session_id"], "session ID")
    episode_id = _token(first["episode_id"], "episode ID")
    robot_id = first["robot_id"]
    body_id = first.get("body_id")
    task_id = first.get("task_id") or rollout_result.get("task_id") or "lerobot_rollout"
    policy_id = first.get("policy_id") or rollout_result.get("policy_id")
    start_time_ns, end_time_ns = first["timestamp_ns"], last["timestamp_ns"]
    duration_ms = (end_time_ns - start_time_ns) / 1e6
    if duration_ms < 0:
        raise ValueError("Rollout time regressed")
    start_time_utc = utc_from_ns(start_time_ns)
    layout = PracticeLayout(resolve_data_root(data_root))
    session_dir = layout.session_dir(practice_id)
    target_events = layout.events_jsonl_path(practice_id)

    stop_reason = RolloutStopReason(rollout_result["stop_reason"])
    end_time_utc = utc_from_ns(end_time_ns)
    session = PracticeSession(
        practice_id=practice_id,
        robot_id=robot_id,
        task_id=task_id,
        task_name=task_id,
        skill_id=first.get("skill_id"),
        session_dir=session_dir,
        start_time_ns=start_time_ns,
        start_time_utc=start_time_utc,
        robot_type=None,
        session_id=session_id,
        episode_id=episode_id,
        metadata={
            "body_id": body_id,
            "policy_id": policy_id,
            "source": "lerobot_rollout",
            "stop_reason": stop_reason.value,
            "evidence_domain": "FIXTURE",
        },
    )

    outcome = "SUCCESS" if stop_reason == RolloutStopReason.COMPLETED else "FAILED"
    summary = PracticeSummary(
        practice_id=practice_id,
        robot_id=robot_id,
        outcome=outcome,
        reward=None,
        duration_ms=duration_ms,
        event_count=len(events),
        end_time_utc=end_time_utc,
        failure_labels=rollout_result.get("errors", []),
        seekdb_committed=False,
    )

    sources = {row["source"]: True for row in events}
    with (
        PracticeCatalog(layout.catalog_db_path, event_batch_size=1) as catalog,
        _import_session(layout, catalog, practice_id),
    ):
        catalog.claim_practice(
            {
                "practice_id": practice_id,
                "session_id": session_id,
                "episode_id": episode_id,
                "robot_id": robot_id,
                "robot_type": session.robot_type,
                "task_id": task_id,
                "task_name": task_id,
                "skill_id": session.skill_id,
                "start_time": start_time_utc,
                "end_time": end_time_utc,
                "duration_ms": duration_ms,
                "outcome": outcome,
                "reward": None,
                "manifest_path": str(layout.manifest_path(practice_id)),
                "events_jsonl_path": str(target_events),
                "replay_path": None,
                "failure_report_path": None,
                "seekdb_committed": 0,
            }
        )
        catalog.insert_session(
            {
                "session_id": session_id,
                "practice_id": practice_id,
                "body_id": body_id,
                "task_name": task_id,
                "started_at": start_time_utc,
                "ended_at": end_time_utc,
                "status": "closed",
                "outcome": outcome,
                "event_count": len(events),
                "metadata": session.metadata,
            }
        )
        catalog.insert_episode(
            {
                "episode_id": episode_id,
                "session_id": session_id,
                "body_id": body_id,
                "skill_id": session.skill_id,
                "policy_id": policy_id,
                "started_at": start_time_utc,
                "ended_at": end_time_utc,
                "outcome": outcome,
                "success": stop_reason == "completed",
                "failure_labels": summary.failure_labels,
                "metrics": rollout_result.get("metrics", {}),
            }
        )

        for event in events:
            catalog.insert_envelope(PracticeEventEnvelope.model_validate(event, strict=True))
        with open_directory(target_events.absolute().parent) as directory:
            publish_bytes(directory, target_events.name, raw, replace=False)
        layout.write_episode_json(practice_id, session, summary, sources=sources)
        layout.write_timeline_jsonl(practice_id, events)

        frames_path = _write_frames_episode(
            layout,
            practice_id,
            events,
            robot_id=robot_id,
            task_id=task_id,
            policy_path=policy_id or "",
            episode_id=episode_id,
        )
        layout.write_manifest(session, summary=summary, sources=sources)
        records = layout.primary_records(
            session, created_at=end_time_utc, frames=frames_path is not None,
        )
        for record in records:
            catalog.insert_artifact_v2(record)
        if not catalog.update_session(session_id, {"artifact_count": len(records)}):
            raise ValueError("Rollout session disappeared before publication")

    return practice_id


def _write_frames_episode(
    layout: PracticeLayout,
    practice_id: str,
    events: list[dict[str, Any]],
    *,
    robot_id: str,
    task_id: str,
    policy_path: str,
    episode_id: str,
) -> Path | None:
    """Build a frame-level normalized episode JSON from rollout trace events.

    Pairs ``rollout.observation.validated`` snapshots with the following
    ``rollout.policy.inference`` proposal for the same step and writes
    ``frames_episode.json`` in the normalized-episode schema accepted by
    ``rosclaw practice export --format lerobot``.  Returns ``None`` when no
    frames can be built.
    """
    doc = _project_frames(
        practice_id, events, robot_id=robot_id, task_id=task_id,
        policy_path=policy_path, episode_id=episode_id,
    )
    if doc is None:
        return None
    path = layout.frames_episode_path(practice_id)
    content = json.dumps(doc, ensure_ascii=False, allow_nan=False).encode()
    with open_directory(path.absolute().parent) as directory:
        publish_bytes(directory, path.name, content, replace=False)
    return path


def verify_rollout_frames(path: Path, content: bytes, document: dict[str, Any]) -> None:
    """Check the actual input bytes and reproduce every frame from the sealed proposal trace."""
    path = path.absolute()
    layout = PracticeLayout(path.parents[2]) if len(path.parents) >= 3 else None
    pid = path.parent.name
    if layout is None or path != layout.frames_episode_path(pid):
        raise ValueError("missing rollout recording")
    try:
        with PracticeCatalog.recording_snapshot(layout.data_root, layout.catalog_db_path) as catalog:
            record = layout.snapshot_record(catalog, pid)
            frames = catalog.get_artifact_v2(f"{pid}_frames_episode_json")
            if (
                not record or not frames or not record.get("seals")
                or record.get("evidence_domain") != "FIXTURE"
                or frames.get("artifact_type") != "frames_episode_json"
                or frames.get("session_id") != record.get("session_id")
                or frames.get("episode_id") != record.get("episode_id")
                or frames.get("sha256") != hashlib.sha256(content).hexdigest()
                or frames.get("size_bytes") != len(content)
            ):
                raise ValueError("unbound rollout frames")
            layout.local_reference(path, frames.get("path"))
    except CatalogReadError as exc:
        raise ValueError("invalid rollout catalog") from exc

    events = list(RecordingStream(record).events())
    expected = _project_frames(
        pid, events, robot_id=record["robot_id"], task_id=record["task_id"],
        policy_path=record.get("policy_id") or "", episode_id=record["episode_id"],
    )
    if canonical_json(expected) != canonical_json(document):
        raise ValueError("rollout frames disagree with recorded observations or proposals")


def _project_frames(
    practice_id: str, events: list[dict[str, Any]], *, robot_id: str, task_id: str,
    policy_path: str, episode_id: str,
) -> dict[str, Any] | None:
    observations: dict[int, dict[str, Any]] = {}
    actions: dict[int, dict[str, Any]] = {}
    feedback: dict[str, dict[str, Any]] = {}
    step_timestamps: dict[int, int] = {}
    references: dict[int, dict[str, Any]] = {}
    for ev in events:
        etype = ev.get("event_type", "")
        payload = ev.get("payload", {}) or {}
        if etype == "execution.step.completed":
            feedback[payload["proposal_id"]] = payload["result"]
            continue
        frame_id = ev.get("frame_id")
        try:
            step = int(frame_id) if frame_id is not None else -1
        except (TypeError, ValueError):
            step = -1
        if step < 0:
            continue
        if etype == "rollout.observation.validated":
            observations[step] = payload.get("snapshot", {}) or {}
            references.setdefault(step,{})["observation_event_id"] = ev.get("event_id")
            ts = ev.get("timestamp_ns")
            if isinstance(ts, int):
                step_timestamps.setdefault(step, ts)
        elif etype == "rollout.policy.inference":
            actions[step] = payload.get("inference", {}) or {}
            references.setdefault(step,{})["proposal_event_id"] = ev.get("event_id")

    steps = sorted(set(observations) & set(actions))
    if not steps:
        return None

    first_ts = step_timestamps.get(steps[0]) or (events[0].get("timestamp_ns", 0) if events else 0)
    # Real inter-step spacing from trace timestamps (fallback to 5 Hz spacing).
    if len(steps) > 1 and steps[0] in step_timestamps and steps[-1] in step_timestamps:
        span_sec = (step_timestamps[steps[-1]] - step_timestamps[steps[0]]) / 1e9
        fps = (len(steps) - 1) / span_sec if span_sec > 0 else 5.0
    else:
        fps = 5.0

    frames: list[dict[str, Any]] = []
    for out_index, step in enumerate(steps):
        snapshot = observations[step]
        proposal = actions[step]
        features = snapshot.get("features", {}) or {}
        state_feature = features.get("observation.state", {}) or {}
        action_block = proposal.get("action", {}) or {}
        step_ts = step_timestamps.get(step, first_ts)

        frame: dict[str, Any] = {
            "frame_index": out_index,
            "timestamp": max(0.0, (step_ts - first_ts) / 1e9),
            "observation": {
                "state": [float(v) for v in state_feature.get("values", [])],
                "images": {},
            },
            "action": [float(v) for v in action_block.get("values", [])],
            "metadata": {
                **references[step],
                "step_index": step,
                "proposal_id": proposal.get("proposal_id"),
                "sandbox_decision": None,
            },
        }
        # Physical telemetry channels (Gate B / P5 §10.1).
        for feature_key, frame_key in (
            ("observation.current", "motor_current"),
            ("observation.temperature", "joint_temperature"),
            ("observation.force", "force_torque"),
        ):
            channel = features.get(feature_key, {}) or {}
            values = channel.get("values")
            if isinstance(values, list) and values:
                frame["observation"][frame_key] = [float(v) for v in values]
        status_feature = features.get("observation.status", {}) or {}
        status_values = status_feature.get("values")
        if isinstance(status_values, list) and status_values:
            frame["observation"]["contact"] = [bool(int(v) & 0x01) for v in status_values]

        # Synthetic feedback belongs to a proposal. It cannot replace pre-action state.
        ref = proposal.get("proposal_id")
        if ref in feedback:
            frame["metadata"]["fixture_feedback"] = feedback[ref]
        frames.append(frame)

    return {
        "schema_version": "rosclaw.practice.episode.normalized.v2",
        "episode_id": episode_id,
        "robot": {
            "robot_id": robot_id,
            "policy_path": policy_path,
        },
        "task": {"text": task_id},
        "fps": round(fps, 3),
        "frames": frames,
        "metadata": {
            "practice_id": practice_id,
            "source": "lerobot_rollout",
            "evidence_domain": "FIXTURE",
            "event_count": len(events),
            "first_timestamp_ns": first_ts,
        },
    }
