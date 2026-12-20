"""EpisodeRecorder — Unified practice event capture and artifact management.

Sprint 7: Subscribes to sandbox, provider, runtime, skill, and critic events;
assembles them into PraxisEvent records; writes artifact directories;
publishes enriched praxis.recorded for Memory ingestion.

Forwards-compatible: stub-subscribes to future topics (provider.inference.completed,
critic.success.detected, sandbox.episode.finished) that will be implemented in
later sprints.
"""

import json
import logging
import math
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from rosclaw.core.event_bus import Event, EventBus, EventPriority
from rosclaw.core.lifecycle import LifecycleMixin
from rosclaw.core.outcome import finite_reward, success_consistent, valid_judgment
from rosclaw.core.types import PraxisEvent, RobotState

logger = logging.getLogger("rosclaw.practice.episode_recorder")

_MAX_ARTIFACT_RECORD_BYTES = 1024 * 1024


def _bounded_artifact_line(entry: dict[str, Any]) -> str:
    """Serialize one artifact record without allowing a single-line disk blow-up."""
    line = json.dumps(entry, default=str)
    size = len((line + "\n").encode("utf-8"))
    if size <= _MAX_ARTIFACT_RECORD_BYTES:
        return line
    raw_result: Any = entry.get("result")
    result: dict[str, Any] = raw_result if isinstance(raw_result, dict) else {}
    bounded = json.dumps(
        {
            "phase": str(entry.get("phase", ""))[:256],
            "timestamp": str(entry.get("timestamp", ""))[:128],
            "persistence_truncated": True,
            "original_size_bytes": size,
            "result_summary": {
                "status": str(result.get("status", ""))[:256],
                "reason": str(result.get("reason", ""))[:1024],
                "keys": [str(key)[:128] for key in list(result)[:50]],
            },
        },
        default=str,
    )
    if len((bounded + "\n").encode("utf-8")) > _MAX_ARTIFACT_RECORD_BYTES:
        return json.dumps(
            {"persistence_truncated": True, "original_size_bytes": size},
            separators=(",", ":"),
        )
    return bounded


@dataclass
class _EpisodeBuffer:
    """In-flight episode state collected from multiple event sources."""

    episode_id: str
    robot_id: str = "default_robot"
    created_at: float = field(default_factory=time.time)
    last_event_at: float = field(default_factory=time.time)

    # Collected from individual events
    semantic_intent: str | None = None
    llm_cot: str | None = None
    initial_state: dict | None = None
    final_state: dict | None = None
    trajectory: list[dict] = field(default_factory=list)
    provider_traces: list[dict] = field(default_factory=list)
    sandbox_actions: list[dict] = field(default_factory=list)
    sandbox_blocked: bool = False
    sandbox_block_reason: str | None = None
    runtime_failed: bool = False
    runtime_error: str | None = None
    critic_reward: float | None = None
    critic_status: str | None = None
    skill_failed: bool = False
    praxis_status: str | None = None
    praxis_reward: float | None = None
    praxis_pending: bool = False
    duration_sec: float | None = None
    # CRITICAL FIX: agent_request stores the original user/agent request for full traceability
    agent_request: dict[str, Any] | None = None

    # Tracking which events have arrived
    received_events: set = field(default_factory=set)

    def is_complete(self) -> bool:
        """Check if minimum expected events have arrived."""
        return {"skill.execution.start", "skill.execution.complete"}.issubset(self.received_events)

    def consistent_result(self, result: Any) -> bool:
        """Older PID records used error for a measured absolute position residual."""
        if self.semantic_intent == "pid_move" and isinstance(result, dict) and "error" in result:
            request = self.agent_request if isinstance(self.agent_request, dict) else {}
            params = request.get("parameters")
            target = params.get("target") if isinstance(params, dict) else None
            position, residual = result.get("final_position"), result["error"]
            if finite_reward(target) and finite_reward(position) and finite_reward(residual):
                if not math.isclose(
                    abs(float(position) - float(target)),
                    float(residual),
                    rel_tol=1e-9,
                    abs_tol=1e-12,
                ):
                    return False
                result = {k: v for k, v in result.items() if k != "error"}
        return success_consistent(result)


class EpisodeRecorder(LifecycleMixin):
    """
    Records robot practice episodes by subscribing to EventBus topics,
    buffering events per episode, and writing artifact directories.

    Subscribes to existing topics (skill.execution.*, praxis.completed/failed,
    firewall.action_blocked, safety.violation, agent.response) and stubs for
    future topics (provider.inference.completed, critic.success.detected,
    sandbox.episode.finished).

    On episode completion publishes ``praxis.recorded`` with full context
    for MemoryInterface ingestion.
    """

    # Topics that exist today
    _ACTIVE_TOPICS = [
        "skill.execution.start",
        "skill.execution.complete",
        "praxis.completed",
        "praxis.failed",
        "firewall.action_blocked",
        "safety.violation",
        "agent.command",
        "agent.response",
    ]

    # Topics from future sprints — subscribed as no-op stubs for forward compat
    _STUB_TOPICS = [
        "rosclaw.provider.inference.completed",
        "rosclaw.critic.success.detected",
        "rosclaw.sandbox.episode.finished",
    ]

    _EPISODE_TIMEOUT_SEC = 300.0

    def __init__(
        self,
        robot_id: str,
        event_bus: EventBus | None,
        artifact_base_dir: str = "~/.rosclaw/artifacts",
        seekdb_bridge: Any | None = None,
        sense_runtime: Any | None = None,
    ):
        super().__init__()
        self._robot_id = robot_id
        self._event_bus = event_bus
        self._artifact_base = Path(artifact_base_dir).expanduser()
        self._seekdb_bridge = seekdb_bridge
        self._sense_runtime = sense_runtime
        self._buffers: dict[str, _EpisodeBuffer] = {}
        self._counter_file = self._artifact_base / "episode_counter.json"
        self._practice_adapter: Any | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _do_initialize(self) -> None:
        self._artifact_base.mkdir(parents=True, exist_ok=True)

        if self._sense_runtime is not None:
            try:
                from rosclaw.sense.adapters.practice_writer import PracticeWriterAdapter

                self._practice_adapter = PracticeWriterAdapter(self._sense_runtime)
            except Exception:
                logger.warning("Failed to initialize PracticeWriterAdapter", exc_info=True)

        if self._event_bus is None:
            print(
                f"[EpisodeRecorder] Initialized in read-only mode for {self._robot_id}, "
                f"artifacts={self._artifact_base}"
            )
            return

        self._topic_handlers: dict[str, Callable[[Event], None]] = {
            "skill.execution.start": self._on_skill_start,
            "skill.execution.complete": self._on_skill_complete,
            "praxis.completed": self._on_praxis_completed,
            "praxis.failed": self._on_praxis_failed,
            "firewall.action_blocked": self._on_firewall_blocked,
            "safety.violation": self._on_safety_violation,
            "agent.command": self._on_agent_command,
            "agent.response": self._on_agent_response,
            "practice.session_started": self._on_practice_session_started,
            "practice.session_finished": self._on_practice_session_finished,
            # Future topics — no-op stubs
            "rosclaw.provider.inference.completed": self._on_provider_inference,
            "rosclaw.critic.success.detected": self._on_critic_success,
            "rosclaw.sandbox.episode.finished": self._on_sandbox_episode_finished,
        }

        for topic, handler in self._topic_handlers.items():
            self._event_bus.subscribe(topic, handler)

        print(
            f"[EpisodeRecorder] Initialized for {self._robot_id}, artifacts={self._artifact_base}"
        )

    def _do_stop(self) -> None:
        if self._event_bus is not None and hasattr(self, "_topic_handlers"):
            for topic, handler in self._topic_handlers.items():
                self._event_bus.unsubscribe(topic, handler)

        # Finalize any remaining buffers
        for episode_id in list(self._buffers.keys()):
            self._finalize_episode(episode_id, reason="shutdown")

    # ------------------------------------------------------------------
    # Episode ID / counter
    # ------------------------------------------------------------------

    def _next_episode_id(self) -> str:
        counter: dict[str, Any] = {"next_sequence": 1}
        if self._counter_file.exists():
            try:
                with open(self._counter_file, encoding="utf-8") as f:
                    counter = json.load(f)
            except (json.JSONDecodeError, OSError):
                pass
        seq = counter.get("next_sequence", 1)
        counter["next_sequence"] = seq + 1
        with open(self._counter_file, "w", encoding="utf-8") as f:
            json.dump(counter, f)
        return f"ep_{seq:04d}"

    _EPISODE_ID_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9_-]")
    _EPISODE_ID_MAX_LEN = 128

    @classmethod
    def _sanitize_episode_id(cls, value: str) -> str:
        """Strip any characters that could enable path traversal (CWE-22).

        Episode IDs are used as directory names under the artifact base;
        untrusted event payloads may attempt "../" escapes or absolute paths.
        Only allow a conservative alphanumeric/underscore/hyphen alphabet.
        """
        cleaned = cls._EPISODE_ID_SANITIZE_RE.sub("", value)[: cls._EPISODE_ID_MAX_LEN]
        return cleaned

    def _extract_episode_id(self, payload: dict) -> str:
        for key in ("episode_id", "correlation_id", "practice_id", "request_id"):
            if key in payload and payload[key]:
                sanitized = self._sanitize_episode_id(str(payload[key]))
                if sanitized:
                    return sanitized
        return self._next_episode_id()

    def _get_or_create_buffer(self, episode_id: str) -> _EpisodeBuffer:
        if episode_id not in self._buffers:
            self._buffers[episode_id] = _EpisodeBuffer(
                episode_id=episode_id,
                robot_id=self._robot_id,
            )
        return self._buffers[episode_id]

    # ------------------------------------------------------------------
    # Event handlers — active topics
    # ------------------------------------------------------------------

    def _on_skill_start(self, event: Event) -> None:
        payload = event.payload if isinstance(event.payload, dict) else {}
        episode_id = self._extract_episode_id(payload)
        buf = self._get_or_create_buffer(episode_id)
        buf.received_events.add("skill.execution.start")
        buf.semantic_intent = payload.get("skill_name", buf.semantic_intent)
        buf.initial_state = payload.get("initial_state", payload.get("state"))
        # CRITICAL FIX: capture the original agent request for artifact traceability
        if "agent_request" in payload:
            buf.agent_request = payload["agent_request"]
        elif "parameters" in payload:
            buf.agent_request = {
                "skill_name": payload.get("skill_name"),
                "parameters": payload.get("parameters"),
            }
        start_entry = {
            "phase": "start",
            "timestamp": time.time(),
            "skill_name": payload.get("skill_name"),
            "parameters": payload.get("parameters"),
        }
        if self._practice_adapter is not None:
            try:
                start_entry = self._practice_adapter.apply(start_entry)
            except Exception:
                logger.warning("PracticeWriterAdapter failed for start entry", exc_info=True)
        buf.trajectory.append(start_entry)
        buf.last_event_at = time.time()

    def _on_skill_complete(self, event: Event) -> None:
        payload = event.payload if isinstance(event.payload, dict) else {}
        episode_id = self._extract_episode_id(payload)
        buf = self._get_or_create_buffer(episode_id)
        buf.received_events.add("skill.execution.complete")
        buf.final_state = payload.get("final_state", payload.get("state"))
        buf.praxis_pending = bool(payload.get("praxis_pending", False))
        result = payload.get("result", {})
        if not buf.consistent_result(result):
            buf.skill_failed = True
        duration = payload.get("duration_sec")
        if duration is None and buf.created_at:
            duration = time.time() - buf.created_at
        buf.duration_sec = duration
        buf.trajectory.append(
            {
                "phase": "complete",
                "timestamp": time.time(),
                "result": result,
                "duration_sec": duration,
            }
        )
        buf.last_event_at = time.time()
        # Finalization waits for a critic or explicit praxis terminal event so
        # that skill output is not mistaken for an evaluated physical outcome.
        if buf.critic_status and buf.is_complete() and not buf.praxis_pending:
            self._finalize_episode(episode_id, reason="critic_terminal")

    def _on_praxis_completed(self, event: Event) -> None:
        """External praxis.completed handler (fallback for non-skill paths)."""
        payload = event.payload if isinstance(event.payload, dict) else {}
        episode_id = self._extract_episode_id(payload)
        buf = self._get_or_create_buffer(episode_id)
        buf.received_events.add("praxis.completed")
        outcome = payload.get("outcome", {})
        if isinstance(outcome, dict) and outcome.get("status") == "FIXTURE_COMPLETED":
            buf.praxis_status, buf.praxis_reward = "FIXTURE_COMPLETED", 0.0
        elif success_consistent(outcome) and finite_reward(outcome.get("reward", 1.0)):
            buf.praxis_status, buf.praxis_reward = "success", outcome.get("reward", 1.0)
        else:
            buf.praxis_status, buf.praxis_reward = "failure", -1.0
        buf.last_event_at = time.time()
        self._finalize_episode(episode_id)

    def _on_praxis_failed(self, event: Event) -> None:
        """External praxis.failed handler (fallback for non-skill paths)."""
        payload = event.payload if isinstance(event.payload, dict) else {}
        episode_id = self._extract_episode_id(payload)
        buf = self._get_or_create_buffer(episode_id)
        buf.received_events.add("praxis.failed")
        outcome = payload.get("outcome", {})
        buf.praxis_status = "failure"
        reward = outcome.get("reward") if isinstance(outcome, dict) else None
        buf.praxis_reward = reward if finite_reward(reward) and reward <= 0 else -1.0
        buf.runtime_error = payload.get("error_log", buf.runtime_error)
        buf.last_event_at = time.time()
        self._finalize_episode(episode_id)

    def _on_firewall_blocked(self, event: Event) -> None:
        payload = event.payload if isinstance(event.payload, dict) else {}
        episode_id = self._extract_episode_id(payload)
        buf = self._get_or_create_buffer(episode_id)
        buf.received_events.add("firewall.action_blocked")
        buf.sandbox_blocked = True
        violations = payload.get("violations", [])
        if violations and isinstance(violations[0], dict):
            buf.sandbox_block_reason = violations[0].get("description", "blocked")
        elif violations:
            buf.sandbox_block_reason = str(violations[0])
        else:
            buf.sandbox_block_reason = "blocked"
        buf.sandbox_actions.append(
            {
                "timestamp": time.time(),
                "action": payload.get("action", "unknown"),
                "blocked": True,
                "reason": buf.sandbox_block_reason,
            }
        )
        buf.last_event_at = time.time()
        # The block is evidence, not the terminal event. Runtime publishes
        # skill completion, critic, and praxis.failed after this point.

    def _on_safety_violation(self, event: Event) -> None:
        payload = event.payload if isinstance(event.payload, dict) else {}
        episode_id = self._extract_episode_id(payload)
        buf = self._get_or_create_buffer(episode_id)
        buf.received_events.add("safety.violation")
        buf.sandbox_blocked = True
        violations = payload.get("violations", [])
        buf.sandbox_block_reason = (
            "; ".join(violations) if isinstance(violations, list) else str(violations)
        ) or "safety violation"
        buf.last_event_at = time.time()
        # Wait for the terminal praxis event so the artifact retains the
        # complete safety, critic, and execution context.

    def _on_agent_command(self, event: Event) -> None:
        """Capture agent command for episode semantic intent."""
        payload = event.payload if isinstance(event.payload, dict) else {}
        episode_id = self._extract_episode_id(payload)
        buf = self._get_or_create_buffer(episode_id)
        buf.received_events.add("agent.command")
        # Prefer explicit agent_request, fallback to instruction or action
        buf.semantic_intent = (
            payload.get("agent_request")
            or payload.get("instruction")  # noqa: W503
            or payload.get("action")  # noqa: W503
            or buf.semantic_intent  # noqa: W503
        )
        buf.llm_cot = payload.get("cot", payload.get("reasoning", buf.llm_cot))
        buf.initial_state = payload.get("initial_state", buf.initial_state)
        buf.last_event_at = time.time()

    def _on_agent_response(self, event: Event) -> None:
        payload = event.payload if isinstance(event.payload, dict) else {}
        episode_id = self._extract_episode_id(payload)
        buf = self._get_or_create_buffer(episode_id)
        buf.received_events.add("agent.response")
        # Provider capability trace
        buf.provider_traces.append(
            {
                "timestamp": time.time(),
                "status": payload.get("status"),
                "is_safe": payload.get("is_safe"),
                "request_id": payload.get("request_id"),
            }
        )
        buf.last_event_at = time.time()

    def _on_practice_session_started(self, event: Event) -> None:
        """Capture PracticeCoordinator session start."""
        payload = event.payload if isinstance(event.payload, dict) else {}
        episode_id = self._extract_episode_id(payload)
        buf = self._get_or_create_buffer(episode_id)
        buf.received_events.add("practice.session_started")
        buf.robot_id = payload.get("robot_id", self._robot_id)
        buf.semantic_intent = (
            payload.get("semantic_intent") or payload.get("task_name") or buf.semantic_intent
        )
        buf.initial_state = payload.get("initial_state", buf.initial_state)
        buf.last_event_at = time.time()

    def _on_practice_session_finished(self, event: Event) -> None:
        """Capture PracticeCoordinator session end and finalize."""
        payload = event.payload if isinstance(event.payload, dict) else {}
        episode_id = self._extract_episode_id(payload)
        buf = self._get_or_create_buffer(episode_id)
        buf.received_events.add("practice.session_finished")
        buf.robot_id = payload.get("robot_id", buf.robot_id)
        outcome = payload.get("outcome", "UNKNOWN")
        buf.praxis_status = outcome.lower()
        buf.praxis_reward = payload.get("reward", 0.0)
        duration_ms = payload.get("duration_ms")
        if duration_ms is not None:
            buf.duration_sec = duration_ms / 1000.0
        buf.last_event_at = time.time()
        self._finalize_episode(episode_id)

    # ------------------------------------------------------------------
    # Event handlers — stub topics (future sprints)
    # ------------------------------------------------------------------

    def _on_provider_inference(self, event: Event) -> None:
        """Stub for rosclaw.provider.inference.completed (Sprint 5)."""
        payload = event.payload if isinstance(event.payload, dict) else {}
        episode_id = self._extract_episode_id(payload)
        buf = self._get_or_create_buffer(episode_id)
        buf.received_events.add("rosclaw.provider.inference.completed")
        buf.semantic_intent = payload.get("intent", buf.semantic_intent)
        buf.llm_cot = payload.get("cot", payload.get("reasoning", buf.llm_cot))
        buf.provider_traces.append(
            {
                "timestamp": time.time(),
                "model": payload.get("model"),
                "tokens": payload.get("tokens"),
                "latency_ms": payload.get("latency_ms"),
            }
        )
        buf.last_event_at = time.time()

    def _on_critic_success(self, event: Event) -> None:
        """Capture a critic terminal result and finalize standalone skills."""
        payload = event.payload if isinstance(event.payload, dict) else {}
        success = payload.get("success")
        if type(success) is not bool:
            return
        status = payload.get("status", "SUCCESS" if success else "FAILED")
        reward = payload.get("reward", 1.0 if success else 0.0)
        identity = (
            payload.get("episode_id") or payload.get("correlation_id") or payload.get("practice_id")
        )
        if (
            not valid_judgment(identity, status, reward, payload)
            or success != (status == "SUCCESS")
            or (not success and reward > 0)
        ):
            return
        episode_id = self._extract_episode_id(payload)
        buf = self._get_or_create_buffer(episode_id)
        buf.received_events.add("rosclaw.critic.success.detected")
        buf.critic_reward = reward
        buf.critic_status = status
        buf.last_event_at = time.time()
        if buf.is_complete() and not buf.praxis_pending:
            self._finalize_episode(episode_id, reason="critic_terminal")

    def _on_sandbox_episode_finished(self, event: Event) -> None:
        """Capture a physics-backed sandbox terminal outcome."""
        payload = event.payload if isinstance(event.payload, dict) else {}
        episode_id = self._extract_episode_id(payload)
        buf = self._get_or_create_buffer(episode_id)
        buf.received_events.add("rosclaw.sandbox.episode.finished")
        if payload.get("final_state"):
            buf.final_state = payload["final_state"]
        success = payload.get("success") is True
        buf.praxis_status = "success" if success else "failure"
        raw_reward = payload.get("reward")
        if (
            isinstance(raw_reward, bool)
            or not isinstance(raw_reward, (int, float))
            or not math.isfinite(float(raw_reward))
        ):
            raw_reward = 1.0 if success else -1.0
        buf.praxis_reward = float(raw_reward)
        if not success:
            buf.runtime_error = str(payload.get("reason") or "sandbox rollout failed")
        buf.last_event_at = time.time()
        # Terminal event — finalize
        self._finalize_episode(episode_id)

    # ------------------------------------------------------------------
    # Finalization
    # ------------------------------------------------------------------

    def _finalize_episode(self, episode_id: str, reason: str = "complete") -> None:
        buf = self._buffers.pop(episode_id, None)
        if buf is None:
            return

        # Determine final status
        if buf.runtime_failed:
            status = "FAILED_RUNTIME"
            reward = -1.0
        elif buf.sandbox_blocked:
            status = "BLOCKED"
            reward = -1.0
        elif buf.praxis_status == "FIXTURE_COMPLETED":
            status, reward = "FIXTURE_COMPLETED", 0.0
        elif buf.critic_status and buf.critic_status != "SUCCESS":
            status = buf.critic_status.lower()
            reward = buf.critic_reward or 0.0
        elif buf.praxis_status == "failure":
            status, reward = "failure", buf.praxis_reward or 0.0
        elif buf.skill_failed:
            status, reward = "failed", -1.0
        elif buf.critic_status == "SUCCESS":
            status, reward = "success", buf.critic_reward or 0.0
        elif buf.praxis_status:
            status = buf.praxis_status
            reward = buf.praxis_reward or 0.0
        else:
            status = "UNKNOWN"
            reward = 0.0

        # Build PraxisEvent
        praxis_event = PraxisEvent(
            event_id=episode_id,
            event_type=status.lower(),
            timestamp=time.time(),
            robot_id=buf.robot_id,
            agent_instruction=buf.semantic_intent or "",
            cot_trace=[buf.llm_cot] if buf.llm_cot else [],
            initial_state=cast(RobotState, buf.initial_state or {}),
            final_state=cast(RobotState | None, buf.final_state),
            trajectory=[t.get("phase", "") for t in buf.trajectory],
            mcap_path=None,
            error_details=buf.runtime_error or buf.sandbox_block_reason or None,
            duration_sec=buf.duration_sec or 0.0,
            metadata={
                "episode_id": episode_id,
                "reward": reward,
                "finalization_reason": reason,
                "received_events": sorted(buf.received_events),
                "is_complete": buf.is_complete(),
                "sandbox_blocked": buf.sandbox_blocked,
                "runtime_failed": buf.runtime_failed,
                "trajectory_entries": len(buf.trajectory),
                "provider_traces": len(buf.provider_traces),
            },
        )

        # Write artifact directory. Defense in depth: even though episode_id
        # is sanitized on ingest via _sanitize_episode_id, verify the resolved
        # path stays under the artifact base to prevent path traversal (CWE-22).
        episodes_root = (self._artifact_base / "episodes").resolve()
        episode_dir = (episodes_root / episode_id).resolve()
        try:
            episode_dir.relative_to(episodes_root)
        except ValueError:
            logger.error(
                "Refusing to finalize episode with unsafe id %r (escapes artifact base)",
                episode_id,
            )
            self._buffers.pop(episode_id, None)
            return
        episode_dir.mkdir(parents=True, exist_ok=True)

        # An episode is "complete" if either all expected events arrived,
        # or it reached a terminal state (success/failure/BLOCKED).
        is_complete = buf.is_complete() or status in (
            "success",
            "failure",
            "BLOCKED",
            "FAILED_RUNTIME",
        )
        metadata = {
            "episode_id": episode_id,
            "robot_id": buf.robot_id,
            "created_at": buf.created_at,
            "finalized_at": time.time(),
            "finalization_reason": reason,
            "duration_sec": buf.duration_sec,
            "received_events": sorted(buf.received_events),
            "is_complete": is_complete,
            "status": status,
            "reward": reward,
            "agent_request": buf.semantic_intent,
            "sandbox_blocked": buf.sandbox_blocked,
            "sandbox_block_reason": buf.sandbox_block_reason,
            "runtime_failed": buf.runtime_failed,
            "runtime_error": buf.runtime_error,
            "praxis_event": {
                "event_id": praxis_event.event_id,
                "event_type": praxis_event.event_type,
                "robot_id": praxis_event.robot_id,
                "agent_instruction": praxis_event.agent_instruction,
                "duration_sec": praxis_event.duration_sec,
                "error_details": praxis_event.error_details,
            },
        }
        # Capture final body-sense snapshot if available
        if self._practice_adapter is not None:
            try:
                end_context = self._practice_adapter.apply({"phase": "end"})
                metadata["body_sense_end"] = end_context.get("body_sense_end")
            except Exception:
                logger.warning("PracticeWriterAdapter failed for end snapshot", exc_info=True)

        with open(episode_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, default=str)

        with open(episode_dir / "trajectory.jsonl", "w", encoding="utf-8") as f:
            for entry in buf.trajectory:
                f.write(_bounded_artifact_line(entry) + "\n")

        with open(episode_dir / "provider_trace.jsonl", "w", encoding="utf-8") as f:
            for entry in buf.provider_traces:
                f.write(_bounded_artifact_line(entry) + "\n")

        with open(episode_dir / "sandbox_replay.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "blocked": buf.sandbox_blocked,
                    "block_reason": buf.sandbox_block_reason,
                    "actions": buf.sandbox_actions,
                },
                f,
                indent=2,
                default=str,
            )

        # Write events.jsonl — full event stream
        with open(episode_dir / "events.jsonl", "w", encoding="utf-8") as f:
            for ev_name in sorted(buf.received_events):
                f.write(
                    json.dumps(
                        {
                            "timestamp": time.time(),
                            "type": ev_name,
                            "episode_id": episode_id,
                            "robot_id": buf.robot_id,
                        },
                        default=str,
                    )
                    + "\n"
                )

        # Write critic_result.json
        critic_result = {
            "episode_id": episode_id,
            "reward": reward,
            "status": status,
            "critic_reward": buf.critic_reward,
            "critic_status": buf.critic_status,
            "praxis_status": buf.praxis_status,
            "praxis_reward": buf.praxis_reward,
        }
        with open(episode_dir / "critic_result.json", "w", encoding="utf-8") as f:
            json.dump(critic_result, f, indent=2, default=str)

        # Write memory_write.json
        memory_write = {
            "episode_id": episode_id,
            "robot_id": buf.robot_id,
            "event_type": praxis_event.event_type,
            "instruction": praxis_event.agent_instruction,
            "outcome": status,
            "duration_sec": buf.duration_sec,
            "artifact_uri": f"rosclaw://artifacts/episodes/{episode_id}",
            "artifact_dir": str(episode_dir),
            "timestamp": time.time(),
        }
        with open(episode_dir / "memory_write.json", "w", encoding="utf-8") as f:
            json.dump(memory_write, f, indent=2, default=str)

        # CRITICAL FIX: write agent_request.json — the original request that started this episode
        agent_request = buf.agent_request or {
            "skill_name": buf.semantic_intent,
            "note": "agent_request not captured from event payload",
        }
        with open(episode_dir / "agent_request.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "episode_id": episode_id,
                    "robot_id": buf.robot_id,
                    "agent_request": agent_request,
                    "timestamp": time.time(),
                },
                f,
                indent=2,
                default=str,
            )

        # Forward to SeekDB if configured; submission failures are non-fatal
        # and must not prevent local persistence or praxis.recorded publication.
        if self._seekdb_bridge is not None:
            try:
                self._seekdb_bridge.commit(praxis_event)
            except Exception as e:
                logger.error(f"SeekDB commit failed for {episode_id}: {e}")

        # Publish enriched praxis.recorded
        if self._event_bus is not None:
            self._event_bus.publish(
                Event(
                    topic="praxis.recorded",
                    payload={
                        "event_id": praxis_event.event_id,
                        "event_type": praxis_event.event_type,
                        "robot_id": praxis_event.robot_id,
                        "instruction": praxis_event.agent_instruction,
                        "duration_sec": praxis_event.duration_sec,
                        "outcome": status,
                        "trajectory_waypoints": len(buf.trajectory),
                        "cot_steps": len(praxis_event.cot_trace),
                        "artifact_dir": str(episode_dir),
                        "artifact_uri": f"rosclaw://artifacts/episodes/{episode_id}",
                        "episode_metadata": metadata,
                    },
                    source="episode_recorder",
                    priority=EventPriority.NORMAL,
                )
            )

        print(
            f"[EpisodeRecorder] Finalized {episode_id}: status={status}, "
            f"reward={reward}, events={len(buf.received_events)}, "
            f"dir={episode_dir}"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def list_episodes(self) -> list[dict]:
        """Return metadata for all recorded episodes."""
        episodes_dir = self._artifact_base / "episodes"
        if not episodes_dir.exists():
            return []
        episodes = []
        for name in sorted(os.listdir(episodes_dir)):
            ep_dir = episodes_dir / name
            if not ep_dir.is_dir():
                continue
            meta_path = ep_dir / "metadata.json"
            if meta_path.exists():
                try:
                    with open(meta_path, encoding="utf-8") as f:
                        meta = json.load(f)
                    episodes.append(
                        {
                            "episode_id": name,
                            "status": meta.get("status", "UNKNOWN"),
                            "timestamp": meta.get("created_at"),
                            "robot_id": meta.get("robot_id", "unknown"),
                            "reward": meta.get("reward"),
                            "is_complete": meta.get("is_complete", False),
                        }
                    )
                except (json.JSONDecodeError, OSError):
                    pass
        return episodes

    def get_episode(self, episode_id: str) -> dict | None:
        """Read full metadata for a single episode."""
        meta_path = self._artifact_base / "episodes" / episode_id / "metadata.json"
        if not meta_path.exists():
            return None
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)

    @property
    def active_episode_count(self) -> int:
        """Number of in-flight episodes."""
        return len(self._buffers)

    @property
    def artifact_base(self) -> Path:
        return self._artifact_base
