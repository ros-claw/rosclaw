"""Tests for EpisodeRecorder — Sprint 7 artifact management and event assembly."""

import json
import os
import tempfile

import pytest

from rosclaw.core.event_bus import Event, EventBus
from rosclaw.practice.episode_recorder import EpisodeRecorder, _bounded_artifact_line


def test_artifact_line_summarizes_oversized_nested_result():
    line = _bounded_artifact_line(
        {
            "phase": "complete",
            "timestamp": 1.0,
            "result": {"status": "blocked", "reason": "test", "hint": "x" * 2_000_000},
        }
    )
    payload = json.loads(line)
    assert payload["persistence_truncated"] is True
    assert payload["result_summary"]["status"] == "blocked"
    assert len(line.encode("utf-8")) < 1024


@pytest.fixture
def temp_artifact_dir():
    with tempfile.TemporaryDirectory() as td:
        yield td


@pytest.fixture
def bus():
    return EventBus()


@pytest.fixture
def recorder(bus, temp_artifact_dir):
    r = EpisodeRecorder("test_bot", bus, artifact_base_dir=temp_artifact_dir)
    r.initialize()
    yield r
    r.stop()


class TestLifecycle:
    def test_initialize_creates_artifact_dir(self, bus, temp_artifact_dir):
        r = EpisodeRecorder("bot", bus, artifact_base_dir=temp_artifact_dir)
        r.initialize()
        assert os.path.isdir(temp_artifact_dir)
        r.stop()

    def test_stop_finalizes_active_buffers(self, bus, temp_artifact_dir):
        r = EpisodeRecorder("bot", bus, artifact_base_dir=temp_artifact_dir)
        r.initialize()
        buf = r._get_or_create_buffer("ep_test")
        buf.received_events.add("skill.execution.start")
        r.stop()
        assert r.active_episode_count == 0


class TestEventBuffering:
    def test_skill_start_creates_buffer(self, recorder):
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "pick", "correlation_id": "ep_001"},
            )
        )
        assert recorder.active_episode_count == 1
        buf = recorder._buffers["ep_001"]
        assert buf.semantic_intent == "pick"
        assert "skill.execution.start" in buf.received_events

    def test_skill_complete_then_praxis_finalizes(self, recorder, temp_artifact_dir):
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "pick", "correlation_id": "ep_002"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.complete",
                payload={
                    "correlation_id": "ep_002",
                    "result": {"status": "success"},
                    "duration_sec": 3.5,
                },
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="praxis.completed",
                payload={"practice_id": "ep_002", "outcome": {"reward": 1.0}},
            )
        )
        assert recorder.active_episode_count == 0
        meta_path = os.path.join(temp_artifact_dir, "episodes", "ep_002", "metadata.json")
        assert os.path.exists(meta_path)

    def test_praxis_completed_sets_status(self, recorder, temp_artifact_dir):
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "pick", "correlation_id": "ep_003"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.complete",
                payload={"correlation_id": "ep_003"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="praxis.completed",
                payload={"practice_id": "ep_003", "outcome": {"reward": 0.95}},
            )
        )
        meta_path = os.path.join(temp_artifact_dir, "episodes", "ep_003", "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        assert meta["status"] == "success"
        assert meta["reward"] == 0.95

    def test_praxis_failed_sets_failure(self, recorder, temp_artifact_dir):
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "pick", "correlation_id": "ep_004"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.complete",
                payload={"correlation_id": "ep_004"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="praxis.failed",
                payload={"practice_id": "ep_004", "outcome": {"reward": -0.8}, "error_log": "slip"},
            )
        )
        meta_path = os.path.join(temp_artifact_dir, "episodes", "ep_004", "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        assert meta["status"] == "failure"
        assert meta["reward"] == -0.8

    def test_firewall_blocked_sets_blocked(self, recorder, temp_artifact_dir):
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "pick", "correlation_id": "ep_005"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="firewall.action_blocked",
                payload={
                    "request_id": "ep_005",
                    "violations": [{"description": "collision detected"}],
                },
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="praxis.failed",
                payload={"practice_id": "ep_005", "outcome": {"reward": -1.0}},
            )
        )
        meta_path = os.path.join(temp_artifact_dir, "episodes", "ep_005", "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        assert meta["status"] == "BLOCKED"
        assert meta["sandbox_blocked"] is True
        assert meta["sandbox_block_reason"] == "collision detected"

    def test_safety_violation_sets_blocked(self, recorder, temp_artifact_dir):
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "pick", "correlation_id": "ep_006"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="safety.violation",
                payload={"request_id": "ep_006", "violations": ["joint limit exceeded"]},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="praxis.failed",
                payload={"practice_id": "ep_006", "outcome": {"reward": -1.0}},
            )
        )
        meta_path = os.path.join(temp_artifact_dir, "episodes", "ep_006", "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        assert meta["status"] == "BLOCKED"

    def test_agent_response_records_provider_trace(self, recorder, temp_artifact_dir):
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "pick", "correlation_id": "ep_007"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="agent.response",
                payload={"request_id": "ep_007", "status": "safe", "is_safe": True},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="praxis.completed",
                payload={"practice_id": "ep_007", "outcome": {"reward": 1.0}},
            )
        )
        trace_path = os.path.join(temp_artifact_dir, "episodes", "ep_007", "provider_trace.jsonl")
        assert os.path.exists(trace_path)
        with open(trace_path) as f:
            traces = [json.loads(line) for line in f]
        assert len(traces) == 1
        assert traces[0]["status"] == "safe"

    def test_out_of_order_events(self, recorder, temp_artifact_dir):
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.complete",
                payload={"correlation_id": "ep_008", "result": {"status": "success"}},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "pick", "correlation_id": "ep_008"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="praxis.completed",
                payload={"practice_id": "ep_008", "outcome": {"reward": 1.0}},
            )
        )
        meta_path = os.path.join(temp_artifact_dir, "episodes", "ep_008", "metadata.json")
        assert os.path.exists(meta_path)
        with open(meta_path) as f:
            meta = json.load(f)
        assert meta["is_complete"] is True


class TestArtifactFiles:
    def test_all_artifact_files_written(self, recorder, temp_artifact_dir):
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "pick", "correlation_id": "ep_009"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="praxis.completed",
                payload={"practice_id": "ep_009", "outcome": {"reward": 1.0}},
            )
        )
        ep_dir = os.path.join(temp_artifact_dir, "episodes", "ep_009")
        assert os.path.exists(os.path.join(ep_dir, "metadata.json"))
        assert os.path.exists(os.path.join(ep_dir, "trajectory.jsonl"))
        assert os.path.exists(os.path.join(ep_dir, "provider_trace.jsonl"))
        assert os.path.exists(os.path.join(ep_dir, "sandbox_replay.json"))
        # CRITICAL FIX: agent_request.json is now part of the 7 artifact files
        assert os.path.exists(os.path.join(ep_dir, "agent_request.json"))

    def test_trajectory_jsonl_content(self, recorder, temp_artifact_dir):
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={
                    "skill_name": "grasp",
                    "parameters": {"force": 10},
                    "correlation_id": "ep_010",
                },
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="praxis.completed",
                payload={"practice_id": "ep_010", "outcome": {"reward": 1.0}},
            )
        )
        traj_path = os.path.join(temp_artifact_dir, "episodes", "ep_010", "trajectory.jsonl")
        with open(traj_path) as f:
            entries = [json.loads(line) for line in f]
        assert len(entries) == 1
        assert entries[0]["phase"] == "start"
        assert entries[0]["skill_name"] == "grasp"

    def test_sandbox_replay_content(self, recorder, temp_artifact_dir):
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "pick", "correlation_id": "ep_011"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="firewall.action_blocked",
                payload={"request_id": "ep_011", "violations": [{"description": "blocked"}]},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="praxis.failed",
                payload={"practice_id": "ep_011", "outcome": {"reward": -1.0}},
            )
        )
        replay_path = os.path.join(temp_artifact_dir, "episodes", "ep_011", "sandbox_replay.json")
        with open(replay_path) as f:
            replay = json.load(f)
        assert replay["blocked"] is True
        assert replay["block_reason"] == "blocked"
        assert len(replay["actions"]) == 1


class TestPraxisRecordedEvent:
    def test_publishes_praxis_recorded(self, recorder):
        captured = []
        recorder._event_bus.subscribe("praxis.recorded", lambda e: captured.append(e))

        recorder._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "pick", "correlation_id": "ep_012"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="praxis.completed",
                payload={"practice_id": "ep_012", "outcome": {"reward": 1.0}},
            )
        )

        assert len(captured) == 1
        evt = captured[0]
        assert evt.topic == "praxis.recorded"
        assert evt.payload["event_id"] == "ep_012"
        assert evt.payload["robot_id"] == "test_bot"
        assert "artifact_uri" in evt.payload
        assert evt.payload["artifact_uri"].startswith("rosclaw://artifacts/episodes/ep_012")


class TestPublicAPI:
    def test_list_episodes(self, recorder, temp_artifact_dir):
        for cid in ["ep_013", "ep_014"]:
            recorder._event_bus.publish(
                Event(
                    topic="skill.execution.start",
                    payload={"skill_name": "pick", "correlation_id": cid},
                )
            )
            recorder._event_bus.publish(
                Event(
                    topic="praxis.completed",
                    payload={"practice_id": cid, "outcome": {"reward": 1.0}},
                )
            )

        episodes = recorder.list_episodes()
        assert len(episodes) == 2
        ids = [e["episode_id"] for e in episodes]
        assert "ep_013" in ids
        assert "ep_014" in ids

    def test_get_episode(self, recorder, temp_artifact_dir):
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "pick", "correlation_id": "ep_015"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="praxis.completed",
                payload={"practice_id": "ep_015", "outcome": {"reward": 1.0}},
            )
        )

        meta = recorder.get_episode("ep_015")
        assert meta is not None
        assert meta["episode_id"] == "ep_015"

    def test_get_episode_missing(self, recorder):
        assert recorder.get_episode("nonexistent") is None


class TestStubTopics:
    def test_sandbox_string_false_and_invalid_reward_fail_closed(self, recorder, temp_artifact_dir):
        recorder._event_bus.publish(
            Event(
                topic="rosclaw.sandbox.episode.finished",
                payload={
                    "episode_id": "ep_sandbox_invalid",
                    "success": "false",
                    "reward": "not-a-number",
                },
            )
        )
        meta_path = os.path.join(
            temp_artifact_dir, "episodes", "ep_sandbox_invalid", "metadata.json"
        )
        with open(meta_path) as f:
            metadata = json.load(f)
        assert metadata["status"] == "failure"
        assert metadata["reward"] == -1.0

    def test_provider_inference_stub(self, recorder, temp_artifact_dir):
        recorder._event_bus.publish(
            Event(
                topic="rosclaw.provider.inference.completed",
                payload={"episode_id": "ep_016", "intent": "grasp red cup", "cot": "plan A"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "grasp", "correlation_id": "ep_016"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="praxis.completed",
                payload={"practice_id": "ep_016", "outcome": {"reward": 1.0}},
            )
        )
        meta_path = os.path.join(temp_artifact_dir, "episodes", "ep_016", "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        assert "rosclaw.provider.inference.completed" in meta["received_events"]

    def test_critic_success_stub(self, recorder, temp_artifact_dir):
        recorder._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "grasp", "correlation_id": "ep_017"},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="rosclaw.critic.success.detected",
                payload={"episode_id": "ep_017", "success": True, "reward": 0.9},
            )
        )
        recorder._event_bus.publish(
            Event(
                topic="praxis.completed",
                payload={"practice_id": "ep_017", "outcome": {"reward": 1.0}},
            )
        )
        meta_path = os.path.join(temp_artifact_dir, "episodes", "ep_017", "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        assert meta["status"] == "success"
        assert meta["reward"] == 0.9


class TestEpisodeRecorderBodySense:
    @pytest.fixture
    def sense_runtime_kick_not_ready(self):
        from rosclaw.sense.config import SenseConfig
        from rosclaw.sense.runtime import SenseRuntime

        bus = EventBus()
        cfg = SenseConfig(
            robot_id="g1_lab_01",
            collector="mock",
            update_hz=0.0,
            extra={"scenario": "kick_not_ready"},
        )
        runtime = SenseRuntime(cfg, event_bus=bus, robot_id="g1_lab_01")
        runtime.initialize()
        runtime.tick()
        yield runtime
        runtime.stop()

    @pytest.fixture
    def recorder_with_sense(self, bus, temp_artifact_dir, sense_runtime_kick_not_ready):
        r = EpisodeRecorder(
            "test_bot",
            bus,
            artifact_base_dir=temp_artifact_dir,
            sense_runtime=sense_runtime_kick_not_ready,
        )
        r.initialize()
        yield r
        r.stop()

    def test_skill_start_captures_body_sense_start(self, recorder_with_sense, temp_artifact_dir):
        recorder_with_sense._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "kick_ball", "correlation_id": "ep_sense_001"},
            )
        )
        recorder_with_sense._event_bus.publish(
            Event(
                topic="praxis.completed",
                payload={"practice_id": "ep_sense_001", "outcome": {"reward": 1.0}},
            )
        )
        traj_path = os.path.join(temp_artifact_dir, "episodes", "ep_sense_001", "trajectory.jsonl")
        with open(traj_path) as f:
            entries = [json.loads(line) for line in f]
        start_entry = entries[0]
        assert "body_sense_start" in start_entry
        assert start_entry["body_sense_start"]["overall_status"] == "not_ready"

    def test_finalize_captures_body_sense_end(self, recorder_with_sense, temp_artifact_dir):
        recorder_with_sense._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "kick_ball", "correlation_id": "ep_sense_002"},
            )
        )
        recorder_with_sense._event_bus.publish(
            Event(
                topic="praxis.completed",
                payload={"practice_id": "ep_sense_002", "outcome": {"reward": 1.0}},
            )
        )
        meta_path = os.path.join(temp_artifact_dir, "episodes", "ep_sense_002", "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        assert "body_sense_end" in meta
        assert meta["body_sense_end"]["overall_status"] == "not_ready"

    def test_recorder_without_sense_does_not_add_body_sense(self, bus, temp_artifact_dir):
        r = EpisodeRecorder("test_bot", bus, artifact_base_dir=temp_artifact_dir)
        r.initialize()
        r._event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={"skill_name": "kick_ball", "correlation_id": "ep_sense_003"},
            )
        )
        r._event_bus.publish(
            Event(
                topic="praxis.completed",
                payload={"practice_id": "ep_sense_003", "outcome": {"reward": 1.0}},
            )
        )
        traj_path = os.path.join(temp_artifact_dir, "episodes", "ep_sense_003", "trajectory.jsonl")
        with open(traj_path) as f:
            entries = [json.loads(line) for line in f]
        assert "body_sense_start" not in entries[0]
        meta_path = os.path.join(temp_artifact_dir, "episodes", "ep_sense_003", "metadata.json")
        with open(meta_path) as f:
            meta = json.load(f)
        assert "body_sense_end" not in meta
        r.stop()


@pytest.mark.parametrize("invalid", [None, 1, "false", [], {}])
def test_incomplete_critic_event_cannot_invent_success(recorder, temp_artifact_dir, invalid):
    for topic in ("skill.execution.start", "skill.execution.complete"):
        recorder._event_bus.publish(Event(topic=topic, payload={"episode_id": "ep_partial"}))
    payload = {"episode_id": "ep_partial", "reward": 1.0}
    if invalid is not None:
        payload["success"] = invalid
    recorder._event_bus.publish(Event(topic="rosclaw.critic.success.detected", payload=payload))
    assert recorder.active_episode_count == 1
    assert not os.path.exists(
        os.path.join(temp_artifact_dir, "episodes", "ep_partial", "metadata.json")
    )


@pytest.mark.parametrize("failure", ["praxis.failed", "blocked", "error", "degraded"])
def test_critic_success_never_overrides_negative_execution_facts(
    recorder, temp_artifact_dir, failure
):
    base = {"episode_id": "ep_conflict"}
    for topic, extra in [
        ("skill.execution.start", {}),
        (
            "skill.execution.complete",
            {
                "result": {"status": "ok" if failure == "praxis.failed" else failure},
                "praxis_pending": True,
            },
        ),
        ("rosclaw.critic.success.detected", {"success": True, "reward": 1.0}),
        ("praxis.failed" if failure == "praxis.failed" else "praxis.completed", {}),
    ]:
        recorder._event_bus.publish(Event(topic=topic, payload={**base, **extra}))
    with open(os.path.join(temp_artifact_dir, "episodes", "ep_conflict", "metadata.json")) as f:
        meta = json.load(f)
    assert meta["status"] not in ("success", "SUCCESS") and meta["reward"] <= 0.0


@pytest.mark.parametrize(
    "skill,result,ok",
    [
        ("pid_move", {"final_position": 1.02, "error": 0.02}, True),
        ("pid_move", {"final_position": 0.98, "error": 0.02}, True),
        ("pid_move", {"final_position": 1.02, "error": 3}, False),
        ("pid_move", {"final_position": 1.02, "error": 0.02, "ok": False}, False),
        ("pid_move", {"final_position": 1.02, "error": 0.02, "status": "failed"}, False),
        ("pid_move", {"final_position": 1.02, "error": "0.02"}, False),
        ("pid_move", {"final_position": 2.0, "error": True}, False),
        ("pid_move", {"final_position": 1.02, "error": "TIMEOUT"}, False),
        ("pid_move", {"error": 0.02}, False),
        ("other", {"error": 0.02, "final_position": 1.02}, False),
    ],
)
def test_legacy_pid_position_residual_is_not_a_failure_code(
    recorder, temp_artifact_dir, skill, result, ok
):
    for topic, fields in [
        ("skill.execution.start", {"skill_name": skill, "parameters": {"target": 1.0}}),
        ("skill.execution.complete", {"result": result}),
        ("praxis.completed", {"outcome": {"reward": 1.0}}),
    ]:
        recorder._event_bus.publish(
            Event(topic=topic, payload={"episode_id": "pid_metric", **fields})
        )
    with open(os.path.join(temp_artifact_dir, "episodes", "pid_metric", "metadata.json")) as f:
        meta = json.load(f)
    assert (meta["status"] == "success") is ok
    assert (meta["reward"] > 0) is ok
