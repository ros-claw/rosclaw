"""Unit tests for proposal-only and shadow rollout loops."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from rosclaw.integrations.lerobot.rollout.loop import (
    RolloutConfig,
    _run_loop,
)
from rosclaw.integrations.lerobot.rollout.metrics import RolloutMetrics, StepTimer
from rosclaw.integrations.lerobot.rollout.observation_source import FixtureObservationSource
from rosclaw.integrations.lerobot.rollout.recorder import RolloutRecorder
from rosclaw.integrations.lerobot.rollout.state import RolloutMode, RolloutStopReason


@pytest.fixture
def observation_fixture(tmp_path: Path) -> Path:
    path = tmp_path / "observations.json"
    path.write_text(
        json.dumps(
            [
                {"observation.state": [0.1, 0.2, 0.3], "task": "test"},
                {"observation.state": [0.2, 0.3, 0.4], "task": "test"},
            ]
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def mock_body() -> Any:
    return type(
        "EffectiveBody",
        (),
        {
            "body_instance_id": "mock_body",
            "joints": {
                "j1": {"type": "revolute", "limits": {"lower": -1, "upper": 1}},
                "j2": {"type": "revolute", "limits": {"lower": -1, "upper": 1}},
                "j3": {"type": "revolute", "limits": {"lower": -1, "upper": 1}},
            },
        },
    )()


def _make_runtime_manager_mock(names: list[str] | None = None) -> MagicMock:
    runtime = MagicMock()
    runtime.start.return_value = type("State", (), {"state": "ready", "error": None})()

    def _call(method: str, params: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        if method == "LOAD_POLICY":
            return {
                "status": "ok",
                "policy_metadata": {
                    "output_features": {
                        "action": {
                            "shape": [3],
                            "names": names or ["j1", "j2", "j3"],
                            "unit": "rad",
                            "representation": "joint_position",
                        }
                    }
                },
            }
        if method == "CREATE_SESSION":
            return {"status": "ok", "session_id": params.get("session_id", "unknown")}
        if method == "INFER":
            return {
                "status": "ok",
                "processed_action": {
                    "values": [0.11, 0.21, 0.31],
                    "shape": [3],
                    "dtype": "float32",
                },
                "raw_action": {"values": [0.1, 0.2, 0.3], "shape": [3], "dtype": "float32"},
            }
        if method == "CLOSE_SESSION":
            return {"status": "ok"}
        return {"status": "ok"}

    runtime.call.side_effect = _call
    return runtime


def test_fixture_observation_source(observation_fixture: Path) -> None:
    source = FixtureObservationSource(observation_fixture)
    assert not source.is_exhausted(0)
    obs = source.get_observation(0)
    assert obs["observation.state"] == [0.1, 0.2, 0.3]
    assert source.is_exhausted(2)


@pytest.mark.parametrize(
    ("scenario", "expected", "calls"),
    [
        ("normal", RolloutStopReason.COMPLETED, 1),
        ("unknown_partial", RolloutStopReason.OBSERVATION_REQUIRED_MISSING, 0),
    ],
)
def test_shadow_contract_uses_builtin_mock_producer_evidence(
    tmp_path: Path, mock_body, scenario, expected, calls
) -> None:
    from rosclaw.integrations.lerobot.contracts import ObservationContract, ObservationFeature
    from rosclaw.integrations.lerobot.rollout.loop import run_shadow_loop

    contract = ObservationContract(
        id="mock-joints",
        policy={},
        body={},
        features={
            "observation.state": ObservationFeature(
                source={"names": ["left_hip_pitch", "left_knee", "left_ankle"]},
                shape=[3],
            ),
        },
    )
    config = RolloutConfig(
        mode=RolloutMode.SHADOW,
        policy_path="mock/policy",
        body_override=mock_body,
        collector="mock",
        scenario=scenario,
        observation_contract=contract,
        steps=1,
        control_hz=0.0,
        run_sandbox_preflight=False,
        trace_path=tmp_path / "shadow.jsonl",
    )
    runtime = _make_runtime_manager_mock()
    with patch(
        "rosclaw.integrations.lerobot.rollout.loop.PersistentRuntimeManager", return_value=runtime
    ):
        result = run_shadow_loop(config)

    assert result.stop_reason == expected, result.errors
    assert result.steps_completed == calls
    assert [call.args[0] for call in runtime.call.call_args_list].count("INFER") == calls


def test_rh56_observations_retain_the_exact_transport_capture() -> None:
    from rosclaw.body.rh56.transport import RH56Feedback
    from rosclaw.integrations.lerobot.rollout.loop import _build_snapshot
    from rosclaw.integrations.lerobot.rollout.rh56_observation_source import RH56ObservationSource

    feedback = RH56Feedback.zero()
    feedback.timestamp_monotonic_ns = time.monotonic_ns() - 20_000_000
    source = RH56ObservationSource(
        SimpleNamespace(read_state=lambda: feedback),
        SimpleNamespace(action_order=[f"joint_{index}" for index in range(6)]),
    )

    snapshot = _build_snapshot(source.get_observation(0), 0, "rh56")

    assert snapshot.captured_at_monotonic_ns == feedback.timestamp_monotonic_ns
    assert snapshot.receipt_at_monotonic_ns > feedback.timestamp_monotonic_ns


def test_rollout_metrics_summary() -> None:
    metrics = RolloutMetrics()
    metrics.record_step(10.0)
    metrics.record_step(20.0)
    metrics.record_inference(5.0)
    summary = metrics.to_dict()
    assert summary["step_latency_ms"]["count"] == 2
    assert summary["step_latency_ms"]["mean_ms"] == 15.0


def test_step_timer() -> None:
    with StepTimer() as timer:
        pass
    assert timer.elapsed_ms >= 0.0


def test_rollout_recorder(tmp_path: Path) -> None:
    trace = tmp_path / "trace.jsonl"
    recorder = RolloutRecorder(trace, robot_id="r1")
    event_id = recorder.record_runtime_started({"policy_path": "p1"})
    trace_events = recorder.read_trace()
    assert len(trace_events) == 1
    assert trace_events[0]["event_type"] == "rollout.runtime.started"
    assert trace_events[0]["robot_id"] == "r1"
    assert trace_events[0]["event_id"] == event_id


@patch("rosclaw.integrations.lerobot.rollout.loop.PersistentRuntimeManager")
@patch("rosclaw.integrations.lerobot.rollout.loop._load_body")
def test_proposal_only_loop_completes(
    mock_load_body,
    mock_runtime_cls,
    observation_fixture: Path,
    mock_body: Any,
    tmp_path: Path,
) -> None:
    mock_load_body.return_value = mock_body
    runtime = _make_runtime_manager_mock()
    mock_runtime_cls.return_value = runtime

    config = RolloutConfig(
        mode=RolloutMode.PROPOSAL_ONLY,
        policy_path="mock/policy",
        observation_fixture=observation_fixture,
        steps=2,
        run_sandbox_preflight=False,
        trace_path=tmp_path / "trace.jsonl",
        practice_data_root=tmp_path / "recording",
        python_executable="python3",
    )
    result = _run_loop(config, FixtureObservationSource(observation_fixture))

    assert result.stop_reason == RolloutStopReason.COMPLETED
    assert result.steps_completed == 2
    assert result.hardware_actions_executed == 0
    assert len(result.proposals) == 2
    assert Path(result.trace_path).exists()
    assert result.practice_id, result.warnings
    from rosclaw.practice.storage.events import read_session

    root = tmp_path / "recording" / "sessions" / result.practice_id
    scope, rows = read_session(root)
    assert scope["practice_id"] == result.practice_id
    assert rows[-1]["event_type"] == "episode.summary"
    assert rows == [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]


@patch("rosclaw.integrations.lerobot.rollout.loop.PersistentRuntimeManager")
@patch("rosclaw.integrations.lerobot.rollout.loop._load_body")
def test_execute_flag_blocks(
    mock_load_body,
    mock_runtime_cls,
    observation_fixture: Path,
    mock_body: Any,
) -> None:
    mock_load_body.return_value = mock_body
    config = RolloutConfig(
        mode=RolloutMode.PROPOSAL_ONLY,
        policy_path="mock/policy",
        observation_fixture=observation_fixture,
        steps=2,
        execute=True,
        run_sandbox_preflight=False,
        python_executable="python3",
    )
    result = _run_loop(config, FixtureObservationSource(observation_fixture))
    assert result.stop_reason == RolloutStopReason.RUNTIME_FAILURE
    assert "--execute is not allowed" in result.errors[0]


@patch("rosclaw.integrations.lerobot.rollout.loop.PersistentRuntimeManager")
@patch("rosclaw.integrations.lerobot.rollout.loop._load_body")
def test_policy_load_failure(
    mock_load_body,
    mock_runtime_cls,
    observation_fixture: Path,
    mock_body: Any,
) -> None:
    mock_load_body.return_value = mock_body
    runtime = _make_runtime_manager_mock()
    runtime.call.side_effect = lambda method, params, **kwargs: {
        "LOAD_POLICY": {"status": "error", "error": {"message": "boom"}},
    }.get(method, {"status": "ok"})
    mock_runtime_cls.return_value = runtime

    config = RolloutConfig(
        mode=RolloutMode.PROPOSAL_ONLY,
        policy_path="mock/policy",
        observation_fixture=observation_fixture,
        steps=2,
        run_sandbox_preflight=False,
        python_executable="python3",
    )
    result = _run_loop(config, FixtureObservationSource(observation_fixture))
    assert result.stop_reason == RolloutStopReason.POLICY_LOAD_FAILED


@patch("rosclaw.integrations.lerobot.rollout.loop.PersistentRuntimeManager")
@patch("rosclaw.integrations.lerobot.rollout.loop._load_body")
def test_runtime_start_failure(
    mock_load_body,
    mock_runtime_cls,
    observation_fixture: Path,
    mock_body: Any,
) -> None:
    mock_load_body.return_value = mock_body
    runtime = _make_runtime_manager_mock()
    runtime.start.return_value = type("State", (), {"state": "error", "error": "no python"})()
    mock_runtime_cls.return_value = runtime

    config = RolloutConfig(
        mode=RolloutMode.PROPOSAL_ONLY,
        policy_path="mock/policy",
        observation_fixture=observation_fixture,
        steps=2,
        run_sandbox_preflight=False,
        python_executable="python3",
    )
    result = _run_loop(config, FixtureObservationSource(observation_fixture))
    assert result.stop_reason == RolloutStopReason.RUNTIME_FAILURE
    assert "no python" in result.errors[0]


def test_temporal_producer_preserves_capture_and_recovers() -> None:
    from rosclaw.integrations.lerobot.contracts import (
        ObservationContract,
        ObservationFeature,
        validate_observation_snapshot,
    )
    from rosclaw.integrations.lerobot.rollout.loop import _build_snapshot

    contract = ObservationContract(id="t", policy={}, body={}, features={
        "observation.state": ObservationFeature(max_age_ms=100),
    })
    raw = {"observation.state": [0.1], "captured_at_monotonic_ns": 2_000_000_001}
    snapshot = _build_snapshot(raw, 0, "t")
    assert snapshot.captured_at_monotonic_ns == raw["captured_at_monotonic_ns"]
    assert snapshot.receipt_at_monotonic_ns is not None
    failed = validate_observation_snapshot(contract, snapshot, now_monotonic_ns=2_000_000_000)
    assert failed.errors[0]["code"] == "observation_capture_time_future"
    raw["captured_at_monotonic_ns"] = 1_950_000_000
    repaired = _build_snapshot(raw, 1, "t")
    result = validate_observation_snapshot(contract, repaired, now_monotonic_ns=2_000_000_000)
    assert result.status == "ok"
    assert result.errors == []
    assert result.age_ms_by_feature == {"observation.state": 50.0}
    assert snapshot.captured_at_monotonic_ns == 2_000_000_001
    raw["captured_at_monotonic_ns"] = 1_000_000_000
    stale = validate_observation_snapshot(contract, _build_snapshot(raw, 2, "t"),
                                          now_monotonic_ns=2_000_000_000)
    assert stale.errors[0]["code"] == "observation_stale"


def test_temporal_producer_missing_is_not_receipt_freshness() -> None:
    from rosclaw.integrations.lerobot.contracts import (
        ObservationContract,
        ObservationFeature,
        ObservationSnapshot,
        validate_observation_snapshot,
    )
    from rosclaw.integrations.lerobot.rollout.loop import _build_snapshot

    raw = {"observation.state": [0.1]}
    snapshot = _build_snapshot(raw, 0, "t")
    assert raw == {"observation.state": [0.1]}
    assert snapshot.captured_at_monotonic_ns is None
    assert isinstance(snapshot.receipt_at_monotonic_ns, int)
    restored = ObservationSnapshot.from_dict(snapshot.to_dict())
    assert restored.captured_at_monotonic_ns is None
    assert restored.receipt_at_monotonic_ns == snapshot.receipt_at_monotonic_ns
    contract = ObservationContract(id="t", policy={}, body={}, features={
        "observation.state": ObservationFeature(),
    })
    result = validate_observation_snapshot(contract, restored,
                                           now_monotonic_ns=snapshot.receipt_at_monotonic_ns)
    assert result.status == "blocked"
    assert result.errors[0]["code"] == "observation_capture_time_missing"
    assert result.age_ms_by_feature == {}


def test_temporal_envelopes_leave_adapter_compatibility_intact() -> None:
    from rosclaw.integrations.lerobot.observation_adapter import adapt_observation_for_worker
    from rosclaw.integrations.lerobot.rollout.loop import _build_snapshot

    flat = {"observation.state": [0.1], "captured_at_monotonic_ns": 123}
    assert adapt_observation_for_worker(flat) == {"observation.state": [0.1]}
    assert _build_snapshot(flat, 0, "t").captured_at_monotonic_ns == 123
    nested = {"captured_at_monotonic_ns": 100, "observation": {
        "state": [0.1], "state_names": ["j1"], "captured_at_monotonic_ns": 123,
    }}
    assert adapt_observation_for_worker(nested) == {"observation.state": [0.1]}
    assert _build_snapshot(nested, 0, "t").captured_at_monotonic_ns == 123
    nested["observation"]["captured_at_monotonic_ns"] = None
    assert _build_snapshot(nested, 0, "t").captured_at_monotonic_ns is None
    del nested["observation"]["captured_at_monotonic_ns"]
    assert _build_snapshot(nested, 0, "t").captured_at_monotonic_ns == 100
    with pytest.raises(ValueError, match="no state_names"):
        adapt_observation_for_worker({"observation": {"state": [0.1]}})
    assert adapt_observation_for_worker({}) == {}


@pytest.mark.parametrize("invalid_capture,code,message", [
    (2_000_000_001, "observation_capture_time_future",
     "Source capture time for 'observation.state' is in the future relative to monotonic validation time."),
    (None, "observation_capture_time_missing",
     "Source capture time for 'observation.state' is unknown."),
])
def test_temporal_run_step_rejects_then_recovers(
    tmp_path: Path, invalid_capture, code: str, message: str,
) -> None:
    from rosclaw.integrations.lerobot.contracts import ObservationContract, ObservationFeature
    from rosclaw.integrations.lerobot.rollout.loop import _run_step

    invalid = {"observation.state": [0.1, 0.2, 0.3]}
    if invalid_capture is not None:
        invalid["captured_at_monotonic_ns"] = invalid_capture
    valid = {"observation.state": [0.2, 0.3, 0.4],
             "captured_at_monotonic_ns": 1_950_000_000}
    fixture = tmp_path / "temporal.json"
    fixture.write_text(json.dumps([invalid, valid]), encoding="utf-8")
    source = FixtureObservationSource(fixture)
    runtime = _make_runtime_manager_mock()
    recorder = MagicMock(spec=RolloutRecorder)
    recorder.record_observation_validated.return_value = "validated-recovery"
    recorder.record_step.return_value = "recovery-step"
    metrics = RolloutMetrics()
    contract = ObservationContract(id="t", policy={}, body={}, features={
        "observation.state": ObservationFeature(max_age_ms=100),
    })
    config = RolloutConfig(mode=RolloutMode.PROPOSAL_ONLY, policy_path="mock/policy",
                           run_sandbox_preflight=False)
    metadata = {"output_features": {"action": {
        "shape": [3], "names": ["j1", "j2", "j3"],
        "unit": "rad", "representation": "joint_position",
    }}}
    # Freeze only clocks, not the production snapshot producer or validator.
    with patch("time.monotonic", return_value=2.0), patch(
        "time.monotonic_ns", return_value=1_990_000_000,
    ):
        rejected = _run_step(
            runtime, source, config, contract, metadata, None, None,
            recorder, metrics, "temporal-session", 0, None,
        )
        assert rejected == {
            "stop": True, "reason": RolloutStopReason.OBSERVATION_REQUIRED_MISSING,
            "errors": [message],
        }
        runtime.call.assert_not_called()
        recorder.record_observation_validated.assert_not_called()
        recorder.record_inference.assert_not_called()
        recorder.record_step.assert_not_called()
        recorder.record_observation_failed.assert_called_once()
        failed_snapshot, failed_report = recorder.record_observation_failed.call_args.args
        assert failed_snapshot["captured_at_monotonic_ns"] == invalid_capture
        assert failed_snapshot["receipt_at_monotonic_ns"] == 1_990_000_000
        assert failed_report["status"] == "blocked"
        assert failed_report["errors"] == [{
            "feature": "observation.state", "code": code, "message": message,
        }]
        assert failed_report["age_ms_by_feature"] == {}
        assert metrics.observation_validation_failures == 1

        recovered = _run_step(
            runtime, source, config, contract, metadata, None, None,
            recorder, metrics, "temporal-session", 1, None,
        )
    runtime.call.assert_called_once_with(
        "INFER", {"session_id": "temporal-session",
                  "observation": {"observation.state": [0.2, 0.3, 0.4]},
                  "step_index": 1}, timeout_sec=config.runtime_timeout_sec,
    )
    assert recovered["stop"] is False
    assert recovered["step_event_id"] == "recovery-step"
    recorder.record_observation_validated.assert_called_once()
    recovered_snapshot, recovered_report = recorder.record_observation_validated.call_args.args
    assert recovered_snapshot["captured_at_monotonic_ns"] == 1_950_000_000
    assert recovered_snapshot["receipt_at_monotonic_ns"] == 1_990_000_000
    assert recovered_report["status"] == "ok"
    assert recovered_report["errors"] == []
    assert recovered_report["age_ms_by_feature"] == {"observation.state": 50.0}
    recorder.record_inference.assert_called_once()
    assert recorder.record_inference.call_args.args[0] == recovered["proposal"]
    assert recorder.record_inference.call_args.kwargs["parent_event_id"] == "validated-recovery"
    recorder.record_action_mapping.assert_called_once()
    recorder.record_step.assert_called_once()
    assert recorder.record_step.call_args.args[1]["hardware_executed"] is False
    assert metrics.observation_validation_failures == 1
    # Recovery must not mutate or relabel the earlier failure evidence.
    assert failed_report["status"] == "blocked"
    assert failed_snapshot["captured_at_monotonic_ns"] == invalid_capture


@pytest.mark.parametrize("joint_name", ["left_knee", "absent_joint"])
def test_shadow_uses_selected_joint_order_and_never_infers_missing_input(tmp_path, mock_body, joint_name):
    from rosclaw.integrations.lerobot.rollout.loop import run_shadow_loop

    mock_body.joints = dict(zip(
        [joint_name, "left_ankle", "left_hip_pitch"], mock_body.joints.values(), strict=True
    ))
    config = RolloutConfig(
        mode=RolloutMode.SHADOW, policy_path="mock/policy",
        body_id="mock_body", body_override=mock_body, collector="mock",
        steps=1, control_hz=0.0, run_sandbox_preflight=False,
        trace_path=tmp_path / "shadow.jsonl",
    )
    runtime = _make_runtime_manager_mock(list(mock_body.joints))
    with patch(
        "rosclaw.integrations.lerobot.rollout.loop.PersistentRuntimeManager", return_value=runtime
    ):
        result = run_shadow_loop(config)
    calls = [c.args[1] for c in runtime.call.call_args_list if c.args[0] == "INFER"]
    if joint_name == "absent_joint":
        assert result.stop_reason == RolloutStopReason.OBSERVATION_REQUIRED_MISSING, result.errors
        assert not calls
        assert result.metrics["observation_validation_failures"] == 1
    else:
        assert len(calls) == 1, result.errors
        assert calls[0]["observation"]["observation.state"] == [0.5, -0.2, 0.1]
