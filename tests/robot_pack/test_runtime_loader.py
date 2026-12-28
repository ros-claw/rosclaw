from __future__ import annotations

import base64
import contextlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from PIL import Image

from rosclaw.contracts.verification import SignedVerificationEvidence, VerificationClaim
from rosclaw.core.runtime import Runtime, RuntimeConfig
from rosclaw.daemon.client import DaemonClient, DaemonRequestError
from rosclaw.daemon.ledger import DaemonLedger
from rosclaw.daemon.permits import ExecutionPermit, PermitAuthority, action_intent_hash
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.kernel import (
    ActionEnvelope,
    ActionState,
    AuthorizationContext,
    EvidenceLevel,
    ExecutionMode,
    VerificationPolicy,
)
from rosclaw.kernel.preflight_evidence import verification_subject_digest
from rosclaw.mcp.onboarding.installed import InstalledRecord, InstalledRegistry
from rosclaw.robot_pack.catalog import RobotPackCatalog
from rosclaw.robot_pack.instance import configure_robot_instance
from rosclaw.robot_pack.runtime_loader import (
    LimoInitialPoseExecutor,
    LimoInitialPoseShadowExecutor,
    LimoNavigationExecutor,
    LimoNavigationShadowExecutor,
    LimoSpeechExecutor,
    LimoSpeechShadowExecutor,
    LimoToneExecutor,
    LimoToneShadowExecutor,
    RealSenseCaptureExecutor,
    RobotPackRuntimeError,
    load_daemon_robot_pack,
)
from rosclaw.robot_pack.store import RobotPackStore
from rosclaw.robot_pack.verification import _validate_receipt
from rosclaw.robot_pack.verifier import signature_payload, verify_robot_pack


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


@pytest.fixture(autouse=True)
def fixture_ros_master(monkeypatch):
    monkeypatch.setenv("ROS_MASTER_URI", "http://localhost:11311")


def test_limo_worker_environment_passes_only_fixed_pulse_bridge(monkeypatch) -> None:
    monkeypatch.setenv("ROSCLAW_LIMO_PULSE_SERVER", "unix:/run/rosclaw/pulse/native")
    monkeypatch.setenv("UNTRUSTED_AUDIO_DEVICE", "/tmp/device")

    environment = LimoInitialPoseExecutor._worker_environment()

    assert environment["ROSCLAW_LIMO_PULSE_SERVER"] == "unix:/run/rosclaw/pulse/native"
    assert environment["PYTHONDONTWRITEBYTECODE"] == "1"
    assert "UNTRUSTED_AUDIO_DEVICE" not in environment


class _Gateway:
    def __init__(self) -> None:
        self.registrations: list[tuple[str, ExecutionMode, object]] = []

    def register_executor(self, capability: str, mode: ExecutionMode, executor: object) -> None:
        self.registrations.append((capability, mode, executor))


def _instance(home: Path):
    InstalledRegistry(home=home).add(
        InstalledRecord(
            server_name="librealsense-mcp",
            manifest_id="librealsense",
            name="librealsense-mcp",
            version="1",
            installed_at="2026-07-21T00:00:00Z",
            artifact_type="test",
            server_dir=str(home / "mcp"),
            extra={"repo_commit": "fdea4c3cfd03e7acf1adb664a9ffca5733d44b59"},
        )
    )
    return configure_robot_instance(
        "realsense",
        home=home,
        instance_id="daemon-d405",
        serial="DAEMON123",
        model="D405",
        allow_offline=True,
    )[0]


def _action(
    instance,
    *,
    approved: bool = True,
    body_snapshot_hash: str | None = None,
    **arguments,
) -> ActionEnvelope:
    return ActionEnvelope(
        action_id="action-camera-test",
        actor_id="test-agent",
        agent_framework="pytest",
        session_id="session-rs",
        body_id=instance.instance_id,
        body_snapshot_hash=body_snapshot_hash or instance.body_snapshot_hash,
        capability_id="camera.capture_rgbd",
        arguments=arguments,
        execution_mode=ExecutionMode.REAL,
        authorization=AuthorizationContext(
            principal_id="operator",
            approved=approved,
            approval_id="approval",
            scopes=["camera.capture_rgbd"],
        ),
    )


def _limo_instance(tmp_path: Path):
    source = tmp_path / "adapter"
    workers = source / "worker"
    workers.mkdir(parents=True)
    for name in (
        "limo_initial_pose_worker.py",
        "limo_navigation_worker.py",
        "limo_speech_worker.py",
        "limo_tone_worker.py",
    ):
        (workers / name).write_text("# fixed worker fixture\n", encoding="utf-8")
    instance = SimpleNamespace(
        instance_id="limo",
        body_snapshot_hash="a" * 64,
        device=SimpleNamespace(stable_uri="ros1://localhost/limo"),
        adapter=SimpleNamespace(component_id="limo-ros-mcp"),
    )
    return instance, source


def _limo_action(instance, **argument_overrides) -> ActionEnvelope:
    arguments = {
        "schema_version": "limo.initial-pose.v1",
        "target_pose": {"frame_id": "map", "x": 0.75, "y": -1.25, "yaw": 0.35},
        "route_policy_id": "lab-default",
        "route_policy_hash": "sha256:route",
        "map_id": "lab-map",
        "map_image_hash": "sha256:map",
        "covariance_diagonal": [0.25, 0.25, 0.0, 0.0, 0.0, 0.0685],
        "expected_effect": {
            "kind": "localization_initialized",
            "final_frame": "map",
            "map_to_odom_required": True,
        },
        **argument_overrides,
    }
    return ActionEnvelope(
        action_id="action-limo-initial-pose",
        actor_id="test-agent",
        agent_framework="pytest",
        session_id="session-limo",
        body_id=instance.instance_id,
        body_snapshot_hash=instance.body_snapshot_hash,
        capability_id="limo.set_initial_pose",
        arguments=arguments,
        execution_mode=ExecutionMode.REAL,
        authorization=AuthorizationContext(
            principal_id="operator",
            approved=True,
            approval_id="permit-limo",
            scopes=["limo.set_initial_pose"],
        ),
        verification_policy=VerificationPolicy(
            required_evidence=EvidenceLevel.TASK_VERIFIED,
            timeout_sec=15.0,
        ),
    )


def _limo_navigation_action(instance, **argument_overrides) -> ActionEnvelope:
    arguments = {
        "schema_version": "limo.navigation.v2",
        "target_pose": {"frame_id": "map", "x": 0.4, "y": 0.0, "yaw": 0.0},
        "readiness_snapshot_hash": "sha256:readiness",
        "route_policy_id": "lab-default",
        "route_policy_hash": "sha256:route",
        "map_id": "lab-map",
        "map_image_hash": "sha256:map",
        "goal_tolerance": {"xy_m": 0.15, "yaw_rad": 0.2},
        "expected_effect": {
            "kind": "navigate_to_pose",
            "final_frame": "map",
            "stop_required": True,
        },
        **argument_overrides,
    }
    return ActionEnvelope(
        action_id="action-limo-navigation",
        actor_id="test-agent",
        agent_framework="pytest",
        session_id="session-limo-navigation",
        body_id=instance.instance_id,
        body_snapshot_hash=instance.body_snapshot_hash,
        capability_id="limo.navigate_to_pose",
        arguments=arguments,
        execution_mode=ExecutionMode.REAL,
        authorization=AuthorizationContext(
            principal_id="operator",
            approved=True,
            approval_id="permit-navigation",
            scopes=["limo.navigate_to_pose"],
        ),
        verification_policy=VerificationPolicy(
            required_evidence=EvidenceLevel.TASK_VERIFIED,
            timeout_sec=60.0,
        ),
    )


def _limo_tone_action(instance, **argument_overrides) -> ActionEnvelope:
    arguments = {
        "schema_version": "limo.tone.v1",
        "frequency_hz": 660,
        "duration_sec": 0.6,
        "volume_percent": 18,
        "expected_effect": {
            "kind": "speaker_tone",
            "playback_required": True,
            "mixer_restore_required": True,
            "microphone_loopback_required": True,
        },
        **argument_overrides,
    }
    return ActionEnvelope(
        action_id="action-limo-tone",
        actor_id="test-agent",
        agent_framework="pytest",
        session_id="session-limo-tone",
        body_id=instance.instance_id,
        body_snapshot_hash=instance.body_snapshot_hash,
        capability_id="limo.play_tone",
        arguments=arguments,
        execution_mode=ExecutionMode.REAL,
        authorization=AuthorizationContext(
            principal_id="operator",
            approved=True,
            approval_id="permit-tone",
            scopes=["limo.play_tone"],
        ),
        verification_policy=VerificationPolicy(
            required_evidence=EvidenceLevel.TASK_VERIFIED,
            timeout_sec=10.0,
        ),
    )


def _limo_speech_action(instance, **argument_overrides) -> ActionEnvelope:
    arguments = {
        "schema_version": "limo.speech.v1",
        "text": "你好，我是 ROSClaw LIMO 巡检机器人。",
        "language": "cmn",
        "volume_percent": 18,
        "rate_wpm": 160,
        "expected_effect": {
            "kind": "speaker_speech",
            "playback_required": True,
            "mixer_restore_required": True,
            "microphone_loopback_required": True,
            "content_recognition_required": False,
        },
        **argument_overrides,
    }
    return ActionEnvelope(
        action_id="action-limo-speech",
        actor_id="test-agent",
        agent_framework="pytest",
        session_id="session-limo-speech",
        body_id=instance.instance_id,
        body_snapshot_hash=instance.body_snapshot_hash,
        capability_id="limo.speak_text",
        arguments=arguments,
        execution_mode=ExecutionMode.REAL,
        authorization=AuthorizationContext(
            principal_id="operator",
            approved=True,
            approval_id="permit-speech",
            scopes=["limo.speak_text"],
        ),
        verification_policy=VerificationPolicy(
            required_evidence=EvidenceLevel.TASK_VERIFIED,
            timeout_sec=15.0,
        ),
    )


def _limo_tone_loopback_payload() -> dict[str, object]:
    return {
        "detected": True,
        "sensor": "onboard_usb_microphone",
        "capture_device": "plughw:2,0",
        "target_frequency_hz": 660,
        "target_gain_db": 24.0,
        "thresholds": {
            "minimum_target_dbfs": -45.0,
            "minimum_gain_db": 10.0,
            "minimum_prominence_db": 8.0,
        },
        "baseline": {"target_dbfs": -54.0},
        "during_playback": {
            "target_dbfs": -30.0,
            "target_prominence_db": 18.0,
        },
        "audio_retained": False,
        "audio_content_returned": False,
    }


def _limo_speech_loopback_payload() -> dict[str, object]:
    return {
        "detected": True,
        "sensor": "onboard_usb_microphone",
        "capture_device": "plughw:2,0",
        "rms_gain_db": 18.5,
        "thresholds": {"minimum_rms_dbfs": -45.0, "minimum_gain_db": 8.0},
        "baseline": {"sample_count": 1600, "rms_dbfs": -55.0, "peak_dbfs": -44.0},
        "during_playback": {
            "sample_count": 16000,
            "rms_dbfs": -36.5,
            "peak_dbfs": -20.0,
        },
        "content_recognition_performed": False,
        "audio_retained": False,
        "audio_content_returned": False,
    }


def _limo_navigation_worker_payload(
    action: ActionEnvelope, *, movement_expected: bool = True, motion_observed: bool = True
) -> dict[str, object]:
    initial_x = 0.0 if movement_expected else 0.39
    initial_y = 0.0 if movement_expected else 0.01
    initial_rotation = [0, 0, 0, 1] if movement_expected else [0, 0, math.sin(0.01), math.cos(0.01)]
    return {
        "protocol": "rosclaw.limo.worker.v1",
        "ok": True,
        "accepted": True,
        "action_id": action.action_id,
        "operation": "NAVIGATE_TO_POSE",
        "action_server": "/move_base",
        "terminal_state": 3,
        "terminal_text": "Goal reached.",
        "dispatched_wall_time": 10.0,
        "completed_wall_time": 20.0,
        "observed_final_pose": {"frame_id": "map", "x": 0.39, "y": 0.01, "yaw": 0.02},
        "observed_final_pose_source": "tf_map_to_base",
        "position_error_m": math.hypot(0.39 - 0.4, 0.01),
        "yaw_error_rad": 0.02,
        "stopped_odometry": {"linear_speed_mps": 0.0, "angular_speed_radps": 0.0},
        "preflight": {
            "chassis_error_code": 0,
            "map_to_odom": {"translation": [0, 0, 0], "rotation": [0, 0, 0, 1]},
            "map_to_base": {"translation": [initial_x, initial_y, 0], "rotation": initial_rotation},
            "initial_goal_error": {
                "position_m": math.hypot(0.4 - initial_x, initial_y),
                "yaw_rad": 0.0 if movement_expected else 0.02,
            },
            "active_goal_tolerance": {"xy_m": 0.15, "yaw_rad": 0.15},
            "requested_goal_satisfied": not movement_expected,
            "goal_already_satisfied": not movement_expected,
            "source_observations": {
                sensor: {
                    "clock_domain": "ros",
                    "source_time_sec": 10.0,
                    "checked_time_sec": 10.5,
                    "age_sec": 0.5,
                }
                for sensor in ("odometry", "map_transform", "scan")
            },
        },
        "map_to_base_after": {
            "translation": [0.39, 0.01, 0],
            "rotation": [0, 0, math.sin(0.01), math.cos(0.01)],
        },
        "motion_evidence": {
            "movement_expected": movement_expected,
            "motion_observed": motion_observed,
            "odom_translation_m": 0.39 if motion_observed else 0.0,
            "odom_rotation_rad": 0.02 if motion_observed else 0.0,
            "map_translation_m": math.hypot(0.39, 0.01) if movement_expected else 0.0,
            "map_rotation_rad": 0.02 if movement_expected else 0.0,
            "translation_threshold_m": 0.02,
            "rotation_threshold_rad": 0.03,
            "physical_motion_independently_observed": False,
        },
    }


@pytest.mark.parametrize(
    "invalid", [None, "non_numeric", "invalid_rotation", "subscriber", "clock"]
)
def test_limo_executor_returns_task_verified_receipt(tmp_path, monkeypatch, invalid) -> None:
    instance, source = _limo_instance(tmp_path)
    action = _limo_action(instance)
    result_payload = {
        "protocol": "rosclaw.limo.worker.v1",
        "ok": True,
        "accepted": True,
        "action_id": action.action_id,
        "operation": "SET_INITIAL_POSE",
        "topic": "/initialpose",
        "subscriber_count": 1,
        "dispatched_wall_time": 10.0,
        "completed_wall_time": 11.0,
        "observed_amcl_pose": {"frame_id": "map", "x": 0.8, "y": -1.2, "yaw": 0.4},
        "map_to_odom": {
            "translation": [0.8, -1.2, 0.0],
            "rotation": [0.0, 0.0, math.sin(0.2), math.cos(0.2)],
        },
    }
    if invalid == "non_numeric":
        result_payload["observed_amcl_pose"]["yaw"] = True
    elif invalid == "invalid_rotation":
        result_payload["map_to_odom"]["rotation"] = [0, 0, 0, 0]
    elif invalid == "subscriber":
        result_payload["subscriber_count"] = True
    elif invalid == "clock":
        result_payload["completed_wall_time"] = 8.0

    def fake_run(command, **kwargs):
        assert command[0] == "/usr/bin/python2"
        assert kwargs["env"]["ROS_MASTER_URI"] == "http://localhost:11311"
        request = __import__("json").loads(kwargs["input"])
        assert request["operation"] == "SET_INITIAL_POSE"
        return SimpleNamespace(
            returncode=0, stdout=__import__("json").dumps(result_payload), stderr=""
        )

    monkeypatch.setattr("rosclaw.robot_pack.runtime_loader.subprocess.run", fake_run)
    result = LimoInitialPoseExecutor(instance, adapter_source=source)(action)

    if invalid:
        assert result.final_state is ActionState.FAILED
        assert result.errors[0]["code"] == "LIMO_INITIAL_POSE_VERIFICATION_FAILED"
        return
    assert result.final_state is ActionState.COMPLETED
    assert result.evidence_level is EvidenceLevel.TASK_VERIFIED
    assert result.dispatch_result["topic"] == "/initialpose"
    assert result.verification_result["success"] is True


def test_limo_executor_rejects_contract_drift_before_worker(tmp_path, monkeypatch) -> None:
    instance, source = _limo_instance(tmp_path)
    called = False

    def fake_run(*_args, **_kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr("rosclaw.robot_pack.runtime_loader.subprocess.run", fake_run)
    result = LimoInitialPoseExecutor(instance, adapter_source=source)(
        _limo_action(instance, covariance_diagonal=[1.0] * 6)
    )

    assert result.final_state is ActionState.FAILED
    assert result.errors[0]["code"] == "LIMO_INITIAL_POSE_CONTRACT_INVALID"
    assert called is False


def test_limo_shadow_executor_validates_without_worker_dispatch(tmp_path, monkeypatch) -> None:
    instance, source = _limo_instance(tmp_path)
    action = _limo_action(instance)
    action.execution_mode = ExecutionMode.SHADOW
    action.authorization = AuthorizationContext()

    def forbidden_run(*_args, **_kwargs):
        pytest.fail("SHADOW executor must not launch the ROS worker")

    monkeypatch.setattr("rosclaw.robot_pack.runtime_loader.subprocess.run", forbidden_run)
    result = LimoInitialPoseShadowExecutor(instance, adapter_source=source)(action)

    assert result.final_state is ActionState.COMPLETED
    assert result.dispatch_result["hardware_dispatched"] is False
    assert result.verification_result["success"] is True


@pytest.mark.parametrize(
    "master", [None, "http://other-fixture.invalid:11311", "http://localhost:12345"]
)
def test_limo_motion_never_launches_on_unbound_ros_master(tmp_path, monkeypatch, master) -> None:
    instance, source = _limo_instance(tmp_path)
    if master is None:
        monkeypatch.delenv("ROS_MASTER_URI")
    else:
        monkeypatch.setenv("ROS_MASTER_URI", master)

    def no_launch(*_args, **_kwargs):
        pytest.fail("worker launch is forbidden without a matching ROS master")

    monkeypatch.setattr(subprocess, "run", no_launch)
    monkeypatch.setattr(subprocess, "Popen", no_launch)
    for executor_type, action in (
        (LimoInitialPoseExecutor, _limo_action(instance)),
        (LimoNavigationExecutor, _limo_navigation_action(instance)),
    ):
        result = executor_type(instance, adapter_source=source)(action)
        assert result.errors[0]["code"] == "LIMO_ROS_MASTER_MISMATCH"
        assert result.dispatch_result["accepted"] is False


def test_limo_recovery_keeps_goal_record_on_wrong_master(tmp_path, monkeypatch) -> None:
    instance, source = _limo_instance(tmp_path)
    record = tmp_path / "recovery" / "goal.json"
    executor = LimoNavigationExecutor(
        instance, adapter_source=source, active_cancel_supported=True, recovery_record=record
    )
    recorded = json.dumps({"action_id": "action-interrupted", "ros_goal_id": "goal:interrupted"})
    record.write_text(recorded)
    record.chmod(0o600)
    monkeypatch.setenv("ROS_MASTER_URI", "http://other-fixture.invalid:11311")

    def no_launch(*_args, **_kwargs):
        pytest.fail("recovery must not launch a worker on another ROS master")

    monkeypatch.setattr(subprocess, "run", no_launch)
    result = executor.reconcile_interrupted_goal()

    assert result is not None and result["physical_stop_observed"] is False
    assert "Configure ROS_MASTER_URI" in result["error"]
    assert record.read_text() == recorded


def _navigation_fixture_worker(
    instance, source, payload, *, active_cancel_supported=False
) -> LimoNavigationExecutor:
    executor = LimoNavigationExecutor(
        instance,
        adapter_source=source,
        python_executable=sys.executable,
        active_cancel_supported=active_cancel_supported,
    )
    executor.worker_path.write_text(
        "import json, sys\n"
        "assert json.load(sys.stdin)['operation'] == 'NAVIGATE_TO_POSE'\n"
        f"print({json.dumps(payload)!r})\n",
        encoding="utf-8",
    )
    return executor


def _limo_stop_evidence() -> dict[str, Any]:
    return {
        "ros_goal_id": "goal:owned",
        "cancel_requested": True,
        "ros_goal_terminal_state": 2,
        "ros_goal_cancel_confirmed": True,
        "stopped_odometry": {
            "clock_domain": "ros",
            "terminal_ros_time_sec": 11.8,
            "first_stopped_source_time_sec": 11.9,
            "source_time_sec": 12.0,
            "checked_time_sec": 12.1,
            "age_sec": 0.1,
            "linear_speed_mps": 0.0,
            "angular_speed_radps": 0.0,
        },
        "physical_stop_observed": False,
    }


def test_daemon_supervision_reaches_only_the_exact_managed_limo_worker(tmp_path) -> None:
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    payload = _limo_navigation_worker_payload(action)
    payload.update(
        ros_goal_id="goal:supervision-fixture",
        dispatched_ros_time_sec=11.0,
        stopped_odometry=_limo_stop_evidence()["stopped_odometry"],
        final_transform_observation={
            "clock_domain": "ros",
            "source_time_sec": 12.0,
            "checked_time_sec": 12.1,
            "age_sec": 0.1,
        },
    )
    executor = _navigation_fixture_worker(instance, source, payload, active_cancel_supported=True)
    fixture = executor.worker_path.read_text(encoding="utf-8")
    executor.worker_path.write_text(
        "import os, select, struct, time\n"
        "fd = int(os.environ['ROSCLAW_LIMO_SUPERVISION_FD'])\n"
        "assert select.select([fd], [], [], 2)[0], 'no daemon supervision'\n"
        "checked_at = struct.unpack('!d', os.read(fd, 8))[0]\n"
        "assert 0 <= time.monotonic() - checked_at < 0.25\n" + fixture,
        encoding="utf-8",
    )
    runtime = Runtime(RuntimeConfig(robot_id=instance.instance_id))
    runtime.register_driver(action.capability_id, executor)
    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.REAL, executor)
    peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
    permits = PermitAuthority()
    assert action.authorization.approval_id is not None
    permits.register(
        ExecutionPermit(
            permit_id=action.authorization.approval_id,
            principal_id="operator",
            peer_uid=peer.uid,
            body_id=instance.instance_id,
            body_snapshot_hash=instance.body_snapshot_hash,
            capabilities=(action.capability_id,),
            action_intent_hash=action_intent_hash(action),
            expires_at=datetime.now(UTC) + timedelta(minutes=1),
        )
    )
    service = DaemonControlPlane(runtime=runtime, permits=permits)
    service.start()
    try:
        service.arm_runtime("Synthetic LIMO worker supervision test", peer)
        service.request_action(action, peer)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            result = service.get_action_status(action.action_id, peer)
            if result["state"] == "FINISHED":
                receipt = result["receipt"]
                assert receipt["final_state"] == "COMPLETED", receipt["errors"]
                return
            time.sleep(0.01)
        pytest.fail("daemon did not finish the supervised fixture action")
    finally:
        service.close()


def _limo_interrupted_payload(action: ActionEnvelope, stop: dict[str, Any]) -> dict[str, Any]:
    return {
        "protocol": "rosclaw.limo.worker.v1",
        "operation": "NAVIGATE_TO_POSE",
        "action_id": action.action_id,
        "ok": False,
        "accepted": True,
        "error": "navigation worker interrupted",
        "stop_evidence": stop,
    }


def test_limo_worker_failure_preserves_exact_goal_and_stop_evidence(tmp_path) -> None:
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    stop = _limo_stop_evidence()
    executor = _navigation_fixture_worker(instance, source, _limo_interrupted_payload(action, stop))

    result = executor(action)

    assert result.final_state is ActionState.FAILED
    assert result.dispatch_result["accepted"] is True
    assert result.dispatch_result["ros_goal_id"] == "goal:owned"
    assert result.verification_result["stop_evidence"] == stop
    assert result.verification_result["physical_stop_observed"] is False


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"stopped_odometry": None},
        {"ros_goal_terminal_state": 2.0},
        {"ros_goal_id": "   "},
        {
            "stopped_odometry": {
                **_limo_stop_evidence()["stopped_odometry"],
                "terminal_ros_time_sec": 12.1,
            }
        },
        {
            "stopped_odometry": {
                **_limo_stop_evidence()["stopped_odometry"],
                "first_stopped_source_time_sec": 12.0,
            }
        },
    ],
)
def test_active_cancel_targets_owned_worker_and_waits_for_evidence(tmp_path, change) -> None:
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    stop = _limo_stop_evidence() | change
    result_json = json.dumps(_limo_interrupted_payload(action, stop))
    ready = tmp_path / "cancel-worker-ready"
    executor = LimoNavigationExecutor(
        instance,
        adapter_source=source,
        python_executable=sys.executable,
        active_cancel_supported=True,
    )
    executor.worker_path.write_text(
        f"""
import os, signal, sys
from pathlib import Path

def stop(*_):
    print({result_json!r})
    sys.exit(1)

assert int(os.environ["ROSCLAW_LIMO_WORKER_PARENT_PID"]) == os.getppid()
signal.signal(signal.SIGTERM, stop)
sys.stdin.read()
Path({str(ready)!r}).touch()
signal.pause()
""",
        encoding="utf-8",
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        execution = pool.submit(executor, action)
        deadline = time.monotonic() + 2
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        try:
            assert ready.exists()
            assert executor.request_cancel("other-action") is False
            assert not execution.done()
            assert executor.request_cancel(action.action_id) is True
            result = execution.result(timeout=2)
        finally:
            if not execution.done():
                executor.emergency_stop()

    assert result.final_state is (ActionState.FAILED if change else ActionState.CANCELLED)
    assert result.verification_result["physical_stop_observed"] is False


@pytest.mark.parametrize("proof", [True, False])
def test_navigation_cancel_before_ros_goal_requires_worker_proof(tmp_path, proof) -> None:
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    ready = tmp_path / "preflight-ready"
    executor = LimoNavigationExecutor(
        instance,
        adapter_source=source,
        python_executable=sys.executable,
        active_cancel_supported=True,
        recovery_record=tmp_path / "recovery" / "goal.json",
    )
    response = {"protocol": "rosclaw.limo.worker.v1", "ok": False}
    if proof:
        response.update(
            error_code="LIMO_NAVIGATION_WORKER_FAILED",
            error="navigation worker interrupted before move_base dispatch",
        )
    executor.worker_path.write_text(
        f"""
import signal, sys
from pathlib import Path

def stop(*_):
    print({json.dumps(response)!r})
    sys.exit(1)

signal.signal(signal.SIGTERM, stop)
sys.stdin.read()
Path({str(ready)!r}).touch()
signal.pause()
""",
        encoding="utf-8",
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        execution = pool.submit(executor, action)
        deadline = time.monotonic() + 2
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        try:
            assert ready.exists()
            assert executor.request_cancel(action.action_id) is True
            result = execution.result(timeout=2)
        finally:
            if not execution.done():
                executor.emergency_stop()

    assert result.final_state is (ActionState.CANCELLED if proof else ActionState.FAILED)
    assert result.dispatch_result == {"accepted": False if proof else None}
    assert result.verification_result["physical_stop_observed"] is False
    assert result.errors[0]["code"] == (
        "ACTION_CANCELLED_BEFORE_DISPATCH" if proof else "LIMO_NAVIGATION_STOP_UNVERIFIED"
    )
    assert not (tmp_path / "recovery" / "goal.json").exists()


def test_killed_navigation_worker_recovers_only_the_recorded_goal(tmp_path) -> None:
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    executor = LimoNavigationExecutor(
        instance,
        adapter_source=source,
        python_executable=sys.executable,
        active_cancel_supported=True,
    )
    expected_scope = {"action_id": action.action_id, "ros_goal_id": "goal:owned"}
    executor.worker_path.write_text(
        f"""
import json, os, signal, sys
from pathlib import Path

payload = json.load(sys.stdin)
if sys.argv[1:] == ["--recover-goal"]:
    assert payload == {expected_scope!r}
    evidence = dict(payload, ros_goal_cancel_confirmed=True, cancel_requested=True,
                    ros_goal_terminal_state=2, physical_stop_observed=False)
    print(json.dumps(dict(protocol="rosclaw.limo.worker.v1", ok=True, recovered_stop=evidence)))
else:
    path = Path(os.environ["ROSCLAW_LIMO_GOAL_RECORD"])
    path.write_text(json.dumps({expected_scope!r}))
    os.write(2, bytes([255]))
    os.kill(os.getpid(), signal.SIGKILL)
""",
        encoding="utf-8",
    )

    result = executor(action)

    assert result.final_state is ActionState.FAILED
    assert result.dispatch_result["accepted"] is None
    assert result.verification_result["recovery_stop_evidence"]["ros_goal_id"] == "goal:owned"
    assert result.verification_result["physical_stop_observed"] is False
    assert executor(action).errors[0]["code"] == "EMERGENCY_STOP_LATCHED"


@pytest.mark.parametrize(
    ("terminal_state", "cancel_confirmed"),
    [(2, True), (8, True), (3, False), (4, False), (None, False)],
)
def test_limo_restart_reconciles_stored_goal_and_latches_navigation(
    tmp_path, terminal_state, cancel_confirmed
):
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    pending = tmp_path / "private-recovery" / "goal.json"
    executor = LimoNavigationExecutor(
        instance,
        adapter_source=source,
        python_executable=sys.executable,
        active_cancel_supported=True,
        recovery_record=pending,
    )
    expected = {"action_id": action.action_id, "ros_goal_id": "goal:before-daemon-crash"}
    pending.write_text(json.dumps(expected), encoding="utf-8")
    pending.chmod(0o600)
    executor.worker_path.write_text(
        f"""
import json, sys
assert sys.argv[1:] == ["--recover-goal"]
payload = json.load(sys.stdin)
assert payload == {expected!r}
evidence = dict(payload, ros_goal_cancel_confirmed={cancel_confirmed!r}, cancel_requested=True,
    ros_goal_terminal_state={terminal_state!r})
print(json.dumps(dict(protocol="rosclaw.limo.worker.v1", ok=True, recovered_stop=evidence)))
""",
        encoding="utf-8",
    )

    after_restart = LimoNavigationExecutor(
        instance,
        adapter_source=source,
        python_executable=sys.executable,
        active_cancel_supported=True,
        recovery_record=pending,
    )
    evidence = after_restart.reconcile_interrupted_goal()

    assert evidence == dict(
        expected,
        cancel_requested=True,
        ros_goal_cancel_confirmed=cancel_confirmed,
        ros_goal_terminal_state=terminal_state,
        physical_stop_observed=False,
    )
    assert pending.exists() is (terminal_state is None)
    assert after_restart(action).errors[0]["code"] == "EMERGENCY_STOP_LATCHED"


@pytest.mark.parametrize(
    "fault",
    [
        "missing_state",
        "active",
        "lost",
        "float_state",
        "conflicting_state",
        "unsolicited",
        "duplicate_terminal",
        "oversize",
        "nonfinite",
        "journal_collision",
    ],
)
def test_limo_unconfirmed_recovery_keeps_the_only_goal_record(tmp_path, fault):
    instance, source = _limo_instance(tmp_path)
    pending = tmp_path / "private-recovery" / "goal.json"
    executor = LimoNavigationExecutor(
        instance,
        adapter_source=source,
        python_executable=sys.executable,
        active_cancel_supported=True,
        recovery_record=pending,
    )
    scope = {"action_id": "before-restart", "ros_goal_id": "goal:owned"}
    record = json.dumps(scope)
    evidence = _limo_stop_evidence() | scope
    if fault == "journal_collision":
        record = '{"ros_goal_id":"another",' + record[1:]
    elif fault == "missing_state":
        del evidence["ros_goal_terminal_state"]
    elif fault == "unsolicited":
        evidence["cancel_requested"] = False
    elif fault in {"active", "lost", "float_state", "conflicting_state"}:
        evidence["ros_goal_terminal_state"] = {
            "active": 1,
            "lost": 9,
            "float_state": 2.0,
            "conflicting_state": 3,
        }[fault]
    pending.write_text(record)
    pending.chmod(0o600)
    response = json.dumps(
        {"protocol": "rosclaw.limo.worker.v1", "ok": True, "recovered_stop": evidence}
    )
    if fault == "duplicate_terminal":
        response = response.replace(
            '"ros_goal_terminal_state":', '"ros_goal_terminal_state":1,"ros_goal_terminal_state":'
        )
    elif fault == "oversize":
        response += " " * (262144 - len(response)) + "trailing"
    elif fault == "nonfinite":
        response = response.replace('"linear_speed_mps": 0.0', '"linear_speed_mps": 1e999')
    invoked = tmp_path / "called"
    executor.worker_path.write_text(
        "import sys\nfrom pathlib import Path\n"
        "assert sys.argv[1:] == ['--recover-goal']\n"
        f"Path({str(invoked)!r}).touch()\nprint({response!r})\n"
    )
    recovered = executor.reconcile_interrupted_goal()
    assert invoked.exists() is (fault != "journal_collision")
    assert pending.read_text() == record
    assert recovered["physical_stop_observed"] is False
    assert not recovered.get("ros_goal_cancel_confirmed")
    assert executor(_limo_navigation_action(instance)).errors[0]["code"] == "EMERGENCY_STOP_LATCHED"


def test_limo_terminal_worker_removes_persistent_goal_record(tmp_path):
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    payload = _limo_navigation_worker_payload(action)
    payload.update(
        ros_goal_id="goal:completed",
        dispatched_ros_time_sec=11.0,
        stopped_odometry=_limo_stop_evidence()["stopped_odometry"],
        final_transform_observation={
            "clock_domain": "ros",
            "source_time_sec": 12.0,
            "checked_time_sec": 12.1,
            "age_sec": 0.1,
        },
    )
    pending = tmp_path / "private-recovery" / "goal.json"
    executor = LimoNavigationExecutor(
        instance,
        adapter_source=source,
        python_executable=sys.executable,
        active_cancel_supported=True,
        recovery_record=pending,
    )
    executor.worker_path.write_text(
        f"""
import json, os, sys
from pathlib import Path
request = json.load(sys.stdin)
record = Path(os.environ["ROSCLAW_LIMO_GOAL_RECORD"])
assert record == Path({str(pending)!r})
record.write_text(json.dumps(dict(action_id=request['action_id'], ros_goal_id='goal:completed')))
record.chmod(0o600)
print({json.dumps(payload)!r})
""",
        encoding="utf-8",
    )

    assert executor(action).final_state is ActionState.COMPLETED
    assert not pending.exists()
    assert executor.reconcile_interrupted_goal() is None


def test_limo_goal_remains_recoverable_after_both_processes_die(tmp_path):
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    record = tmp_path / "private-recovery" / "goal.json"
    ready = tmp_path / "goal-published"
    executor = LimoNavigationExecutor(
        instance,
        adapter_source=source,
        python_executable=sys.executable,
        active_cancel_supported=True,
        recovery_record=record,
    )
    executor.worker_path.write_text(
        f"""
import json, os, signal, sys
from pathlib import Path

request = json.load(sys.stdin)
if sys.argv[1:] == ["--recover-goal"]:
    assert request == {{'action_id': {action.action_id!r}, 'ros_goal_id': 'goal:daemon-killed'}}
    evidence = dict(request, cancel_requested=True, ros_goal_cancel_confirmed=True, ros_goal_terminal_state=2)
    print(json.dumps(dict(protocol='rosclaw.limo.worker.v1', ok=True, recovered_stop=evidence)))
else:
    path = os.environ['ROSCLAW_LIMO_GOAL_RECORD']
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'w') as stream:
        json.dump(dict(action_id=request['action_id'], ros_goal_id='goal:daemon-killed'), stream)
    Path({str(ready)!r}).touch()
    signal.pause()
""",
        encoding="utf-8",
    )
    runner = f"""
from pathlib import Path
from types import SimpleNamespace
from rosclaw.robot_pack.runtime_loader import LimoNavigationExecutor
from rosclaw.kernel import ActionEnvelope

instance = SimpleNamespace(instance_id={instance.instance_id!r},
    body_snapshot_hash={instance.body_snapshot_hash!r},
    device=SimpleNamespace(stable_uri={instance.device.stable_uri!r}),
    adapter=SimpleNamespace(component_id={instance.adapter.component_id!r}))
executor = LimoNavigationExecutor(instance, adapter_source=Path({str(source)!r}),
    python_executable={sys.executable!r}, active_cancel_supported=True,
    recovery_record=Path({str(record)!r}))
executor(ActionEnvelope.from_dict({action.to_dict()!r}))
"""
    import rosclaw

    env = {**os.environ, "PYTHONPATH": str(Path(rosclaw.__file__).resolve().parent.parent)}
    process = subprocess.Popen([sys.executable, "-c", runner], start_new_session=True, env=env)
    try:
        deadline = time.monotonic() + 4
        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists() and record.exists()
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=2)

    recovered = executor.reconcile_interrupted_goal()
    assert recovered is not None and recovered["ros_goal_cancel_confirmed"] is True
    assert recovered["ros_goal_id"] == "goal:daemon-killed"
    assert recovered["physical_stop_observed"] is False
    assert not record.exists()


@pytest.mark.parametrize(
    "field",
    ['"accepted":false', '"extra":1e999', '"extra":NaN', '"extra":Infinity', '"extra":"\\udc00"'],
)
def test_limo_navigation_rejects_ambiguous_worker_json(tmp_path, field):
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    payload = _limo_navigation_worker_payload(action)
    executor = _navigation_fixture_worker(instance, source, payload)
    text = "{" + field + "," + json.dumps(payload)[1:]
    executor.worker_path.write_text(f"import sys\nsys.stdin.read()\nprint({text!r})\n")
    result = executor(action)
    assert result.final_state is ActionState.FAILED
    assert result.errors[0]["code"] == "LIMO_WORKER_PROTOCOL_ERROR"


def test_limo_navigation_executor_returns_task_verified_receipt(tmp_path) -> None:
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    payload = _limo_navigation_worker_payload(action)

    result = _navigation_fixture_worker(instance, source, payload)(action)

    assert result.final_state is ActionState.COMPLETED
    assert result.evidence_level is EvidenceLevel.TASK_VERIFIED
    assert result.dispatch_result["terminal_state"] == 3
    assert result.dispatch_result["motion_observed"] is True
    assert result.verification_result["success"] is True


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("observed_final_pose.x", -0.39),
        ("observed_final_pose.yaw", 1.2),
        ("observed_final_pose.x", "0.39"),
        ("observed_final_pose.y", False),
        ("observed_final_pose_source", "delayed_amcl"),
        ("position_error_m", -0.05),
        ("position_error_m", 0.0),
        ("yaw_error_rad", False),
        ("map_to_base_after.translation", [0.05, 0, 0]),
        ("map_to_base_after.rotation", [0, 0, 0, 0]),
        ("preflight.map_to_odom.rotation", [0, 0, 0, True]),
        ("preflight.map_to_base.translation", [0.39, 0.01, 0]),
        ("preflight.active_goal_tolerance.xy_m", 0.5),
        ("preflight.initial_goal_error.position_m", 0.0),
        ("preflight.chassis_error_code", False),
        ("preflight.source_observations.scan.age_sec", 10.0),
        ("preflight.source_observations.odometry", None),
        ("preflight.source_observations.map_transform.checked_time_sec", 14.0),
        ("motion_evidence.map_translation_m", 0.01),
        ("motion_evidence.odom_translation_m", 0.0),
        ("motion_evidence.odom_rotation_rad", True),
        ("motion_evidence.translation_threshold_m", 0.0),
        ("motion_evidence.rotation_threshold_rad", 0.0001),
        ("motion_evidence.physical_motion_independently_observed", True),
        ("stop_evidence", _limo_stop_evidence()),
        ("stopped_odometry.linear_speed_mps", False),
        ("stopped_odometry.terminal_ros_time_sec", 10.5),
        ("stopped_odometry.terminal_ros_time_sec", True),
        ("stopped_odometry.terminal_ros_time_sec", None),
        ("stopped_odometry.first_stopped_source_time_sec", 11.7),
        ("stopped_odometry.first_stopped_source_time_sec", 12.0),
        ("stopped_odometry.first_stopped_source_time_sec", True),
        ("stopped_odometry.first_stopped_source_time_sec", None),
        (
            "final_transform_observation",
            {
                "clock_domain": "ros",
                "source_time_sec": 11.2,
                "checked_time_sec": 12.1,
                "age_sec": 0.9,
            },
        ),
        (
            "final_transform_observation",
            {
                "clock_domain": "ros",
                "source_time_sec": 11.99,
                "checked_time_sec": 12.1,
                "age_sec": 0.11,
            },
        ),
        (
            "final_transform_observation",
            {
                "clock_domain": "ros",
                "source_time_sec": 12.0,
                "checked_time_sec": 12.0,
                "age_sec": 0.0,
            },
        ),
    ],
)
def test_limo_cannot_verify_contradictory_goal_evidence(tmp_path, path, value):
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    payload = _limo_navigation_worker_payload(action)
    payload.update(
        ros_goal_id="goal:owned",
        dispatched_ros_time_sec=11.0,
        stopped_odometry=_limo_stop_evidence()["stopped_odometry"],
        final_transform_observation={
            "clock_domain": "ros",
            "source_time_sec": 12.0,
            "checked_time_sec": 12.1,
            "age_sec": 0.1,
        },
    )
    data = payload
    *parts, key = path.split(".")
    for part in parts:
        data = data[part]
    data[key] = value
    result = _navigation_fixture_worker(instance, source, payload, active_cancel_supported=True)(
        action
    )
    assert result.final_state is ActionState.FAILED
    assert result.evidence_level is EvidenceLevel.DRIVER_CONFIRMED
    assert result.dispatch_result["ros_goal_id"] == "goal:owned"
    assert result.dispatch_result["accepted"] is True
    assert result.verification_result["success"] is False
    assert (
        result.observations[0]["motion_evidence"]["physical_motion_independently_observed"] is False
    )
    assert result.errors[0]["code"] == "LIMO_NAVIGATION_VERIFICATION_FAILED"


def test_limo_movement_exemption_requires_pose_within_planner_tolerance(tmp_path):
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    payload = _limo_navigation_worker_payload(action, motion_observed=False)
    payload["preflight"]["goal_already_satisfied"] = True
    payload["motion_evidence"]["movement_expected"] = False
    result = _navigation_fixture_worker(instance, source, payload)(action)
    assert result.final_state is ActionState.FAILED


def test_limo_pose_error_wraps_yaw_across_pi(tmp_path):
    instance, source = _limo_instance(tmp_path)
    target_yaw = math.pi - 0.01
    end_yaw = -target_yaw
    action = _limo_navigation_action(
        instance, target_pose={"frame_id": "map", "x": 0.4, "y": 0.0, "yaw": target_yaw}
    )
    payload = _limo_navigation_worker_payload(action)
    payload["observed_final_pose"]["yaw"] = end_yaw
    payload["map_to_base_after"]["rotation"] = [0, 0, math.sin(end_yaw / 2), math.cos(end_yaw / 2)]
    payload["motion_evidence"]["map_rotation_rad"] = abs(end_yaw)
    payload["motion_evidence"]["odom_rotation_rad"] = abs(end_yaw)
    payload["preflight"]["initial_goal_error"]["yaw_rad"] = target_yaw
    result = _navigation_fixture_worker(instance, source, payload)(action)
    assert result.final_state is ActionState.COMPLETED
    assert result.verification_result["yaw_error_rad"] == pytest.approx(0.02)


@pytest.mark.parametrize("fresh", [True, False])
def test_candidate_navigation_verification_requires_fresh_pose_and_odometry(
    tmp_path, fresh
) -> None:
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    payload = _limo_navigation_worker_payload(action)
    stopped = _limo_stop_evidence()["stopped_odometry"]
    pose = {
        "clock_domain": "ros",
        "source_time_sec": 12.0 if fresh else 10.0,
        "checked_time_sec": 12.1,
        "age_sec": 0.1 if fresh else 2.1,
    }
    payload.update(
        ros_goal_id="goal:owned",
        dispatched_ros_time_sec=11.0,
        stopped_odometry=stopped,
        final_transform_observation=pose,
    )
    executor = _navigation_fixture_worker(instance, source, payload, active_cancel_supported=True)

    result = executor(action)

    assert result.final_state is (ActionState.COMPLETED if fresh else ActionState.FAILED)
    assert result.dispatch_result["accepted"] is True
    if fresh:
        assert result.observations[0]["final_transform_observation"] == pose
        assert result.observations[0]["dispatched_ros_time_sec"] == 11.0
        assert result.verification_result["physical_stop_observed"] is False
    else:
        assert "fresh map transform" in result.errors[0]["message"]


def test_limo_navigation_executor_rejects_success_without_expected_motion(tmp_path) -> None:
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    payload = _limo_navigation_worker_payload(action, motion_observed=False)

    result = _navigation_fixture_worker(instance, source, payload)(action)

    assert result.final_state is ActionState.FAILED
    assert result.errors[0]["code"] == "LIMO_NAVIGATION_VERIFICATION_FAILED"
    assert "movement was not observed" in result.errors[0]["message"]
    assert result.evidence_level is EvidenceLevel.DRIVER_CONFIRMED
    assert result.dispatch_result["accepted"] is True
    assert result.driver_ack["acknowledged"] is True
    assert result.verification_result["success"] is False
    assert result.observations[0]["motion_evidence"]["movement_expected"] is True


def test_limo_navigation_executor_preserves_dispatch_when_pose_misses_tolerance(tmp_path) -> None:
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    payload = _limo_navigation_worker_payload(action)
    payload["yaw_error_rad"] = 0.08
    action.arguments["goal_tolerance"]["yaw_rad"] = 0.05

    result = _navigation_fixture_worker(instance, source, payload)(action)

    assert result.final_state is ActionState.FAILED
    assert result.evidence_level is EvidenceLevel.DRIVER_CONFIRMED
    assert result.dispatch_result == {
        "accepted": True,
        "adapter": instance.adapter.component_id,
        "operation": "NAVIGATE_TO_POSE",
        "action_server": "/move_base",
        "terminal_state": 3,
        "terminal_text": "Goal reached.",
        "movement_expected": True,
        "motion_observed": True,
    }
    assert result.driver_ack == {"acknowledged": True, "dispatched_wall_time": 10.0}
    assert result.observations[0]["kind"] == "navigation_verification_failed"
    assert result.verification_result["success"] is False
    assert result.verification_result["yaw_error_rad"] == 0.08
    assert result.errors[0]["code"] == "LIMO_NAVIGATION_VERIFICATION_FAILED"


def test_limo_navigation_executor_reports_goal_already_satisfied(tmp_path) -> None:
    instance, source = _limo_instance(tmp_path)
    action = _limo_navigation_action(instance)
    payload = _limo_navigation_worker_payload(
        action, movement_expected=False, motion_observed=False
    )

    result = _navigation_fixture_worker(instance, source, payload)(action)

    assert result.final_state is ActionState.COMPLETED
    assert result.dispatch_result["movement_expected"] is False
    assert result.observations[0]["kind"] == "navigation_goal_already_satisfied"


def test_limo_tone_executor_returns_microphone_verified_receipt(tmp_path, monkeypatch) -> None:
    instance, source = _limo_instance(tmp_path)
    action = _limo_tone_action(instance)
    payload = {
        "protocol": "rosclaw.limo.worker.v1",
        "ok": True,
        "accepted": True,
        "action_id": action.action_id,
        "operation": "PLAY_TONE",
        "device": "pulse:alsa_output.usb-0c76_USB_PnP_Audio_Device-00.analog-stereo",
        "playback_backend": "pulseaudio",
        "frequency_hz": 660,
        "duration_sec": 0.6,
        "volume_percent": 18,
        "sample_rate_hz": 16000,
        "frame_count": 9600,
        "volume_mapping": "pcm_linear_percent",
        "digital_peak_scale": 0.162,
        "reference_output_gain_percent": 100,
        "original_output_state": {"backend": "pulseaudio", "unmuted": True},
        "started_wall_time": 10.0,
        "completed_wall_time": 10.6,
        "mixer_restored": True,
        "acoustic_loopback": _limo_tone_loopback_payload(),
        "acoustic_loopback_detected": True,
    }

    monkeypatch.setattr(
        "rosclaw.robot_pack.runtime_loader.subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0, stdout=__import__("json").dumps(payload), stderr=""
        ),
    )
    result = LimoToneExecutor(instance, adapter_source=source)(action)

    assert result.final_state is ActionState.COMPLETED
    assert result.evidence_level is EvidenceLevel.TASK_VERIFIED
    assert result.driver_ack["playback_backend"] == "pulseaudio"
    assert result.driver_ack["mixer_restored"] is True
    assert result.verification_result["acoustic_output_independently_observed"] is True
    assert result.verification_result["target_gain_db"] == 24.0


def test_limo_tone_executor_fails_without_microphone_loopback(tmp_path, monkeypatch) -> None:
    instance, source = _limo_instance(tmp_path)
    action = _limo_tone_action(instance)
    payload = {
        "protocol": "rosclaw.limo.worker.v1",
        "ok": True,
        "accepted": True,
        "action_id": action.action_id,
        "operation": "PLAY_TONE",
        "device": "plughw:2,0",
        "playback_backend": "alsa",
        "frequency_hz": 660,
        "duration_sec": 0.6,
        "volume_percent": 18,
        "sample_rate_hz": 16000,
        "frame_count": 9600,
        "volume_mapping": "pcm_linear_percent",
        "digital_peak_scale": 0.162,
        "reference_output_gain_percent": 100,
        "original_output_state": {"backend": "alsa", "volume_percent": 0},
        "started_wall_time": 10.0,
        "completed_wall_time": 10.6,
        "mixer_restored": True,
        "acoustic_loopback": {
            **_limo_tone_loopback_payload(),
            "detected": False,
        },
        "acoustic_loopback_detected": False,
    }
    monkeypatch.setattr(
        "rosclaw.robot_pack.runtime_loader.subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0, stdout=__import__("json").dumps(payload), stderr=""
        ),
    )

    result = LimoToneExecutor(instance, adapter_source=source)(action)

    assert result.final_state is ActionState.FAILED
    assert result.errors[0]["code"] == "LIMO_TONE_VERIFICATION_FAILED"
    assert "did not observe" in result.errors[0]["message"]


def test_limo_speech_executor_returns_energy_verified_receipt(tmp_path, monkeypatch) -> None:
    instance, source = _limo_instance(tmp_path)
    action = _limo_speech_action(instance)
    text = action.arguments["text"]
    payload = {
        "protocol": "rosclaw.limo.worker.v1",
        "ok": True,
        "accepted": True,
        "action_id": action.action_id,
        "operation": "SPEAK_TEXT",
        "device": "pulse:alsa_output.usb-0c76_USB_PnP_Audio_Device-00.analog-stereo",
        "playback_backend": "pulseaudio",
        "language": "cmn",
        "rate_wpm": 160,
        "volume_percent": 18,
        "sample_rate_hz": 22050,
        "frame_count": 24000,
        "text_character_count": len(text),
        "text_sha256": "sha256:" + __import__("hashlib").sha256(text.encode()).hexdigest(),
        "volume_mapping": "normalized_pcm_linear_percent",
        "digital_peak_scale": 0.162,
        "reference_output_gain_percent": 100,
        "original_output_state": {"backend": "pulseaudio", "unmuted": True},
        "started_wall_time": 10.0,
        "completed_wall_time": 11.4,
        "mixer_restored": True,
        "acoustic_loopback": _limo_speech_loopback_payload(),
        "acoustic_loopback_detected": True,
    }
    worker_call = {}

    def run_worker(*_args, **kwargs):
        worker_call.update(kwargs)
        return SimpleNamespace(returncode=0, stdout=__import__("json").dumps(payload), stderr="")

    monkeypatch.setattr("rosclaw.robot_pack.runtime_loader.subprocess.run", run_worker)

    result = LimoSpeechExecutor(instance, adapter_source=source)(action)

    assert result.final_state is ActionState.COMPLETED
    assert result.evidence_level is EvidenceLevel.TASK_VERIFIED
    assert result.driver_ack["text_sha256"] == payload["text_sha256"]
    assert result.verification_result["acoustic_output_independently_observed"] is True
    assert result.verification_result["content_recognition_performed"] is False
    assert result.verification_result["rms_gain_db"] == 18.5
    assert worker_call["timeout"] == 90.0


@pytest.mark.parametrize(
    ("executor_type", "action_factory", "override", "code"),
    [
        (
            LimoNavigationExecutor,
            _limo_navigation_action,
            {"goal_tolerance": {"xy_m": 2.0, "yaw_rad": 0.2}},
            "LIMO_NAVIGATION_CONTRACT_INVALID",
        ),
        (
            LimoToneExecutor,
            _limo_tone_action,
            {"volume_percent": 80},
            "LIMO_TONE_CONTRACT_INVALID",
        ),
        (
            LimoSpeechExecutor,
            _limo_speech_action,
            {"volume_percent": 80},
            "LIMO_SPEECH_CONTRACT_INVALID",
        ),
    ],
)
def test_limo_fixed_workers_reject_contract_drift_before_dispatch(
    tmp_path, monkeypatch, executor_type, action_factory, override, code
) -> None:
    instance, source = _limo_instance(tmp_path)
    called = False

    def fake_run(*_args, **_kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr("rosclaw.robot_pack.runtime_loader.subprocess.run", fake_run)
    result = executor_type(instance, adapter_source=source)(action_factory(instance, **override))

    assert result.final_state is ActionState.FAILED
    assert result.errors[0]["code"] == code
    assert called is False


@pytest.mark.parametrize(
    ("shadow_type", "action_factory"),
    [
        (LimoNavigationShadowExecutor, _limo_navigation_action),
        (LimoToneShadowExecutor, _limo_tone_action),
        (LimoSpeechShadowExecutor, _limo_speech_action),
    ],
)
def test_limo_fixed_worker_shadows_never_dispatch(
    tmp_path, monkeypatch, shadow_type, action_factory
) -> None:
    instance, source = _limo_instance(tmp_path)
    action = action_factory(instance)
    action.execution_mode = ExecutionMode.SHADOW
    action.authorization = AuthorizationContext()
    monkeypatch.setattr(
        "rosclaw.robot_pack.runtime_loader.subprocess.run",
        lambda *_args, **_kwargs: pytest.fail("SHADOW must not launch a worker"),
    )

    result = shadow_type(instance, adapter_source=source)(action)

    assert result.final_state is ActionState.COMPLETED
    assert result.dispatch_result["hardware_dispatched"] is False


@pytest.mark.parametrize("protocol_v1", [False, True])
def test_daemon_loader_blocks_legacy_limo_navigation(tmp_path, monkeypatch, protocol_v1) -> None:
    home = tmp_path / "limo-home"
    RobotPackStore(home).install("limo")
    InstalledRegistry(home=home).add(
        InstalledRecord(
            server_name="limo-ros-mcp",
            manifest_id="limo-ros-mcp",
            name="limo-ros-mcp",
            version="0.8.8",
            installed_at="2026-07-30T00:00:00Z",
            artifact_type="test",
            server_dir=str(home / "mcp"),
            extra={"repo_commit": "0c7cf9a92510dc8867faf404a946d8131ba956ff"},
        )
    )
    instance, _ = configure_robot_instance(
        "limo",
        home=home,
        instance_id="limo",
        serial="LIMO-LAB-01",
        model="LIMO",
        stable_uri="ros1://localhost/limo",
        allow_offline=True,
        switch_active=True,
    )
    runtime = Runtime(RuntimeConfig(robot_id="limo", enable_event_persistence=False))
    gateway = _Gateway()
    loader_runtime = SimpleNamespace(
        action_gateway=gateway, register_driver=runtime.register_driver, resources=runtime.resources
    )
    if protocol_v1:

        def verified_v1(path):
            verified = verify_robot_pack(path)
            manifest = verified.manifest
            assert verified.ok and verified.trusted and manifest is not None
            capabilities = [
                item.model_copy(update={"active_cancel_protocol": "limo.move_base.cancel.v1"})
                if item.id == "limo.navigate_to_pose"
                else item
                for item in manifest.capabilities
            ]
            return replace(
                verified, manifest=manifest.model_copy(update={"capabilities": capabilities})
            )

        monkeypatch.setattr("rosclaw.robot_pack.runtime_loader.verify_robot_pack", verified_v1)
        monkeypatch.setattr(
            LimoNavigationExecutor,
            "reconcile_interrupted_goal",
            lambda self: {"status": "STOP_ONLY_RECOVERY"},
        )

    # Registration must use the same record that was checked against the pack.
    registry_reads = []
    load_records = InstalledRegistry.load

    def record_load(registry):
        registry_reads.append(registry.path)
        return load_records(registry)

    monkeypatch.setattr(InstalledRegistry, "load", record_load)
    with runtime.resources:
        status = load_daemon_robot_pack(loader_runtime, robot_id="limo", home=home)

    assert registry_reads == [home / "mcp" / "installed.yaml"]
    assert gateway.registrations[1][2].adapter_source == (home / "mcp").resolve()
    assert status is not None
    assert status["pack_ref"].endswith("limo-ros1@0.1.32")
    assert status["registered_executors"] == [
        "limo.set_initial_pose:SHADOW",
        "limo.set_initial_pose:REAL",
        "limo.navigate_to_pose:SHADOW",
        "limo.play_tone:SHADOW",
        "limo.play_tone:REAL",
        "limo.speak_text:SHADOW",
        "limo.speak_text:REAL",
    ]
    assert isinstance(gateway.registrations[0][2], LimoInitialPoseShadowExecutor)
    assert isinstance(gateway.registrations[1][2], LimoInitialPoseExecutor)
    assert isinstance(gateway.registrations[2][2], LimoNavigationShadowExecutor)
    assert isinstance(gateway.registrations[3][2], LimoToneShadowExecutor)
    assert isinstance(gateway.registrations[4][2], LimoToneExecutor)
    assert isinstance(gateway.registrations[5][2], LimoSpeechShadowExecutor)
    assert isinstance(gateway.registrations[6][2], LimoSpeechExecutor)
    navigation = loader_runtime.robot_pack_capabilities["limo.navigate_to_pose"]
    assert navigation["supported_modes"] == ["SHADOW"]
    assert (
        navigation["unavailable_modes"]["REAL"]["code"]
        == "LIMO_NAVIGATION_CANCEL_PROTOCOL_REQUIRED"
    )
    if protocol_v1:
        assert isinstance(runtime.get_driver("limo.navigate_to_pose"), LimoNavigationExecutor)
        assert status["interrupted_navigation_recovery"] == {"status": "STOP_ONLY_RECOVERY"}
    else:
        assert runtime.get_driver("limo.navigate_to_pose") is None


def test_runtime_routes_stop_to_active_limo_navigation(tmp_path) -> None:
    instance, source = _limo_instance(tmp_path)
    runtime = Runtime(RuntimeConfig(robot_id="limo", enable_event_persistence=False))
    executor = LimoNavigationExecutor(
        instance,
        adapter_source=source,
        python_executable=sys.executable,
        active_cancel_supported=True,
    )
    runtime.register_driver("limo.navigate_to_pose", executor)
    executor = runtime.get_driver("limo.navigate_to_pose")
    assert isinstance(executor, LimoNavigationExecutor)

    ready = tmp_path / "worker-ready"
    stopped = tmp_path / "worker-signal"
    executor.python_executable = sys.executable
    executor.worker_path.write_text(
        f"""
import signal
import sys
import time
from pathlib import Path

def stop(*_):
    Path({str(stopped)!r}).touch()
    sys.exit(1)

signal.signal(signal.SIGTERM, stop)
sys.stdin.read()
Path({str(ready)!r}).touch()
time.sleep(5)
""",
        encoding="utf-8",
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        action = _limo_navigation_action(instance)
        execution = pool.submit(executor, action)
        wait_until = time.monotonic() + 2
        while not ready.exists() and time.monotonic() < wait_until:
            time.sleep(0.01)
        assert ready.exists()

        receipt = runtime.request_emergency_stop("test stop", timeout_sec=1.0)
        assert receipt.driver_results["limo.navigate_to_pose"]["worker_signal_sent"] is True
        assert receipt.driver_results["limo.navigate_to_pose"]["action_id"] == action.action_id
        assert receipt.driver_acknowledged is False
        assert receipt.physical_stop_observed is False

        result = execution.result(timeout=2)
        assert stopped.exists()
        assert result.errors[0]["code"] == "LIMO_NAVIGATION_STOP_UNVERIFIED"
        assert result.dispatch_result["accepted"] is None

    result = executor(_limo_navigation_action(instance))
    assert result.errors[0]["code"] == "EMERGENCY_STOP_LATCHED"


@pytest.fixture
def signed_limo_runtime(tmp_path):
    return _load_signed_limo_fixture(tmp_path, "limo")


def _load_signed_limo_fixture(tmp_path, source, *, endpoint="localhost", serial="LIMO-LAB-01"):
    home = tmp_path / "limo-home"
    record = RobotPackStore(home).install(source)
    adapter_source = home / "mcp"
    workers = adapter_source / "worker"
    workers.mkdir(parents=True)
    for name in (
        "limo_initial_pose_worker.py",
        "limo_navigation_worker.py",
        "limo_speech_worker.py",
        "limo_tone_worker.py",
    ):
        (workers / name).write_text("# fixed worker fixture\n", encoding="utf-8")
    InstalledRegistry(home=home).add(
        InstalledRecord(
            server_name="limo-ros-mcp",
            manifest_id="limo-ros-mcp",
            name="limo-ros-mcp",
            version="0.8.8",
            installed_at="2026-07-31T00:00:00Z",
            artifact_type="test",
            server_dir=str(adapter_source),
            extra={"repo_commit": "0c7cf9a92510dc8867faf404a946d8131ba956ff"},
        )
    )
    instance = configure_robot_instance(
        record.ref,
        home=home,
        instance_id="limo",
        serial=serial,
        model="LIMO",
        stable_uri=f"ros1://{endpoint}/limo",
        allow_offline=True,
        switch_active=True,
    )[0]
    runtime = Runtime(
        RuntimeConfig(
            robot_id=instance.instance_id,
            enable_firewall=False,
            enable_memory=False,
            enable_practice=False,
            enable_skill_manager=False,
            enable_knowledge=False,
            enable_how=False,
            enable_auto=False,
            enable_provider=False,
            enable_sense=False,
            enable_event_persistence=False,
            enable_tracing=False,
        )
    )
    assert load_daemon_robot_pack(runtime, robot_id=instance.instance_id, home=home) is not None
    return runtime, instance


def test_signed_pack_requires_verification_before_worker_and_preserves_stop(tmp_path, monkeypatch):
    source = tmp_path / "signed-source"
    builtin = RobotPackCatalog().resolve("limo").root
    shutil.copytree(builtin, source)
    release_key = Ed25519PrivateKey.generate()
    verifier_key = Ed25519PrivateKey.generate()
    trust = {
        "schema_version": "rosclaw.robot_pack.trust.v1",
        "keys": {
            "test-release": {
                "algorithm": "ed25519",
                "public_key_base64": base64.b64encode(
                    release_key.public_key().public_bytes_raw()
                ).decode(),
                "scopes": ["ros-claw/limo-ros1@0.1.32"],
                "status": "trusted",
            }
        },
    }
    trust_path = tmp_path / "trusted.json"
    trust_path.write_text(json.dumps(trust))
    monkeypatch.setattr("rosclaw.robot_pack.verifier.default_trust_store_path", lambda: trust_path)
    manifest_path = source / "robot-pack.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["integrity"]["signature"]["key_id"] = "test-release"
    tone = next(item for item in manifest["capabilities"] if item["id"] == "limo.play_tone")
    profile = {
        "property_id": "speaker.volume_bound",
        "evidence_kind": "STATIC_CHECK",
        "backend_id": "test-independent-checker",
        "backend_version": "1.0",
        "toolchain_digest": "a" * 64,
        "assumption_digest": "b" * 64,
        "world_digest": "c" * 64,
    }
    tone["preflight_verification"] = [
        {
            **profile,
            "verifier_public_key": verifier_key.public_key().public_bytes_raw().hex(),
            "max_age_seconds": 60,
        }
    ]
    manifest_path.write_text(yaml.safe_dump(manifest))
    checksums = (source / "checksums.txt").read_bytes()
    signature = release_key.sign(signature_payload(manifest_path.read_bytes(), checksums))
    (source / manifest["integrity"]["signature"]["file"]).write_bytes(base64.b64encode(signature))
    assert verify_robot_pack(source).trusted
    runtime, instance = _load_signed_limo_fixture(tmp_path, source)
    calls = []
    stops = []

    def fake_worker(executor, action):
        calls.append(action.action_id)
        return subprocess.CompletedProcess([], 1, '{"ok": false}', "")

    def fake_stop():
        stops.append(True)
        return {"acknowledged": False, "physical_stop_observed": False}

    monkeypatch.setattr(LimoToneExecutor, "_run_worker", fake_worker)
    runtime.register_driver("fixture-stop", SimpleNamespace(emergency_stop=fake_stop))
    peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
    permits = PermitAuthority()
    service = DaemonControlPlane(runtime=runtime, permits=permits)
    service.start()
    try:
        service.arm_runtime("Device-free signed validation test", peer)
        inventory = service.get_capability_inventory("all", peer)
        assert (
            inventory["capabilities"][tone["id"]]["preflight_verification"]
            == tone["preflight_verification"]
        )

        def submit(action):
            permit_id = "permit-" + action.action_id
            action.authorization = AuthorizationContext(
                principal_id="operator", approval_id=permit_id
            )
            permits.register(
                ExecutionPermit(
                    permit_id=permit_id,
                    principal_id="operator",
                    peer_uid=peer.uid,
                    body_id=instance.instance_id,
                    body_snapshot_hash=instance.body_snapshot_hash,
                    capabilities=(tone["id"],),
                    action_intent_hash=action_intent_hash(action),
                    expires_at=datetime.now(UTC) + timedelta(minutes=1),
                )
            )
            service.request_action(action, peer)
            until = time.monotonic() + 3
            while time.monotonic() < until:
                status = service.get_action_status(action.action_id, peer)
                if status["receipt"] is not None:
                    return status["receipt"]
                time.sleep(0.005)
            pytest.fail("daemon failed to complete the device-free action")

        action = _limo_tone_action(instance)
        action.action_id = "missing-verification"
        receipt = submit(action)
        assert receipt["final_state"] == "BLOCKED"
        assert receipt["errors"][0]["code"] == "PREFLIGHT_EVIDENCE_REQUIRED"
        assert calls == []

        action.action_id = "verified-then-worker-fails"
        subject = verification_subject_digest(
            action,
            pack_manifest_digest=inventory["body"]["manifest_digest"],
            calibration_digest=inventory["body"]["preflight_calibration_digest"],
        )
        now = int(datetime.now(UTC).timestamp())
        claim = VerificationClaim(
            **profile,
            schema_version="rosclaw.preflight-verification.v1",
            subject_digest=subject,
            request_digest="d" * 64,
            result_digest="e" * 64,
            issued_at=now,
            expires_at=now + 20,
            verdict="PASS",
        )
        action.verification_evidence = [
            SignedVerificationEvidence(
                claim=claim, signature=verifier_key.sign(claim.signing_bytes()).hex()
            )
        ]
        receipt = submit(action)
        assert receipt["final_state"] == "FAILED"
        assert receipt["policy_decision"]["preflight_evidence"] == {
            profile["property_id"]: claim.result_digest
        }
        assert calls == [action.action_id]
        stop = runtime.request_emergency_stop("Device-free stop after validation")
        assert stop.request_dispatched is True
        assert stop.physical_stop_observed is False
        assert stops == [True]
    finally:
        service.close()


def test_signed_limo_pack_runs_tone_through_daemon_permit_and_receipt(
    signed_limo_runtime, monkeypatch
) -> None:
    runtime, instance = signed_limo_runtime
    action = _limo_tone_action(instance)
    payload = {
        "protocol": "rosclaw.limo.worker.v1",
        "ok": True,
        "accepted": True,
        "action_id": action.action_id,
        "operation": "PLAY_TONE",
        "device": "plughw:2,0",
        "playback_backend": "alsa",
        "frequency_hz": 660,
        "duration_sec": 0.6,
        "volume_percent": 18,
        "sample_rate_hz": 16000,
        "frame_count": 9600,
        "volume_mapping": "pcm_linear_percent",
        "digital_peak_scale": 0.162,
        "reference_output_gain_percent": 100,
        "original_output_state": {"backend": "alsa", "volume_percent": 0},
        "started_wall_time": 10.0,
        "completed_wall_time": 10.6,
        "mixer_restored": True,
        "acoustic_loopback": _limo_tone_loopback_payload(),
        "acoustic_loopback_detected": True,
    }
    monkeypatch.setattr(
        "rosclaw.robot_pack.runtime_loader.subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0, stdout=__import__("json").dumps(payload), stderr=""
        ),
    )
    peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
    permits = PermitAuthority()
    permits.register(
        ExecutionPermit(
            permit_id="permit-tone",
            principal_id="operator",
            peer_uid=peer.uid,
            body_id=instance.instance_id,
            body_snapshot_hash=instance.body_snapshot_hash,
            capabilities=("limo.play_tone",),
            action_intent_hash=action_intent_hash(action),
            expires_at=datetime.now(UTC) + timedelta(minutes=1),
        )
    )
    service = DaemonControlPlane(runtime=runtime, permits=permits)
    service.start()
    try:
        service.arm_runtime("Offline signed LIMO Pack integration test", peer)
        service.request_action(action, peer)
        deadline = time.monotonic() + 2.0
        while True:
            status = service.get_action_status(action.action_id, peer)
            if status["state"] == "FINISHED":
                break
            if time.monotonic() >= deadline:
                pytest.fail("daemon did not finish the LIMO tone action")
            time.sleep(0.01)
    finally:
        service.close()

    receipt = status["receipt"]
    assert receipt["final_state"] == "COMPLETED", receipt.get("errors")
    assert receipt["evidence_level"] == "TASK_VERIFIED"
    assert receipt["dispatch_result"]["operation"] == "PLAY_TONE"
    assert receipt["driver_ack"]["mixer_restored"] is True
    assert receipt["verification_result"]["acoustic_output_independently_observed"] is True


def test_signed_limo_shadow_cancel_fences_claimed_action_and_same_id_retry(
    signed_limo_runtime, tmp_path, monkeypatch
) -> None:
    runtime, instance = signed_limo_runtime
    action = _limo_navigation_action(instance)
    action.execution_mode = ExecutionMode.SHADOW
    action.authorization = AuthorizationContext()
    worker_claimed = threading.Event()
    release_worker = threading.Event()
    previewed = []
    preview = LimoNavigationShadowExecutor.__call__

    def record_preview(executor, envelope):
        previewed.append(envelope.action_id)
        return preview(executor, envelope)

    monkeypatch.setattr(LimoNavigationShadowExecutor, "__call__", record_preview)
    with DaemonLedger(tmp_path / "ledger.sqlite3", key_path=tmp_path / "ledger.key") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        daemon = RosclawDaemon(service=service, socket_path=tmp_path / "limo.sock")
        client = DaemonClient(socket_path=daemon.socket_path)
        run_action = service._run_action

        def pause_claimed_job(job):
            if job.action.action_id == action.action_id:
                worker_claimed.set()
                assert release_worker.wait(10)
            return run_action(job)

        # Stall the scheduler after it claims the future and before _run_action
        # starts. The release below lets that same scheduler attempt complete.
        monkeypatch.setattr(service, "_run_action", pause_claimed_job)
        daemon.start()
        try:
            pending = client.request_action(action)
            assert pending["state"] == "QUEUED"
            assert worker_claimed.wait(3)
            future = service._jobs[action.action_id].future
            assert future is not None and future.running()
            cancelled = client.cancel_action(action.action_id, expected_action_ref=pending["action_ref"])
            assert cancelled["cancelled"] is True
            receipt = cancelled["receipt"]
            assert receipt["action_id"] == action.action_id
            assert receipt["final_state"] == "CANCELLED"
            assert receipt["errors"][0]["code"] == "ACTION_CANCELLED_BEFORE_DISPATCH"
            assert receipt["dispatch_result"] == {}

            assert client.request_action(action)["receipt"] == receipt
            changed_payload = action.to_dict()
            changed_payload["arguments"]["target_pose"] = {
                **action.arguments["target_pose"],
                "x": 0.5,
            }
            with pytest.raises(DaemonRequestError) as conflict:
                client.request_action(changed_payload)
            assert conflict.value.code == "ACTION_ID_CONFLICT"

            release_worker.set()
            assert future.result(timeout=3) == receipt
            assert client.get_execution_receipt(action.action_id)["receipt"] == receipt
            assert previewed == []
            events = ledger.events(entity_kind="ACTION", entity_id=action.action_id)
            assert [event.event_type for event in events] == ["ACTION_SUBMITTED", "ACTION_TERMINAL"]

            control_id = "action-limo-shadow-control"
            client.request_action(action.to_dict() | {"action_id": control_id})
            control = client.wait_for_action(control_id, timeout_sec=3)["receipt"]
            assert control["final_state"] == "COMPLETED"
            assert control["dispatch_result"]["operation"] == "VALIDATE_NAVIGATION"
            assert control["dispatch_result"]["hardware_dispatched"] is False
            assert previewed == [control_id]
            assert client.get_runtime_status()["hardware_actions_executed"] == 0
        finally:
            release_worker.set()
            daemon.stop()


def test_daemon_loader_registers_only_real_read_only_executor(installed_pack) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)
    runtime = SimpleNamespace(action_gateway=_Gateway())

    with contextlib.ExitStack() as resources:
        runtime.resources = resources
        status = load_daemon_robot_pack(runtime, robot_id=instance.instance_id, home=home)

    assert status is not None
    assert status["pack_ref"].endswith("realsense-d400@1.0.0")
    assert status["safety"]["actuation"] == "forbidden"
    catalog = runtime.robot_pack_capabilities
    assert list(catalog) == ["camera.capture_rgbd"]
    camera = catalog["camera.capture_rgbd"]
    assert camera["safety_class"] == "read_only"
    assert camera["supported_modes"] == ["REAL"]
    assert camera["input_schema"]["additionalProperties"] is False
    assert status["body_snapshot_hash"] == instance.body_snapshot_hash
    assert status["adapter_status"] == "installed"
    assert [(capability, mode) for capability, mode, _ in runtime.action_gateway.registrations] == [
        ("camera.capture_rgbd", ExecutionMode.REAL)
    ]


def test_daemon_loader_rejects_body_snapshot_tamper(installed_pack) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)
    body_path = home / "bodies" / instance.instance_id / "body.yaml"
    body = yaml.safe_load(body_path.read_text(encoding="utf-8"))
    body["body_instance"]["serial_number"] = "TAMPERED"
    body_path.write_text(yaml.safe_dump(body), encoding="utf-8")
    runtime = SimpleNamespace(action_gateway=_Gateway())

    with pytest.raises(RobotPackRuntimeError, match="Body snapshot"):
        load_daemon_robot_pack(runtime, robot_id=instance.instance_id, home=home)


def test_daemon_loader_rejects_adapter_revision_drift(installed_pack) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)
    registry = InstalledRegistry(home=home)
    record = registry.get("librealsense-mcp")
    assert record is not None
    record.extra["repo_commit"] = "0" * 40
    registry.add(record)
    runtime = SimpleNamespace(action_gateway=_Gateway())

    with pytest.raises(RobotPackRuntimeError, match="adapter binding"):
        load_daemon_robot_pack(runtime, robot_id=instance.instance_id, home=home)


def test_daemon_loader_rejects_instance_device_contract_tamper(installed_pack) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)
    config_path = home / "robots" / "instances" / f"{instance.instance_id}.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["device"]["model"] = "D435i"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(RobotPackRuntimeError, match="device contract"):
        load_daemon_robot_pack(
            SimpleNamespace(action_gateway=_Gateway()),
            robot_id=instance.instance_id,
            home=home,
        )


def test_daemon_loader_rejects_instance_safety_contract_tamper(installed_pack) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)
    config_path = home / "robots" / "instances" / f"{instance.instance_id}.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["safety"]["actuation"] = "allowed"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(RobotPackRuntimeError, match="safety contract"):
        load_daemon_robot_pack(
            SimpleNamespace(action_gateway=_Gateway()),
            robot_id=instance.instance_id,
            home=home,
        )


def test_daemon_loader_rejects_symlinked_instance_config(installed_pack) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)
    config_path = home / "robots" / "instances" / f"{instance.instance_id}.yaml"
    external = home / "external-instance.yaml"
    config_path.replace(external)
    config_path.symlink_to(external)

    with pytest.raises(RobotPackRuntimeError, match="symbolic link"):
        load_daemon_robot_pack(
            SimpleNamespace(action_gateway=_Gateway()),
            robot_id=instance.instance_id,
            home=home,
        )


def test_executor_blocks_serial_substitution_before_adapter_call(installed_pack) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)
    executor = RealSenseCaptureExecutor(instance, home=home)

    result = executor(_action(instance, serial="OTHER"))

    assert result.final_state.value == "FAILED"
    assert result.errors[0]["code"] == "ROBOT_PACK_DEVICE_IDENTITY_MISMATCH"


def test_executor_blocks_artifact_path_outside_workspace(installed_pack) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)
    executor = RealSenseCaptureExecutor(instance, home=home)

    result = executor(_action(instance, output_dir="/tmp/outside-rosclaw"))

    assert result.final_state.value == "FAILED"
    assert result.errors[0]["code"] == "ROBOT_PACK_ARTIFACT_PATH_DENIED"


def test_executor_blocks_symlinked_artifact_root(installed_pack) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)
    external = home / "external-artifacts"
    external.mkdir()
    artifacts = home / "artifacts"
    artifacts.mkdir()
    (artifacts / "robot-packs").symlink_to(external, target_is_directory=True)

    result = RealSenseCaptureExecutor(instance, home=home)(_action(instance))

    assert result.final_state.value == "FAILED"
    assert result.errors[0]["code"] == "ROBOT_PACK_ARTIFACT_PATH_DENIED"
    assert list(external.iterdir()) == []


def test_executor_requires_daemon_authorization_and_exact_body_snapshot(installed_pack) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)
    executor = RealSenseCaptureExecutor(instance, home=home)

    unauthorized = executor(_action(instance, approved=False))
    stale_body = executor(_action(instance, body_snapshot_hash="0" * 64))

    assert unauthorized.errors[0]["code"] == "ROBOT_PACK_AUTHORIZATION_REQUIRED"
    assert stale_body.errors[0]["code"] == "ROBOT_PACK_BODY_SNAPSHOT_MISMATCH"


def test_executor_hashes_real_artifacts_and_reports_physical_observation(
    installed_pack,
    monkeypatch,
) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)

    def fake_run(_instance, _home, output, _action):
        output.mkdir(parents=True, exist_ok=True)
        color = output / "color.png"
        depth = output / "depth.png"
        Image.new("RGB", (640, 480), "red").save(color)
        Image.new("I;16", (640, 480), 120).save(depth)
        return {
            "status": "success",
            "serial": "DAEMON123",
            "timestamp": _now(),
            "server_name": "librealsense-mcp",
            "tool": "capture_aligned_rgbd",
            "artifacts": {"color": str(color), "depth": str(depth)},
            "mcp_result": {"width": 640, "height": 480, "aligned": True},
        }

    from rosclaw.robot_pack import realsense as runner

    monkeypatch.setattr(runner, "capture", fake_run)
    result = RealSenseCaptureExecutor(instance, home=home)(_action(instance))

    assert result.final_state.value == "COMPLETED"
    assert result.evidence_level.value == "PHYSICALLY_OBSERVED"
    assert result.dispatch_result["accepted"] is True
    assert result.observations[0]["device_identity"]["serial"] == "DAEMON123"
    assert set(result.observations[0]["artifact_hashes"]) == {"color", "depth"}


def test_executor_rejects_preexisting_action_artifacts(installed_pack) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)
    output = home / "artifacts" / "robot-packs" / "action-camera-test"
    output.mkdir(parents=True)
    (output / "color.png").write_bytes(b"stale")

    result = RealSenseCaptureExecutor(instance, home=home)(_action(instance))

    assert result.final_state.value == "FAILED"
    assert result.errors[0]["code"] == "ROBOT_PACK_ARTIFACT_COLLISION"


def test_executor_rejects_success_without_capture_metadata(installed_pack, monkeypatch) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)

    def fake_run(_instance, _home, output, _action):
        (output / "color.png").write_bytes(b"color")
        (output / "depth.png").write_bytes(b"depth")
        return {
            "status": "success",
            "serial": "DAEMON123",
            "timestamp": "",
            "artifacts": {
                "color": str(output / "color.png"),
                "depth": str(output / "depth.png"),
            },
        }

    from rosclaw.robot_pack import realsense as runner

    monkeypatch.setattr(runner, "capture", fake_run)
    result = RealSenseCaptureExecutor(instance, home=home)(_action(instance))

    assert result.final_state.value == "FAILED"
    assert result.errors[0]["code"] == "ROBOT_PACK_CAPTURE_METADATA_INVALID"


@pytest.mark.parametrize(
    ("timestamp", "server_name"),
    [
        ("not-a-timestamp", "librealsense-mcp"),
        (None, "different-realsense-mcp"),
    ],
)
def test_executor_rejects_invalid_timestamp_or_adapter_server(
    installed_pack,
    monkeypatch,
    timestamp,
    server_name,
) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)

    def fake_run(_instance, _home, output, _action):
        color = output / "color.png"
        depth = output / "depth.png"
        Image.new("RGB", (640, 480), "red").save(color)
        Image.new("I;16", (640, 480), 120).save(depth)
        return {
            "status": "success",
            "serial": "DAEMON123",
            "timestamp": timestamp or _now(),
            "server_name": server_name,
            "tool": "capture_aligned_rgbd",
            "artifacts": {"color": str(color), "depth": str(depth)},
            "mcp_result": {"width": 640, "height": 480, "aligned": True},
        }

    from rosclaw.robot_pack import realsense as runner

    monkeypatch.setattr(runner, "capture", fake_run)
    result = RealSenseCaptureExecutor(instance, home=home)(_action(instance))

    assert result.final_state.value == "FAILED"
    assert result.errors[0]["code"] == "ROBOT_PACK_CAPTURE_METADATA_INVALID"


def test_executor_rejects_stale_capture_completion_timestamp(installed_pack, monkeypatch) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)

    def fake_run(_instance, _home, output, _action):
        color = output / "color.png"
        depth = output / "depth.png"
        Image.new("RGB", (640, 480), "red").save(color)
        Image.new("I;16", (640, 480), 120).save(depth)
        stale = datetime.now(UTC) - timedelta(hours=1)
        return {
            "status": "success",
            "serial": "DAEMON123",
            "timestamp": stale.isoformat().replace("+00:00", "Z"),
            "server_name": "librealsense-mcp",
            "tool": "capture_aligned_rgbd",
            "artifacts": {"color": str(color), "depth": str(depth)},
            "mcp_result": {"width": 640, "height": 480, "aligned": True},
        }

    from rosclaw.robot_pack import realsense as runner

    monkeypatch.setattr(runner, "capture", fake_run)
    result = RealSenseCaptureExecutor(instance, home=home)(_action(instance))

    assert result.final_state.value == "FAILED"
    assert result.errors[0]["code"] == "ROBOT_PACK_CAPTURE_METADATA_INVALID"


def test_executor_rejects_non_mapping_adapter_response(installed_pack, monkeypatch) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)

    from rosclaw.robot_pack import realsense as runner

    monkeypatch.setattr(runner, "capture", lambda *_params: None)
    result = RealSenseCaptureExecutor(instance, home=home)(_action(instance))

    assert result.final_state.value == "FAILED"
    assert result.errors[0]["code"] == "ROBOT_PACK_ADAPTER_PROTOCOL_ERROR"


def test_signed_pack_runs_through_daemon_permit_and_canonical_receipt(
    installed_pack,
    monkeypatch,
) -> None:
    home, _store, _manifest = installed_pack
    instance = _instance(home)

    def fake_run(_instance, _home, output, _action):
        assert output.is_dir()
        assert not any(output.iterdir())
        color = output / "color.png"
        depth = output / "depth.png"
        Image.new("RGB", (640, 480), "red").save(color)
        Image.new("I;16", (640, 480), 120).save(depth)
        return {
            "status": "success",
            "serial": "DAEMON123",
            "timestamp": _now(),
            "server_name": "librealsense-mcp",
            "tool": "capture_aligned_rgbd",
            "artifacts": {"color": str(color), "depth": str(depth)},
            "mcp_result": {"width": 640, "height": 480, "aligned": True},
        }

    from rosclaw.robot_pack import realsense as runner

    monkeypatch.setattr(runner, "capture", fake_run)
    runtime = Runtime(
        RuntimeConfig(
            robot_id=instance.instance_id,
            enable_firewall=False,
            enable_memory=False,
            enable_practice=False,
            enable_skill_manager=False,
            enable_knowledge=False,
            enable_how=False,
            enable_auto=False,
            enable_provider=False,
            enable_sense=False,
            enable_event_persistence=False,
            enable_tracing=False,
        )
    )
    pack_status = load_daemon_robot_pack(runtime, robot_id=instance.instance_id, home=home)
    assert pack_status is not None

    action = ActionEnvelope(
        action_id="action-daemon-rgbd",
        actor_id="codex-agent",
        agent_framework="codex",
        session_id="session-daemon-rgbd",
        body_id=instance.instance_id,
        body_snapshot_hash=instance.body_snapshot_hash,
        capability_id="camera.capture_rgbd",
        arguments={},
        execution_mode=ExecutionMode.REAL,
        authorization=AuthorizationContext(
            principal_id="operator-1",
            approved=False,
            approval_id="permit-realsense",
            scopes=[],
        ),
        verification_policy=VerificationPolicy(
            required_evidence=EvidenceLevel.PHYSICALLY_OBSERVED,
            timeout_sec=2.0,
        ),
    )
    peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
    permits = PermitAuthority()
    permits.register(
        ExecutionPermit(
            permit_id="permit-realsense",
            principal_id="operator-1",
            peer_uid=peer.uid,
            body_id=instance.instance_id,
            body_snapshot_hash=instance.body_snapshot_hash,
            capabilities=("camera.capture_rgbd",),
            action_intent_hash=action_intent_hash(action),
            expires_at=datetime.now(UTC) + timedelta(minutes=1),
        )
    )
    service = DaemonControlPlane(runtime=runtime, permits=permits)
    service.start()
    try:
        service.arm_runtime("Robot Integration test preflight complete", peer)
        service.request_action(action, peer)
        deadline = time.monotonic() + 2.0
        while True:
            status = service.get_action_status(action.action_id, peer)
            if status["state"] == "FINISHED":
                break
            if time.monotonic() >= deadline:
                pytest.fail("daemon did not finish the Robot Pack action")
            time.sleep(0.01)
        daemon_status = service.get_runtime_status(peer)
    finally:
        service.close()

    receipt = status["receipt"]
    assert receipt["final_state"] == "COMPLETED", receipt
    assert receipt["evidence_level"] == "PHYSICALLY_OBSERVED"
    assert receipt["authorization_decision"]["authorized"] is True
    assert receipt["dispatch_result"]["accepted"] is True
    assert receipt["driver_ack"]["acknowledged"] is True
    assert set(receipt["observations"][0]["artifact_hashes"]) == {"color", "depth"}
    receipt_path = home / "artifacts" / "robot-packs" / action.action_id / "receipt.json"
    receipt_ok, receipt_message, _evidence = _validate_receipt(receipt_path, instance, home)
    assert receipt_ok, receipt_message
    assert daemon_status["hardware_actions_executed"] == 1
    assert daemon_status["permits"]["consumed_actions"] == 1


def test_busy_worker_drops_heartbeat_without_delaying_the_watchdog(tmp_path):
    """Creating or cleaning up a worker must not extend any action's supervision."""
    import struct

    instance, source = _limo_instance(tmp_path)
    executor = LimoNavigationExecutor(
        instance,
        adapter_source=source,
        active_cancel_supported=True,
    )
    read_fd, write_fd = os.pipe()
    try:
        os.set_blocking(read_fd, False)
        os.set_blocking(write_fd, False)
        executor._active_worker = SimpleNamespace(
            action_id="fixture", supervision_fd=write_fd, stop_requested_at=None
        )
        with ThreadPoolExecutor(max_workers=1) as pool, executor._worker_lock:
            blocked = pool.submit(executor.report_action_supervision, "fixture", 100.0)
            assert blocked.result(timeout=0.5) is None
        executor.report_action_supervision("unrelated", 101.0)
        with pytest.raises(BlockingIOError):
            os.read(read_fd, 8)
        executor.report_action_supervision("fixture", 102.0)
        assert os.read(read_fd, 8) == struct.pack("!d", 102.0)
        executor._active_worker.stop_requested_at = 103.0
        executor.report_action_supervision("fixture", 104.0)
        with pytest.raises(BlockingIOError):
            os.read(read_fd, 8)
    finally:
        executor._active_worker = None
        os.close(write_fd)
        os.close(read_fd)
