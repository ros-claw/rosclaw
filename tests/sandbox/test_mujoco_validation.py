"""Real bounded validation for the locked UR5e joint-trajectory fixture."""

import hashlib
import importlib.metadata
import json
import shutil
import socket
import sys
from threading import Event, Thread
from time import monotonic, sleep

import pytest

from rosclaw.sandbox import validation

HOME = [-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]
MIDPATH_COLLISION = [3.44263581, -0.76807675, 2.25307073, 2.48020165, -5.09972166, 5.97685121]
WORLD_DIGESTS = {
    "empty": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
    "tabletop": "dc7406467a88cdd40eca139b2d8179ba619396ca741feabe2183170b8f955219",
}


def _request(tmp_path, *, trajectory=None, world="empty", seed=42, **overrides):
    assumptions = {
        "schema_version": "rosclaw.mujoco-trajectory.v1",
        "robot_id": "ur5e",
        "world_id": world,
        "model_digest": "ffd0a7b336d3c2d27c35a15cc0d4aaa95196769aca190ac8d6522d3318c345a0",
        "mesh_digest": "defa0be728412857c566ba40f3853d63483b6aee7d3fd979daa2ff6279a2ac53",
        "world_digest": WORLD_DIGESTS[world],
        "body_snapshot_digest": "a" * 64,
    }
    assumptions.update(overrides)
    encoded_assumptions = json.dumps(assumptions, sort_keys=True, separators=(",", ":")).encode()
    artifact = tmp_path / f"scenario-{seed}.json"
    artifact.write_text(json.dumps(dict(assumptions, seed=seed, trajectory=trajectory or [HOME])))
    return validation.ValidationRequest(
        schema_version="rosclaw.validation-request.v1",
        request_id="simulation-check",
        scope_id="local",
        backend_id="mujoco",
        backend_version="3.13.0",
        evidence_kind="PHYSICS_ROLLOUT",
        subject_digest=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        assumption_digest=hashlib.sha256(encoded_assumptions).hexdigest(),
        property_ids=["ur5e.trajectory.collision_free_tracking"],
        details={},
    ), artifact


def _require_isolation():
    if sys.platform != "linux" or shutil.which("bwrap") is None:
        pytest.skip("Linux bubblewrap is required for physics validation")


def _require_plugin():
    _require_isolation()
    try:
        importlib.metadata.version("rosclaw-sandbox-mujoco")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("optional physics distribution is missing")


def _set_test_worker(monkeypatch, code):
    monkeypatch.setattr(validation, "_worker_argv", lambda domain: ["-c", code])


def test_real_rollout_is_replayed_with_seed_binding(tmp_path):
    _require_plugin()
    request, scenario = _request(tmp_path)
    result = validation.validate(request, scenario)
    assert result["verdict"] == "PASS", result
    assert result["evidence"][0]["domain"] == "SIMULATION"
    assert result["evidence"][0]["digest_sha256"] == request.subject_digest
    assert result["usable_for_real_execution"] is False
    rollout = result["details"]["rollout"]
    assert rollout["physics_executed"] is True
    assert rollout["metrics"]["steps"] > 0
    assert rollout["metrics"]["final_time"] > 0
    assert rollout["seed"] == 42
    assert rollout["randomization"]["seed_applied"] is True
    assert rollout["replay_report"]["verified"] is True
    assert rollout["replay_report"]["hashes_verified"] is True
    assert rollout["replay_report"]["final_qpos_max_abs_error"] <= 1e-9

    repeat = validation.validate(request, scenario)
    assert repeat["validation_id"] == result["validation_id"]
    assert repeat["details"]["rollout"]["final_qpos"] == rollout["final_qpos"]
    different_seed = validation.validate(*_request(tmp_path, seed=43))
    assert different_seed["verdict"] == "PASS", different_seed
    assert different_seed["validation_id"] != result["validation_id"]
    assert (
        different_seed["details"]["rollout"]["randomization"]["initial_state_hash"]
        != rollout["randomization"]["initial_state_hash"]
    )


@pytest.mark.parametrize(
    ("trajectory", "world", "overrides", "reason", "executed"),
    [
        ([[20.0, *HOME[1:]]], "empty", {}, "JOINT_0_LIMIT", False),
        ([MIDPATH_COLLISION, HOME], "tabletop", {}, "collision_detected", True),
        ([HOME], "empty", {"robot_id": "missing-robot-model"}, "MODEL_UNAVAILABLE", False),
        ([HOME], "empty", {"model_digest": "b" * 64}, "MODEL_DIGEST_MISMATCH", False),
        ([HOME], "empty", {"mesh_digest": "b" * 64}, "MESH_DIGEST_MISMATCH", False),
        ([HOME], "empty", {"world_digest": "b" * 64}, "WORLD_DIGEST_MISMATCH", False),
    ],
)
def test_real_rollout_rejects_invalid_or_colliding_inputs(
    tmp_path, trajectory, world, overrides, reason, executed
):
    _require_plugin()
    result = validation.validate(
        *_request(tmp_path, trajectory=trajectory, world=world, **overrides)
    )
    assert result["verdict"] == "FAIL", result
    assert result["properties"][0]["reason"] == reason
    assert result["details"].get("rollout", {}).get("physics_executed", False) is executed
    if executed:
        rollout = result["details"]["rollout"]
        assert any("tabletop_surface" in pair for pair in rollout["collision_pairs"])
        assert rollout["replay_report"]["verified"] is True


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("assumption_digest", "0" * 64, "ASSUMPTION_DIGEST_MISMATCH"),
        (
            "details",
            {"endpoint": "https://invalid.test/", "model_path": "/tmp/example.xml"},
            "PHYSICS_OPTIONS_INVALID",
        ),
        ("backend_version", "3.12.0", "VALIDATION_BACKEND_UNSUPPORTED"),
    ],
)
def test_physics_requires_exact_assumptions_and_backend(tmp_path, field, value, reason):
    request, scenario = _request(tmp_path)
    result = validation.validate(request.model_copy(update={field: value}), scenario)
    assert result["verdict"] in {"FAIL", "UNSUPPORTED"}, result
    assert result["properties"][0]["reason"] == reason
    assert result["provenance"]["execution_observed"] is False


def test_missing_plugin_can_be_diagnosed_before_starting_a_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda **_: ())
    monkeypatch.setattr(validation.shutil, "which", lambda *_, **__: None)
    result = validation.validate(*_request(tmp_path))
    assert result["verdict"] == "UNSUPPORTED"
    assert result["properties"][0]["reason"] == "PLUGIN_MISSING"
    assert result["details"]["install"] == "rosclaw-sandbox-mujoco"


@pytest.mark.parametrize(
    ("code", "verdict", "reason"),
    [
        ("import os; os._exit(37)", "ERROR", "VALIDATION_WORKER_FAILED"),
        ("import time; time.sleep(20)", "TIMEOUT", "VALIDATION_WORKER_TIMEOUT"),
    ],
)
def test_physics_worker_lifecycle_is_bounded(tmp_path, monkeypatch, code, verdict, reason):
    _require_plugin()
    _set_test_worker(monkeypatch, code)
    result = validation.validate(*_request(tmp_path), timeout_s=0.5)
    assert result["verdict"] == verdict, result
    assert result["properties"][0]["reason"] == reason
    assert result["usable_for_real_execution"] is False


def test_running_physics_worker_can_be_cancelled(tmp_path, monkeypatch):
    _require_plugin()
    request, scenario = _request(tmp_path)
    # The active runner creates its private mount namespace before launching this worker.
    _set_test_worker(monkeypatch, "import time; time.sleep(20)")
    monotonic_at_spawn = []
    spawn = validation.subprocess.Popen

    def capture_spawn(*args, **kwargs):
        process = spawn(*args, **kwargs)
        monotonic_at_spawn.append(monotonic())
        return process

    monkeypatch.setattr(validation.subprocess, "Popen", capture_spawn)
    cancel = Event()

    def cancel_running_worker():
        deadline = monotonic() + 2
        while not monotonic_at_spawn and monotonic() < deadline:
            sleep(0.01)
        sleep(0.15)
        cancel.set()

    watcher = Thread(target=cancel_running_worker)
    watcher.start()
    try:
        result = validation.validate(request, scenario, timeout_s=3, cancel=cancel)
    finally:
        watcher.join()
    assert monotonic_at_spawn
    assert result["verdict"] == "CANCELLED", result
    assert result["properties"][0]["reason"] == "VALIDATION_WORKER_CANCELLED"


def test_physics_worker_cannot_read_host_files_or_connect_to_host_sockets(tmp_path, monkeypatch):
    _require_plugin()
    request, scenario = _request(tmp_path)
    credential = tmp_path / "fake-control-credential"
    credential.write_text("synthetic secret")
    monkeypatch.setenv("ROSCLAW_CREDENTIAL_FIXTURE", "synthetic secret")
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as tcp,
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as control,
    ):
        tcp.bind(("127.0.0.1", 0))
        tcp.listen()
        control_socket = tmp_path / "control.sock"
        control.bind(str(control_socket))
        control.listen()
        _set_test_worker(
            monkeypatch,
            "import hashlib, json, os, socket, sys\n"
            "from pathlib import Path\n"
            f"assert not Path({str(credential)!r}).exists()\n"
            "assert 'ROSCLAW_CREDENTIAL_FIXTURE' not in os.environ\n"
            "assert not Path('/dev/full').exists()\n"
            f"for family, address in ((socket.AF_INET, {tcp.getsockname()!r}), "
            f"(socket.AF_UNIX, {str(control_socket)!r})):\n"
            "    with socket.socket(family, socket.SOCK_STREAM) as client:\n"
            "        client.settimeout(0.5)\n"
            "        try:\n"
            "            client.connect(address)\n"
            "        except OSError:\n"
            "            continue\n"
            "        raise AssertionError('Accessible host control endpoint')\n"
            "request = sys.stdin.buffer.readline().rstrip(b'\\n')\n"
            "print(json.dumps({'request_digest': hashlib.sha256(request).hexdigest(), "
            "'subject_digest': hashlib.sha256(sys.stdin.buffer.read()).hexdigest(), "
            "'verdict': 'UNKNOWN', 'reason': 'ISOLATION_FIXTURE_OK', 'details': {}, "
            "'toolchain_digest': None, 'applicability': None}))\n",
        )
        result = validation.validate(request, scenario)
    assert result["verdict"] == "UNKNOWN", result
    assert result["properties"][0]["reason"] == "ISOLATION_FIXTURE_OK"


def test_physics_worker_pass_with_tampered_body_is_rejected(tmp_path, monkeypatch):
    _require_plugin()
    request, scenario = _request(tmp_path)
    actual = validation.validate(request, scenario)
    assert actual["verdict"] == "PASS", actual
    actual["details"]["rollout"]["body_snapshot_hash"] = "sha256:" + "b" * 64
    _set_test_worker(
        monkeypatch,
        "import hashlib, json, sys\n"
        "request = sys.stdin.buffer.readline().rstrip(b'\\n')\n"
        "print(json.dumps({'request_digest': hashlib.sha256(request).hexdigest(), "
        "'subject_digest': hashlib.sha256(sys.stdin.buffer.read()).hexdigest(), "
        f"'verdict': 'PASS', 'reason': 'physics_trajectory_safe', 'details': {actual['details']!r}, "
        f"'toolchain_digest': {actual['toolchain_digest']!r}, "
        f"'applicability': {actual['applicability']!r}}}))\n",
    )
    result = validation.validate(request, scenario)
    assert result["verdict"] == "ERROR", result
    assert result["properties"][0]["reason"] == "VALIDATION_WORKER_OUTPUT_INVALID"


def test_trajectory_plugin_load_is_independent_of_action_gateway(tmp_path):
    import subprocess

    _require_plugin()
    # The isolated rollout worker has no action gateway or receipt store.
    # Reaching through the action API is a separate operation.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import rosclaw_sandbox_mujoco as plugin; "
            "assert callable(plugin.PLUGIN.run_reach); "
            "assert 'rosclaw.kernel.action_gateway' not in sys.modules; "
            "assert 'rosclaw.sandbox.episode' not in sys.modules",
        ],
        cwd=tmp_path,
        check=True,
        timeout=20,
    )


def test_ambiguous_trajectory_is_rejected_before_plugin_discovery(tmp_path):
    request, artifact = _request(tmp_path)
    artifact.write_text('{"world_id":"tabletop",' + artifact.read_text()[1:])
    request.subject_digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    result = validation.validate(request, artifact)
    assert result["properties"][0]["reason"] == "PHYSICS_SCENARIO_INVALID"
