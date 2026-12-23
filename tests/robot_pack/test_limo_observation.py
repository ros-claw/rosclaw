import base64
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from rosclaw.core.event_bus import EventBus
from rosclaw.daemon.cli import build_daemon_runtime
from rosclaw.daemon.client import DaemonClient, DaemonRequestError
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.mcp.onboarding.installed import InstalledRecord, InstalledRegistry
from rosclaw.robot_pack.instance import configure_robot_instance
from rosclaw.robot_pack.limo_observation import LimoPoseCollector, observation_master_uri
from rosclaw.robot_pack.schema import RobotPackManifest
from rosclaw.robot_pack.store import RobotPackStore
from rosclaw.robot_pack.verifier import signature_payload
from rosclaw.sense.collectors.base import ObservationFailure, ObservationUnavailableError
from rosclaw.sense.config import SenseConfig
from rosclaw.sense.runtime import SenseRuntime

PROTOCOL = "rosclaw.limo.robot-pose-worker.v2"
WORKER = Path("src/limo_ros_mcp/workers/limo_tf_observation_worker.py")
BUILTIN = Path(__file__).parents[2] / "src/rosclaw/robot_pack/packs/limo-ros1"


def test_observation_is_an_explicit_bounded_limo_pack_contract():
    payload = yaml.safe_load((BUILTIN / "robot-pack.yaml").read_text())
    assert RobotPackManifest.model_validate(payload).observation is None
    payload["observation"] = {"protocol": PROTOCOL, "max_age_ms": 2500}
    assert RobotPackManifest.model_validate(payload).observation.max_age_ms == 2500
    payload["observation"]["max_age_ms"] = 50_000
    with pytest.raises(ValueError, match="max_age_ms"):
        RobotPackManifest.model_validate(payload)
    payload["observation"]["max_age_ms"] = 2500
    payload["pack"]["name"] = "another-device"
    with pytest.raises(ValueError, match="observation"):
        RobotPackManifest.model_validate(payload)


@pytest.mark.parametrize(
    "instance, configured, expected",
    [
        ("ros1://agilex/limo", "http://agilex:11311/", "http://agilex:11311/"),
        ("ros1://agilex:12345/limo", "http://agilex:12345", "http://agilex:12345"),
        ("ros1://agilex/limo", "http://other-robot:11311", None),
        ("ros1://agilex/limo", "http://agilex:12345", None),
        ("ros1://agilex/limo", "http://agilex", None),
        ("ros1://agilex/limo", "http://u:p@agilex:11311", None),
        ("ros1://agilex/limo", "http://agilex:11311/other", None),
        ("ros1://agilex/limo", "http://agilex:garbage", None),
        ("ros1://agilex/limo", None, None),
    ],
)
def test_master_matches_operator_binding(instance, configured, expected):
    assert observation_master_uri(instance, configured) == expected


@pytest.fixture
def adapter(tmp_path):
    return create_adapter(tmp_path)


def create_adapter(tmp_path):
    source = tmp_path / "adapter"
    path = source / WORKER
    path.parent.mkdir(parents=True)
    path.write_text(
        """import json, os, sys, time
request = json.load(sys.stdin)
assert request["protocol"] == "rosclaw.limo.robot-pose-worker.v2"
assert set(request) == {"protocol", "timeout_sec"}
assert 0.1 <= request["timeout_sec"] <= 5.0
assert os.environ["ROS_MASTER_URI"] == "http://fixture:11311"
now = time.time_ns()
scenario = os.environ.get("FIXTURE_CASE")
if scenario == "timeout" or (scenario == "slow-registration" and request["timeout_sec"] <= 0.6):
    print(json.dumps({"ok": False, "protocol": request["protocol"], "error_code": "TF_TIMEOUT"}))
    sys.exit(1)
stamp = lambda n: dict(zip(("secs", "nsecs"), divmod(n, 1_000_000_000)))
source_age = 10_000_000_000 if scenario == "stale" else 350_000_000
source = now - source_age
if scenario == "future": source = now + 1
reply = json.dumps({"ok": True, "protocol": request["protocol"],
    "parent_frame": "map", "child_frame": "base_link", "source_time": stamp(source),
    "source_clock": "ros_sim" if scenario == "simulation" else "ros_wall",
    "received_ros_time": stamp(now), "received_wall_time": now / 1_000_000_000,
    "source_age_sec": (now - source) / 1_000_000_000,
    "translation": {"x": 1, "y": 2, "z": 0},
    "rotation": {"x": 0, "y": 0, "z": 0, "w": 1, "yaw_rad": 0}})
print('{"child_frame":"wrong",' + reply[1:] if scenario == "duplicate" else reply)
""",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "add", "--", str(WORKER)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.org",
            "commit",
            "-qm",
            "Trusted observation worker fixture",
        ],
        check=True,
    )
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True)
    return source, revision.strip()


def _collector(adapter, scenario=""):
    return LimoPoseCollector(
        "limo-configured",
        *adapter,
        max_age_ms=2500,
        python_executable=sys.executable,
        environment={"ROS_MASTER_URI": "http://fixture:11311", "FIXTURE_CASE": scenario},
    )


def test_tf_registration_budget_preserves_deadline_and_failure_reason(adapter):
    collector = _collector(adapter, "slow-registration")
    assert collector.request["timeout_sec"] < collector.worker_timeout_sec
    state = collector.collect()
    assert state.raw["received_wall_time"] - state.timestamp == pytest.approx(0.35, abs=1e-5)
    with pytest.raises(ObservationUnavailableError) as failure:
        _collector(adapter, "timeout").collect()
    assert failure.value.failure is ObservationFailure.TIMEOUT


def test_worker_preserves_source_time_and_the_loaded_bytes(adapter):
    collector = _collector(adapter)
    (adapter[0] / WORKER).write_text("raise AssertionError('unexpected replacement')\n")
    state = collector.collect()
    assert state.robot_id == "limo-configured"
    assert state.source == "ros1:limo_tf"
    assert state.raw["pose"]["translation"]["y"] == 2
    assert state.raw["received_wall_time"] - state.timestamp == pytest.approx(0.35, abs=1e-5)
    with pytest.raises(ValueError, match="worker"):
        _collector(adapter)


@pytest.mark.parametrize("case", ["stale", "future", "simulation", "duplicate"])
def test_unusable_tf_does_not_produce_a_body_snapshot(adapter, case):
    with pytest.raises(ValueError):
        _collector(adapter, case).collect()


def test_wall_clock_step_does_not_extend_cached_pose_lifetime(adapter, monkeypatch):
    collector = _collector(adapter)
    clock = SimpleNamespace(wall=time.time(), elapsed=100.0)
    sense = SenseRuntime(
        SenseConfig(collector=collector.name, publish_events=False),
        EventBus(),
        collector=collector,
        observation_max_age_ms=2500,
    )
    monkeypatch.setattr(
        "rosclaw.sense.runtime.time",
        SimpleNamespace(time=lambda: clock.wall, monotonic=lambda: clock.elapsed),
    )
    sense.tick()
    state = sense.get_latest_state()
    assert state is not None
    assert sense.observation_freshness(state)[0] is False
    clock.elapsed += 3
    stale, age_ms = sense.observation_freshness(state)
    assert stale and age_ms > 2500


def _sign_test_manifest(root, revision, trust, monkeypatch, protocol, diagnostics=None):
    path = root / "robot-pack.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest["pack"]["version"] = "0.1.99"
    manifest["observation"] = {"protocol": PROTOCOL, "max_age_ms": 2500}
    if diagnostics:
        manifest["observation"]["diagnostics_protocol"] = diagnostics
    if protocol:
        navigation = next(
            item for item in manifest["capabilities"] if item["id"] == "limo.navigate_to_pose"
        )
        navigation["active_cancel_protocol"] = protocol
    component = next(item for item in manifest["components"] if item["id"] == "limo-ros-mcp")
    component["version"] = revision
    manifest["integrity"]["signature"]["key_id"] = "fixture-limo-observation"
    content = yaml.safe_dump(manifest, sort_keys=False).encode()
    path.write_bytes(content)
    key = Ed25519PrivateKey.generate()
    signature = key.sign(signature_payload(content, (root / "checksums.txt").read_bytes()))
    (root / "signatures/manifest.ed25519").write_bytes(base64.b64encode(signature))
    trust.write_text(
        json.dumps(
            {
                "schema_version": "rosclaw.robot_pack.trust.v1",
                "keys": {
                    "fixture-limo-observation": {
                        "algorithm": "ed25519",
                        "status": "trusted",
                        "scopes": ["ros-claw/limo-ros1@0.1.99"],
                        "public_key_base64": base64.b64encode(
                            key.public_key().public_bytes_raw()
                        ).decode(),
                    }
                },
            }
        )
    )
    monkeypatch.setattr("rosclaw.robot_pack.verifier.default_trust_store_path", lambda: trust)
    return component["ref"]


def install_fixture(
    adapter,
    tmp_path,
    monkeypatch,
    bound_endpoint="fixture",
    protocol=None,
    diagnostics=None,
    serial="TEST-01",
):
    source, revision = adapter
    home = tmp_path / "home"
    stage = tmp_path / "pack"
    pinned_source = home / "mcp/installed/limo-ros-mcp/source"
    pinned_source.parent.mkdir(parents=True)
    source.rename(pinned_source)
    shutil.copytree(BUILTIN, stage)
    upstream = _sign_test_manifest(
        stage, revision, tmp_path / "trust.json", monkeypatch, protocol, diagnostics
    )
    InstalledRegistry(home=home).add(
        InstalledRecord(
            server_name="limo-ros-mcp",
            manifest_id="limo-ros-mcp",
            name="limo-ros-mcp",
            version="test",
            installed_at="2026-12-05T00:00:00Z",
            artifact_type="git",
            server_dir=str(pinned_source),
            extra={
                "repo_commit": revision,
                "requested_revision": revision,
                "source_url": upstream,
            },
        )
    )
    record = RobotPackStore(home).install(stage)
    assert record.signature_status == "valid"
    instance, _ = configure_robot_instance(
        record.ref,
        home=home,
        instance_id="fixture-limo",
        serial=serial,
        model="LIMO",
        stable_uri=f"ros1://{bound_endpoint}/limo",
        allow_offline=True,
    )
    assert instance.device.offline_configured
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
    monkeypatch.setenv("ROS_MASTER_URI", "http://fixture:11311")

    def fixture_collector(*args, **kwargs):
        assert kwargs.pop("python_executable") == "/usr/bin/python2"
        return LimoPoseCollector(*args, python_executable=sys.executable, **kwargs)

    if diagnostics is None:
        monkeypatch.setattr(
            "rosclaw.robot_pack.limo_observation.LimoPoseCollector", fixture_collector
        )
    return instance


@pytest.mark.parametrize("bound_endpoint", ["fixture", "other"])
def test_signed_pack_collects_only_its_configured_source(
    adapter, tmp_path, monkeypatch, bound_endpoint
):
    instance = install_fixture(adapter, tmp_path, monkeypatch, bound_endpoint)
    runtime = build_daemon_runtime(instance.instance_id)
    service = DaemonControlPlane(runtime=runtime)
    daemon = RosclawDaemon(service=service, socket_path=tmp_path / "d.sock")
    try:
        daemon.start()
        client = DaemonClient(socket_path=tmp_path / "d.sock", timeout_sec=1)
        status = client.get_runtime_status()
        assert status["hardware_actions_executed"] == 0
        if bound_endpoint != "fixture":
            assert (
                status["robot_pack"]["observation"]["status"]
                == "endpoint_unconfigured_or_mismatched"
            )
            with pytest.raises(DaemonRequestError) as error:
                client.get_robot_state()
            assert error.value.code == "SENSE_NOT_CONFIGURED"
            return
        assert status["robot_pack"]["observation"]["status"] == "configured"
        end = time.monotonic() + 4
        while True:
            try:
                state = client.get_robot_state()
                break
            except DaemonRequestError as exc:
                assert exc.code == "STATE_PROVENANCE_UNAVAILABLE" and time.monotonic() < end
                time.sleep(0.05)
        assert state["mode"] == "live" and state["observation_owner"] == "rosclawd"
        assert state["body_state"]["raw"]["pose"]["translation"]["x"] == 1
        assert state["usable_for_real_execution"] is False
    finally:
        daemon.stop()
        service.close()
        runtime.stop()
