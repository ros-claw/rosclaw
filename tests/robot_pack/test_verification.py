from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from PIL import Image

from rosclaw.mcp.onboarding.installed import InstalledRecord, InstalledRegistry
from rosclaw.robot_pack.discovery import (
    DiscoveredDevice,
    DiscoveryReport,
    StreamProfile,
)
from rosclaw.robot_pack.instance import configure_robot_instance
from rosclaw.robot_pack.store import RobotPackStore
from rosclaw.robot_pack.verification import verify_installed_robot_pack


def _install_fake_adapter(home: Path) -> None:
    InstalledRegistry(home=home).add(
        InstalledRecord(
            server_name="librealsense-mcp",
            manifest_id="ros-claw/librealsense-mcp",
            name="librealsense-mcp",
            version="1.0.0",
            installed_at="2026-07-21T00:00:00Z",
            artifact_type="test",
            server_dir=str(home / "mcp" / "servers" / "librealsense-mcp"),
            extra={"repo_commit": "fdea4c3cfd03e7acf1adb664a9ffca5733d44b59"},
        )
    )


def _discovery(serial: str) -> DiscoveryReport:
    return DiscoveryReport(
        device_type="camera",
        attempted_backends=("pyrealsense2",),
        devices=(
            DiscoveredDevice(
                device_type="camera",
                vendor_id="8086",
                product_id="0b5b",
                model="Intel RealSense D405",
                serial=serial,
                firmware="5.16.0.1",
                usb_speed="3.2",
                stable_uri=f"realsense://{serial}",
                stable_path=None,
                backend="pyrealsense2",
                stream_profiles=(
                    StreamProfile("depth", "z16", 30, 640, 480),
                    StreamProfile("color", "rgb8", 30, 640, 480),
                ),
                body_profile="realsense_d405",
                pack_ref="rosclaw://robot_pack/ros-claw/realsense-d400@1.0.0",
                identity_complete=True,
            ),
        ),
    )


def _receipt(home: Path, instance, *, tamper_hash: bool = False) -> Path:
    artifacts = home / "artifacts" / "robot-packs" / "acceptance"
    artifacts.mkdir(parents=True)
    color = artifacts / "color.png"
    depth = artifacts / "depth.png"
    Image.new("RGB", (640, 480), "red").save(color)
    Image.new("I;16", (640, 480), 120).save(depth)
    hashes = {
        "color": f"sha256:{hashlib.sha256(color.read_bytes()).hexdigest()}",
        "depth": f"sha256:{hashlib.sha256(depth.read_bytes()).hexdigest()}",
    }
    if tamper_hash:
        hashes["depth"] = "sha256:" + "0" * 64
    captured_at = datetime.now(UTC)
    started_at = captured_at - timedelta(seconds=1)
    transition_at = captured_at + timedelta(milliseconds=100)
    finished_at = captured_at + timedelta(seconds=1)

    def timestamp(value: datetime) -> str:
        return value.isoformat().replace("+00:00", "Z")

    path = artifacts / "receipt.json"
    payload = {
        "schema_version": "rosclaw.receipt.v1",
        "action_id": "action-rs-acceptance",
        "trace_id": "trace_rs_acceptance",
        "body_id": instance.instance_id,
        "body_snapshot_hash": instance.body_snapshot_hash,
        "capability_id": "camera.capture_rgbd",
        "execution_mode": "REAL",
        "final_state": "COMPLETED",
        "evidence_level": "PHYSICALLY_OBSERVED",
        "verified": True,
        "trust_level": "VERIFIED",
        "usable_for_real_execution": True,
        "policy_decision": {"allowed": True},
        "authorization_decision": {"authorized": True},
        "resource_lease": {
            "lease_id": "lease_rs_acceptance",
            "resource_id": instance.instance_id,
            "action_id": "action-rs-acceptance",
            "acquired_at": timestamp(started_at),
            "exclusive": True,
        },
        "dispatch_result": {"accepted": True},
        "driver_ack": {"acknowledged": True},
        "verification_result": {"success": True},
        "artifacts": [color.as_uri(), depth.as_uri(), path.as_uri()],
        "transitions": [
            {"state": "DISPATCHED", "at": timestamp(transition_at)},
            {"state": "DRIVER_ACKNOWLEDGED", "at": timestamp(transition_at)},
            {"state": "PHYSICALLY_OBSERVED", "at": timestamp(transition_at)},
            {"state": "COMPLETED", "at": timestamp(transition_at)},
        ],
        "observations": [
            {
                "kind": "rgbd_capture",
                "device_identity": {
                    "model": instance.device.model,
                    "serial": instance.device.serial,
                    "stable_uri": instance.device.stable_uri,
                },
                "captured_at": timestamp(captured_at),
                "metrics": {"width": 640, "height": 480, "aligned": True},
                "artifacts": {"color": color.as_uri(), "depth": depth.as_uri()},
                "artifact_hashes": hashes,
            }
        ],
        "started_at": timestamp(started_at),
        "finished_at": timestamp(finished_at),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _tools(_server_name: str, _home: Path) -> list[dict[str, str]]:
    return [
        {"name": "list_devices"},
        {"name": "start_pipeline"},
        {"name": "capture_aligned_rgbd"},
        {"name": "stop_pipeline"},
    ]


def test_contract_verification_persists_h1_evidence(installed_pack) -> None:
    home, store, _manifest = installed_pack

    report = verify_installed_robot_pack("realsense", home=home)

    assert report.passed
    assert report.support_tier == "H1_CONTRACT_VERIFIED"
    assert report.observed_candidate_tier is None
    assert report.report_path is not None and Path(report.report_path).is_file()
    assert store.list_installed()[0].latest_verification_id == report.evidence_id


@pytest.mark.parametrize(
    "key,value",
    [
        ("trusted", False),
        ("support_tier", "H3_HARDWARE_READ_VERIFIED"),
        ("signature_status", "invalid"),
        ("manifest_digest", "sha256:" + "0" * 64),
    ],
)
def test_persisted_record_checks_are_common_to_install_verify_and_use(installed_pack, key, value):
    from rosclaw.robot_pack.store import RobotPackStoreError

    home, store, manifest = installed_pack
    payload = json.loads(store.index_path.read_bytes())
    payload["packs"][manifest.canonical_ref][key] = value
    store.index_path.write_text(json.dumps(payload))
    before = store.index_path.read_bytes()
    report = verify_installed_robot_pack(manifest.canonical_ref, home=home)
    assert not report.passed
    assert store.index_path.read_bytes() == before
    with pytest.raises(RobotPackStoreError):
        store.resolve_installed(manifest.canonical_ref)
    with pytest.raises(RobotPackStoreError):
        store.install("realsense")
    assert store.index_path.read_bytes() == before


def test_local_report_cannot_promote_hardware_or_overwrite_changed_locked_pack(
    installed_pack, monkeypatch
):
    from rosclaw.robot_pack import verification
    from rosclaw.robot_pack.schema import SupportTier
    from rosclaw.robot_pack.store import RobotPackStoreError

    home, store, manifest = installed_pack
    before = store.index_path.read_bytes()
    with pytest.raises(RobotPackStoreError):
        store.record_verification(
            manifest.canonical_ref,
            evidence_id="local",
            support_tier=SupportTier.H3_HARDWARE_READ_VERIFIED,
        )
    assert before == store.index_path.read_bytes()

    write = verification._write_report

    def replace_pack(path, report):
        write(path, report)
        payload = json.loads(store.index_path.read_bytes())
        payload["packs"][manifest.canonical_ref]["manifest_digest"] = "sha256:" + "0" * 64
        store.index_path.write_text(json.dumps(payload))

    monkeypatch.setattr(verification, "_write_report", replace_pack)
    with pytest.raises(RobotPackStoreError):
        verify_installed_robot_pack("realsense", home=home)
    assert store.list_installed()[0].latest_verification_id is None


def test_verify_reports_installed_build_not_host_environment(installed_pack, monkeypatch):
    from rosclaw.version_diag import wheel_commit

    home, _, manifest = installed_pack
    monkeypatch.setenv("GITHUB_SHA", "f" * 40)
    report = verify_installed_robot_pack(manifest.canonical_ref, home=home)
    assert report.environment["commit_sha"] == wheel_commit()


@pytest.mark.parametrize(
    "field,wrong",
    [
        ("device_type", "other"),
        ("body_profile", "realsense_d435i"),
        ("pack_ref", "other"),
        ("firmware", "unknown"),
        ("usb_speed", "unknown"),
        ("backend", "linux_sysfs"),
        ("model", "D435i"),
    ],
)
def test_live_identity_claims_cannot_replace_observed_fields(installed_pack, field, wrong):
    home, _, _ = installed_pack
    _install_fake_adapter(home)
    instance, _ = configure_robot_instance(
        "realsense",
        home=home,
        instance_id="sample",
        serial="REAL123",
        model="D405",
        allow_offline=True,
    )
    report = _discovery("REAL123")
    bad = replace(report, devices=(replace(report.devices[0], **{field: wrong}),))
    outcome = verify_installed_robot_pack(
        "sample",
        stage="read-only",
        home=home,
        discovery_report=bad,
        adapter_probe=_tools,
        receipt_path=_receipt(home, instance),
    )
    assert not outcome.passed and outcome.observed_candidate_tier is None
    assert any(
        c.id == "read-only.live-device-identity" and c.status == "fail" for c in outcome.checks
    )


def test_read_only_alias_must_match_instance_pack(installed_pack):
    from rosclaw.robot_pack.instance import RobotInstanceError

    home, store, _ = installed_pack
    _install_fake_adapter(home)
    instance, _ = configure_robot_instance(
        "realsense",
        home=home,
        instance_id="cam",
        serial="REAL123",
        model="D405",
        allow_offline=True,
    )
    store.install("limo")
    receipt = _receipt(home, instance)
    options = {
        "stage": "read-only",
        "home": home,
        "discovery_report": _discovery("REAL123"),
        "receipt_path": receipt,
    }
    calls = []
    with pytest.raises(RobotInstanceError):
        verify_installed_robot_pack(
            "limo",
            instance_id="cam",
            adapter_probe=lambda *args: calls.append(args) or _tools(*args),
            **options,
        )
    assert not calls
    assert verify_installed_robot_pack("realsense", adapter_probe=_tools, **options).passed


def test_limo_guarded_contract_verification_is_not_treated_as_perception_only(
    tmp_path: Path,
) -> None:
    home = tmp_path / "limo-home"
    store = RobotPackStore(home)
    store.install("limo")

    report = verify_installed_robot_pack("limo", home=home)

    assert report.passed
    assert report.support_tier == "H1_CONTRACT_VERIFIED"
    safety_check = next(
        check for check in report.checks if check.id == "contract.guarded-actuation-policy"
    )
    assert safety_check.status == "pass"
    loader_check = next(
        check for check in report.checks if check.id == "contract.daemon-loader-contract"
    )
    assert loader_check.status == "pass"
    assert "all declared Pack capabilities" in loader_check.message


def test_full_local_read_only_run_is_candidate_not_canonical_h3(installed_pack) -> None:
    home, store, _manifest = installed_pack
    _install_fake_adapter(home)
    instance, _path = configure_robot_instance(
        "realsense",
        home=home,
        instance_id="acceptance-d405",
        serial="REAL123",
        model="D405",
        allow_offline=True,
    )

    report = verify_installed_robot_pack(
        "acceptance-d405",
        stage="read-only",
        home=home,
        discovery_report=_discovery("REAL123"),
        adapter_probe=_tools,
        receipt_path=_receipt(home, instance),
    )

    assert report.passed
    assert report.support_tier == "H1_CONTRACT_VERIFIED"
    assert report.observed_candidate_tier == "H3_HARDWARE_READ_VERIFIED"
    assert not report.canonical_promotion
    assert any("independent physical observer" in item for item in report.promotion_blockers)
    assert store.list_installed()[0].support_tier == "H1_CONTRACT_VERIFIED"


@pytest.mark.parametrize(
    "drift",
    [
        "serial",
        "gateway",
        "perception",
        "instance_safety",
        "adapter",
        "capability",
        "hash",
        "policy_payload",
        "device_model",
        "fault",
        "profile",
    ],
)
def test_binding_drift_skips_adapter_and_never_qualifies(installed_pack, drift):
    from rosclaw.body.notes import MaintenanceLog

    home, store, _ = installed_pack
    _install_fake_adapter(home)
    instance, path = configure_robot_instance(
        "realsense",
        home=home,
        instance_id="lab",
        serial="REAL123",
        model="D405",
        allow_offline=True,
    )
    body = home / "bodies/lab/body.yaml"
    fields = {
        "serial": (body, "body_instance", "serial_number", "OTHER"),
        "gateway": (body, "agent_policy", "robot_pack_gateway", "other"),
        "perception": (body, "metadata", "perception_only", False),
        "instance_safety": (path, "safety", "actuation", "allowed"),
        "adapter": (path, "adapter", "component_id", "other"),
        "device_model": (path, "device", "model", "D435i"),
        "capability": (path, None, "capabilities", []),
        "profile": (path, None, "body_profile", "realsense_d435i"),
        "hash": (path, None, "body_snapshot_hash", "1" * 64),
    }
    if drift == "fault":
        MaintenanceLog(body.parent / "maintenance.log").write_fault_event(
            "lab", "depth_camera", "critical", "lost data", "fault-1"
        )
    elif drift == "policy_payload":
        policy = Path(store.list_installed()[0].path) / "policies/perception-only.yaml"
        policy.write_bytes(policy.read_bytes() + b"\n# drift")
    else:
        target, section, key, value = fields[drift]
        raw = yaml.safe_load(target.read_bytes())
        (raw[section] if section else raw)[key] = value
        target.write_text(yaml.safe_dump(raw))
    calls = []
    report = verify_installed_robot_pack(
        "lab",
        home=home,
        stage="read-only",
        discovery_report=_discovery("REAL123"),
        adapter_probe=lambda *args: calls.append(args) or _tools(*args),
        receipt_path=_receipt(home, instance),
    )
    assert not report.passed and report.observed_candidate_tier is None
    assert not calls
    assert any(check.status == "fail" for check in report.checks)


def test_read_only_verification_rejects_artifact_hash_mismatch(installed_pack) -> None:
    home, _store, _manifest = installed_pack
    _install_fake_adapter(home)
    instance, _path = configure_robot_instance(
        "realsense",
        home=home,
        instance_id="hash-d405",
        serial="HASH123",
        model="D405",
        allow_offline=True,
    )

    report = verify_installed_robot_pack(
        "hash-d405",
        stage="read-only",
        home=home,
        discovery_report=_discovery("HASH123"),
        adapter_probe=_tools,
        receipt_path=_receipt(home, instance, tamper_hash=True),
    )

    assert not report.passed
    receipt_check = next(
        check for check in report.checks if check.id == "read-only.rgbd-artifact-receipt"
    )
    assert receipt_check.status == "fail"
    assert "hash does not match" in receipt_check.message


def test_read_only_verification_rejects_receipt_without_driver_ack(installed_pack) -> None:
    home, _store, _manifest = installed_pack
    _install_fake_adapter(home)
    instance, _path = configure_robot_instance(
        "realsense",
        home=home,
        instance_id="ack-d405",
        serial="ACK123",
        model="D405",
        allow_offline=True,
    )
    receipt = _receipt(home, instance)
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    payload["driver_ack"]["acknowledged"] = False
    receipt.write_text(json.dumps(payload), encoding="utf-8")

    report = verify_installed_robot_pack(
        "ack-d405",
        stage="read-only",
        home=home,
        discovery_report=_discovery("ACK123"),
        adapter_probe=_tools,
        receipt_path=receipt,
    )

    check = next(item for item in report.checks if item.id == "read-only.rgbd-artifact-receipt")
    assert check.status == "fail"
    assert "control-plane decisions" in check.message


def test_read_only_verification_rejects_artifacts_outside_managed_root(installed_pack) -> None:
    home, _store, _manifest = installed_pack
    _install_fake_adapter(home)
    instance, _path = configure_robot_instance(
        "realsense",
        home=home,
        instance_id="outside-d405",
        serial="OUT123",
        model="D405",
        allow_offline=True,
    )
    receipt = _receipt(home, instance)
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    outside = home / "outside-color.png"
    outside.write_bytes(b"outside")
    payload["observations"][0]["artifacts"]["color"] = outside.as_uri()
    payload["artifacts"][0] = outside.as_uri()
    payload["observations"][0]["artifact_hashes"]["color"] = (
        f"sha256:{hashlib.sha256(outside.read_bytes()).hexdigest()}"
    )
    receipt.write_text(json.dumps(payload), encoding="utf-8")

    report = verify_installed_robot_pack(
        "outside-d405",
        stage="read-only",
        home=home,
        discovery_report=_discovery("OUT123"),
        adapter_probe=_tools,
        receipt_path=receipt,
    )

    check = next(item for item in report.checks if item.id == "read-only.rgbd-artifact-receipt")
    assert check.status == "fail"
    assert "managed Robot Pack artifact root" in check.message


def test_read_only_verification_rejects_invalid_timestamp_and_transition_order(
    installed_pack,
) -> None:
    home, _store, _manifest = installed_pack
    _install_fake_adapter(home)
    instance, _path = configure_robot_instance(
        "realsense",
        home=home,
        instance_id="sequence-d405",
        serial="SEQ123",
        model="D405",
        allow_offline=True,
    )
    receipt = _receipt(home, instance)
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    payload["observations"][0]["captured_at"] = "not-a-timestamp"
    payload["transitions"] = list(reversed(payload["transitions"]))
    receipt.write_text(json.dumps(payload), encoding="utf-8")

    report = verify_installed_robot_pack(
        "sequence-d405",
        stage="read-only",
        home=home,
        discovery_report=_discovery("SEQ123"),
        adapter_probe=_tools,
        receipt_path=receipt,
    )

    check = next(item for item in report.checks if item.id == "read-only.rgbd-artifact-receipt")
    assert check.status == "fail"
    assert "timestamp" in check.message or "transitions" in check.message


def test_read_only_verification_rejects_noncanonical_lease_and_timing(
    installed_pack,
) -> None:
    home, _store, _manifest = installed_pack
    _install_fake_adapter(home)
    instance, _path = configure_robot_instance(
        "realsense",
        home=home,
        instance_id="timing-d405",
        serial="TIME123",
        model="D405",
        allow_offline=True,
    )
    receipt = _receipt(home, instance)
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    payload.pop("resource_lease")
    payload["transitions"][0].pop("at")
    receipt.write_text(json.dumps(payload), encoding="utf-8")

    report = verify_installed_robot_pack(
        "timing-d405",
        stage="read-only",
        home=home,
        discovery_report=_discovery("TIME123"),
        adapter_probe=_tools,
        receipt_path=receipt,
    )

    check = next(item for item in report.checks if item.id == "read-only.rgbd-artifact-receipt")
    assert check.status == "fail"
    assert "lease" in check.message or "timing" in check.message


def test_read_only_verification_rejects_symlinked_managed_artifact_root(
    installed_pack,
) -> None:
    home, _store, _manifest = installed_pack
    _install_fake_adapter(home)
    instance, _path = configure_robot_instance(
        "realsense",
        home=home,
        instance_id="symlink-d405",
        serial="LINK123",
        model="D405",
        allow_offline=True,
    )
    external = home / "external-artifacts"
    external.mkdir()
    artifacts_parent = home / "artifacts"
    artifacts_parent.mkdir()
    (artifacts_parent / "robot-packs").symlink_to(external, target_is_directory=True)
    receipt = _receipt(home, instance)

    report = verify_installed_robot_pack(
        "symlink-d405",
        stage="read-only",
        home=home,
        discovery_report=_discovery("LINK123"),
        adapter_probe=_tools,
        receipt_path=receipt,
    )

    check = next(item for item in report.checks if item.id == "read-only.rgbd-artifact-receipt")
    assert check.status == "fail"
    assert "symbolic link" in check.message


def test_contract_verification_requires_loadable_action_descriptors(installed_pack, monkeypatch):
    from rosclaw.robot_pack import runtime_loader

    home, store, _ = installed_pack

    def reject(*args, **kwargs):
        raise runtime_loader.RobotPackRuntimeError("Invalid input schema")

    monkeypatch.setattr(runtime_loader, "_load_capability_descriptors", reject)
    report = verify_installed_robot_pack("realsense", home=home)
    assert not report.passed and report.support_tier == "H0_INDEXED"
    assert store.list_installed()[0].latest_verification_id is None
    assert any(
        c.id == "contract.daemon-loader-contract" and c.status == "fail" for c in report.checks
    )
