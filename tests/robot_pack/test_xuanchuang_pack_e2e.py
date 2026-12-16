"""Xuanchuang pack end-to-end: signed pack → install → instance → daemon loader
→ Permit → SHADOW dispatch through DaemonControlPlane → receipt.

No real platform is contacted: SHADOW mode never dispatches by design.
REAL dispatch with a live platform is an on-site (Phase 3) activity.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from rosclaw.core.runtime import Runtime, RuntimeConfig
from rosclaw.daemon.permits import ExecutionPermit, PermitAuthority, action_intent_hash
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.kernel import (
    ActionEnvelope,
    AuthorizationContext,
    EvidenceLevel,
    ExecutionMode,
    VerificationPolicy,
)
from rosclaw.mcp.onboarding.installed import InstalledRecord, InstalledRegistry
from rosclaw.robot_pack import verifier
from rosclaw.robot_pack.instance import configure_robot_instance
from rosclaw.robot_pack.runtime_loader import load_daemon_robot_pack
from rosclaw.robot_pack.store import RobotPackStore
from rosclaw.robot_pack.verifier import verify_robot_pack


@pytest.fixture(autouse=True)
def signed_example(tmp_path, monkeypatch):
    # No private checkout, release signing material or global trust changes.
    home = tmp_path / "xc-home"
    adapter_src = home / "mcp" / "installed" / "inspection-adapter" / "source"
    adapter_src.mkdir(parents=True)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(adapter_src), *args], text=True).strip()

    git("init", "-q")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-q",
        "--no-gpg-sign",
        "--allow-empty",
        "-m",
        "fixture",
    )
    revision = git("rev-parse", "HEAD")
    pack = tmp_path / "pack"
    shutil.copytree(
        Path(__file__).resolve().parents[2] / "examples/robot_packs/xuanchuang-inspection", pack
    )
    manifest = pack / "robot-pack.yaml"
    manifest.write_text(manifest.read_text().replace("0" * 40, revision))
    key = Ed25519PrivateKey.generate()
    pub = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    payload = verifier.signature_payload(
        manifest.read_bytes(), (pack / "checksums.txt").read_bytes()
    )
    (pack / "signatures").mkdir(exist_ok=True)
    (pack / "signatures" / "manifest.ed25519").write_bytes(base64.b64encode(key.sign(payload)))
    assert not verify_robot_pack(pack).trusted
    trust = tmp_path / "trust.json"
    trust.write_text(
        json.dumps(
            {
                "schema_version": "rosclaw.robot_pack.trust.v1",
                "keys": {
                    "example-xuanchuang-pack-v1": {
                        "algorithm": "ed25519",
                        "status": "trusted",
                        "public_key_base64": base64.b64encode(pub).decode("ascii"),
                        "scopes": ["example/xuanchuang-inspection@0.1.0"],
                    }
                },
            }
        )
    )
    monkeypatch.setattr(verifier, "default_trust_store_path", lambda: trust)
    monkeypatch.delenv("ROSCLAW_XUANCHUANG_PLATFORM_URL", raising=False)
    monkeypatch.delenv("ROSCLAW_XUANCHUANG_ROUTES", raising=False)
    InstalledRegistry(home=home).add(
        InstalledRecord(
            server_name="inspection-adapter",
            manifest_id="inspection-adapter",
            name="inspection-adapter",
            version="1",
            installed_at="2026-10-11T00:00:00Z",
            artifact_type="git",
            server_dir=str(adapter_src),
            extra={
                "repo_commit": revision,
                "requested_revision": revision,
                "source_url": "https://example.invalid/inspection-adapter",
            },
        )
    )
    return pack


def _installed_home(tmp_path):
    home = tmp_path / "xc-home"
    return home, RobotPackStore(home).install(tmp_path / "pack")


def test_signed_xuanchuang_pack_verifies(signed_example) -> None:
    result = verify_robot_pack(signed_example)
    assert result.ok, result.errors
    assert result.signature_status == "valid"
    assert result.trusted is True


def test_xuanchuang_pack_shadow_navigation_through_daemon(tmp_path) -> None:
    home, record = _installed_home(tmp_path)
    instance, _path = configure_robot_instance(
        "xuanchuang",
        home=home,
        instance_id="xc-r01",
        serial="ROBOT-001",
        model="Xuanchuang Inspection",
        stable_uri="ros1://robot.invalid/xuanchuang-robot-001",
        allow_offline=True,
        switch_active=True,
    )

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
    status = load_daemon_robot_pack(runtime, robot_id=instance.instance_id, home=home)
    assert status is not None
    registered = set(status["registered_executors"])
    assert "xuanchuang.navigate_preset_point:SHADOW" in registered
    assert "xuanchuang.navigate_preset_point:REAL" in registered
    assert "xuanchuang.emergency_stop:REAL" in registered
    assert "xuanchuang.get_status:REAL" in registered

    action = ActionEnvelope(
        action_id="action-xc-shadow-nav",
        actor_id="test-agent",
        agent_framework="pytest",
        session_id="session-xc",
        body_id=instance.instance_id,
        body_snapshot_hash=instance.body_snapshot_hash,
        capability_id="xuanchuang.navigate_preset_point",
        arguments={
            "schema_version": "xuanchuang.navigation.v1",
            "point_id": "DEMO-14",
            "goal_tolerance": {"xy_m": 0.5},
            "expected_effect": {"kind": "navigate_preset_point", "stop_required": True},
        },
        execution_mode=ExecutionMode.SHADOW,
        authorization=AuthorizationContext(),
        verification_policy=VerificationPolicy(
            required_evidence=EvidenceLevel.SYNTHETIC, timeout_sec=10.0
        ),
    )
    peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
    permits = PermitAuthority()
    permits.register(
        ExecutionPermit(
            permit_id="permit-xc-shadow",
            principal_id="operator",
            peer_uid=peer.uid,
            body_id=instance.instance_id,
            body_snapshot_hash=instance.body_snapshot_hash,
            capabilities=("xuanchuang.navigate_preset_point",),
            action_intent_hash=action_intent_hash(action),
            expires_at=datetime.now(UTC) + timedelta(minutes=1),
        )
    )
    service = DaemonControlPlane(runtime=runtime, permits=permits)
    service.start()
    try:
        service.arm_runtime("Xuanchuang SHADOW integration test", peer)
        service.request_action(action, peer)
        deadline = time.monotonic() + 3.0
        while True:
            action_status = service.get_action_status(action.action_id, peer)
            if action_status["state"] == "FINISHED":
                break
            if time.monotonic() >= deadline:
                raise AssertionError("daemon did not finish the SHADOW navigation action")
            time.sleep(0.01)
    finally:
        service.close()

    receipt = action_status["receipt"]
    assert receipt["final_state"] == "COMPLETED", receipt.get("errors")
    assert receipt["dispatch_result"]["hardware_dispatched"] is False
    assert receipt["evidence_domain"] == "SHADOW"


def test_xuanchuang_real_navigation_without_permit_is_blocked(tmp_path) -> None:
    """REAL 动作无 Permit → AUTHORIZATION_REQUIRED，且绝不触网（无 platform 调用）。"""
    home, _record = _installed_home(tmp_path)
    instance, _path = configure_robot_instance(
        "xuanchuang",
        home=home,
        instance_id="xc-r02",
        serial="ROBOT-001",
        model="Xuanchuang Inspection",
        stable_uri="ros1://robot.invalid/xuanchuang-robot-001",
        allow_offline=True,
    )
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
    assert load_daemon_robot_pack(runtime, robot_id=instance.instance_id, home=home)
    peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
    service = DaemonControlPlane(runtime=runtime, permits=PermitAuthority())
    service.start()
    try:
        service.arm_runtime("REAL-without-permit must be blocked", peer)
        action = ActionEnvelope(
            action_id="action-xc-real-no-permit",
            actor_id="test-agent",
            agent_framework="pytest",
            session_id="session-xc",
            body_id=instance.instance_id,
            body_snapshot_hash=instance.body_snapshot_hash,
            capability_id="xuanchuang.navigate_preset_point",
            arguments={
                "schema_version": "xuanchuang.navigation.v1",
                "point_id": "DEMO-14",
                "goal_tolerance": {"xy_m": 0.5},
                "expected_effect": {"kind": "navigate_preset_point", "stop_required": True},
            },
            execution_mode=ExecutionMode.REAL,
            authorization=AuthorizationContext(
                principal_id="forged",
                approved=True,
                approval_id="forged",
                scopes=["*"],
            ),
        )
        service.request_action(action, peer)
        deadline = time.monotonic() + 3.0
        while True:
            action_status = service.get_action_status(action.action_id, peer)
            if action_status["state"] == "FINISHED":
                break
            if time.monotonic() >= deadline:
                raise AssertionError("daemon did not finish the forged REAL action")
            time.sleep(0.01)
    finally:
        service.close()
    receipt = action_status["receipt"]
    assert receipt["final_state"] == "BLOCKED"
    assert receipt["errors"][0]["code"] == "AUTHORIZATION_REQUIRED"
