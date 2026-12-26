"""One daemon-owned RGB-D capture, including the hardware MCP process boundary."""

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from rosclaw.adapter_registry import InstalledRegistry
from rosclaw.robot_pack import instance as binding
from rosclaw.robot_pack.runtime_loader import RealSenseCaptureExecutor
from rosclaw.robot_pack.verification import verify_installed_robot_pack
from rosclaw.skill.builtins.realsense_capture_rgbd import runner

from .test_runtime_loader import _action, _instance
from .test_verification import _discovery, _receipt, _tools

SERVER = """
import json, os, sys
from pathlib import Path
from PIL import Image
root = Path(__file__).parent
fault = (root / "fault").read_text()
started = False
for line in sys.stdin:
    req = json.loads(line)
    if "id" not in req:
        continue
    method = req["method"]
    name = req["params"]["name"] if method == "tools/call" else method
    with (root / "calls").open("a") as log:
        print(name, os.getpid(), file=log)
    if name == "initialize":
        result = {"protocolVersion": "2024-11-05"}
    elif name == "tools/list":
        tools = ["list_devices", "start_pipeline", "capture_aligned_rgbd", "stop_pipeline"]
        if fault == "missing_stop":
            tools.remove("stop_pipeline")
        if fault == "color_only":
            tools[2] = "capture_color_image"
        result = {"tools": [{"name": x} for x in tools]}
    else:
        args = req["params"]["arguments"]
        serial = "DAEMON123"
        if name != "list_devices":
            assert args["serial"] == serial
        if name == "list_devices":
            match = dict(name="Intel RealSense D405", serial=serial, firmware_version="5.16.0.1",
                         product_line="D400")
            if fault == "same_serial_wrong_model":
                match["name"] = "Intel RealSense D435I"
            devices = [dict(match, serial="OTHER")]
            if fault != "absent":
                devices.append(match)
            if fault == "duplicate":
                devices.append(match)
            data = dict(devices=devices, count=len(devices))
        elif name == "start_pipeline":
            assert args.get("reset_before_start", False) is False
            started = True
            data = dict(serial="OTHER" if fault=="start_serial" else serial,
                        streams=["depth", "color"], resolution="640x480", fps=30,
                        depth_scale=0.001, reset_before_start=False, reset_done=False)
            if fault == "start_error":
                data = {"error": "busy"}
            if fault == "start_list":
                data = []
            if fault == "reset":
                data["reset_done"] = True
        elif name == "capture_aligned_rgbd":
            assert started
            color = Path(args["color_path"])
            depth = Path(args["depth_path"])
            if fault != "empty":
                Image.new("RGB", (640, 480), "red").save(color)
                Image.new("I;16", (640, 480), 123).save(depth)
                if fault=="uncompressed":
                    Image.new("RGB", (640,480), "red").save(color,compress_level=0)
                    Image.new("I;16", (640,480), 123).save(depth,compress_level=0)
            data = dict(width=640, height=480, aligned=True, color_path=str(color),
                        depth_path=str(depth), depth_scale=0.001, usb_mode="USB3")
            if fault == "foreign":
                data["color_path"] = str(root / "foreign")
            if fault == "scale":
                data["depth_scale"] = 0.1
            if fault == "failed":
                data["status"] = "failed"
            if fault == "mismatch":
                data["serial"] = "other"
            if fault == "not_aligned":
                data["aligned"] = False
            if fault == "bad_frame":
                depth.write_bytes(b"PNG")
        elif name == "stop_pipeline":
            data = dict(serial=serial, stopped=fault != "stop_failed")
        elif name == "capture_color_image":
            data = {}
        else:
            raise RuntimeError(name)
        raw = json.dumps(data)
        if fault == "duplicate_key" and name == "capture_aligned_rgbd":
            raw = raw.replace('"aligned": true', '"aligned": false, "aligned": true')
        result = dict(content=[dict(type="text", text=raw)], structuredContent=dict(result=raw))
        if fault == "contradiction" and name == "capture_aligned_rgbd":
            result["structuredContent"]["result"] = '{"success": false}'
    print(json.dumps({"jsonrpc":"2.0", "id":req["id"], "result":result}), flush=True)
"""


@pytest.fixture
def stdio_camera(installed_pack, monkeypatch):
    home = installed_pack[0]
    instance = _instance(home)
    registry = InstalledRegistry(home)
    server = instance.adapter.server_name
    record = registry.get(server)
    script = home / "fixture.py"
    script.write_text(SERVER)
    (home / "foreign").write_text("unrelated")
    (home / "fault").write_text("")
    config = home / "mcp" / "runtime" / f"{server}.yaml"
    config.parent.mkdir()
    config.write_text(
        json.dumps(
            {
                "server_name": server,
                "id": record.manifest_id,
                "name": record.name,
                "version": record.version,
                "transport": {"type": "stdio", "command": sys.executable, "args": [str(script)]},
            }
        )
    )
    local = replace(
        record,
        runtime_config_path=str(config),
        artifact_type="python",
        extra={**record.extra, "runtime_sha256": hashlib.sha256(config.read_bytes()).hexdigest()},
    )
    registry.add(local)
    monkeypatch.setattr(
        binding,
        "_adapter_source_matches_lock",
        lambda item, source, revision, root: (
            item == local and root == home and revision == local.extra["repo_commit"]
        ),
    )
    return home, instance


def calls(home):
    path = home / "calls"
    return [line.split()[0] for line in path.read_text().splitlines()] if path.exists() else []


def test_one_session_one_capture_and_stop(stdio_camera):
    home, instance = stdio_camera
    result = RealSenseCaptureExecutor(instance, home=home)(_action(instance))
    assert result.final_state.value == "COMPLETED", result.errors
    assert calls(home) == [
        "initialize",
        "tools/list",
        "list_devices",
        "start_pipeline",
        "capture_aligned_rgbd",
        "stop_pipeline",
    ]
    assert len({line.split()[1] for line in (home / "calls").read_text().splitlines()}) == 1
    observation = result.observations[0]
    assert observation["device_identity"]["firmware"] == "5.16.0.1"
    assert observation["metrics"]["depth_scale"] == 0.001
    assert observation["metrics"]["usb_mode"] == "USB3"
    assert observation["metrics"]["degraded"] is False
    assert observation["metrics"]["timestamp_source"] == "host_capture_completed"
    assert not (Path(result.artifact_directory) / "capture_result.json").exists()


@pytest.mark.parametrize(
    "fault",
    [
        "absent",
        "duplicate",
        "same_serial_wrong_model",
        "start_error",
        "start_serial",
        "start_list",
        "reset",
        "empty",
        "foreign",
        "scale",
        "failed",
        "duplicate_key",
        "mismatch",
        "not_aligned",
        "bad_frame",
        "stop_failed",
        "contradiction",
        "missing_stop",
        "color_only",
        "changed_source",
    ],
)
def test_no_other_device_or_success_on_protocol_fault(stdio_camera, fault):
    home, instance = stdio_camera
    (home / "fault").write_text(fault)
    if fault == "changed_source":
        registry = InstalledRegistry(home)
        rec = registry.get(instance.adapter.server_name)
        registry.add(replace(rec, extra={**rec.extra, "repo_commit": "0" * 40}))
    result = RealSenseCaptureExecutor(instance, home=home)(_action(instance))
    actions = calls(home)
    assert not list((home / "artifacts").rglob("foreign"))
    assert result.final_state.value == "FAILED" and not result.observations, actions
    if fault == "changed_source":
        assert actions == []
    if fault in {"absent", "duplicate", "same_serial_wrong_model", "missing_stop", "color_only"}:
        assert "start_pipeline" not in actions
    if fault.startswith("start_") or fault == "reset":
        assert "capture_aligned_rgbd" not in actions
    assert actions.count("start_pipeline") == actions.count("stop_pipeline") <= 1


@pytest.mark.parametrize(
    "fields",
    [
        {"body_id": "absent"},
        {"serial": "other"},
        {},
        {"server_name": "librealsense-mcp"},
        {"camera_name": "d435i"},
    ],
)
def test_builtin_never_launches_even_on_valid_workspace(stdio_camera, fields):
    home, instance = stdio_camera
    result = runner.run(
        dict(
            {
                "workspace": str(home),
                "body_id": instance.instance_id,
                "output_dir": str(home / "out"),
            },
            **fields,
        )
    )
    assert calls(home) == []
    assert not (home / "out").exists()
    assert result["status"] == "blocked"
    assert result["capability_id"] == "camera.capture_rgbd"


@pytest.mark.parametrize("missing", ["stop_pipeline", "capture_aligned_rgbd"])
def test_unusable_capture_contract_cannot_qualify(installed_pack, missing):
    home = installed_pack[0]
    instance = _instance(home)
    report = verify_installed_robot_pack(
        instance.instance_id,
        home=home,
        stage="read-only",
        receipt_path=_receipt(home, instance),
        discovery_report=_discovery(instance.device.serial),
        adapter_probe=lambda *a: (
            [t for t in _tools(*a) if t["name"] != missing] + [{"name": "capture_frames"}]
        ),
    )
    assert not report.passed
    check = next(c for c in report.checks if c.id == "read-only.mcp-adapter-tool-contract")
    assert check.status == "fail" and missing in check.message


def test_recheck_by_owner_over_socket_never_restarts_device(stdio_camera, monkeypatch, capfd):
    import asyncio
    import os
    import threading
    import time
    from datetime import UTC, datetime, timedelta

    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    import rosclaw
    from rosclaw import entrypoint
    from rosclaw.core.runtime import Runtime, RuntimeConfig
    from rosclaw.daemon.client import DaemonClient, DaemonRequestError
    from rosclaw.daemon.ledger import DaemonLedger
    from rosclaw.daemon.permits import ExecutionPermit, PermitAuthority, action_intent_hash
    from rosclaw.daemon.protocol import PeerCredentials
    from rosclaw.daemon.server import RosclawDaemon
    from rosclaw.daemon.service import ControlPlaneError, DaemonControlPlane
    from rosclaw.kernel import EvidenceLevel, VerificationPolicy
    from rosclaw.robot_pack import verification
    from rosclaw.robot_pack.runtime_loader import load_daemon_robot_pack

    home, instance = stdio_camera
    socket = home / "run" / "rosclawd.sock"
    (home / "fault").write_text("uncompressed")
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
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
    load_daemon_robot_pack(runtime, robot_id=instance.instance_id, home=home)
    peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
    action = _action(instance, approved=False, output_dir="field run/first")
    action.verification_policy = VerificationPolicy(
        required_evidence=EvidenceLevel.PHYSICALLY_OBSERVED
    )
    action_id = action.action_id
    body_id = instance.instance_id
    params = {"action_id": action_id, "body_id": body_id, "workspace": str(home)}

    async def recheck_via_mcp(success):
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "rosclaw.entrypoint", "mcp", "serve"],
            env={
                **os.environ,
                "ROSCLAW_DAEMON_SOCKET": str(socket),
                "PYTHONPATH": str(Path(rosclaw.__file__).resolve().parents[1])
                + os.pathsep
                + os.getenv("PYTHONPATH", ""),
            },
        )
        async with (
            asyncio.timeout(20),
            stdio_client(server) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            original = await session.call_tool(
                "get_execution_receipt", {"run_reference": action_id}
            )
            assert not original.is_error
            receipt = json.loads(original.content[0].text)["data"]
            assert "rgbd_verification" not in receipt
            result = await session.call_tool(
                "get_execution_receipt", {"run_reference": action_id, "verify_rgbd": True}
            )
            payload = json.loads(result.content[0].text)
            assert payload["ok"] is success and result.is_error is not success
            if not success:
                assert payload["error"]["code"] == "RGBD_EVIDENCE_INVALID"
                return
            assert payload["data"]["receipt"] == receipt["receipt"]
            check = payload["data"]["rgbd_verification"]
            assert check["verified"] is True
            assert "daemon_peer" not in check
            assert (
                check["artifact_hashes"] == receipt["receipt"]["observations"][0]["artifact_hashes"]
            )

    with DaemonLedger(
        home / "private" / "ledger.db", key_path=home / "private" / "ledger.key"
    ) as ledger:
        permits = PermitAuthority(ledger=ledger)
        permits.register(
            ExecutionPermit(
                permit_id="approval",
                principal_id="operator",
                peer_uid=peer.uid,
                body_id=body_id,
                body_snapshot_hash=instance.body_snapshot_hash,
                capabilities=("camera.capture_rgbd",),
                action_intent_hash=action_intent_hash(action),
                expires_at=datetime.now(UTC) + timedelta(minutes=1),
            )
        )
        service = DaemonControlPlane(
            runtime=runtime, ledger=ledger, permits=permits, rgbd_export_uid=peer.uid
        )
        daemon = RosclawDaemon(service=service, socket_path=socket)
        client = DaemonClient(socket_path=socket)
        release = threading.Event()
        daemon.start()
        try:
            service.arm_runtime("Isolated camera simulator", peer)
            service.request_action(action, peer)
            deadline = time.monotonic() + 8
            while True:
                status = client.get_action_status(action_id)
                if status["state"] == "FINISHED":
                    break
                assert time.monotonic() < deadline
                time.sleep(0.02)
            assert status["receipt"]["final_state"] == "COMPLETED", status["receipt"]["errors"]
            frame = status["receipt"]["observations"][0]
            assert calls(home).count("capture_aligned_rgbd") == 1
            # Mirror publication may lag the ledger. It is not the source of truth.
            assert service._jobs[action_id].mirror_done.wait(3)
            directory = home / "artifacts/robot-packs/field run/first"
            mirrored = directory / "receipt.json"
            assert json.loads(mirrored.read_text()) == status["receipt"]
            mirrored.unlink()
            result = runner.run(params)
            assert result["status"] == "success" and result["action_id"] == action_id, result
            assert result["artifacts"] == frame["artifacts"] == result["frames"]
            assert result["artifact_hashes"] == frame["artifact_hashes"]
            assert result["metrics"]["timestamp_source"] == "host_capture_completed"
            capfd.readouterr()
            assert (
                entrypoint._dispatch(
                    [
                        "test",
                        "realsense",
                        "--workspace",
                        str(home),
                        "--body",
                        body_id,
                        "--action-id",
                        action_id,
                        "--json",
                    ]
                )
                == 0
            )
            assert json.loads(capfd.readouterr().out)["artifact_hashes"] == frame["artifact_hashes"]

            def recheck_skill(success):
                rc = entrypoint._dispatch(
                    ["skill", "invoke", "realsense_capture_rgbd", json.dumps(params), "--json"]
                )
                data = json.loads(capfd.readouterr().out)
                assert data["usable_for_real_execution"] is False
                if success:
                    assert rc == 0 and data["status"] == "success"
                    assert data["handler_result"]["artifact_hashes"] == frame["artifact_hashes"]
                else:
                    assert rc == 1 and data["reason"] == "RGBD_EVIDENCE_INVALID"
                assert calls(home).count("capture_aligned_rgbd") == 1

            recheck_skill(True)
            report, pair = client.read_rgbd(action_id, body_id)
            assert report["artifact_hashes"] == frame["artifact_hashes"]
            assert all(len(v) > 524288 for v in pair.values())
            assert pair == {
                name: (directory / f"{name}.png").read_bytes() for name in ("color", "depth")
            }
            from rosclaw.practice.writers.mcap_writer import McapWriter

            if McapWriter.is_available():
                from mcap.reader import make_reader

                from rosclaw.practice.schemas import decode_rgbd_planes

                archive = home / "archive"
                capfd.readouterr()
                assert (
                    entrypoint._dispatch(
                        [
                            "practice",
                            "run",
                            "--robot",
                            body_id,
                            "--action-id",
                            action_id,
                            "--skill",
                            "realsense_capture_rgbd",
                            "--workspace",
                            str(home),
                            "--output-root",
                            str(archive),
                            "--json",
                        ]
                    )
                    == 0
                )
                result = json.loads(capfd.readouterr().out)
                assert result["receipt_sha256"] == report["receipt_sha256"]
                assert result["evidence_domain"] == "UNKNOWN"
                with Path(result["mcap_path"]).open("rb") as stream:
                    (item,) = [
                        json.loads(m.data) for _, _, m in make_reader(stream).iter_messages()
                    ]
                assert item["quality"]["artifact_hashes"] == report["artifact_hashes"]
                assert decode_rgbd_planes(item["payload"]) == (
                    bytes((255, 0, 0)) * (640 * 480),
                    bytes((123, 0)) * (640 * 480),
                )
                assert item["payload"]["depth_unit_m"] == 0.001
                assert calls(home).count("capture_aligned_rgbd") == 1
            request = {
                "action_id": action_id,
                "body_id": body_id,
                "plane": "color",
                "offset": 0,
                "receipt_sha256": report["receipt_sha256"],
            }
            for invalid in (
                {"path": str(mirrored)},
                {"offset": True},
                {"offset": -1},
                {"plane": "../../outside"},
                {"offset": 1},
            ):
                with pytest.raises(DaemonRequestError) as bad:
                    client.call("action.read_rgbd", request | invalid)
                assert bad.value.code == "INVALID_ARGUMENT"
            for mismatch in ({"receipt_sha256": "0" * 64}, {"body_id": "other"}):
                with pytest.raises(DaemonRequestError) as bad:
                    client.call("action.read_rgbd", request | mismatch)
                assert bad.value.code == "RGBD_NOT_BOUND"
            with pytest.raises(ControlPlaneError) as bad_peer:
                service.read_rgbd(
                    peer=PeerCredentials(uid=peer.uid + 1, gid=peer.gid, pid=peer.pid), **request
                )
            assert bad_peer.value.code == "RGBD_EXPORT_DENIED"
            with monkeypatch.context() as changed:
                changed.setattr(service, "_binding_current", lambda: False)
                with pytest.raises(DaemonRequestError) as rejected:
                    client.call("action.read_rgbd", request)
                assert rejected.value.code == "RGBD_NOT_BOUND"
            with monkeypatch.context() as changed:
                changed.setattr(service, "_check_binding", None)
                with pytest.raises(DaemonRequestError) as rejected:
                    client.call("action.read_rgbd", request)
                assert rejected.value.code == "RGBD_NOT_BOUND"
            with monkeypatch.context() as unsafe:
                original = runtime.verify_rgbd_receipt

                def wrong_pair(receipt, *, planes):
                    report = original(receipt, planes=planes)
                    planes["color"] = b"unverified"
                    return report

                unsafe.setattr(runtime, "verify_rgbd_receipt", wrong_pair)
                with pytest.raises(DaemonRequestError) as rejected:
                    client.call("action.read_rgbd", request)
                assert rejected.value.code == "RGBD_EVIDENCE_INVALID"
            with monkeypatch.context() as state:
                state.setattr(
                    service._jobs[action_id],
                    "peer",
                    PeerCredentials(uid=peer.uid + 1, gid=peer.gid, pid=peer.pid),
                )
                with pytest.raises(DaemonRequestError) as bad:
                    client.call("action.read_rgbd", request)
                assert bad.value.code == "ACTION_OWNERSHIP_MISMATCH"
            asyncio.run(recheck_via_mcp(True))
            for invalid in [
                {"body_id": "wrong"},
                {"serial": "other"},
                {"server_name": "unrelated"},
                {"output_dir": "/tmp"},
                {"action_id": "other"},
            ]:
                assert runner.run({**params, **invalid})["status"] != "success"
            with pytest.raises(DaemonRequestError, match="action_id"):
                client.call(
                    "action.verify_rgbd",
                    {"action_id": action_id, "body_id": body_id, "path": str(mirrored)},
                )
            with pytest.raises(ControlPlaneError) as err:
                service.verify_rgbd(
                    action_id,
                    body_id,
                    PeerCredentials(uid=peer.uid + 1, gid=peer.gid, pid=peer.pid),
                )
            assert err.value.code == "ACTION_OWNERSHIP_MISMATCH"

            entered = threading.Event()
            verify = verification.verify_rgbd

            def wait(*a, **kw):
                entered.set()
                assert release.wait(5)
                return verify(*a, **kw)

            monkeypatch.setattr(verification, "verify_rgbd", wait)
            reports = []
            thread = threading.Thread(target=lambda: reports.append(runner.run(params)))
            thread.start()
            assert entered.wait(2)
            assert client.get_action_status(action_id)["state"] == "FINISHED"
            assert runner.run(params)["reason"] == "EVIDENCE_BUSY"
            with pytest.raises(DaemonRequestError) as busy:
                client.call("action.read_rgbd", request)
            assert busy.value.code == "EVIDENCE_BUSY"
            release.set()
            thread.join(5)
            assert reports[0]["status"] == "success"

            (directory / "depth.png").write_bytes(b"corrupt")
            assert runner.run(params)["reason"] == "RGBD_EVIDENCE_INVALID"
            recheck_skill(False)
            with pytest.raises(DaemonRequestError) as bad:
                client.call("action.read_rgbd", request)
            assert bad.value.code == "RGBD_EVIDENCE_INVALID"
            asyncio.run(recheck_via_mcp(False))
            assert client.get_execution_receipt(action_id)["receipt"] == status["receipt"]
            assert calls(home).count("capture_aligned_rgbd") == 1
            assert calls(home).count("initialize") == 1
        finally:
            release.set()
            daemon.stop()


@pytest.mark.parametrize(
    "contradiction",
    [
        {"mode": "SHADOW"},
        {"evidence_domain": "FIXTURE"},
        {"simulation_result": {"ok": True}},
        {"errors": [{"code": "FAILED"}]},
        {"valid_for_promotion": True},
        {"dispatch_result": {"accepted": True, "server_name": "different"}},
        {"dispatch_result": {"accepted": True, "tool": "capture_color_image"}},
        {"dispatch_result": {"accepted": True, "adapter": "unrelated"}},
        {"safety_stop": {"requested": True}},
        {"action_id": " "},
        {"trace_id": "  "},
        {"driver_ack": {"acknowledged": True, "captured_at": "2020-01-01T00:00:00Z"}},
    ],
)
def test_contradictory_receipt_cannot_qualify(installed_pack, contradiction):
    from rosclaw.robot_pack.verification import _validate_receipt

    home = installed_pack[0]
    instance = _instance(home)
    path = _receipt(home, instance)
    receipt = json.loads(path.read_text())
    receipt.update(contradiction)
    receipt["resource_lease"]["action_id"] = receipt["action_id"]
    path.write_text(json.dumps(receipt))
    assert not _validate_receipt(path, instance, home)[0]


def test_no_fake_risk_assessment():
    from rosclaw.runtime.handlers.camera import _handle_scene_risk_scan

    result = _handle_scene_risk_scan({})
    assert result["status"] == "blocked"
    assert "risk_score" not in result and "physical_risks" not in result
