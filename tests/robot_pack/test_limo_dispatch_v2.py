import json
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

from rosclaw.daemon.cli import build_daemon_runtime
from rosclaw.daemon.client import DaemonClient
from rosclaw.daemon.ledger import DaemonLedger, LedgerIntegrityError
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.robot_pack.limo_dispatch import LimoDispatchChannel
from tests.robot_pack.test_limo_observation import create_adapter, install_fixture
from tests.robot_pack.test_runtime_loader import (
    _limo_interrupted_payload,
    _limo_navigation_action,
    _limo_navigation_worker_payload,
    _limo_stop_evidence,
)


def prepare(**updates):
    return (
        json.dumps(
            {
                "protocol": "rosclaw.limo.dispatch.v2",
                "type": "prepare",
                "action_id": "action-1",
                "ros_goal_id": "goal-1",
                "daemon_generation": "daemon-1",
            }
            | updates
        ).encode()
        + b"\n"
    )


def test_commit_is_bound_to_recorded_goal_and_sent_once():
    grants = []

    def grant(send, goal_id):
        grants.append(goal_id)
        return send(time.monotonic() + 0.5)

    parent, child = socket.socketpair()
    with parent, child:
        state = LimoDispatchChannel(parent, "action-1", "daemon-1")
        frame = prepare()
        child.sendall(frame[:20])
        assert not state.poll(lambda: "goal-1", grant)
        assert not grants
        child.sendall(frame[20:])
        assert state.poll(lambda: "goal-1", grant)
        assert state.commit_possible and grants == ["goal-1"]
        response = json.loads(child.recv(4096))
        assert response["type"] == "commit" and response["expires_monotonic"] > time.monotonic()
        assert response["ros_goal_id"] == "goal-1"
        assert not state.poll(lambda: "goal-1", grant)
        assert grants == ["goal-1"]


@pytest.mark.parametrize(
    "data",
    [
        prepare(action_id="other"),
        prepare(daemon_generation="old"),
        prepare(ros_goal_id="wrong"),
        prepare() + prepare(),
        prepare().replace(b'{"protocol"', b'{"type":"prepare","protocol"'),
        b"x" * 4097,
    ],
)
def test_invalid_identity_never_calls_grant(data):
    parent, child = socket.socketpair()
    with parent, child:
        child.sendall(data)
        state = LimoDispatchChannel(parent, "action-1", "daemon-1")
        assert not state.poll(lambda: "goal-1", lambda *_: pytest.fail("invalid prepare won"))
        assert not state.commit_possible and child.recv(4096) == b""


def test_cancel_and_failed_durable_admission_produce_only_reject():
    parent, child = socket.socketpair()
    with parent, child:
        child.sendall(prepare())
        state = LimoDispatchChannel(parent, "action-1", "daemon-1")
        assert not state.poll(lambda: "goal-1", lambda *_: False)
        assert not state.commit_possible
        response = json.loads(child.recv(4096))
        assert response["type"] == "reject" and "expires_monotonic" not in response


@pytest.mark.parametrize(
    "interference",
    [
        "unqualified",
        "none",
        "cancel",
        "blocked",
        "locked",
        "fault_during_admission",
        "revoke",
        "estop",
        "disarm",
        "ledger",
        "commit_ack_lost",
        "after_commit",
        "wrong_stop",
        "changed",
        "wrong_receipt",
        "wrong_position",
        "contradictory_stop",
        "duplicate_ack",
        "invalid_ok",
        "crash_after_output",
        "missing_tf",
        "stale_scan",
        "foreign_action",
        "foreign_code",
        "foreign_sensor",
        "foreign_phase",
        "after_grant",
        "missing",
    ],
)
def test_signed_navigation_publication(tmp_path, monkeypatch, interference):
    source, _ = create_adapter(tmp_path)
    published, release, ready = (tmp_path / name for name in ("published", "release", "ready"))
    program = """import json, os, signal, socket, sys, time
from pathlib import Path
cancelled=[]
signal.signal(signal.SIGTERM, lambda *_: cancelled.append(True))
request = json.load(sys.stdin)
action = request['action_id']
goal = 'fixture-goal-1'
record = Path(os.environ['ROSCLAW_LIMO_GOAL_RECORD'])
failure=dict(protocol='rosclaw.limo.worker.v1',ok=False,accepted=False,
    action_id='foreign' if {case!r}=='foreign_action' else action,
    operation='NAVIGATE_TO_POSE',ros_goal_id=None,
    dispatch_phase='ACTIVE' if {case!r}=='foreign_phase' else 'PRE_DISPATCH',
    sensor={sensor!r},error_code={fault!r},error='test-local-private-diagnostic')
if {case!r} in ('stale_scan','missing_tf','foreign_action','foreign_code','foreign_sensor','foreign_phase'):
    Path({ready!r}).touch()
    while not Path({release!r}).exists(): time.sleep(.01)
    print(json.dumps(failure))
    sys.exit(1)
record.write_text(json.dumps(dict(action_id=action, ros_goal_id=goal)))
Path({ready!r}).touch()
while not Path({release!r}).exists(): time.sleep(.01)
with socket.socket(fileno=int(os.environ['ROSCLAW_LIMO_DISPATCH_FD'])) as channel:
    channel.sendall(json.dumps(dict(protocol='rosclaw.limo.dispatch.v2', type='prepare', action_id=action,
        ros_goal_id=goal, daemon_generation=os.environ['ROSCLAW_LIMO_DISPATCH_GENERATION'])).encode()+b'\\n')
    reply = json.loads(channel.makefile('rb').readline())
if reply['type'] != 'commit' or time.monotonic() >= reply['expires_monotonic']:
    sys.exit(1)
Path({published!r}).write_text(goal)
if {case!r}=='after_grant':
    print(json.dumps(failure))
    sys.exit(1)
if {lost!r}: sys.exit(1)
if {after!r}:
    end=time.monotonic()+4
    while not cancelled and time.monotonic()<end: time.sleep(.01)
    assert cancelled
    stopped = {stop!r}
    stopped['action_id']=action
    stopped['stop_evidence']['ros_goal_id']='wrong' if {wrong!r} else goal
    print(json.dumps(stopped))
    sys.exit(1)
if {missing!r}: record.unlink()
if {changed!r}:
    goal = 'different'
    record.write_text(json.dumps(dict(action_id=action, ros_goal_id=goal)))
result = {payload!r}
result.update(action_id=action, ros_goal_id=goal)
if {wrong_position!r}:
    result['observed_final_pose']['x'] = -0.39
if {invalid!r}:
    result['stop_evidence'] = dict(ros_goal_id=goal, ros_goal_terminal_state=2)
    if {invalid_ok!r}: result['ok'] = 1
reply = json.dumps(result)
print('{{"ok":false,'+reply[1:] if {duplicate!r} else reply)
if {crash!r}: sys.exit(2)
""".format(
        payload=dict(
            _limo_navigation_worker_payload(SimpleNamespace(action_id="fixture")),
            dispatched_ros_time_sec=11.0,
            stopped_odometry=_limo_stop_evidence()["stopped_odometry"],
            final_transform_observation={
                "clock_domain": "ros",
                "source_time_sec": 12.0,
                "checked_time_sec": 12.1,
                "age_sec": 0.1,
            },
        ),
        ready=str(ready),
        release=str(release),
        published=str(published),
        lost=interference == "commit_ack_lost",
        after=interference in {"after_commit", "wrong_stop"},
        wrong=interference == "wrong_stop",
        wrong_position=interference == "wrong_position",
        case=interference,
        sensor={
            "missing_tf": "map_transform",
            "foreign_sensor": "test-local-private-diagnostic",
        }.get(interference, "scan"),
        fault={
            "missing_tf": "CAPABILITY_READINESS_UNAVAILABLE",
            "foreign_code": "PERMIT_REVOKED",
        }.get(interference, "PREFLIGHT_EVIDENCE_STALE"),
        invalid=interference in {"contradictory_stop", "invalid_ok"},
        invalid_ok=interference == "invalid_ok",
        duplicate=interference == "duplicate_ack",
        crash=interference == "crash_after_output",
        stop=_limo_interrupted_payload(SimpleNamespace(action_id="fixture"), _limo_stop_evidence()),
        missing=interference == "missing",
        changed=interference == "changed",
    )
    (source / "worker").mkdir(exist_ok=True)
    (source / "worker" / "limo_navigation_worker.py").write_text(program)

    (source / "worker/limo_controller_lease.py").write_text("# synthetic controller")
    git = ["git", "-C", str(source)]
    subprocess.run([*git, "add", "worker"], check=True)
    subprocess.run(
        [
            *git,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.org",
            "commit",
            "-qm",
            "Synthetic goal worker",
        ],
        check=True,
    )
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    # This suite and pose collection run concurrently with separate devices.
    instance = install_fixture(
        (source, revision),
        tmp_path,
        monkeypatch,
        protocol="limo.move_base.cancel.v2",
        bound_endpoint="navigation.invalid",
        serial=uuid.uuid4().hex,
    )
    monkeypatch.setenv("ROS_MASTER_URI", "http://navigation.invalid:11311")
    if interference != "unqualified":
        monkeypatch.setattr(
            "rosclaw.robot_pack.runtime_loader._QUALIFIED_LIMO_DISPATCH_REVISIONS",
            frozenset({revision}),
        )
    runtime = build_daemon_runtime(instance.instance_id)
    action = _limo_navigation_action(instance)
    driver = runtime.get_driver(action.capability_id)
    if interference == "unqualified":
        try:
            assert driver is None
            assert (
                "limo.navigate_to_pose:REAL"
                not in runtime.robot_pack_status["registered_executors"]
            )
            assert runtime.robot_pack_capabilities[action.capability_id]["supported_modes"] == [
                "SHADOW"
            ]
        finally:
            runtime.stop()
        return
    driver.python_executable = sys.executable
    if interference == "wrong_receipt":
        submit = runtime.submit_action

        def wrong_goal(*args, **kwargs):
            receipt = submit(*args, **kwargs).to_dict()
            assert receipt["dispatch_result"]["ros_goal_id"] == "fixture-goal-1"
            receipt["dispatch_result"]["ros_goal_id"] = "other-goal"
            return receipt

        monkeypatch.setattr(runtime, "submit_action", wrong_goal)
    recovered = []
    monkeypatch.setattr(
        driver,
        "_recover_recorded_goal",
        lambda action_id, goal, _: recovered.append((action_id, goal)) or {},
    )
    path = tmp_path / "ledger"
    with DaemonLedger(path) as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        daemon = RosclawDaemon(service=service, socket_path=tmp_path / "d.sock")
        inside, finish = threading.Event(), threading.Event()
        try:
            daemon.start()
            client = DaemonClient(socket_path=tmp_path / "d.sock", timeout_sec=2)
            generation = client.arm_runtime("synthetic navigation")["daemon_instance_id"]
            client.create_session(
                session_id=action.session_id,
                actor_id=action.actor_id,
                agent_framework=action.agent_framework,
                body_scope=[action.body_id],
                capability_scope=[action.capability_id],
            )
            authorized = client.issue_execution_permit(
                action,
                principal_id="operator",
                target_peer_uid=os.geteuid(),
                reason="synthetic navigation",
            )["authorized_action"]
            ref = client.request_action(authorized)["action_ref"]
            for _ in range(150):
                if ready.exists():
                    break
                time.sleep(0.01)
            assert ready.exists(), client.get_action_status(action.action_id)
            if interference == "cancel":
                assert client.cancel_action(action.action_id, expected_action_ref=ref)["cancel_requested"]
            if interference == "estop":
                client.emergency_stop("synthetic emergency")
            if interference == "disarm":
                client.disarm_runtime("synthetic disarm")
            if interference == "revoke":
                service.permits.revoke_all(reason="fixture")
            if interference in {"ledger", "blocked", "locked", "fault_during_admission"}:
                method = "_append_locked" if interference == "locked" else "append"
                append = getattr(ledger, method)

                def slow(event, **kwargs):
                    if event == "ACTION_PUBLISH_ADMISSION":
                        if interference == "ledger":
                            raise OSError("synthetic ledger failure")
                        inside.set()
                        finish.wait(4)
                    return append(event, **kwargs)

                monkeypatch.setattr(ledger, method, slow)
            release.touch()
            if interference == "fault_during_admission":
                from rosclaw.body.notes import MaintenanceLog
                from rosclaw.body.resolver import BodyResolver

                assert inside.wait(2)
                path_to_log = BodyResolver(
                    tmp_path / "home", instance.instance_id
                ).maintenance_log_path
                MaintenanceLog(path_to_log).write_fault_event(
                    instance.instance_id, "lidar", "critical", "synthetic fault", "x"
                )
                finish.set()
            if interference in {"after_commit", "wrong_stop"}:
                for _ in range(150):
                    if published.exists():
                        break
                    time.sleep(0.01)
                assert published.exists()
                ack = client.cancel_action(action.action_id, expected_action_ref=ref)
                assert ack["cancel_requested"] and not ack["physical_stop_observed"]
            if interference == "locked":
                assert inside.wait(2)
                with ThreadPoolExecutor(1) as pool:
                    cancel = pool.submit(client.cancel_action, action.action_id, expected_action_ref=ref)
                    try:
                        for _ in range(50):
                            if client.get_action_status(action.action_id)["cancel_requested"]:
                                break
                            time.sleep(0.01)
                        else:
                            pytest.fail("cancel did not reach executor with stalled ledger")
                        assert not cancel.done()
                    finally:
                        finish.set()
                    assert cancel.result()["cancel_requested"]
            if interference == "blocked":
                assert inside.wait(2)
                ack = client.cancel_action(action.action_id, expected_action_ref=ref)
                assert ack["cancel_requested"] and not ack["physical_stop_observed"]
                finish.set()
            status = client.wait_for_action(action.action_id, timeout_sec=6)
            if interference.startswith("foreign_") or interference in {"missing_tf", "stale_scan"}:
                assert not published.exists() and not recovered
                assert status["final_state"] == "FAILED"
                assert status["receipt"]["dispatch_result"] == {"accepted": False}
                assert status["error_code"] == {
                    "missing_tf": "CAPABILITY_READINESS_UNAVAILABLE",
                    "stale_scan": "PREFLIGHT_EVIDENCE_STALE",
                }.get(interference, "LIMO_PUBLICATION_NOT_ADMITTED")
                assert "test-local-private-diagnostic" not in json.dumps(status)
                if not interference.startswith("foreign_"):
                    sensor = "map_transform" if interference == "missing_tf" else "scan"
                    assert sensor in status["receipt"]["errors"][0]["message"]
            elif interference in {
                "cancel",
                "fault_during_admission",
                "blocked",
                "locked",
                "revoke",
                "ledger",
                "estop",
                "disarm",
            }:
                assert not published.exists() and not recovered
                if interference == "fault_during_admission":
                    assert status["receipt"]["dispatch_result"]["accepted"] is False
                    assert client.get_runtime_status()["hardware_actions_executed"] == 0
                    assert status["receipt"]["verification_result"]["publication_gate"] == {
                        "granted": False,
                        "code": "ROBOT_PACK_BINDING_CHANGED",
                    }
                if interference in {"cancel", "blocked", "locked"}:
                    assert status["final_state"] == "CANCELLED"
                    assert status["receipt"]["dispatch_result"]["accepted"] is False
                else:
                    assert status["final_state"] != "COMPLETED"
            else:
                assert published.read_text() == "fixture-goal-1"
                if interference == "none":
                    assert status["final_state"] == "COMPLETED", status["receipt"]["errors"]
                    assert client.request_action(authorized)["receipt"] == status["receipt"]
                    assert client.get_runtime_status()["hardware_actions_executed"] == 1
                    for worker in (
                        driver.worker_path,
                        driver.worker_path.parent / "limo_controller_lease.py",
                    ):
                        original = worker.read_bytes()
                        worker.write_bytes(original + b"\n# changed")
                        assert not driver._trusted_worker_path()
                        worker.write_bytes(original)
                elif interference == "wrong_position":
                    receipt = status["receipt"]
                    assert status["final_state"] == "FAILED"
                    assert receipt["dispatch_result"]["ros_goal_id"] == "fixture-goal-1"
                    assert receipt["verification_result"]["success"] is False
                    assert receipt["errors"][0]["code"] == "LIMO_NAVIGATION_VERIFICATION_FAILED"
                    assert client.get_runtime_status()["emergency_stop_latched"]
                    assert client.get_runtime_status()["recovery"]["real_action_ids"] == [
                        action.action_id
                    ]
                    assert client.request_action(authorized)["receipt"] == receipt
                elif interference == "wrong_receipt":
                    assert status["final_state"] == "FAILED"
                    assert status["error_code"] == "DAEMON_ACTION_FAILED"
                    assert client.get_runtime_status()["recovery"]["real_action_ids"] == [
                        action.action_id
                    ]
                    assert client.get_runtime_status()["emergency_stop_latched"]
                    assert client.request_action(authorized)["receipt"] == status["receipt"]
                elif interference == "after_commit":
                    assert status["final_state"] == "CANCELLED"
                    receipt = status["receipt"]
                    assert receipt["dispatch_result"] == {
                        "accepted": True,
                        "ros_goal_id": "fixture-goal-1",
                    }
                    assert not receipt["verification_result"]["physical_stop_observed"]
                    assert receipt["verification_result"]["stop_evidence"][
                        "ros_goal_cancel_confirmed"
                    ]
                    assert not recovered
                else:
                    assert status["final_state"] == "FAILED"
                    assert status["receipt"]["dispatch_result"]["accepted"] is None
                    assert recovered == [(action.action_id, "fixture-goal-1")]
                    assert client.get_runtime_status()["recovery"]["real_action_ids"] == [
                        action.action_id
                    ]
                    assert client.get_runtime_status()["emergency_stop_latched"]
                    assert client.request_action(authorized)["receipt"] == status["receipt"]
            if interference in {
                "none",
                "fault_during_admission",
                "blocked",
                "locked",
                "commit_ack_lost",
                "after_commit",
                "wrong_stop",
                "wrong_receipt",
                "wrong_position",
                "contradictory_stop",
                "duplicate_ack",
                "invalid_ok",
                "crash_after_output",
                "after_grant",
                "changed",
                "missing",
            }:
                assert status["publication_attempt"] == {
                    "ros_goal_id": "fixture-goal-1",
                    "daemon_generation": generation,
                    "capability_id": action.capability_id,
                }
            else:
                assert "publication_attempt" not in status
        finally:
            release.touch()
            finish.set()
            daemon.stop()
            service.close()
            runtime.stop()
    with DaemonLedger(path) as ledger:
        events = ledger.events(entity_kind="ACTION", entity_id=action.action_id)
        restored = DaemonControlPlane._decode_persisted_job(events)
        assert restored.publication_attempt == status.get("publication_attempt")
        assert restored.receipt == status["receipt"]
        if interference == "missing":
            _restart_after_unknown(tmp_path, instance, ledger, monkeypatch, status)
        if interference == "none":
            assert [event.event_type for event in events] == [
                "ACTION_SUBMITTED",
                "ACTION_STARTED",
                "ACTION_PUBLISH_ADMISSION",
                "ACTION_TERMINAL",
            ]
            attempt = events[2]
            for invalid in [
                [*events[:3], attempt],
                [events[0], attempt],
                [events[0], events[1], events[3], attempt],
                [*events[:2], replace(attempt, payload={**attempt.payload, "ros_goal_id": ""})],
                [
                    *events[:2],
                    replace(attempt, payload={**attempt.payload, "ros_goal_id": "wrong"}),
                    events[3],
                ],
                [
                    *events[:2],
                    replace(attempt, payload={**attempt.payload, "daemon_generation": "old"}),
                ],
            ]:
                with pytest.raises(LedgerIntegrityError):
                    DaemonControlPlane._decode_persisted_job(invalid)
            _restart_before_terminal(tmp_path, instance, events[:-1], monkeypatch)


def _restart_before_terminal(tmp_path, instance, events, monkeypatch):
    # Replay the authenticated prefix into a separate ledger to model power
    # loss between grant and receipt without editing a production ledger.
    with DaemonLedger(tmp_path / "interrupted") as ledger:
        for event in events:
            ledger.append(
                event.event_type,
                entity_id=event.entity_id,
                entity_kind=event.entity_kind,
                payload=event.payload,
            )
        runtime = build_daemon_runtime(instance.instance_id)
        driver = runtime.get_driver("limo.navigate_to_pose")
        action_id = events[0].entity_id
        driver._recovery_record.write_text(
            json.dumps({"action_id": action_id, "ros_goal_id": "wrong"})
        )
        recovered = []
        monkeypatch.setattr(
            driver,
            "_recover_recorded_goal",
            lambda action, goal, _: (
                recovered.append((action, goal)) or {"physical_stop_observed": False}
            ),
        )
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        daemon = RosclawDaemon(service=service, socket_path=tmp_path / "restart.sock")
        try:
            daemon.start()
            client = DaemonClient(socket_path=tmp_path / "restart.sock", timeout_sec=2)
            status = client.get_action_status(action_id)
            assert status["publication_attempt"] == events[-1].payload
            assert status["error_code"] == "DAEMON_RESTART_OUTCOME_UNKNOWN"
            assert recovered == [(action_id, "fixture-goal-1")]
            assert client.get_runtime_status()["recovery"]["required"]
            inventory = client.get_capability_inventory()["capabilities"]["limo.navigate_to_pose"]
            assert inventory["registered_modes"] == ["SHADOW"]
            assert client.get_runtime_status()["hardware_actions_executed"] == 0
        finally:
            daemon.stop()
            service.close()
            runtime.stop()


def _restart_after_unknown(tmp_path, instance, ledger, monkeypatch, status):
    runtime = build_daemon_runtime(instance.instance_id)
    driver = runtime.get_driver("limo.navigate_to_pose")
    recovered = []
    monkeypatch.setattr(
        driver,
        "_recover_recorded_goal",
        lambda action, goal, _: recovered.append((action, goal)) or {},
    )
    service = DaemonControlPlane(runtime=runtime, ledger=ledger)
    daemon = RosclawDaemon(service=service, socket_path=tmp_path / "after.sock")
    try:
        daemon.start()
        client = DaemonClient(socket_path=tmp_path / "after.sock", timeout_sec=2)
        action_id = status["action_id"]
        assert client.get_runtime_status()["recovery"]["real_action_ids"] == [action_id]
        assert client.get_runtime_status()["emergency_stop_latched"]
        assert client.get_action_status(action_id)["receipt"] == status["receipt"]
        assert recovered == [(action_id, "fixture-goal-1")]
        review_id = client.get_runtime_status()["recovery_review_id"]
        assert client.acknowledge_recovery("fixture review", review_id=review_id)[
            "emergency_stop_latched"
        ]
    finally:
        daemon.stop()
        service.close()
        runtime.stop()
