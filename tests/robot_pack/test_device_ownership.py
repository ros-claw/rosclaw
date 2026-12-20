"""A physical endpoint has one local daemon even across workspaces and UIDs."""

from __future__ import annotations

import uuid

import pytest

from rosclaw.daemon.cli import build_daemon_runtime
from rosclaw.robot_pack.instance import configure_robot_instance
from rosclaw.robot_pack.runtime_loader import RobotPackRuntimeError
from tests.robot_pack.test_runtime_loader import _load_signed_limo_fixture


@pytest.fixture
def configured(tmp_path, monkeypatch):
    from rosclaw.robot_pack.instance import load_robot_instance

    bootstrap, _ = _load_signed_limo_fixture(
        tmp_path, "limo", endpoint=uuid.uuid4().hex + ".invalid", serial=uuid.uuid4().hex
    )
    bootstrap.stop()
    home = tmp_path / "limo-home"
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
    monkeypatch.delenv("ROS_MASTER_URI", raising=False)
    instance, _ = load_robot_instance("limo", home=home)
    key = uuid.uuid4().hex[:12]

    def add(name, serial, uri):
        return configure_robot_instance(
            instance.pack.ref,
            home=home,
            instance_id=name,
            serial=serial,
            model="LIMO",
            stable_uri=uri,
            allow_offline=True,
        )[0]

    first = add("first", key, f"ros1://{key}.invalid/limo")
    duplicate = add("duplicate", "dup-" + key, f"ros1://{key.upper()}.invalid.:11311/other")
    alternate = add("alternate", key, f"ros1://alternate-{key}.invalid/limo")
    distinct = add("distinct", "other-" + key, f"ros1://{key}.invalid:11313/limo")
    return first, duplicate, alternate, distinct


@pytest.mark.parametrize("conflict", [0, 1, 2])
def test_daemon_owns_device_before_adapter_setup_and_until_runtime_stop(
    configured, conflict, monkeypatch
):
    first, _, _, distinct = configured
    selected = configured[conflict]
    owner = build_daemon_runtime(first.instance_id)
    try:
        with monkeypatch.context() as patch:
            from rosclaw.kernel.action_gateway import ActionGateway

            def refuse(*args, **kwargs):
                pytest.fail("A second daemon was able to register an executor")

            patch.setattr(ActionGateway, "register_executor", refuse)
            with pytest.raises(RobotPackRuntimeError, match="DEVICE_ALREADY_OWNED"):
                build_daemon_runtime(selected.instance_id)
        owner.check_robot_pack_binding()
        other = build_daemon_runtime(distinct.instance_id)
        other.stop()
        with pytest.raises(RobotPackRuntimeError, match="DEVICE_ALREADY_OWNED"):
            build_daemon_runtime(first.instance_id)
    finally:
        owner.stop()
    successor = build_daemon_runtime(selected.instance_id)
    successor.stop()


def test_startup_failure_releases_claim(configured, monkeypatch):
    from rosclaw.core.runtime import Runtime

    def failed(*args, **kwargs):
        raise RuntimeError("aborted start")

    with monkeypatch.context() as patch:
        patch.setattr(Runtime, "start", failed)
        with pytest.raises(RuntimeError, match="aborted start"):
            build_daemon_runtime(configured[0].instance_id)
    runtime = build_daemon_runtime(configured[0].instance_id)
    runtime.stop()


def test_direct_pack_registration_honors_the_same_owner(configured):
    from rosclaw.core.runtime import Runtime, RuntimeConfig
    from rosclaw.robot_pack.runtime_loader import load_daemon_robot_pack

    first = configured[0]
    owner = build_daemon_runtime(first.instance_id)
    second = Runtime(RuntimeConfig(robot_id=first.instance_id, enable_event_persistence=False))
    try:
        with pytest.raises(RobotPackRuntimeError, match="DEVICE_ALREADY_OWNED"):
            load_daemon_robot_pack(second, robot_id=first.instance_id)
        assert not second.action_gateway.registered_executors
        assert not second.driver_names
    finally:
        owner.stop()
        second.stop()


def test_old_pack_cannot_be_reused_after_ownership_handoff(configured):
    first = configured[0]
    owner = build_daemon_runtime(first.instance_id)
    owner.stop()
    successor = build_daemon_runtime(first.instance_id)
    try:
        successor.check_robot_pack_binding()
        with pytest.raises(RobotPackRuntimeError, match="ownership"):
            owner.check_robot_pack_binding()
    finally:
        successor.stop()


def test_failed_registration_does_not_keep_partial_claims(configured, monkeypatch):
    from rosclaw.core.runtime import Runtime, RuntimeConfig
    from rosclaw.kernel.action_gateway import ActionGateway
    from rosclaw.robot_pack.runtime_loader import load_daemon_robot_pack

    first = configured[0]
    runtime = Runtime(RuntimeConfig(robot_id=first.instance_id, enable_event_persistence=False))

    def fail(*args, **kwargs):
        raise RuntimeError("fixture registration failure")

    with monkeypatch.context() as patch:
        patch.setattr(ActionGateway, "register_executor", fail)
        with pytest.raises(RuntimeError, match="fixture registration failure"):
            load_daemon_robot_pack(runtime, robot_id=first.instance_id)
    try:
        successor = build_daemon_runtime(first.instance_id)
        successor.stop()
    finally:
        runtime.stop()


def test_supervisor_cannot_reactivate_old_runtime_after_handoff(configured):
    from rosclaw.daemon.service import DaemonControlPlane

    first = configured[0]
    old = build_daemon_runtime(first.instance_id)
    old.stop()
    successor = build_daemon_runtime(first.instance_id)
    try:
        with pytest.raises((RuntimeError, ValueError), match="ownership"):
            DaemonControlPlane(runtime=old)
    finally:
        successor.stop()


def test_runtime_cannot_accumulate_multiple_pack_bindings(configured):
    from rosclaw.robot_pack.runtime_loader import load_daemon_robot_pack

    first, _, _, other = configured
    runtime = build_daemon_runtime(first.instance_id)
    try:
        with pytest.raises(RobotPackRuntimeError, match="already"):
            load_daemon_robot_pack(runtime, robot_id=other.instance_id)
        assert runtime.robot_pack_status["instance_id"] == first.instance_id
        runtime.check_robot_pack_binding()
        independent = build_daemon_runtime(other.instance_id)
        independent.stop()
    finally:
        runtime.stop()


def test_partial_registration_never_becomes_a_standalone_executor(configured, monkeypatch):
    from rosclaw.core.runtime import Runtime, RuntimeConfig
    from rosclaw.daemon.service import DaemonControlPlane
    from rosclaw.kernel.action_gateway import ActionGateway
    from rosclaw.robot_pack.runtime_loader import load_daemon_robot_pack

    first = configured[0]
    runtime = Runtime(RuntimeConfig(robot_id=first.instance_id, enable_event_persistence=False))
    register = ActionGateway.register_executor

    def fail_second(gateway, *args):
        if gateway.registered_executors:
            raise OSError("fixture failure during registration")
        register(gateway, *args)

    monkeypatch.setattr(ActionGateway, "register_executor", fail_second)
    try:
        with pytest.raises(OSError, match="fixture failure"):
            load_daemon_robot_pack(runtime, robot_id=first.instance_id)
        assert runtime.action_gateway.registered_executors
        with pytest.raises(RobotPackRuntimeError, match="ownership"):
            DaemonControlPlane(runtime=runtime)
    finally:
        runtime.stop()


def test_pack_remains_exclusive_after_timeout_until_driver_returns(configured, monkeypatch):
    import threading

    first, duplicate, *_ = configured
    runtime = build_daemon_runtime(first.instance_id)
    entered = threading.Event()
    unblock = threading.Event()
    released = threading.Event()

    class DelayedStop:
        def emergency_stop(self):
            entered.set()
            unblock.wait(5)
            return {"acknowledged": True}

    runtime.register_driver("delayed", DelayedStop())
    close = runtime.resources.close

    def observe_release():
        close()
        released.set()

    monkeypatch.setattr(runtime.resources, "close", observe_release)
    try:
        stop = runtime.request_emergency_stop("test", timeout_sec=0.02)
        assert entered.wait(1)
        assert stop.timeout
        runtime.stop()
        with pytest.raises(RobotPackRuntimeError, match="DEVICE_ALREADY_OWNED"):
            build_daemon_runtime(duplicate.instance_id)
    finally:
        unblock.set()
        runtime.stop()
    assert released.wait(1)
    build_daemon_runtime(duplicate.instance_id).stop()
