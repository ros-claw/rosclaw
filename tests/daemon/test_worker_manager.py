"""Real subprocess fault tests for isolated Adapter workers."""

from __future__ import annotations

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from rosclaw.core.runtime import Runtime, RuntimeConfig
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.daemon.worker_manager import WorkerError, WorkerManager, WorkerSpec

FIXTURE = Path(__file__).parents[1] / "fixtures" / "daemon_worker.py"


def _command(mode: str, *, after: float = 0.1) -> tuple[str, ...]:
    return (
        sys.executable,
        str(FIXTURE),
        "--mode",
        mode,
        "--after",
        str(after),
    )


def _wait_for(predicate, *, timeout_sec: float = 3.0):
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("worker condition did not become true")


def _runtime() -> Runtime:
    return Runtime(
        RuntimeConfig(
            robot_id="worker-test",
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


def test_healthy_worker_reports_ready_and_fresh_heartbeat() -> None:
    manager = WorkerManager(monitor_interval_sec=0.01)
    manager.register(
        WorkerSpec(
            worker_id="healthy",
            command=_command("healthy"),
            heartbeat_timeout_sec=0.2,
        )
    )
    try:
        status = manager.start_worker("healthy")
        time.sleep(0.08)
        current = manager.get_status("healthy")
    finally:
        manager.close()

    assert status["state"] == "READY"
    assert status["generation"] == 1
    assert current["state"] == "READY"
    assert current["heartbeat_age_ms"] < 200


def test_crashed_worker_restarts_with_new_connection_generation() -> None:
    changes: list[tuple[str | None, str]] = []
    manager = WorkerManager(
        monitor_interval_sec=0.01,
        on_generation_change=lambda _worker, old, new: changes.append((old, new)),
    )
    manager.register(
        WorkerSpec(
            worker_id="crasher",
            command=_command("crash", after=0.08),
            heartbeat_timeout_sec=0.3,
            restart_limit=3,
        )
    )
    try:
        first = manager.start_worker("crasher")
        restarted = _wait_for(
            lambda: status if (status := manager.get_status("crasher"))["generation"] >= 2 else None
        )
    finally:
        manager.close()

    assert restarted["connection_id"] != first["connection_id"]
    assert changes[0][0] is None
    assert changes[1][0] == first["connection_id"]


def test_stalled_worker_is_killed_and_restart_budget_is_bounded() -> None:
    manager = WorkerManager(monitor_interval_sec=0.01)
    manager.register(
        WorkerSpec(
            worker_id="stalled",
            command=_command("stall"),
            heartbeat_timeout_sec=0.08,
            stop_timeout_sec=0.05,
            restart_limit=1,
        )
    )
    try:
        manager.start_worker("stalled")
        failed = _wait_for(
            lambda: (
                status if (status := manager.get_status("stalled"))["state"] == "FAILED" else None
            )
        )
    finally:
        manager.close()

    assert failed["generation"] == 2
    assert failed["restart_count_window"] == 1
    assert failed["last_error"] == "restart budget exhausted"
    assert failed["pid"] is None


def test_worker_generation_change_estops_and_disarms_daemon() -> None:
    service = DaemonControlPlane(runtime=_runtime())
    service.workers.register(
        WorkerSpec(
            worker_id="adapter",
            command=_command("crash", after=0.08),
            heartbeat_timeout_sec=0.3,
            restart_limit=2,
        )
    )
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    service.start()
    try:
        service.arm_runtime("test preflight complete", peer)
        first = service.control_worker("start", "adapter", peer)["worker"]
        status = _wait_for(
            lambda: (
                value
                if (
                    (value := service.get_runtime_status(peer))["workers"]["workers"][0][
                        "generation"
                    ]
                    >= 2
                    and value["emergency_stop_latched"] is True
                )
                else None
            )
        )
    finally:
        service.close()

    worker = status["workers"]["workers"][0]
    assert worker["connection_id"] != first["connection_id"]
    assert status["supervision_state"] == "ESTOPPED"


def test_generation_callback_runs_without_worker_manager_lock() -> None:
    callback_results: list[bool] = []
    manager: WorkerManager

    def callback(_worker: str, _old: str | None, _new: str) -> None:
        inspected = threading.Event()

        def inspect_status() -> None:
            manager.status()
            inspected.set()

        thread = threading.Thread(target=inspect_status)
        thread.start()
        callback_results.append(inspected.wait(timeout=0.5))
        thread.join(timeout=1.0)

    manager = WorkerManager(
        monitor_interval_sec=0.01,
        on_generation_change=callback,
    )
    manager.register(WorkerSpec(worker_id="callback", command=_command("healthy")))
    try:
        manager.start_worker("callback")
    finally:
        manager.close()

    assert callback_results == [True]


@pytest.mark.parametrize("mode", ["invalid", "oversize"])
def test_invalid_worker_protocol_is_terminated_without_unbounded_restart(mode: str) -> None:
    manager = WorkerManager(monitor_interval_sec=0.01)
    manager.register(
        WorkerSpec(
            worker_id=mode,
            command=_command(mode),
            heartbeat_timeout_sec=0.08,
            stop_timeout_sec=0.05,
            restart_limit=0,
        )
    )
    try:
        manager.start_worker(mode, wait_ready=False)
        failed = _wait_for(
            lambda: status if (status := manager.get_status(mode))["state"] == "FAILED" else None
        )
    finally:
        manager.close()

    assert failed["generation"] == 1
    assert failed["pid"] is None
    assert failed["desired_running"] is False


def test_start_reply_is_bound_to_first_ready_even_if_caller_is_delayed() -> None:
    # Suspend the first caller until the next generation has been published.
    second = threading.Event()
    connections: list[str] = []

    def slow_caller(_worker: str, old: str | None, new: str) -> None:
        connections.append(new)
        if old is None:
            second.wait(3)
        else:
            second.set()

    manager = WorkerManager(monitor_interval_sec=0.01, on_generation_change=slow_caller)
    manager.register(WorkerSpec("delayed", _command("crash", after=0.1), restart_limit=1))
    try:
        reply = manager.start_worker("delayed")
        assert second.is_set()
        assert reply["generation"] == 1
        assert reply["connection_id"] == connections[0]
        assert reply["state"] == "READY"
        assert manager.get_status("delayed")["connection_id"] == connections[1]
    finally:
        manager.close()


def test_pre_ready_exit_cannot_borrow_next_heartbeat(tmp_path: Path) -> None:
    marker = tmp_path / "attempt"
    command = (
        sys.executable,
        "-c",
        "import os,sys,pathlib; p=pathlib.Path(sys.argv[1]); "
        "os.execv(sys.executable, sys.argv[2:]) if p.exists() else p.touch()",
        str(marker),
        *_command("healthy"),
    )
    manager = WorkerManager(monitor_interval_sec=0.01)
    manager.register(WorkerSpec("early", command, restart_limit=1, startup_timeout_sec=1.5))
    try:
        with pytest.raises(WorkerError) as caught:
            manager.start_worker("early")
        assert caught.value.code == "WORKER_START_INTERRUPTED"
        _wait_for(lambda: manager.get_status("early")["state"] == "READY")
        assert manager.get_status("early")["generation"] == 2
    finally:
        manager.close()


def test_a_stopped_startup_cannot_terminate_its_successor() -> None:
    launched = threading.Event()
    release = threading.Event()

    def gated(_worker: str, _old: str | None, _new: str) -> None:
        if not launched.is_set():
            launched.set()
            release.wait(3)

    manager = WorkerManager(monitor_interval_sec=0.01, on_generation_change=gated)
    manager.register(
        WorkerSpec(
            "slow",
            (sys.executable, "-c", "import time; time.sleep(5)"),
            startup_timeout_sec=1.2,
            restart_limit=1,
        )
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        start = pool.submit(manager.start_worker, "slow")
        try:
            assert launched.wait(2)
            manager.stop_worker("slow")
            new = manager.start_worker("slow", wait_ready=False)
            release.set()
            with pytest.raises(WorkerError) as caught:
                start.result(timeout=2)
            assert caught.value.code == "WORKER_START_INTERRUPTED"
            state = manager.get_status("slow")
            assert state["generation"] == 2 and state["pid"] == new["pid"]
            assert state["heartbeat_age_ms"] is None
        finally:
            release.set()
            manager.close()


@pytest.mark.parametrize("injected", [True, False])
@pytest.mark.parametrize("failure", ["exhausted", "manual", "restart"])
def test_connection_loss_stops_daemon_without_waiting_for_replacement(
    failure: str,
    injected: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = WorkerManager(monitor_interval_sec=0.01) if injected else None
    service = DaemonControlPlane(runtime=_runtime(), worker_manager=manager)
    mode = "crash" if failure == "exhausted" else "healthy"
    service.workers.register(
        WorkerSpec("adapter", _command(mode), restart_limit=int(failure == "restart"))
    )
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    revoked = []
    original = service.permits.revoke_all

    def record(*, reason):
        revoked.append(reason)
        return original(reason=reason)

    monkeypatch.setattr(service.permits, "revoke_all", record)
    service.start()
    try:
        service.arm_runtime("synthetic connection loss", peer)
        service.control_worker("start", "adapter", peer)
        if failure == "exhausted":
            _wait_for(lambda: service.workers.get_status("adapter")["state"] == "FAILED")
        else:
            service.control_worker("stop" if failure == "manual" else "restart", "adapter", peer)
        status = service.get_runtime_status(peer)
        assert status["emergency_stop_latched"] is True
        assert status["supervision_state"] == "ESTOPPED"
        assert status["emergency_stop_requests"] == 1
        assert revoked == ["worker_generation_changed:adapter"]
        assert status["hardware_actions_executed"] == 0
    finally:
        service.close()


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), "1"])
@pytest.mark.parametrize(
    "key",
    ["startup_timeout_sec", "stop_timeout_sec", "heartbeat_timeout_sec", "restart_window_sec"],
)
def test_worker_requires_finite_numeric_timeouts(value, key) -> None:
    with pytest.raises(ValueError, match=key):
        WorkerSpec("bad", _command("healthy"), **{key: value})


@pytest.mark.parametrize("value", [0.0, False, float("nan"), float("inf")])
def test_invalid_monitor_interval_is_rejected(value) -> None:
    with pytest.raises(ValueError, match="monitor_interval_sec"):
        WorkerManager(monitor_interval_sec=value)


@pytest.mark.parametrize("mode", ["degraded", "bad-type", "closed"])
def test_worker_fault_does_not_wait_for_a_long_heartbeat_deadline(mode) -> None:
    command = (
        sys.executable,
        "-c",
        "import json, os, sys, time\n"
        "def send(kind):\n"
        " print(json.dumps(dict(protocol_version='rosclaw.adapter.worker.v1',type=kind)), flush=True)\n"
        "send('ready')\n"
        "if sys.argv[1]=='closed': os.close(1); time.sleep(8)\n"
        "send([] if sys.argv[1]=='bad-type' else 'degraded')\n"
        "while True: time.sleep(0.02); send('heartbeat')\n",
        mode,
    )
    service = DaemonControlPlane(runtime=_runtime())
    service.workers.register(WorkerSpec("loss", command, restart_limit=0, heartbeat_timeout_sec=10))
    peer = PeerCredentials(pid=11, uid=os.geteuid(), gid=os.getegid())
    service.start()
    try:
        service.arm_runtime("synthetic degraded channel", peer)
        service.control_worker("start", "loss", peer)
        _wait_for(lambda: service.runtime.emergency_stop_latched, timeout_sec=1.5)
        expected = "DEGRADED" if mode == "degraded" else "FAILED"
        _wait_for(lambda: service.workers.get_status("loss")["state"] == expected)
        assert service.get_runtime_status(peer)["emergency_stop_requests"] == 1
    finally:
        service.close()


def test_close_does_not_reopen_a_worker_manager():
    manager = WorkerManager()
    manager.register(WorkerSpec("late", _command("healthy")))
    manager.close()
    try:
        with pytest.raises(WorkerError, match="closed"):
            manager.start_worker("late")
    finally:
        manager.close()


def test_timeout_termination_failure_cannot_spawn_or_end_supervision(monkeypatch):
    import subprocess

    manager = WorkerManager(monitor_interval_sec=0.01)
    manager.register(WorkerSpec("stuck", _command("stall"), heartbeat_timeout_sec=0.1))
    manager.register(
        WorkerSpec("other", _command("stall"), heartbeat_timeout_sec=0.3, restart_limit=0)
    )
    terminate = manager._terminate
    injected = threading.Event()

    def delayed_exit(worker, process):
        if worker.spec.worker_id == "stuck" and not injected.is_set():
            injected.set()
            raise subprocess.TimeoutExpired("stuck", 0.1)
        terminate(worker, process)

    monkeypatch.setattr(manager, "_terminate", delayed_exit)
    try:
        original = manager.start_worker("stuck")
        manager.start_worker("other")
        assert injected.wait(2)
        _wait_for(lambda: manager.get_status("other")["state"] == "FAILED")
        status = manager.get_status("stuck")
        assert status["pid"] == original["pid"]
        assert status["state"] == "FAILED"
        assert status["desired_running"] is False
        assert status["generation"] == 1
        with pytest.raises(WorkerError):
            manager.start_worker("stuck")
    finally:
        terminate(manager._get("stuck"), manager._get("stuck").process)
        manager.close()


def test_blocked_reap_never_serializes_unrelated_deadlines(monkeypatch):
    manager = WorkerManager(monitor_interval_sec=0.01)
    manager.register(
        WorkerSpec("slow", _command("stall"), heartbeat_timeout_sec=0.1, restart_limit=0)
    )
    manager.register(
        WorkerSpec("other", _command("stall"), heartbeat_timeout_sec=0.1, restart_limit=0)
    )
    terminate = manager._terminate
    entered, release = threading.Event(), threading.Event()

    def delayed_exit(worker, process):
        if worker.spec.worker_id == "slow":
            entered.set()
            release.wait(5)
        terminate(worker, process)

    monkeypatch.setattr(manager, "_terminate", delayed_exit)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            manager.start_worker("slow")
            assert entered.wait(2)
            manager.start_worker("other")
            _wait_for(lambda: manager.get_status("other")["state"] == "FAILED", timeout_sec=1.5)
            stopping = pool.submit(manager.stop_worker, "slow")
            _wait_for(lambda: not manager.get_status("slow")["desired_running"])
            assert not stopping.done()
            release.set()
            assert stopping.result(timeout=2)["state"] == "STOPPED"
        finally:
            release.set()
            manager.close()
