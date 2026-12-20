"""Emergency-stop receipt and idempotency contracts."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import pytest

from rosclaw.core.runtime import Runtime, RuntimeConfig
from rosclaw.kernel import ActionEnvelope, ActionState, EmergencyStopStatus, ExecutionMode


class _Driver:
    def __init__(self, result: object = None) -> None:
        self.result = result
        self.calls = 0

    def emergency_stop(self) -> object:
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _runtime() -> Runtime:
    return Runtime(
        RuntimeConfig(
            enable_event_persistence=False,
            enable_tracing=False,
            enable_firewall=False,
            enable_memory=False,
            enable_practice=False,
            enable_skill_manager=False,
            enable_knowledge=False,
            enable_how=False,
            enable_auto=False,
            enable_provider=False,
            enable_sense=False,
        )
    )


def test_stop_dispatch_is_not_reported_as_physical_stop() -> None:
    runtime = _runtime()
    driver = _Driver(None)
    runtime.register_driver("arm", driver)

    receipt = runtime.request_emergency_stop("operator request", request_id="stop-1")

    assert receipt.request_dispatched is True
    assert receipt.driver_acknowledged is False
    assert receipt.physical_stop_observed is False
    assert receipt.stopped is False
    assert receipt.final_status is EmergencyStopStatus.UNVERIFIED


def test_stop_requires_every_target_to_be_physically_verified() -> None:
    runtime = _runtime()
    verified = _Driver(
        {
            "acknowledged": True,
            "physical_stop_observed": True,
            "observed_joint_velocity": [0.0] * 6,
            "verification_source": "simulator_state",
        }
    )
    unverified = _Driver({"acknowledged": True})
    runtime.register_driver("arm", verified)
    runtime.register_driver("gripper", unverified)

    receipt = runtime.request_emergency_stop("collision", request_id="stop-2")

    assert receipt.driver_acknowledged is True
    assert receipt.physical_stop_observed is False
    assert receipt.stopped is False
    assert receipt.final_status is EmergencyStopStatus.ACKNOWLEDGED
    assert receipt.acknowledged_drivers == ["arm", "gripper"]


class _ReportingDriver(_Driver):
    def emergency_stop(self):
        return {
            "acknowledged": True,
            "physical_stop_observed": True,
            "observed_velocity": 0.0,
            "observed_joint_velocity": [0.0] * 6,
            "observed_at": datetime.now(UTC).isoformat(),
            "verification_source": "joint_state_feedback",
            "execution_mode": "REAL",
            **super().emergency_stop(),
        }


def test_physically_verified_stop_is_truthfully_reported() -> None:
    runtime = _runtime()
    driver = _ReportingDriver({})
    runtime.register_driver("arm", driver)

    receipt = runtime.request_emergency_stop("collision", request_id="stop-3")

    assert receipt.stopped is True
    assert receipt.final_status is EmergencyStopStatus.PHYSICALLY_VERIFIED
    assert receipt.verification_source == "joint_state_feedback"


def test_repeated_stop_request_is_idempotent() -> None:
    runtime = _runtime()
    driver = _Driver({"acknowledged": True})
    runtime.register_driver("arm", driver)

    first = runtime.request_emergency_stop("first", request_id="stop-repeat")
    second = runtime.request_emergency_stop("duplicate", request_id="stop-repeat")
    assert runtime.emergency_stop_generation == 1

    assert first.to_dict() == second.to_dict()
    assert driver.calls == 1


def test_stop_without_runtime_drivers_fails_closed() -> None:
    receipt = _runtime().request_emergency_stop("no drivers", request_id="stop-none")

    assert receipt.request_dispatched is False
    assert receipt.stopped is False
    assert receipt.final_status is EmergencyStopStatus.FAILED


def test_each_distinct_stop_advances_generation_before_driver_fanout() -> None:
    runtime = _runtime()
    observed = []

    class ObservingDriver:
        def emergency_stop(self):
            observed.append(runtime.emergency_stop_generation)
            return {"acknowledged": True}

    runtime.register_driver("arm", ObservingDriver())
    assert runtime.emergency_stop_generation == 0
    runtime.request_emergency_stop("first", request_id="generation-1")
    runtime.request_emergency_stop("second", request_id="generation-2")
    runtime.request_emergency_stop("same second", request_id="generation-2")
    assert observed == [1, 2]
    assert runtime.emergency_stop_generation == 2


def test_stop_timeout_is_reported_without_acknowledgement() -> None:
    class SlowDriver:
        def emergency_stop(self) -> dict[str, object]:
            time.sleep(0.05)
            return {"acknowledged": True, "physical_stop_observed": False}

    runtime = _runtime()
    runtime.register_driver("slow", SlowDriver())

    receipt = runtime.request_emergency_stop(
        "timeout injection",
        request_id="stop-timeout",
        timeout_sec=0.005,
    )

    assert receipt.timeout is True
    assert receipt.driver_acknowledged is False
    assert receipt.final_status is EmergencyStopStatus.UNVERIFIED
    assert receipt.errors[0]["code"] == "DRIVER_ACK_TIMEOUT"


def test_stop_partial_ack_is_distinct_from_full_ack() -> None:
    runtime = _runtime()
    runtime.register_driver("arm", _Driver({"acknowledged": True}))
    runtime.register_driver("gripper", _Driver({"acknowledged": False}))

    receipt = runtime.request_emergency_stop("partial", request_id="stop-partial")

    assert receipt.driver_acknowledged is False
    assert receipt.acknowledged_drivers == ["arm"]
    assert receipt.unacknowledged_drivers == ["gripper"]
    assert receipt.final_status is EmergencyStopStatus.PARTIALLY_ACKNOWLEDGED


def test_stop_latch_blocks_subsequent_real_action() -> None:
    runtime = _runtime()
    runtime.request_emergency_stop("operator", request_id="stop-latch")
    action = ActionEnvelope(
        actor_id="pytest",
        agent_framework="pytest",
        session_id="stop-latch",
        body_id="real-arm",
        capability_id="arm.move",
        arguments={},
        execution_mode=ExecutionMode.REAL,
    )

    receipt = runtime.submit_action(action)

    assert receipt.final_state is ActionState.BLOCKED
    assert receipt.errors[0]["code"] == "EMERGENCY_STOP_LATCHED"


def test_blocked_listeners_do_not_serialize_stop_or_duplicate_receipts():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    runtime = _runtime()
    entered = threading.Event()
    release = threading.Event()
    receipts = []
    complete = threading.Event()

    def stalled_listener(event):
        entered.set()
        release.wait(4)

    def receipt_listener(event):
        receipts.append(event.payload["request_id"])
        if len(receipts) == 2:
            complete.set()

    driver = _Driver({"acknowledged": True})
    runtime.register_driver("arm", driver)
    runtime.event_bus.subscribe("robot.emergency_stop", stalled_listener)
    runtime.event_bus.subscribe("robot.emergency_stop.receipt", receipt_listener)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(runtime.request_emergency_stop, "halt", request_id="one")
        try:
            assert entered.wait(1)
            second = pool.submit(runtime.request_emergency_stop, "another", request_id="two")
            assert second.result(timeout=1).driver_acknowledged
            assert first.result(timeout=1).driver_acknowledged
            assert driver.calls == runtime.emergency_stop_generation == 2
        finally:
            release.set()
        assert complete.wait(1)
        assert receipts == ["one", "two"]


def test_wedged_driver_is_bounded_and_does_not_block_healthy_repeat():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    runtime = _runtime()
    entered = threading.Event()
    release = threading.Event()

    class WedgedDriver:
        calls = 0

        def emergency_stop(self):
            self.calls += 1
            entered.set()
            release.wait(5)
            return {"acknowledged": True}

    slow = WedgedDriver()
    healthy = _Driver({"acknowledged": True})
    runtime.register_driver("wedged", slow)
    runtime.register_driver("arm", healthy)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(runtime.request_emergency_stop, "one", request_id="one", timeout_sec=2)
        try:
            assert entered.wait(1)
            second = pool.submit(runtime.request_emergency_stop, "two", request_id="two")
            result = second.result(timeout=1)
            assert result.acknowledged_drivers == ["arm"]
            assert result.unacknowledged_drivers == ["wedged"]
            assert result.driver_results["wedged"]["code"] == "STOP_IN_FLIGHT"
            assert slow.calls == 1
            assert healthy.calls == 2
        finally:
            release.set()
        assert first.result(timeout=1).driver_acknowledged


def test_driver_timeout_does_not_leave_non_daemon_shutdown_barrier():
    import threading

    runtime = _runtime()
    entered = threading.Event()
    release = threading.Event()
    done = threading.Event()
    daemons = []

    class Driver:
        def emergency_stop(self):
            daemons.append(threading.current_thread().daemon)
            entered.set()
            release.wait(4)
            done.set()
            return {"acknowledged": True}

    runtime.register_driver("arm", Driver())
    try:
        result = runtime.request_emergency_stop("timeout", timeout_sec=0.08, request_id="one")
        assert entered.wait(1)
        assert result.timeout
        assert daemons == [True]
        blocked = runtime.request_emergency_stop("two", timeout_sec=0.08)
        assert blocked.driver_results["arm"]["code"] == "STOP_IN_FLIGHT"
        assert blocked.request_dispatched is False
    finally:
        release.set()
    assert done.wait(1)
    assert runtime.request_emergency_stop("duplicate", request_id="one").timeout
    assert daemons == [True]


def test_same_id_replays_a_private_snapshot_even_after_mutation():
    from concurrent.futures import ThreadPoolExecutor

    runtime = _runtime()
    driver = _Driver({"acknowledged": True, "observed_joint_velocity": [0.25]})
    runtime.register_driver("arm", driver)

    def request(_):
        return runtime.request_emergency_stop("halt", request_id="original")

    with ThreadPoolExecutor(max_workers=12) as pool:
        receipts = list(pool.map(request, range(24)))
    receipts[0].targets.clear()
    receipts[0].to_dict()["driver_results"]["arm"]["acknowledged"] = False
    driver.result["observed_joint_velocity"].clear()
    for receipt in [*receipts[1:], request(None)]:
        assert receipt.targets == ["arm"]
        assert receipt.driver_results["arm"]["acknowledged"] is True
        assert receipt.driver_results["arm"]["observed_joint_velocity"] == [0.25]
    assert driver.calls == runtime.emergency_stop_generation == 1


def test_driver_property_or_missing_stop_never_prevent_other_delivery():
    runtime = _runtime()

    class Broken:
        @property
        def emergency_stop(self):
            raise OSError("broken channel")

    healthy = _Driver({"acknowledged": True})
    runtime.register_driver("missing", object())
    runtime.register_driver("broken", Broken())
    runtime.register_driver("arm", healthy)
    result = runtime.request_emergency_stop("test")
    assert runtime.emergency_stop_latched is True
    assert result.acknowledged_drivers == ["arm"]
    assert result.unacknowledged_drivers == ["broken", "missing"]
    assert healthy.calls == 1


@pytest.mark.parametrize(
    "change",
    [
        {"acknowledged": "false"},
        {"acknowledged": False},
        {"acknowledged": 1},
        {"physical_stop_observed": 1},
        {"physical_stop_observed": "false"},
        {"observed_velocity": False},
        {"observed_velocity": 1.4},
        {"observed_velocity": "fake"},
        {"observed_joint_velocity": [0.0, True]},
        {"observed_joint_velocity": [0, -0.2]},
        {"observed_velocity": None, "observed_joint_velocity": None},
        {"observed_joint_velocity": []},
        {"observed_joint_velocity": [0, float("nan")]},
        {"verification_source": None},
        {"verification_source": "  "},
        {"observed_at": None},
        {"observed_at": "2000-01-01T00:00:00Z"},
        {"observed_at": "2100-01-01T00:00:00Z"},
        {"observed_at": "today"},
        {"execution_mode": "FIXTURE"},
        {"execution_mode": None},
        {"execution_mode": "SHADOW"},
        {"execution_mode": "SIMULATION"},
        {"timeout": True},
        {"error": "IO"},
        {"code": "FAILED"},
        {"tag": {"value": object()}},
        {"tag": "s" * 20000},
        {"tag": {"n": 1e999}},
    ],
)
def test_partial_or_invalid_stop_evidence_cannot_become_real(change):
    runtime = _runtime()
    runtime.register_driver("arm", _ReportingDriver(change))
    receipt = runtime.request_emergency_stop("check")
    assert not receipt.stopped
    assert not receipt.physical_stop_observed
    assert receipt.to_dict()["trust_level"] != "VERIFIED"
    assert receipt.final_status is not EmergencyStopStatus.PHYSICALLY_VERIFIED
    if change.get("acknowledged") is not True and "acknowledged" in change:
        assert not receipt.driver_acknowledged
    json.dumps(receipt.to_dict(), allow_nan=False)


def test_peer_cannot_supply_a_missing_mode_or_witness_to_another_target():
    runtime = _runtime()
    runtime.register_driver("arm", _ReportingDriver({}))
    runtime.register_driver("undocumented", _ReportingDriver({"execution_mode": None}))
    receipt = runtime.request_emergency_stop("check")
    assert receipt.execution_mode == "UNKNOWN"
    assert not receipt.stopped
    assert not receipt.physical_stop_observed
    assert receipt.to_dict()["trust_level"] == "UNVERIFIED"


def test_wedged_callback_notifications_are_bounded():
    import threading

    runtime = _runtime()
    entered = threading.Event()
    release = threading.Event()

    def block(event):
        entered.set()
        release.wait(1)

    runtime.event_bus.subscribe("robot.emergency_stop", block)
    try:
        runtime.request_emergency_stop("block")
        assert entered.wait(1)
        for _ in range(80):
            assert not runtime.request_emergency_stop("stop").stopped
        assert runtime.emergency_stop_notifications_dropped == 16
    finally:
        release.set()


def test_retired_dispatcher_does_not_touch_a_successor_or_release_mid_call():
    import threading

    runtime = _runtime()
    entered = threading.Event()
    finish = threading.Event()
    released = threading.Event()
    calls = []

    class Delayed:
        def emergency_stop(self):
            calls.append("start")
            entered.set()
            finish.wait(4)
            calls.append("end")

    runtime.register_driver("arm", Delayed())
    runtime.resources.callback(released.set)
    try:
        receipt = runtime.request_emergency_stop("halt", timeout_sec=0.02)
        assert entered.wait(1)
        assert receipt.timeout
        runtime.stop()
        assert not released.is_set()
    finally:
        finish.set()
    assert released.wait(1)
    assert calls == ["start", "end"]
    result = runtime.request_emergency_stop("late operator")
    assert result.request_dispatched is False
    assert result.errors[0]["code"] == "STOP_TARGET_RETIRED"
    assert calls == ["start", "end"]


def test_a_slow_sibling_does_not_extend_the_observation_window_of_a_driver():
    from datetime import timedelta

    runtime = _runtime()

    class Slow:
        def emergency_stop(self):
            time.sleep(0.2)
            return _ReportingDriver({}).emergency_stop()

    class Future(_ReportingDriver):
        def emergency_stop(self):
            data = super().emergency_stop()
            data["observed_at"] = (datetime.now(UTC) + timedelta(seconds=0.1)).isoformat()
            return data

    runtime.register_driver("ahead", Future({}))
    runtime.register_driver("slow", Slow())
    assert not runtime.request_emergency_stop("clock").stopped


def test_failed_call_is_still_an_attempt_and_property_timeout_is_not_delivery():
    runtime = _runtime()

    class Deferred:
        @property
        def emergency_stop(self):
            time.sleep(0.2)
            return lambda: {"acknowledged": True}

    runtime.register_driver("blocked", Deferred())
    one = runtime.request_emergency_stop("one", timeout_sec=0.05)
    assert one.timeout
    assert one.request_dispatched is False
    runtime.register_driver("failed", _Driver(OSError("offline")))
    two = runtime.request_emergency_stop("two")
    assert two.request_dispatched is True
    assert not two.driver_acknowledged
    assert two.driver_results["failed"]["code"] == "DRIVER_STOP_FAILED"


def test_echoed_device_timeout_is_not_an_ack():
    runtime = _runtime()
    runtime.register_driver("arm", _ReportingDriver({"timeout": True}))
    receipt = runtime.request_emergency_stop("timeout")
    assert receipt.timeout and not receipt.stopped and not receipt.driver_acknowledged


def test_transport_receipt_cannot_change_or_conflict_with_driver_observations():
    from rosclaw.kernel.stop_evidence import physical_stop_confirmed

    runtime = _runtime()
    runtime.register_driver("arm", _ReportingDriver({}))
    receipt = runtime.request_emergency_stop("halt")
    result = receipt.to_dict()
    assert physical_stop_confirmed(result)
    for change in (
        {"targets": ["arm", "base"]},
        {"acknowledged_drivers": []},
        {"driver_results": {}},
        {"simulation_stop_observed": True},
        {"observed_velocity": 2},
        {"trust_level": "SIMULATED"},
        {"mode": "simulation"},
        {"finished_at": result["requested_at"]},
        {"request_id": None},
        {"verification_source": None},
        {"observed_joint_velocity": [1]},
    ):
        assert not physical_stop_confirmed({**result, **change}), change
    result["driver_results"]["arm"]["observed_velocity"] = 2
    assert not physical_stop_confirmed(result)
    assert physical_stop_confirmed(receipt.to_dict())


def test_deep_extension_or_invalid_result_cannot_break_another_drivers_stop_receipt():
    runtime = _runtime()
    value = {}
    for _ in range(600):
        value = {"nested": value}
    runtime.register_driver("deep", _ReportingDriver({"extra": value}))
    runtime.register_driver("real", _ReportingDriver({}))
    receipt = runtime.request_emergency_stop("bad record")
    assert receipt.acknowledged_drivers == ["real"]
    assert not receipt.stopped
    json.dumps(receipt.to_dict(), allow_nan=False)


def test_ambiguous_driver_feedback_is_not_admissible():
    runtime = _runtime()
    runtime.register_driver(
        "mixed", _ReportingDriver({"mode": "simulation", "trust_level": "SIMULATED"})
    )
    assert not runtime.request_emergency_stop("wrong domain").stopped


def test_missing_driver_lock_early_shutdown_does_not_allow_late_stop_or_registration():
    runtime = _runtime()
    runtime.stop()
    with pytest.raises(RuntimeError):
        runtime.register_driver("late", _Driver({}))


def test_stop_cache_eviction_does_not_reissue_an_explicit_request():
    runtime = _runtime()
    driver = _Driver({"acknowledged": True})
    runtime.register_driver("arm", driver)
    first = runtime.request_emergency_stop("initial", request_id="external-id")
    for _ in range(256):
        runtime.request_emergency_stop("automatic stop")
    replay = runtime.request_emergency_stop("repeat", request_id="external-id")
    assert replay.to_dict() == first.to_dict()
    assert driver.calls == 257
