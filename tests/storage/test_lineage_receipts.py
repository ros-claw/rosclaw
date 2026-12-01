"""PR-DF-14: execution_receipts + lineage_edges — projector and repository."""

import errno
import os
import threading
import time

import pytest

from rosclaw.core.event_bus import Event, EventBus
from rosclaw.core.event_sink import JsonlEventSink
from rosclaw.core.event_topics import EventTopics
from rosclaw.core.runtime import Runtime, RuntimeConfig
from rosclaw.daemon.ledger import DaemonLedger, LedgerError
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.kernel import (
    ActionEnvelope,
    ActionExecutionResult,
    ActionGateway,
    ActionState,
    EvidenceLevel,
    ExecutionMode,
)
from rosclaw.memory.seekdb_client import InMemoryStructuredStore, SQLiteStructuredStore
from rosclaw.storage.lineage import LineageRepository
from rosclaw.storage.receipts import ReceiptProjector


def _store():
    s = InMemoryStructuredStore()
    s.connect()
    return s


def test_lineage_link_parents_children_trace():
    repo = LineageRepository(_store())
    repo.link("champion", "champ_1", "promoted_from", "evaluation", "eval_9")
    repo.link("evaluation", "eval_9", "evaluated_by", "experiment", "exp_3")
    repo.link("experiment", "exp_3", "derived_from", "patch", "patch_2")

    parents = repo.parents("champion", "champ_1")
    assert parents[0]["to_id"] == "eval_9"
    children = repo.children("patch", "patch_2")
    assert children[0]["from_id"] == "exp_3"

    trace = repo.trace("champion", "champ_1")
    kinds = [(c["to_type"], c["to_id"]) for c in trace["chain"]]
    assert kinds == [("evaluation", "eval_9"), ("experiment", "exp_3"), ("patch", "patch_2")]


def test_lineage_link_idempotent_and_cycle_safe():
    repo = LineageRepository(_store())
    a = repo.link("memory", "m1", "derived_from", "episode", "e1")
    b = repo.link("memory", "m1", "derived_from", "episode", "e1")
    assert a == b
    # cycle: e1 -> m1 while m1 -> e1 exists; ancestors must terminate
    repo.link("episode", "e1", "observed_in", "memory", "m1")
    chain = repo.ancestors("memory", "m1")
    assert len(chain) <= 3


def test_receipt_projector_writes_and_links():
    store = _store()
    bus = EventBus()
    lineage = LineageRepository(store)
    proj = ReceiptProjector(bus, store, lineage=lineage)
    proj.subscribe()
    bus.publish(
        Event(
            topic=EventTopics.ACTION_RECEIPT,
            payload={
                "action_id": "act_1",
                "trace_id": "trace_1",
                "mode": "REAL",
                "final_state": "SUCCEEDED",
                "body_id": "rh56_right",
                "capability_id": "rh56.single_step",
                "evidence_level": "task_verified",
                "evidence_domain": "hardware",
                "episode_id": "ep_1",
                "practice_id": "prac_1",
                "artifacts": ["file:///tmp/x.mcap"],
            },
            trace_id="trace_1",
        )
    )
    assert proj.drain(2)
    assert proj.unsubscribe()
    rows = store.query("execution_receipts", {"action_id": "act_1"})
    assert len(rows) == 1
    row = rows[0]
    assert row["execution_mode"] == "REAL"
    assert row["evidence_domain"] == "hardware"
    assert row["trace_id"] == "trace_1"
    # lineage edge receipt -> action
    edges = store.query("lineage_edges", {"from_id": "rcpt_act_1"})
    assert edges and edges[0]["relation"] == "generated_from"
    assert edges[0]["to_id"] == "act_1"
    # idempotent re-delivery
    proj.project({"action_id": "act_1", "final_state": "SUCCEEDED"})
    assert store.count("execution_receipts", {"action_id": "act_1"}) == 1


def test_action_gateway_returns_receipt_while_projection_is_blocked():
    entered = threading.Event()
    release = threading.Event()
    returned = threading.Event()

    class SlowIndex(InMemoryStructuredStore):
        def insert(self, table, record):
            entered.set()
            assert release.wait(5)
            return super().insert(table, record)

    bus = EventBus()
    store = SlowIndex()
    store.connect()
    projector = ReceiptProjector(bus, store)
    projector.subscribe()
    gateway = ActionGateway(event_bus=bus)
    action = ActionEnvelope(
        action_id="slow-index",
        actor_id="fixture",
        agent_framework="pytest",
        session_id="fixture",
        body_id="fixture",
        body_snapshot_hash="sha256:fixture",
        capability_id="sandbox.reach",
        arguments={},
        execution_mode=ExecutionMode.FIXTURE,
    )

    def submit():
        gateway.submit(action)
        returned.set()

    submitter = threading.Thread(target=submit)
    submitter.start()
    try:
        assert entered.wait(2)
        assert returned.wait(0.5), "optional index blocked the gateway receipt"
        assert gateway.get_receipt(action.action_id).final_state is ActionState.FAILED
        assert projector.status()["pending"] == 1
        assert store.count("execution_receipts", {}) == 0
    finally:
        release.set()
        submitter.join(5)
        projector.unsubscribe()
    assert store.count("execution_receipts", {"action_id": action.action_id}) == 1


def test_daemon_persists_terminal_and_stop_receipts_with_blocked_optional_writers(tmp_path):
    index_entered = threading.Event()
    dashboard_entered = threading.Event()
    release = threading.Event()

    class SlowIndex(InMemoryStructuredStore):
        def insert(self, table, record):
            index_entered.set()
            assert release.wait(5)
            return super().insert(table, record)

    class SlowDashboard(JsonlEventSink):
        def _write(self, record):
            dashboard_entered.set()
            assert release.wait(5)
            super()._write(record)

    bus = EventBus()
    store = SlowIndex()
    store.connect()
    projector = ReceiptProjector(bus, store)
    projector.subscribe()
    dashboard = SlowDashboard(home=tmp_path)
    dashboard.attach(bus)
    runtime = Runtime(RuntimeConfig(robot_id="fixture"), event_bus=bus)
    peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
    action = ActionEnvelope(
        action_id="durable-during-slow-index",
        actor_id="fixture",
        agent_framework="pytest",
        session_id="fixture",
        body_id="fixture",
        body_snapshot_hash="sha256:fixture",
        capability_id="sandbox.reach",
        arguments={},
        execution_mode=ExecutionMode.SHADOW,
    )

    with DaemonLedger(tmp_path / "ledger.sqlite3", key_path=tmp_path / "ledger.key") as ledger:
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        try:
            service.request_action(action, peer)
            assert index_entered.wait(2)
            assert dashboard_entered.wait(2)
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                status = service.get_action_status(action.action_id, peer)
                if status["state"] == "FINISHED":
                    break
                time.sleep(0.01)
            else:
                raise AssertionError("daemon terminal state waited on the optional index")
            events = ledger.events(entity_kind="ACTION", entity_id=action.action_id)
            assert events[-1].event_type == "ACTION_TERMINAL"
            assert events[-1].payload["receipt"] == status["receipt"]
            stop = service.emergency_stop(
                "fixture stop", source="pytest", timeout_sec=0.1, peer=peer
            )
            assert runtime.emergency_stop_latched
            assert stop["physical_stop_observed"] is False
            assert stop["ledger_recorded"] is True
            stop_events = ledger.events(entity_kind="EMERGENCY_STOP", entity_id=stop["request_id"])
            assert len(stop_events) == 1
            assert store.count("execution_receipts", {}) == 0
        finally:
            release.set()
            service.close()
            projector.unsubscribe()
            dashboard.close()


@pytest.mark.parametrize("commit_terminal", [True, False])
def test_daemon_projects_only_committed_terminal_receipt(tmp_path, monkeypatch, commit_terminal):
    started = threading.Event()
    release_executor = threading.Event()
    terminal_pending = threading.Event()
    release_ledger = threading.Event()
    bus = EventBus()
    store = _store()
    projector = ReceiptProjector(bus, store)
    projector.subscribe()
    runtime = Runtime(RuntimeConfig(robot_id="fixture"), event_bus=bus)
    action = ActionEnvelope(
        action_id="lease-override",
        actor_id="fixture",
        agent_framework="pytest",
        session_id="fixture",
        body_id="fixture",
        body_snapshot_hash="sha256:fixture",
        capability_id="sandbox.reach",
        arguments={},
        execution_mode=ExecutionMode.SHADOW,
    )

    def execute(_action):
        started.set()
        assert release_executor.wait(5)
        return ActionExecutionResult(
            final_state=ActionState.COMPLETED, evidence_level=EvidenceLevel.TASK_VERIFIED
        )

    runtime.action_gateway.register_executor(action.capability_id, ExecutionMode.SHADOW, execute)
    peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
    with DaemonLedger(tmp_path / "ledger.sqlite3") as ledger:
        append = ledger.append

        def record_terminal(event_type, **kwargs):
            if event_type == "ACTION_TERMINAL":
                terminal_pending.set()
                assert release_ledger.wait(5)
                if not commit_terminal:
                    raise LedgerError("fixture terminal commit failure")
            return append(event_type, **kwargs)

        monkeypatch.setattr(ledger, "append", record_terminal)
        service = DaemonControlPlane(runtime=runtime, ledger=ledger)
        service.start()
        try:
            service.request_action(action, peer)
            assert started.wait(2)
            service.close_session(action.session_id, peer)
            release_executor.set()
            assert terminal_pending.wait(2)
            assert runtime.action_gateway.get_receipt(action.action_id).final_state is (
                ActionState.COMPLETED
            )
            assert projector.drain(2)
            assert store.query("execution_receipts", {"action_id": action.action_id}) == []
        finally:
            release_executor.set()
            release_ledger.set()
            service.close()
            assert projector.unsubscribe(timeout=2)

        rows = store.query("execution_receipts", {"action_id": action.action_id})
        events = bus.get_history(topic=EventTopics.ACTION_RECEIPT)
        durable = ledger.events(entity_kind="ACTION", entity_id=action.action_id)
        if commit_terminal:
            assert [row["final_state"] for row in rows] == ["ORPHANED"]
            assert [event.source for event in events] == ["rosclawd"]
            assert durable[-1].event_type == "ACTION_TERMINAL"
            assert events[0].payload == durable[-1].payload["receipt"]
        else:
            assert rows == []
            assert events == []
            assert all(event.event_type != "ACTION_TERMINAL" for event in durable)


def test_receipt_projection_reports_queue_overflow_and_bounded_shutdown():
    entered = threading.Event()
    release = threading.Event()

    class SlowIndex(InMemoryStructuredStore):
        def insert(self, table, record):
            entered.set()
            assert release.wait(5)
            return super().insert(table, record)

    bus = EventBus()
    store = SlowIndex()
    store.connect()
    projector = ReceiptProjector(bus, store, queue_capacity=1)
    projector.subscribe()
    try:
        bus.publish(Event(EventTopics.ACTION_RECEIPT, {"action_id": "active"}))
        assert entered.wait(2)
        bus.publish(Event(EventTopics.ACTION_RECEIPT, {"action_id": "queued"}))
        bus.publish(Event(EventTopics.ACTION_RECEIPT, {"action_id": "overflow"}))
        status = projector.status()
        assert status["pending"] == 2
        assert status["failed"] == 1
        assert status["last_failure"] == {"job_id": "overflow", "reason": "queue_full"}

        assert projector.unsubscribe(timeout=0.01) is False
        status = projector.status()
        assert status["pending"] == 1
        assert status["failed"] == 2
        assert status["last_failure"] == {"job_id": "queued", "reason": "shutdown"}
    finally:
        release.set()
        assert projector.unsubscribe(timeout=2) is True
    assert projector.unsubscribe() is True
    assert {row["action_id"] for row in store.query("execution_receipts", {})} == {"active"}


def test_receipt_projection_recovers_after_disk_full():
    class FailingIndex(InMemoryStructuredStore):
        def insert(self, table, record):
            if record["action_id"] == "disk-full":
                raise OSError(errno.ENOSPC, "index volume full")
            return super().insert(table, record)

    bus = EventBus()
    store = FailingIndex()
    store.connect()
    projector = ReceiptProjector(bus, store)
    projector.subscribe()
    try:
        bus.publish(Event(EventTopics.ACTION_RECEIPT, {"action_id": "disk-full"}))
        bus.publish(Event(EventTopics.ACTION_RECEIPT, {"action_id": "next"}))
        assert projector.drain(2)
        status = projector.status()
        assert status["pending"] == 0
        assert status["failed"] == 1
        assert status["last_failure"] == {"job_id": "disk-full", "reason": "OSError"}
        assert {row["action_id"] for row in store.query("execution_receipts", {})} == {"next"}
    finally:
        projector.unsubscribe()


def test_schemas_in_structured_store(tmp_path):
    """execution_receipts + lineage_edges exist in the SQLite schema set."""
    store = SQLiteStructuredStore(str(tmp_path / "k.sqlite"))
    store.connect()
    store.insert("execution_receipts", {"id": "r1", "action_id": "a1", "final_state": "SUCCEEDED"})
    store.insert(
        "lineage_edges",
        {
            "id": "l1",
            "from_type": "receipt",
            "from_id": "r1",
            "relation": "generated_from",
            "to_type": "action",
            "to_id": "a1",
        },
    )
    assert store.count("execution_receipts", {}) == 1
    assert store.count("lineage_edges", {}) == 1
    store.disconnect()
