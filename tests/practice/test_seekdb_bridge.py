"""Tests for the ROSClaw -> rosclaw_practice SeekDB bridge."""

import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

pytest.importorskip("rosclaw_practice")

from rosclaw.core.types import PraxisEvent, RobotState
from rosclaw.practice.seekdb_bridge import SeekDBBridge


@pytest.fixture
def robot_state():
    return RobotState(
        timestamp=1.0,
        joint_positions=np.array([0.1, 0.2, 0.3]),
        joint_velocities=np.array([0.0, 0.0, 0.0]),
        joint_torques=np.array([0.0, 0.0, 0.0]),
        joint_names=["j1", "j2", "j3"],
    )


@pytest.fixture
def praxis_event(robot_state):
    return PraxisEvent(
        event_id="evt_123",
        event_type="success",
        timestamp=1718875200.0,
        robot_id="ur5e_lab_01",
        agent_instruction="抓取红色水杯",
        cot_trace=["检测目标", "规划路径", "执行抓取"],
        initial_state=robot_state,
        final_state=robot_state,
        trajectory=[[0.1, 0.2], [0.2, 0.3]],
        mcap_path="/data/rosclaw/mcap/evt_123/evt_123.mcap",
        error_details=None,
        duration_sec=1.5,
        metadata={"reward": 1.0},
    )


class TestSeekDBBridge:
    def test_convert_maps_fields(self, praxis_event):
        bridge = SeekDBBridge()
        converted = bridge._convert(praxis_event)

        assert converted.practice_id == "evt_123"
        assert converted.timestamp == "2024-06-20T09:20:00Z"
        assert converted.robot_id == "ur5e_lab_01"
        assert converted.cognitive_context.semantic_intent == "抓取红色水杯"
        assert converted.cognitive_context.llm_cot == "检测目标\n规划路径\n执行抓取"
        assert converted.physical_feedback.status == "SUCCESS"
        assert converted.physical_feedback.reward == 1.0
        assert converted.physical_feedback.error_log == ""
        assert converted.data_pointers.mcap_path == "/data/rosclaw/mcap/evt_123/evt_123.mcap"

    def test_convert_default_reward_and_empty_mcap(self, robot_state):
        event = PraxisEvent(
            event_id="evt_456",
            event_type="failure",
            timestamp=0.0,
            robot_id="ur5e_lab_02",
            agent_instruction="插入U盘",
            cot_trace=[],
            initial_state=robot_state,
            final_state=None,
            trajectory=[],
            mcap_path=None,
            error_details="gripper fault",
            duration_sec=0.0,
            metadata={},
        )
        bridge = SeekDBBridge()
        converted = bridge._convert(event)

        assert converted.physical_feedback.status == "FAILURE"
        assert converted.physical_feedback.reward == 0.0
        assert converted.physical_feedback.error_log == "gripper fault"
        assert converted.data_pointers.mcap_path == ""

    def test_commit_posts_to_seekdb(self, praxis_event):
        bridge = SeekDBBridge()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = b""

        with patch("requests.post", return_value=mock_response) as mock_post:
            bridge.commit(praxis_event)

        mock_post.assert_called_once()
        call_kwargs = mock_post.call_args.kwargs
        assert call_kwargs["json"]["table"] == "praxis_events"
        assert call_kwargs["json"]["data"]["practice_id"] == "evt_123"
        assert call_kwargs["timeout"] == 2.0

    def test_commit_fallback_on_failure(self, praxis_event):
        fallback_dir = tempfile.mkdtemp()
        bridge = SeekDBBridge(fallback_dir=fallback_dir)

        with patch("requests.post", side_effect=ConnectionError(" SeekDB offline")):
            bridge.commit(praxis_event)

        fallback_files = [f for f in os.listdir(fallback_dir) if f.endswith(".json")]
        assert len(fallback_files) == 1

        with open(os.path.join(fallback_dir, fallback_files[0]), encoding="utf-8") as f:
            saved = json.load(f)

        assert saved["practice_id"] == "evt_123"
        assert saved["physical_feedback"]["status"] == "SUCCESS"

        os.remove(os.path.join(fallback_dir, fallback_files[0]))
        os.rmdir(fallback_dir)

    @pytest.mark.asyncio
    async def test_commit_async(self, praxis_event):
        bridge = SeekDBBridge()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = b""

        with patch("requests.post", return_value=mock_response) as mock_post:
            await bridge.commit_async(praxis_event)

        mock_post.assert_called_once()

    def test_commit_with_outbox_enqueues_without_http(self, praxis_event, tmp_path):
        from rosclaw.storage.outbox import OutboxStore

        outbox = OutboxStore(db_path=str(tmp_path / "outbox.sqlite"))
        # Defer background draining so pending-row assertions cannot race it.
        # close() still exercises the real worker flush and stop, under HTTP isolation.
        with (
            patch("rosclaw.storage.outbox.OutboxWorker.start", autospec=True),
            patch("requests.post") as mock_post,
        ):
            bridge = None
            try:
                bridge = SeekDBBridge(outbox=outbox)
                bridge.commit(praxis_event)
                mock_post.assert_not_called()
                stats = outbox.stats()
                assert stats["total"] == 1
                assert stats["pending"] == 1
            finally:
                try:
                    if bridge is not None:
                        bridge.close()
                finally:
                    outbox.close()

    def test_bridge_owned_worker_uses_custom_interval_and_batch_size(self, tmp_path):
        from rosclaw.storage.outbox import OutboxStore

        outbox = OutboxStore(db_path=str(tmp_path / "outbox.sqlite"))
        bridge = SeekDBBridge(
            outbox=outbox,
            outbox_interval_sec=2.5,
            outbox_batch_size=42,
        )
        try:
            assert bridge._owned_worker is not None
            assert bridge._owned_worker._interval_sec == 2.5
            assert bridge._owned_worker._batch_size == 42
        finally:
            bridge.close()
            outbox.close()


@pytest.mark.parametrize("fault", ["offline", "redirect", "accepted", "rejected"])
def test_failed_http_cannot_become_a_delivered_receipt(tmp_path, praxis_event, caplog, fault):
    from rosclaw.storage.outbox import OutboxStore, OutboxWorker

    store = OutboxStore(str(tmp_path / "queue"))
    fallback = tmp_path / "json"
    try:
        with patch.object(OutboxWorker, "start"), patch("requests.post") as post:
            bridge = SeekDBBridge(
                seekdb_url="http://adapter.invalid/a", fallback_dir=str(fallback), outbox=store
            )
            try:
                if fault == "offline":
                    post.side_effect = ConnectionError("private_endpoint")
                else:
                    post.return_value.status_code = {"redirect": 307, "accepted": 202, "rejected": 200}[fault]
                    post.return_value.content = b'{"success":false}'
                bridge.commit(praxis_event)
                assert bridge._owned_worker.flush() == 1
                assert store.stats()["retry"] == 1 and store.stats()["delivered"] == 0
                assert not list(fallback.glob("*.json"))
                [first] = store.records()
                assert "private_endpoint" not in caplog.text + str(first.error_log)
                post.side_effect = None
                post.return_value.status_code = 201
                post.return_value.content = b'{"success":true}'
                store.wake_retries("seekdb_http", {first.id})
                assert bridge._owned_worker.flush() == 1
                assert store.stats()["delivered"] == 1 and post.call_count == 2
                first_call, second_call = post.call_args_list
                assert first_call == second_call
                assert first_call.kwargs["allow_redirects"] is False
                assert first_call.kwargs["headers"]["Idempotency-Key"]
            finally:
                bridge.close()
    finally:
        store.close()


def test_shared_queue_rejects_another_http_endpoint(tmp_path, praxis_event):
    from rosclaw.storage.outbox import OutboxStore, OutboxWorker

    with patch.object(OutboxWorker, "start"), patch("requests.post") as post:
        path = str(tmp_path / "queue")
        store = OutboxStore(path)
        first = SeekDBBridge(seekdb_url="https://adapter.invalid/team-a", outbox=store)
        first.commit(praxis_event)
        store.close()
        store = OutboxStore(path)
        try:
            with pytest.raises(ValueError, match="destination"):
                SeekDBBridge(seekdb_url="https://adapter.invalid/team-b", outbox=store)
            assert store.stats()["pending"] == 1
            post.return_value.status_code = 200
            post.return_value.content = b""
            bridge = SeekDBBridge(seekdb_url="https://ADAPTER.INVALID:443/team-a/", outbox=store)
            bridge.close()
            assert store.stats()["delivered"] == 1
            post.assert_called_once()
        finally:
            store.close()


def test_foreign_worker_cannot_drain_practice(tmp_path):
    from rosclaw.storage.outbox import OutboxStore, OutboxWorker

    store = OutboxStore(str(tmp_path / "queue"))
    worker = OutboxWorker(store, MagicMock(), target="active_projection")
    try:
        with pytest.raises(ValueError, match="worker"):
            SeekDBBridge(outbox=store, outbox_worker=worker)
    finally:
        store.close()


def test_loopback_adapter_ack_loss_and_redirect_do_not_duplicate_effects(tmp_path, praxis_event):
    import socket
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from rosclaw.storage.outbox import OutboxStore, OutboxWorker

    attempts, writes = [], {}

    class Adapter(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            key = self.headers["Idempotency-Key"]
            payload = self.rfile.read(int(self.headers["Content-Length"]))
            attempts.append((self.path, key, payload))
            if len(attempts) == 1:
                writes[key] = payload
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
                return
            if len(attempts) == 2:
                self.send_response(307)
                self.send_header("Location", "/other-site")
            elif writes.get(key) == payload:
                self.send_response(200)
            else:
                writes[key] = payload
                self.send_response(409)
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Adapter) as server:
        target = f"http://127.0.0.1:{server.server_port}/site-a"
        task = threading.Thread(target=server.serve_forever, daemon=True)
        task.start()
        try:
            with patch.object(OutboxWorker, "start"):
                for attempt in range(3):
                    store = OutboxStore(str(tmp_path / "queue"))
                    bridge = SeekDBBridge(seekdb_url=target, outbox=store)
                    try:
                        bridge.commit(praxis_event)
                        [event] = store.records()
                        store.wake_retries("seekdb_http", {event.id})
                        assert bridge._owned_worker.flush() == 1
                        assert store.stats()["delivered"] == int(attempt == 2)
                        assert store.stats()["retry"] == int(attempt != 2)
                    finally:
                        bridge.close()
                        store.close()
        finally:
            server.shutdown()
            task.join(2)
    assert len(attempts) == 3 and len(writes) == 1
    assert attempts == [attempts[0]] * 3
    assert attempts[0][0] == "/site-a/api/v1/insert"
    assert json.loads(attempts[0][2])["data"]["practice_id"] == praxis_event.event_id


def test_fallback_only_retries_at_original_destination_and_cannot_escape(tmp_path, praxis_event):
    from dataclasses import replace

    from rosclaw.practice.storage.fallback_sync import FallbackSync

    event = replace(praxis_event, event_id="../other")
    a, b = "http://adapter.invalid/a", "http://adapter.invalid/b"
    pending = tmp_path / "pending"
    bridge = SeekDBBridge(seekdb_url=a, fallback_dir=str(pending))
    with patch("requests.post") as post:
        post.side_effect = ConnectionError("private")
        bridge.commit(event)
        bridge.commit(event)
        assert not (tmp_path / "other.json").exists()
        [original] = pending.glob("*.json")
        assert json.loads(original.read_bytes())["practice_id"] == event.event_id
        assert FallbackSync(b, pending).sync()["failed"] == 1
        assert post.call_count == 2
        post.side_effect = None
        post.return_value.status_code = 200
        post.return_value.content = b'{"success":true}'
        assert FallbackSync(a, pending).sync()["success"] == 1
        assert post.call_args_list == [post.call_args_list[0]] * 3
        assert not original.exists()
