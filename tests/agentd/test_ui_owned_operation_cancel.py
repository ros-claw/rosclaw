"""The Native editor can cancel only its authenticated, current-turn receipt."""

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from rosclaw.agentd.pi_bridge.server import PiBridgeServer
from rosclaw.agentd.pi_entry import find_pi_agent_entry
from rosclaw.sim import render as sim_render
from tests.agentd.test_h1_native_work import _DirectWorkFake, _Handler, _prepare_home
from tests.agentd.test_pi_tool_bridge import _request, _setup
from tests.agentd.test_product_journey import (
    PtySession,
    _chunk,
    _decision_messages,
    _sse,
    _tool_call_frames,
)


async def test_owned_editor_stop_leaves_previous_turn_process_running(tmp_path):
    service, mission = await _setup(tmp_path)
    bridge = PiBridgeServer(service, tmp_path / "pi-bridge.sock")
    mission_id = mission.mission_id
    pid, uid = os.getpid(), os.getuid()
    bridge._bindings.acquire_lease(
        mission_id=mission_id, pi_session_id="pi_1", owner_pid=pid, owner_uid=uid
    )
    service._task_kernel.ensure_task_for_effect(
        mission_id=mission_id,
        session_ref="pi_1",
        backend_native_id="test",
        cwd=str(tmp_path),
        mode="SIMULATION",
        body_id=mission.body_binding.body_id,
    )

    async def call(method, params, *, peer=pid):
        return await bridge._dispatch(
            f"user:local:{uid}", peer, method, {"token": service.control_token, **params}
        )

    async def record(text):
        result = await call(
            "pi.turn.record", {"pi_session_id": "pi_1", "text": text, "source": "interactive"}
        )
        return result["turn"]["turn_id"]

    async def start_result(turn, key, *, peer=pid):
        params = _request(
            "rosclaw_process_start",
            mission=mission_id,
            idem=key,
            arguments={"command": "exec sleep 60"},
        ).model_dump()
        result = await call("pi.tools.execute", {"request": params, "ui_turn_id": turn}, peer=peer)
        assert result["ok"], result
        return result["result"]

    render = subprocess.Popen(["sleep", "60"], start_new_session=True)
    sim_render._track_render_proc(render)
    try:
        first = await record("first task instruction")
        previous = (await start_result(first, "previous_turn_operation"))["ui_operation_receipt"]
        foreign_replay = await start_result(first, "previous_turn_operation", peer=pid + 1)
        assert foreign_replay["details"]["operation_id"] == previous["operation_id"]
        assert "ui_operation_receipt" not in foreign_replay
        second = await record("second instruction for the same task")
        replay = await start_result(second, "previous_turn_operation")
        assert replay["ui_operation_receipt"] == previous
        current = (await start_result(second, "current_turn_operation"))["ui_operation_receipt"]
        assert previous["task_id"] == current["task_id"]
        assert (await call("pi.op.cancel_owned", previous))["code"] == "OWNERSHIP_STALE"
        assert (await call("pi.op.cancel_owned", current, peer=pid + 1))[
            "code"
        ] == "CALLER_MISMATCH"
        altered = {**current, "operation_id": previous["operation_id"]}
        assert (await call("pi.op.cancel_owned", altered))["code"] == "OWNERSHIP_MISMATCH"

        result = await call("pi.op.cancel_owned", current)
        assert result["ok"] and result["operations_cancelled"] == 1
        ops = service._operation_manager
        assert ops.get(current["operation_id"])["state"] == "CANCELLED"
        assert ops.get(previous["operation_id"])["state"] == "RUNNING"
        assert render.poll() is None

        bridge._bindings.acquire_lease(
            mission_id=mission_id, pi_session_id="pi_1", owner_pid=pid, owner_uid=uid
        )
        replay_after_reacquire = await start_result(second, "current_turn_operation")
        assert "ui_operation_receipt" not in replay_after_reacquire
        assert (await call("pi.op.cancel_owned", current))["code"] == "OWNERSHIP_MISMATCH"
    finally:
        try:
            await service.close()
            assert render.poll() is None
        finally:
            sim_render._untrack_render_proc(render)
            render.terminate()
            render.wait(timeout=5)


@pytest.mark.skipif(not find_pi_agent_entry(), reason="the pinned Native Agent must be built")
@pytest.mark.parametrize("key", ["escape", "ctrl+c"])
def test_native_editor_cancels_current_process_without_touching_previous_turn(tmp_path, key):
    entered = threading.Event()
    release = threading.Event()

    class Model(_DirectWorkFake):
        def answer(self, body):
            if not body.get("stream"):
                return super().answer(body)
            messages = _decision_messages(body.get("messages", []))
            user = [message for message in messages if message.get("role") == "user"][-1]
            is_second = "second inert process" in str(user.get("content", ""))
            if messages[-1].get("role") == "tool":
                if is_second:
                    entered.set()
                    release.wait(20)
                text = "second process started" if is_second else "first process started"
                frames = [_sse(_chunk(text)), _sse(_chunk("", "stop"))]
            else:
                call = "process_second" if is_second else "process_first"
                frames = _tool_call_frames(
                    call, "process_start", json.dumps({"command": "exec sleep 90"})
                )
            return b"".join([*frames, b"data: [DONE]\n\n"])

    server = ThreadingHTTPServer(("127.0.0.1", 0), type("Handler", (_Handler,), {"fake": Model()}))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    home, env = _prepare_home(tmp_path, f"http://127.0.0.1:{server.server_address[1]}/v1")
    if key == "ctrl+c":
        (home / "agent" / "keybindings.json").write_text(
            json.dumps({"app.interrupt": "ctrl+c", "app.clear": "ctrl+u"}), encoding="utf-8"
        )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = PtySession(
        [sys.executable, "-m", "rosclaw.entrypoint", "chat"],
        env,
        log_path=tmp_path / "pty.log",
        cwd=workspace,
    )
    database = home / "agentd" / "missions.db"

    def operations():
        with sqlite3.connect(database) as connection:
            return connection.execute(
                "SELECT operation_id, state FROM operations ORDER BY started_at"
            ).fetchall()

    try:
        session.expect(b"ROSClaw Native Agent", timeout=20)
        session.send("Start first inert process for this task\r")
        session.expect(b"first process started", timeout=20)
        (first,) = operations()
        assert first[1] == "RUNNING"
        session.send("Continue this task and start the second inert process\r")
        assert entered.wait(20), session.clean[-1200:]
        first, second = operations()
        assert first[1] == second[1] == "RUNNING"

        if key == "escape":
            # Default Ctrl-C clears the editor, including while a model is busy.
            session.send("draft before clear")
            session.expect(b"draft before clear", timeout=5)
            session.send("\x03")
            session.send("editor remains active")
            session.expect(b"editor remains active", timeout=5)
            assert operations() == [first, second]

        marker = len(session.clean)
        session.send("\x1b" if key == "escape" else "\x03")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and operations()[1][1] != "CANCELLED":
            time.sleep(0.05)
        assert operations() == [first, (second[0], "CANCELLED")]
        session.expect("后台操作".encode(), after=marker, timeout=5)
        session.expect(b"CANCELLED", after=marker, timeout=5)
    finally:
        release.set()
        session.stop()
        server.shutdown()
        server.server_close()
