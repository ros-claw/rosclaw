"""Verify transcript ownership before the Native bridge grants a mission lease."""

import json
import socketserver
import subprocess
import threading
import uuid

import pytest

from rosclaw.agentd.pi_entry import find_pi_agent_entry
from tests.agentd.test_n1_single_workspace import _prepare_home

pytestmark = pytest.mark.skipif(not find_pi_agent_entry(), reason="Native Agent dist is not built")


@pytest.mark.parametrize("continue_recent", [False, True])
def test_native_startup_refuses_a_second_writer_before_mission_attach(tmp_path, continue_recent):
    home, env = _prepare_home(tmp_path, "http://127.0.0.1:1/v1")
    workdir = tmp_path / "workspace"
    workdir.mkdir()
    session_id = str(uuid.uuid4())
    session_dir = home / "agent" / "sessions"
    session_dir.mkdir()
    transcript = session_dir / f"2026-12-02T00-00-00-000Z_{session_id}.jsonl"
    transcript.write_text(
        json.dumps(
            {
                "type": "session",
                "id": session_id,
                "version": 3,
                "timestamp": "2026-12-02T00:00:00.000Z",
                "cwd": str(workdir),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    original_arrived = threading.Event()
    release_original = threading.Event()
    bind_requests = []

    class Bridge(socketserver.StreamRequestHandler):
        def handle(self):
            request = json.loads(self.rfile.readline())
            if request["method"] == "pi.session.bind":
                bind_requests.append(request["params"]["pi_session_id"])
                if len(bind_requests) == 1:
                    original_arrived.set()
                    release_original.wait(timeout=15)
            self.wfile.write(b'{"ok":false,"code":"FIXTURE_REFUSED"}\n')

    socket_path = str(home / "run" / "pi-bridge.sock")
    node, entry = find_pi_agent_entry()
    common = [node, entry, "--workspace", str(workdir), "--mission", "fixture-mission", "--print"]
    explicit = [*common, "--resume-path", str(transcript)]
    contender = [*common, "--continue"] if continue_recent else explicit
    with socketserver.ThreadingUnixStreamServer(socket_path, Bridge) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with subprocess.Popen(
                explicit, cwd=workdir, env=env, stderr=subprocess.PIPE
            ) as original:
                try:
                    assert original_arrived.wait(timeout=10)
                    snapshot = transcript.read_bytes()
                    refused = subprocess.run(
                        contender,
                        cwd=workdir,
                        env=env,
                        capture_output=True,
                        timeout=10,
                    )
                    assert refused.returncode == 2
                    assert b"SESSION_IN_USE" in refused.stderr
                    assert bind_requests == [session_id]
                    assert transcript.read_bytes() == snapshot
                finally:
                    release_original.set()
                    assert original.wait(timeout=10) == 2
            # Startup refusal disposes the original writer. A subsequent process
            # can resume the same file and reach the bridge again.
            resumed = subprocess.run(
                explicit,
                cwd=workdir,
                env=env,
                capture_output=True,
                timeout=10,
            )
            assert resumed.returncode == 2
            assert b"FIXTURE_REFUSED" in resumed.stderr
            assert bind_requests == [session_id, session_id]
        finally:
            server.shutdown()
            thread.join(timeout=5)
