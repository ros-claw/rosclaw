"""Fleet coverage requires one observed stop per registered body."""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
from unittest.mock import patch

import pytest

from rosclaw.daemon.protocol import receive_frame
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane
from rosclaw.entrypoint import main
from tests.daemon.test_cli import _runtime
from tests.daemon.test_stop_surfaces import Driver


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.delenv("ROSCLAW_DAEMON_SOCKET", raising=False)
    running = []

    def daemon(robot_id, name, driver=None):
        runtime = _runtime()
        runtime.config.robot_id = robot_id
        driver = driver or Driver()
        runtime.register_driver("arm", driver)
        server = RosclawDaemon(
            service=DaemonControlPlane(runtime=runtime),
            socket_path=tmp_path / name,
        )
        server.start()
        running.append(server)
        return driver

    yield daemon
    for server in running:
        server.stop()


def registry(home, *ids):
    data = {
        "current_body_id": ids[0],
        "bodies": {
            key: {"body_id": key, "profile_id": "test", "path": f"bodies/{key}"} for key in ids
        },
    }
    (home / "body_registry.yaml").write_text(json.dumps(data))


def stop(home, capsys, *names, code=1):
    args = ["fleet", "stop", "--workspace", str(home), "--json"]
    for name in names:
        args.extend(["--socket", str(home / name)])
    with patch.object(sys, "argv", ["rosclaw", *args]):
        assert main() == code
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is (code == 0)
    assert result["physical_stop_observed"] is (code == 0)
    assert result["usable_for_real_execution"] is False
    assert "authenticated_peer" not in str(result)
    if code:
        assert "physical E-stop" in result["message"]
    return result


def test_distinct_daemons_receive_one_concurrent_stop_each(tmp_path, capsys, fleet):
    registry(tmp_path, "left", "right")
    rendezvous = threading.Barrier(2)

    class Waiting(Driver):
        def emergency_stop(self):
            rendezvous.wait(timeout=2)
            return super().emergency_stop()

    a = fleet("left", "a", Waiting())
    b = fleet("right", "b", Waiting())
    result = stop(tmp_path, capsys, "a", "a", "b", code=0)
    assert result["confirmed"] == ["left", "right"]
    assert result["unconfirmed"] == []
    assert len(result["results"]) == 2
    assert a.calls == b.calls == 1


def test_wrong_and_missing_daemons_do_not_count(tmp_path, capsys, fleet):
    registry(tmp_path, "left", "right")
    a = fleet("left", "a")
    b = fleet("other", "b")
    result = stop(tmp_path, capsys, "a", "b", "missing")
    assert result["confirmed"] == ["left"]
    assert result["unconfirmed"] == ["right"]
    assert result["unexpected"] == ["other"]
    assert result["results"][2]["error_code"] == "DAEMON_UNAVAILABLE"
    assert a.calls == b.calls == 1


def test_duplicate_body_identity_is_ambiguous(tmp_path, capsys, fleet):
    registry(tmp_path, "left")
    a = fleet("left", "a")
    b = fleet("left", "b")
    result = stop(tmp_path, capsys, "a", "b")
    assert result["duplicates"] == result["unconfirmed"] == ["left"]
    assert result["confirmed"] == []
    assert a.calls == b.calls == 1


@pytest.mark.parametrize("invalid", ["empty", "syntax", "fifo"])
def test_default_socket_still_stopped_if_registry_unusable(
    tmp_path, capsys, fleet, invalid, monkeypatch
):
    body = fleet("left", "run/rosclawd.sock")
    decoy = fleet("other", "other")
    monkeypatch.setenv("ROSCLAW_DAEMON_SOCKET", str(tmp_path / "other"))
    inventory = tmp_path / "body_registry.yaml"
    if invalid == "syntax":
        inventory.write_text("broken: [")
    if invalid == "fifo":
        os.mkfifo(inventory)
    result = stop(tmp_path, capsys)
    assert result["registry_error"] == (
        "EMPTY_REGISTRY" if invalid == "empty" else "REGISTRY_UNAVAILABLE"
    )
    assert body.calls == 1 and decoy.calls == 0


def test_lost_reply_still_stops_peer_without_resubmitting(tmp_path, capsys, fleet):
    registry(tmp_path, "left", "right")
    peer = fleet("right", "b")
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(tmp_path / "a"))
        os.chmod(tmp_path / "a", 0o600)
        listener.listen()
        listener.settimeout(2)
        received = []

        def drop():
            connection, _ = listener.accept()
            with connection:
                received.append(receive_frame(connection)["method"])

        worker = threading.Thread(target=drop)
        worker.start()
        try:
            result = stop(tmp_path, capsys, "a", "b")
        finally:
            worker.join(3)
        assert received == ["safety.emergency_stop"]
        assert result["results"][0]["error_code"] == "OUTCOME_UNKNOWN"
        assert result["confirmed"] == ["right"]
        assert result["unconfirmed"] == ["left"]
        assert peer.calls == 1
