"""Lifecycle aliases have the same authority and semantics as rosclawd."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest

from rosclaw.daemon.client import DaemonClient, DaemonClientError, DaemonUnavailableError


@pytest.mark.parametrize(
    ("start", "stop"),
    [
        (("start",), ("runtime", "stop")),
        (("runtime", "start"), ("stop",)),
        (("run",), ("daemon", "stop")),
    ],
)
def test_single_daemon_subprocess(tmp_path, start, stop):
    home = tmp_path / "h"
    home.mkdir(mode=0o700)
    path = home / "run" / "d.sock"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROSCLAW_")}
    env.update(ROSCLAW_HOME=str(home))
    cmd = [sys.executable, "-m", "rosclaw.entrypoint"]
    address = ["--socket", str(path)]
    serve = [*address, "--robot-id", "universal_robots_ur5e", "--log-level", "ERROR"]

    def call(*args):
        return subprocess.run([*cmd, *args], env=env, text=True, capture_output=True, timeout=20)

    process = subprocess.Popen([*cmd, *start, *serve], env=env)
    try:
        client = DaemonClient(socket_path=path, timeout_sec=2.0)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            assert process.poll() is None
            try:
                owner = client.get_runtime_status()
                break
            except DaemonUnavailableError:
                time.sleep(0.05)
        else:
            pytest.fail("No daemon")
        assert owner["southbound_owner"] == "rosclawd"
        assert owner["supervision_state"] == "DISARMED"
        assert owner["daemon_pid"] == process.pid
        assert owner["robot_id"] == "universal_robots_ur5e"
        assert not (home / "runtime.pid").exists()
        duplicate = call("start", *serve)
        assert duplicate.returncode == 1
        assert "LEDGER_ALREADY_OWNED" in duplicate.stderr
        assert "Traceback" not in duplicate.stderr
        check = call("runtime", "status", *address, "--json")
        assert check.returncode == 0, check.stderr
        status = json.loads(check.stdout)
        assert status["daemon_instance_id"] == owner["daemon_instance_id"]
        assert status["running"] is True
        result = call(*stop, *address, "--json")
        assert result.returncode == 0, result.stderr
        reply = json.loads(result.stdout)
        assert reply.pop("daemon_peer")["pid"] == process.pid
        assert reply == {"shutdown_requested": True}
        assert process.wait(timeout=10) == 0
        assert not path.exists()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


@pytest.mark.parametrize(
    "reply", [{}, {"shutdown_requested": False}, {"shutdown_requested": 1}, {"stopped": True}]
)
def test_shutdown_must_be_acknowledged(monkeypatch, reply):
    client = DaemonClient()
    monkeypatch.setattr(client, "call", lambda method: reply)
    with pytest.raises(DaemonClientError) as err:
        client.shutdown()
    assert err.value.code == "INVALID_RESPONSE"


@pytest.mark.parametrize("command", [["run"], ["start"], ["runtime", "start"]])
def test_removed_options_cannot_be_ignored(monkeypatch, command):
    from rosclaw import entrypoint

    monkeypatch.setattr(
        "rosclaw.daemon.cli.run_daemon", lambda **kw: pytest.fail("invalid daemon start")
    )
    monkeypatch.setattr(
        "rosclaw.core.runtime.Runtime", lambda *a, **kw: pytest.fail("second runtime")
    )
    monkeypatch.setattr(sys, "argv", ["rosclaw", *command, "--swarm"])
    with pytest.raises(SystemExit) as error:
        entrypoint.main()
    assert error.value.code == 2


def test_restart_cannot_stop_or_start(monkeypatch, tmp_path, capsys):
    from rosclaw import entrypoint

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setattr(os, "kill", lambda *args: pytest.fail("PID signal"))
    monkeypatch.setattr(
        "rosclaw.core.runtime.Runtime", lambda *a, **kw: pytest.fail("second runtime")
    )
    monkeypatch.setattr("rosclaw.daemon.cli.run_daemon", lambda **kw: pytest.fail("daemon start"))
    monkeypatch.setattr(DaemonClient, "shutdown", lambda self: pytest.fail("daemon shutdown"))
    monkeypatch.setattr(sys, "argv", ["rosclaw", "restart"])
    assert entrypoint.main() == 2
    assert "daemon serve" in capsys.readouterr().err


@pytest.mark.parametrize(
    "options",
    [["--timeout", "inf"], ["--timeout", "nan"], ["--timeout", "-1"], ["--timeout", "1e50"], []],
)
def test_invalid_client_configuration_never_contacts_daemon(monkeypatch, options, capsys):
    from rosclaw.daemon.cli import dispatch_daemon_argv

    if not options:
        monkeypatch.setenv("ROSCLAW_DAEMON_UID", "invalid")
    monkeypatch.setattr(DaemonClient, "shutdown", lambda self: pytest.fail("daemon shutdown"))
    assert dispatch_daemon_argv(["stop", *options, "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "INVALID_DAEMON_CONFIGURATION"


def test_estop_has_bounded_fallback_timeout(monkeypatch, capsys):
    from rosclaw.daemon.cli import dispatch_daemon_argv

    calls = []

    def call(self, method, params, *, timeout_sec):
        calls.append((method, timeout_sec))
        raise DaemonUnavailableError("TEST", "test")

    monkeypatch.setattr(DaemonClient, "call", call)
    assert (
        dispatch_daemon_argv(
            ["daemon", "emergency-stop", "--reason", "test", "--timeout", "inf", "--json"]
        )
        == 3
    )
    assert calls == [("safety.emergency_stop", 5.0)]
    assert json.loads(capsys.readouterr().out)["stopped"] is False


def test_estop_misconfigured_identity_reports_warning(monkeypatch, capsys):
    from rosclaw.daemon.cli import dispatch_daemon_argv

    monkeypatch.setenv("ROSCLAW_DAEMON_UID", "invalid")
    monkeypatch.setattr(DaemonClient, "call", lambda *a, **kw: pytest.fail("bad identity"))
    assert dispatch_daemon_argv(["daemon", "emergency-stop", "--reason", "test", "--json"]) == 3
    reply = json.loads(capsys.readouterr().out)
    assert reply["request_dispatched"] is False
    assert reply["stopped"] is False
    assert "E-stop" in reply["message"]
