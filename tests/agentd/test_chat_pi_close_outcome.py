"""The Python Native CLI reports close failures and preserves child outcomes."""

import asyncio
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from rosclaw import version_diag
from rosclaw.agentd import cli, onboarding, pi_config, service
from rosclaw.firstboot import os_isolation
from rosclaw.operatord.enrollment import IDENTITY_FILE


@pytest.fixture
def launch(tmp_path, monkeypatch):
    events = []
    ready = threading.Event()
    outcome = SimpleNamespace(child=0, close_error=None)
    home = tmp_path / "chat"
    (home / "run").mkdir(parents=True)
    (home / "run" / "pi-bridge.sock").touch()
    (home / "operatord").mkdir()
    (home / "operatord" / IDENTITY_FILE).touch()

    class Server:
        async def serve(self):
            self.loop = asyncio.get_running_loop()
            self.exit_requested = self.loop.create_future()
            ready.set()
            await self.exit_requested
            events.append("server stopped")

        @property
        def should_exit(self):
            return self.exit_requested.done()

        @should_exit.setter
        def should_exit(self, value):
            assert value is True
            self.loop.call_soon_threadsafe(self.exit_requested.set_result, None)

    server = Server()

    class FixtureService:
        def __init__(self, config, actual_home):
            assert actual_home == home

        def create_mission(self, goal, mode):
            return SimpleNamespace(mode=SimpleNamespace(value="SIMULATION"), mission_id="fixture")

        async def close(self):
            assert asyncio.get_running_loop() is server.loop
            assert server.should_exit
            events.append("service close")
            if outcome.close_error is not None:
                raise outcome.close_error

    def run_child(argv, *, env):
        assert argv[:4] == ["fixture-node", "fixture-entry", "--profile", "developer"]
        assert env["ROSCLAW_HOME"] == str(home)
        assert ready.wait(timeout=2)
        if isinstance(outcome.child, BaseException):
            raise outcome.child
        return outcome.child

    def start_managed_operator(argv, *, env, stdout, stderr):
        assert argv[3:5] == ["operatord", "start"]
        stdout.close()
        stderr.close()
        return SimpleNamespace(terminate=lambda: events.append("managed operator terminated"))

    monkeypatch.setattr(cli, "_native_runtime_available", lambda: True)
    monkeypatch.setattr(cli, "_find_pi_agent_entry", lambda **_: ("fixture-node", "fixture-entry"))
    monkeypatch.setattr(cli, "_route_internal_diagnostics_to_log", lambda *_a, **_k: None)
    monkeypatch.setattr(pi_config, "pi_model_configured", lambda _home: True)
    monkeypatch.setattr(version_diag, "is_stamped_install", lambda: False)
    monkeypatch.setattr(os_isolation, "probe_and_persist", lambda _home: None)
    monkeypatch.setattr(onboarding, "_write_retry_budget", lambda _home: None)
    monkeypatch.setattr(service, "AgentService", FixtureService)
    monkeypatch.setattr(service, "create_app", lambda _service: None)
    monkeypatch.setitem(
        sys.modules,
        "uvicorn",
        SimpleNamespace(Config=lambda *_a, **_k: None, Server=lambda _config: server),
    )
    monkeypatch.setattr(subprocess, "call", run_child)
    monkeypatch.setattr(subprocess, "Popen", start_managed_operator)

    outcome.invoke = lambda: cli.main(["--home", str(home), "chat"])
    outcome.events = events
    yield outcome
    if hasattr(server, "loop"):
        assert not server.loop.is_running()
        server.loop.close()


@pytest.mark.parametrize(
    ("child", "close_error", "expected"),
    [
        (0, None, 0),
        (0, RuntimeError, 2),
        (0, TimeoutError, 2),
        (7, RuntimeError, 7),
        (-9, RuntimeError, -9),
        (KeyboardInterrupt, None, 0),
        (KeyboardInterrupt, RuntimeError, 2),
    ],
)
def test_cli_exit_code_reports_close_error_without_overriding_child(
    launch, capsys, child, close_error, expected
):
    launch.child = KeyboardInterrupt() if child is KeyboardInterrupt else child
    if close_error is not None:
        launch.close_error = close_error("fixture close failed")

    assert launch.invoke() == expected
    assert launch.events == ["server stopped", "service close", "managed operator terminated"]
    stderr = capsys.readouterr().err
    if close_error is None:
        assert "内核关闭异常" not in stderr
    else:
        assert f"内核关闭异常：{close_error.__name__}: fixture close failed" in stderr


@pytest.mark.parametrize("child_error", [OSError, SystemExit])
def test_cli_preserves_original_exception_after_close_error(launch, capsys, child_error):
    original = child_error("fixture child failed")
    launch.child = original
    launch.close_error = RuntimeError("fixture close failed")

    with pytest.raises(child_error) as raised:
        launch.invoke()

    assert raised.value is original
    assert launch.events == ["server stopped", "service close", "managed operator terminated"]
    assert "内核关闭异常：RuntimeError: fixture close failed" in capsys.readouterr().err
