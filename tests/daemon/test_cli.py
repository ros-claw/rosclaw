"""CLI tests for the lightweight ``rosclaw daemon`` dispatcher."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import rosclaw.daemon.cli as daemon_cli
import rosclaw.daemon.service as daemon_service
from rosclaw.core.runtime import Runtime, RuntimeConfig
from rosclaw.daemon.cli import _any_effective_access, _parse_octal_mode, dispatch_daemon_argv
from rosclaw.daemon.ledger import DaemonLedger, LedgerIntegrityError
from rosclaw.daemon.server import RosclawDaemon
from rosclaw.daemon.service import DaemonControlPlane


def _runtime() -> Runtime:
    return Runtime(
        RuntimeConfig(
            robot_id="cli-test",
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


def test_active_handoff_is_available_from_daemon_cli(tmp_path: Path, capsys) -> None:
    socket_path = tmp_path / "rosclawd.sock"
    daemon = RosclawDaemon(service=DaemonControlPlane(runtime=_runtime()), socket_path=socket_path)
    daemon.start()
    try:
        args = ["daemon", "action-status", "--active-for-body", "cli-test"]
        assert dispatch_daemon_argv([*args, "--socket", str(socket_path), "--json"]) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["body_id"] == "cli-test" and data["active_actions"] == []
        with pytest.raises(SystemExit):
            dispatch_daemon_argv([*args, "ambiguous-action-id"])
    finally:
        daemon.stop()


def test_daemon_status_fast_path_returns_json(
    tmp_path: Path,
    capsys,
) -> None:
    socket_path = tmp_path / "rosclawd.sock"
    daemon = RosclawDaemon(
        service=DaemonControlPlane(runtime=_runtime()),
        socket_path=socket_path,
    )
    daemon.start()
    try:
        result = dispatch_daemon_argv(["daemon", "status", "--socket", str(socket_path), "--json"])
    finally:
        daemon.stop()

    payload = json.loads(capsys.readouterr().out)
    assert result == 0
    assert payload["running"] is True
    assert payload["southbound_owner"] == "rosclawd"


def test_sigterm_does_not_reenter_the_daemon_shutdown_event(tmp_path, monkeypatch):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    probe = textwrap.dedent("""
        import os
        import signal

        from rosclaw.daemon.cli import main
        from rosclaw.daemon.server import RosclawDaemon

        original_start = RosclawDaemon.start

        def start_with_signal(server):
            original_start(server)
            original_wait = server._shutdown.wait

            def wait_with_signal(timeout):
                server._shutdown.wait = original_wait
                # Interrupt the foreground while it owns the Event condition.
                with server._shutdown._cond:
                    os.kill(os.getpid(), signal.SIGTERM)
                return original_wait(timeout)

            server._shutdown.wait = wait_with_signal

        RosclawDaemon.start = start_with_signal
        raise SystemExit(main(["--robot-id", "shutdown-fixture"]))
    """)
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=6, check=False
    )
    assert result.returncode == 0, result.stderr


def test_daemon_status_missing_socket_fails_closed(
    tmp_path: Path,
    capsys,
) -> None:
    result = dispatch_daemon_argv(
        [
            "daemon",
            "status",
            "--socket",
            str(tmp_path / "missing.sock"),
            "--json",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert result == 2
    assert payload["ok"] is False
    assert payload["error"]["code"] == "DAEMON_UNAVAILABLE"


def test_daemon_security_check_same_uid_and_readable_ledger_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    socket_path = tmp_path / "run" / "rosclawd.sock"
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    monkeypatch.setenv("ROSCLAW_DAEMON_UID", str(os.geteuid()))
    with DaemonLedger(database, key_path=key) as ledger:
        daemon = RosclawDaemon(
            service=DaemonControlPlane(runtime=_runtime(), ledger=ledger),
            socket_path=socket_path,
        )
        daemon.start()
        try:
            result = dispatch_daemon_argv(
                ["daemon", "security-check", "--socket", str(socket_path), "--json"]
            )
        finally:
            daemon.stop()

    payload = json.loads(capsys.readouterr().out)
    assert result == 3
    assert payload["schema_version"] == "rosclaw.daemon.security_check.v2"
    assert payload["process_separated"] is False
    assert payload["privilege_separated"] is False
    assert payload["daemon_observed_client"] is True
    assert payload["daemon_peer_matches_status"] is True
    assert payload["daemon_uid_pinned"] is True
    assert payload["daemon_uid_pin_matches"] is True
    assert payload["socket_owner_matches_daemon"] is True
    assert payload["socket_client_read_write"] is True
    assert payload["runtime_directory_owner_trusted"] is True
    assert payload["ledger_integrity_verified"] is True
    assert payload["ledger_write_available"] is True
    assert payload["ledger_state_private"] is False
    assert set(payload["ledger_state_client_accessible"]) == {
        str(database.resolve()),
        str(database.resolve()) + ".anchor",
        str(key.resolve()),
    }
    assert payload["boundary_ready"] is False
    assert {"process_separated", "privilege_separated", "ledger_state_private"} <= set(
        payload["boundary_blockers"]
    )
    assert "daemon_uid_pinned" not in payload["boundary_blockers"]

    # Reproduce a separated deployment whose only blocker is direct device access.
    clean = dict(payload)
    for field in payload["boundary_blockers"]:
        clean[field] = not clean[field]
    clean["accessible_serial_devices"] = []
    assert daemon_cli._boundary_blockers(clean) == []
    clean["accessible_serial_devices"] = ["/dev/fixture"]
    assert daemon_cli._boundary_blockers(clean) == ["accessible_serial_devices"]
    clean["daemon_uid_pinned"] = False
    assert daemon_cli._boundary_blockers(clean) == ["daemon_uid_pinned", "accessible_serial_devices"]


def test_socket_mode_parser_requires_owner_access_and_blocks_world_access() -> None:
    assert _parse_octal_mode("0600") == 0o600
    assert _parse_octal_mode("0660") == 0o660

    for mode in ("0000", "0060", "0606", "0666"):
        with pytest.raises(argparse.ArgumentTypeError):
            _parse_octal_mode(mode)


def test_security_access_probe_detects_read_only_or_write_only_paths(tmp_path: Path) -> None:
    read_only = tmp_path / "read-only"
    read_only.write_text("private", encoding="utf-8")
    read_only.chmod(0o400)
    write_only = tmp_path / "write-only"
    write_only.write_text("private", encoding="utf-8")
    write_only.chmod(0o200)

    assert _any_effective_access(read_only) is True
    assert _any_effective_access(write_only) is True


@pytest.mark.parametrize(
    ("physical_stop_observed", "expected_exit"),
    [(False, 3), (True, 3)],
)
def test_daemon_emergency_stop_exit_requires_physical_confirmation(
    physical_stop_observed: bool,
    expected_exit: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    class FakeDaemon:
        def emergency_stop(
            self,
            reason: str,
            *,
            source: str,
            timeout_sec: float,
        ) -> dict[str, object]:
            assert reason == "operator test"
            assert source == "rosclaw.daemon.cli"
            assert timeout_sec == 1.0
            return {
                "request_dispatched": True,
                "driver_acknowledged": True,
                "physical_stop_observed": physical_stop_observed,
                "stopped": physical_stop_observed,
            }

    monkeypatch.setattr(daemon_cli, "_client", lambda _args: FakeDaemon())

    result = dispatch_daemon_argv(
        [
            "daemon",
            "emergency-stop",
            "--reason",
            "operator test",
            "--json",
        ]
    )

    assert result == expected_exit
    payload = json.loads(capsys.readouterr().out)
    # Neither reply includes the target, observation window or velocity.
    assert payload["physical_stop_observed"] is False
    assert payload["stopped"] is False


def test_daemon_recovery_acknowledgement_cli(
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    class FakeDaemon:
        def acknowledge_recovery(self, reason: str, *, review_id: str) -> dict[str, object]:
            assert review_id == "incident-1"
            assert reason == "operator reviewed evidence"
            return {
                "acknowledged": True,
                "recovery_required": False,
                "emergency_stop_latched": True,
            }

    monkeypatch.setattr(daemon_cli, "_client", lambda _args: FakeDaemon())

    result = dispatch_daemon_argv(
        [
            "daemon",
            "acknowledge-recovery",
            "--review-id",
            "incident-1",
            "--reason",
            "operator reviewed evidence",
            "--json",
        ]
    )

    assert result == 0
    assert json.loads(capsys.readouterr().out) == {
        "acknowledged": True,
        "recovery_required": False,
        "emergency_stop_latched": True,
    }


def test_daemon_operator_permit_issue_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    proposal = {
        "actor_id": "codex-agent",
        "agent_framework": "codex",
        "session_id": "hardware-session",
        "body_id": "camera-lab",
        "body_snapshot_hash": "sha256:body",
        "capability_id": "camera.capture_rgbd",
        "arguments": {},
        "execution_mode": "REAL",
    }
    action_path = tmp_path / "proposed-action.json"
    action_path.write_text(json.dumps(proposal), encoding="utf-8")

    class FakeDaemon:
        def issue_execution_permit(
            self,
            action: dict[str, object],
            *,
            principal_id: str,
            target_peer_uid: int,
            expires_in_sec: float,
            reason: str,
        ) -> dict[str, object]:
            assert action == proposal
            assert principal_id == "operator-7"
            assert target_peer_uid == 1234
            assert expires_in_sec == 45.0
            assert reason == "reviewed camera-only capture"
            return {
                "permit": {"permit_id": "permit-test"},
                "authorized_action": {**proposal, "authorization": {"approved": True}},
            }

    monkeypatch.setattr(daemon_cli, "_client", lambda _args: FakeDaemon())

    result = dispatch_daemon_argv(
        [
            "daemon",
            "permit-issue",
            str(action_path),
            "--principal-id",
            "operator-7",
            "--target-uid",
            "1234",
            "--expires-in",
            "45",
            "--reason",
            "reviewed camera-only capture",
            "--json",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert result == 0
    assert payload["permit"]["permit_id"] == "permit-test"
    assert payload["authorized_action"]["authorization"]["approved"] is True


def test_daemon_serve_forwards_explicit_ledger_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_run_daemon(**kwargs: object) -> int:
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(daemon_cli, "run_daemon", fake_run_daemon)
    database = tmp_path / "ledger.sqlite3"
    key = tmp_path / "ledger.key"

    result = dispatch_daemon_argv(
        [
            "daemon",
            "serve",
            "--ledger",
            str(database),
            "--ledger-key",
            str(key),
        ]
    )

    assert result == 0
    assert captured["ledger_path"] == str(database)
    assert captured["ledger_key_path"] == str(key)


def test_tampered_ledger_blocks_daemon_before_runtime_construction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "state" / "ledger.sqlite3"
    key = tmp_path / "state" / "ledger.key"
    with DaemonLedger(database, key_path=key) as ledger:
        ledger.append(
            "TEST_EVENT",
            entity_kind="TEST",
            entity_id="test-1",
            payload={"safe": True},
        )
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE ledger_events SET payload_json = ? WHERE sequence = 2",
            ('{"safe":false}',),
        )
    runtime_built = False

    def fail_if_runtime_built(_robot_id: str):
        nonlocal runtime_built
        runtime_built = True
        raise AssertionError("runtime must not be built for a tampered ledger")

    monkeypatch.setattr(daemon_cli, "build_daemon_runtime", fail_if_runtime_built)

    with pytest.raises(LedgerIntegrityError):
        daemon_cli.run_daemon(
            socket_path=tmp_path / "run" / "rosclawd.sock",
            socket_mode=0o600,
            socket_group=None,
            robot_id="test",
            log_level="ERROR",
            ledger_path=database,
            ledger_key_path=key,
        )

    assert runtime_built is False


def test_daemon_startup_failure_stops_an_already_initialized_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class FakeRuntime:
        def request_emergency_stop(self, *_args: object, **_kwargs: object) -> None:
            calls.append("emergency_stop")

        def stop(self) -> None:
            calls.append("stop")

    monkeypatch.setattr(daemon_cli, "build_daemon_runtime", lambda _robot_id: FakeRuntime())

    def fail_control_plane(**_kwargs: object) -> None:
        raise LedgerIntegrityError("injected semantic ledger failure")

    monkeypatch.setattr(daemon_service, "DaemonControlPlane", fail_control_plane)

    with pytest.raises(LedgerIntegrityError, match="semantic ledger"):
        daemon_cli.run_daemon(
            socket_path=tmp_path / "run" / "rosclawd.sock",
            socket_mode=0o600,
            socket_group=None,
            robot_id="test",
            log_level="ERROR",
            ledger_path=tmp_path / "state" / "ledger.sqlite3",
            ledger_key_path=tmp_path / "state" / "ledger.key",
        )

    assert calls == ["emergency_stop", "stop"]


@pytest.mark.parametrize(
    ("robot_id", "expected_profile"),
    [
        ("limo", "limo"),
        ("sim_ur5e", "universal_robots_ur5e"),
        ("unitree-go2", "unitree_go2"),
        ("isolated-fixture", None),
    ],
)
def test_daemon_grounds_only_the_selected_body(tmp_path, monkeypatch, robot_id, expected_profile):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    runtime = daemon_cli.build_daemon_runtime(robot_id)
    try:
        assert runtime.config.robot_id == robot_id
        assert getattr(runtime._robot_profile, "robot_id", None) == expected_profile
        if expected_profile in (None, "limo"):
            assert runtime._e_urdf is None
    finally:
        runtime.stop()


def test_yaml_only_daemon_does_not_import_geometry_parser(tmp_path):
    script = """
import sys
from rosclaw.daemon.cli import build_daemon_runtime
runtime = build_daemon_runtime("limo")
try:
    assert "rosclaw.e_urdf.parser" not in sys.modules
    assert runtime._robot_profile.robot_id == "limo"
finally:
    runtime.stop()
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        env={**os.environ, "ROSCLAW_HOME": str(tmp_path)},
        timeout=20,
    )
