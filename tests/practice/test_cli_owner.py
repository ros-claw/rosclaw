"""Workspace-scoped recording control must never rely on a PID file."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from argparse import Namespace

import pytest
import yaml

from rosclaw.cli import cmd_practice_init, cmd_practice_start, cmd_practice_stop
from rosclaw.practice.coordinator import PracticeCoordinator
from rosclaw.practice.seekdb_ingestor import IngestionReport


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.delenv("ROSCLAW_SEEKDB_URL", raising=False)
    monkeypatch.delenv("ROSCLAW_PRACTICE_HTTP_ADAPTER_URL", raising=False)
    return tmp_path


def args(home, **changes):
    return Namespace(
        **(
            {
                "robot": "demo",
                "task": None,
                "robot_type": None,
                "duration": "220ms",
                "sample_hz": 1.0,
                "data_root": str(home / "data"),
                "sources": "runtime",
                "mock": True,
                "seekdb": False,
            }
            | changes
        )
    )


@pytest.mark.parametrize("pid", ["0", "-1", "23456", ""])
def test_legacy_pid_is_never_a_stop_target(home, monkeypatch, pid):
    (home / "practice").mkdir()
    old = home / "practice" / "coordinator.pid"
    old.write_text(f"{pid}\n", encoding="utf8")
    signals = []
    monkeypatch.setattr(os, "kill", lambda *args: signals.append(args))
    result = cmd_practice_stop(Namespace(practice_id=None))
    assert signals == []
    assert result != 0
    assert old.is_file()


def test_stop_matches_live_recording_and_never_replaces_pid_file(home, capsys):
    practice = home / "practice"
    practice.mkdir()
    marker = home / "other-file"
    marker.write_text("original")
    (practice / "coordinator.pid").symlink_to(marker)
    active = practice / "run" / "active.json"
    command = [
        sys.executable,
        "-m",
        "rosclaw.entrypoint",
        "practice",
        "start",
        "--robot",
        "demo",
        "--sources",
        "runtime",
        "--duration",
        "30s",
        "--mock",
        "--data-root",
        str(home / "data"),
    ]
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as child:
        try:
            deadline = time.monotonic() + 12
            while not active.exists() and time.monotonic() < deadline and child.poll() is None:
                if marker.read_text() != "original":
                    break
                time.sleep(0.05)
            assert marker.read_text() == "original"
            if child.poll() is not None:
                pytest.fail(child.communicate()[0])
            assert active.is_file()
            owner = json.loads(active.read_text())
            assert cmd_practice_start(args(home, data_root=str(home / "second"))) != 0
            assert not (home / "second").exists()
            assert cmd_practice_stop(Namespace(practice_id="another")) != 0
            assert child.poll() is None
            assert cmd_practice_stop(Namespace(practice_id=owner["practice_id"])) == 0
            assert "requested" in capsys.readouterr().out.lower()
            output = child.communicate(timeout=12)[0]
            assert child.returncode == 0, output
            assert owner["practice_id"] in output and "Stopped" in output
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)
    assert not active.exists()
    assert marker.read_text() == "original"
    assert cmd_practice_stop(Namespace(practice_id=None)) != 0
    assert cmd_practice_start(args(home)) == 0
    assert not active.exists()


def test_private_control_path_and_idempotent_init(home):
    root = home / "practice"
    assert cmd_practice_init(Namespace(robot="on")) == 0
    path = root / "robots/on/robot.yaml"
    assert yaml.safe_load(path.read_text())["robot_id"] == "on"
    path.write_text("robot_id: customized\n")
    (root / "config.yaml").write_text("keep: true\n")
    assert cmd_practice_init(Namespace(robot="on")) == 0
    assert cmd_practice_init(Namespace(robot="second")) == 0
    assert path.read_text() == "robot_id: customized\n"
    assert (root / "config.yaml").read_text() == "keep: true\n"
    assert cmd_practice_init(Namespace(robot="../escape")) != 0
    assert not (root / "escape").exists()
    other = home / "dir"
    other.mkdir(mode=0o700)
    (root / "run").symlink_to(other)
    assert cmd_practice_start(args(home)) != 0
    assert list(other.iterdir()) == []
    assert not (home / "data").exists()


def test_init_refuses_redirected_files(home):
    root = home / "practice"
    root.mkdir()
    victim = home / "outside"
    victim.write_text("untouched")
    (root / "config.yaml").symlink_to(victim)
    assert cmd_practice_init(Namespace(robot="demo")) != 0
    assert victim.read_text() == "untouched"


@pytest.mark.parametrize(
    "changes",
    [
        {"sample_hz": 0},
        {"sample_hz": float("inf")},
        {"sample_hz": float("nan")},
        {"duration": "nan"},
        {"robot": "../other"},
        {"seekdb": True},
    ],
)
def test_bad_start_options_have_no_side_effects(home, changes):
    assert cmd_practice_start(args(home, **changes)) != 0
    assert not (home / "data").exists()


def test_no_implicit_ingestion_and_restore_handlers(home, monkeypatch):
    calls = []
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://user@127.0.0.1/db")
    monkeypatch.setenv("ROSCLAW_PRACTICE_HTTP_ADAPTER_URL", "http://127.0.0.1:2882")
    monkeypatch.setattr(PracticeCoordinator, "_ingest_seekdb", lambda self: calls.append(self))
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        assert cmd_practice_start(args(home)) == 0
        assert calls == []
        assert all(signal.getsignal(sig) == prev for sig, prev in previous.items())
    finally:
        for sig, prev in previous.items():
            signal.signal(sig, prev)


@pytest.mark.parametrize(
    "committed,success,expected", [(False, False, 1), (True, False, 1), (True, True, 0)]
)
def test_requested_sql_requires_commit_and_reconciliation(
    home, monkeypatch, capsys, committed, success, expected
):
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://user:fake-password@127.0.0.1/db")

    def ingest(self):
        assert self.config.seekdb.http_adapter_url is None
        return IngestionReport(self.session.practice_id, None, success=success, committed=committed)

    monkeypatch.setattr(PracticeCoordinator, "_ingest_seekdb", ingest)
    assert cmd_practice_start(args(home, seekdb=True)) == expected
    logs = capsys.readouterr()
    assert "fake-password" not in logs.out + logs.err
    assert "SUCCESS" in logs.out
    assert f"committed={str(committed).lower()}" in logs.out
    if not success:
        assert "ingest-seekdb" in logs.err


def test_sdk_recordings_only_ingest_when_explicitly_configured(home, monkeypatch):
    from rosclaw.practice.config import PracticeConfig, SeekDBConfig

    dsn = "seekdb://user@127.0.0.1/db"
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", dsn)
    monkeypatch.setenv("ROSCLAW_PRACTICE_HTTP_ADAPTER_URL", "http://127.0.0.1")
    assert not PracticeConfig().seekdb.integration_enabled
    assert SeekDBConfig(url=dsn).sql_ingestion_enabled


def test_sql_exception_distinguishes_unknown_commit_and_protects_credentials(
    home, monkeypatch, capsys, caplog
):
    secret = "fake-secret-test"
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", f"seekdb://user:{secret}@127.0.0.1/db")

    def ingest(self):
        raise OSError(f"Lost connection to user:{secret}@127.0.0.1")

    monkeypatch.setattr(PracticeCoordinator, "_ingest_seekdb", ingest)
    assert cmd_practice_start(args(home, seekdb=True)) == 1
    result = capsys.readouterr()
    assert "committed=unknown" in result.out
    assert secret not in result.out + result.err + caplog.text
    assert "ingest-seekdb" in result.err
