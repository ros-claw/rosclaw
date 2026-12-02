"""Offline Native model selection using private synthetic transcripts."""

import argparse
import json
import subprocess
import sys

import pytest

from rosclaw.agentd.cli import add_agent_subparsers
from rosclaw.agentd.pi_entry import find_pi_agent_entry
from tests.agentd.test_n1_single_workspace import _prepare_home
from tests.agentd.test_product_journey import PtySession


@pytest.mark.parametrize(
    "command",
    [["chat"], ["chat", "--continue"], ["resume", "fixture-id"], ["continue"]],
)
def test_native_cli_accepts_an_explicit_provider_model_pair(command):
    parser = argparse.ArgumentParser()
    add_agent_subparsers(parser.add_subparsers(required=True))
    args = parser.parse_args([*command, "--provider", "fixture", "--model", "target"])
    assert (args.provider, args.model) == ("fixture", "target")


@pytest.mark.skipif(not find_pi_agent_entry(), reason="Native Agent dist is not built")
@pytest.mark.parametrize("command", ["chat", "resume", "continue"])
def test_explicit_native_selection_creates_an_independent_session(tmp_path, command):
    home, env = _prepare_home(tmp_path, "http://127.0.0.1:1/v1")
    workdir = tmp_path / "workspace"
    workdir.mkdir()
    agent = home / "agent"
    settings = (agent / "settings.json").read_bytes()
    models = agent / "models.json"
    config = json.loads(models.read_text(encoding="utf-8"))
    config["providers"]["override-fixture"] = {
        **config["providers"]["journey-fake"],
        "models": [{"id": "target", "name": "Target", "contextWindow": 16384, "maxTokens": 256}],
    }
    models.write_text(json.dumps(config), encoding="utf-8")
    original_models = models.read_bytes()
    transcript_dir = agent / "sessions"
    transcript_dir.mkdir()
    source = transcript_dir / "2026-12-02T00-00-00-000Z_fixture-source.jsonl"
    timestamp = "2026-12-02T00:00:00Z"
    history = [
        {
            "type": "session",
            "id": "fixture-source",
            "version": 3,
            "timestamp": timestamp,
            "cwd": str(workdir),
        },
        {
            "type": "model_change",
            "id": "model",
            "parentId": None,
            "timestamp": timestamp,
            "provider": "journey-fake",
            "modelId": "fake-k3",
        },
        {
            "type": "message",
            "id": "user",
            "parentId": "model",
            "timestamp": timestamp,
            "message": {"role": "user", "timestamp": 1, "content": "synthetic source only"},
        },
    ]
    source.write_text("\n".join(json.dumps(entry) for entry in history), encoding="utf-8")
    before = source.read_bytes()
    requested = [command, "fixture-source"] if command == "resume" else [command]
    session = PtySession(
        [
            sys.executable,
            "-m",
            "rosclaw.entrypoint",
            *requested,
            "--provider",
            "override-fixture",
            "--model",
            "target",
        ],
        env,
        log_path=tmp_path / "native-model-override.log",
        cwd=workdir,
    )
    try:
        session.expect(b"Selected override-fixture/target", timeout=20)
        session.expect(b"ROSClaw Native Agent", timeout=15)
        if command != "chat":
            [fork] = [path for path in transcript_dir.glob("*.jsonl") if path != source]
            entries = [json.loads(line) for line in fork.read_text(encoding="utf-8").splitlines()]
            assert entries[0]["id"] != "fixture-source"
            assert entries[0]["parentSession"] == str(source.resolve())
            assert [entry["provider"] for entry in entries if entry["type"] == "model_change"][
                -1
            ] == "override-fixture"
        for _ in range(20):
            if session.proc.poll() is not None:
                break
            session.send("/quit\r")
            try:
                session.proc.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                continue
        assert session.proc.wait(timeout=6) == 0
        assert source.read_bytes() == before
        assert (agent / "settings.json").read_bytes() == settings
        assert models.read_bytes() == original_models
        assert not list(transcript_dir.glob("*.owner.json"))
    finally:
        session.stop()


@pytest.mark.skipif(not find_pi_agent_entry(), reason="Native Agent dist is not built")
@pytest.mark.parametrize(
    ("options", "error"),
    [
        (["--provider", "journey-fake"], b"MODEL_OVERRIDE_PAIR_REQUIRED"),
        (["--provider", "journey-fake", "--model", "missing"], b"UNKNOWN_MODEL_TARGET"),
    ],
)
def test_invalid_explicit_selection_fails_before_kernel_creation(tmp_path, options, error):
    home, env = _prepare_home(tmp_path, "http://127.0.0.1:1/v1")
    settings = home / "agent" / "settings.json"
    before = settings.read_bytes()
    result = subprocess.run(
        [sys.executable, "-m", "rosclaw.entrypoint", "chat", *options],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 2
    assert error in result.stderr
    assert not (home / "agentd" / "missions.db").exists()
    assert not (home / "agent" / "sessions").exists()
    assert settings.read_bytes() == before
