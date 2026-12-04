"""Exercise the opt-in tool policy with the actual Native launcher."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rosclaw.agentd.cli import _load_tool_call_policy
from rosclaw.agentd.pi_entry import find_pi_agent_entry, resolve_native_workspace
from tests.agentd.test_n1_single_workspace import _FakeServer, _prepare_home
from tests.agentd.test_product_journey import PtySession


@pytest.mark.parametrize(
    ("document", "error"),
    [
        ('{"allowedTools":["injected"]}', b"TOOL_CALL_POLICY_UNSUPPORTED"),
        ('{"allowedTools":["read"],"exactPaths":{"read":["../outside"]}}', b"TOOL_CALL_POLICY_UNSUPPORTED"),
        ('{"allowedTools":["read"],"exactCommands":{"read":["other"]}}', b"TOOL_CALL_POLICY_UNSUPPORTED"),
        ('{"allowedTools":["bash"],"exactCommands":{"bash":["printf fixture "]}}', b"TOOL_CALL_POLICY_UNSUPPORTED"),
        ('{"allowedTools":["bash"],"exactCommands":{"bash":["\\ufeffprintf fixture"]}}', b"TOOL_CALL_POLICY_UNSUPPORTED"),
        ('{"allowedTools":["read"],"maxCalls":{"read":1.00000000000000001}}', b"TOOL_CALL_POLICY_UNSUPPORTED"),
        (
            '{"allowedTools":[],"modelUsagePreadmission":{"version":1,"mode":"strict"}}',
            b"TOOL_CALL_POLICY_UNSUPPORTED",
        ),
        ('{"allowedTools":[],"visibleBudgetMode":null}', b"INVALID_TOOL_CALL_POLICY"),
        ('{"allowedTools":[],"maxTotalCalls":1e-999}', b"TOOL_CALL_POLICY_UNSUPPORTED"),
        ('{"allowedTools":[],"maxTotalCalls":-0.0001E-999}', b"TOOL_CALL_POLICY_UNSUPPORTED"),
        ('{"allowedTools":[],"maxTotalCalls":false}', b"TOOL_CALL_POLICY_UNSUPPORTED"),
        (
            r'{"allowedTools":[],"maxTotalCalls":1,"ma\u0078TotalCalls":0}',
            b"INVALID_TOOL_CALL_POLICY",
        ),
        ('{"allowedTools":["read"],"allowedTools":[]}', b"INVALID_TOOL_CALL_POLICY"),
    ],
)
def test_unsupported_policy_leaves_the_native_home_unopened(tmp_path, document, error):
    home = tmp_path / "unused-home"
    policy = tmp_path / "policy.json"
    policy.write_text(document, encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "rosclaw.entrypoint",
            "chat",
            "--tool-call-policy",
            str(policy),
        ],
        capture_output=True,
        env={**os.environ, "ROSCLAW_HOME": str(home)},
        timeout=15,
        check=False,
    )
    assert result.returncode == 2
    assert error in result.stderr
    assert not home.exists()


def test_exact_delivery_picker_requires_a_workspace_before_opening_home(tmp_path):
    home = tmp_path / "unused-home"
    policy = tmp_path / "deliver.json"
    policy.write_text('{"allowedTools":["rosclaw_deliver"],"exactPaths":{"rosclaw_deliver":["fixture.txt"]}}')
    result = subprocess.run(
        [sys.executable, "-m", "rosclaw.entrypoint", "chat", "--resume", "--tool-call-policy", str(policy)],
        capture_output=True, env={**os.environ, "ROSCLAW_HOME": str(home)}, timeout=15, check=False,
    )
    assert result.returncode == 2
    assert b"ARTIFACT_DELIVERY_WORKSPACE_REQUIRED" in result.stderr
    assert not home.exists()


@pytest.mark.skipif(not find_pi_agent_entry(), reason="Native Agent dist is not built")
def test_exact_delivery_workspace_uses_the_native_named_resume_selection(tmp_path, monkeypatch):
    runtime = find_pi_agent_entry()
    assert runtime is not None
    home = tmp_path / "home"
    current = tmp_path / "current"
    workspace = tmp_path / "recorded"
    current.mkdir()
    workspace.mkdir()
    transcript = home / "agent" / "sessions" / "2026-12-05T00-00-00-000Z_fixture.jsonl"
    transcript.parent.mkdir(parents=True)
    transcript.write_text(json.dumps({
        "type": "session", "id": "fixture", "version": 3,
        "cwd": str(workspace), "timestamp": "2026-12-05T00:00:00Z",
    }) + "\n" + json.dumps({
        "type": "message", "id": "in", "parentId": None, "timestamp": "2026-12-05T00:00:00Z",
        "message": {"role": "user", "content": "Fixture", "timestamp": 1},
    }) + "\n", encoding="utf-8")
    before = transcript.read_bytes()
    monkeypatch.chdir(current)
    assert resolve_native_workspace(*runtime, home) == current
    assert resolve_native_workspace(*runtime, home, resume="fixture") == workspace
    monkeypatch.chdir(workspace)
    assert resolve_native_workspace(*runtime, home, continue_last=True) == workspace
    assert transcript.read_bytes() == before


def test_policy_size_bound_and_invalid_json(tmp_path):
    policy = tmp_path / "policy.json"
    valid = b'{"allowedTools": []}'
    policy.write_bytes(valid.ljust(4096))
    assert _load_tool_call_policy(str(policy))[0] == policy.resolve()
    for document in (valid.ljust(4097), b'{"allowedTools":'):
        policy.write_bytes(document)
        with pytest.raises(ValueError, match="INVALID_TOOL_CALL_POLICY"):
            _load_tool_call_policy(str(policy))


def test_policy_accepts_exact_zero_in_json_number_forms(tmp_path):
    policy = tmp_path / "policy.json"
    for number in ("0", "-0", "0e-999", "-0.00E+999999999999999999999"):
        policy.write_text(f'{{"allowedTools":[],"maxTotalCalls":{number}}}', encoding="utf-8")
        assert _load_tool_call_policy(str(policy))[0] == policy.resolve()


def test_policy_accepts_positive_native_scopes_with_exact_integer_limits(tmp_path):
    policy = tmp_path / "policy.json"
    policy.write_text(
        '{"allowedTools":["read","bash"],"exactPaths":{"read":["fixture.txt"]},'
        '"exactCommands":{"bash":["printf fixture"]},"maxCalls":{"read":2.0},"maxTotalCalls":3e0}',
        encoding="utf-8",
    )
    assert _load_tool_call_policy(str(policy))[0] == policy.resolve()


def test_policy_alias_resolves_but_canonical_target_cannot_be_replaced(tmp_path, monkeypatch):
    path = tmp_path / "policy.json"
    alias = tmp_path / "alias.json"
    replacement = tmp_path / "replacement.json"
    for candidate in (path, replacement):
        candidate.write_text('{"allowedTools": []}', encoding="utf-8")
    alias.symlink_to(path.name)
    assert _load_tool_call_policy(str(alias))[0] == path.resolve()

    resolve = Path.resolve

    def replace_after_resolve(self, *, strict=False):
        result = resolve(self, strict=strict)
        if self == alias:
            result.unlink()
            result.symlink_to(replacement.name)
        return result

    monkeypatch.setattr(Path, "resolve", replace_after_resolve)
    with pytest.raises(ValueError, match="INVALID_TOOL_CALL_POLICY"):
        _load_tool_call_policy(str(alias))


@pytest.mark.skipif(not find_pi_agent_entry(), reason="Native Agent dist is not built")
@pytest.mark.parametrize(
    ("mode", "scoped"), [("new", False), ("resume", False), ("fork", False), ("resume", True)],
    ids=("zero-new", "zero-resume", "zero-fork", "scoped-resume"),
)
def test_native_chat_enforces_tool_policy_on_the_wire(tmp_path, request, mode, scoped):
    fake = _FakeServer()
    request.addfinalizer(fake.close)
    home, env = _prepare_home(tmp_path, fake.base_url)
    workdir = tmp_path / "workspace"
    workdir.mkdir()
    agent = home / "agent"
    settings_path = agent / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    settings["compaction"] = {"enabled": False}
    settings_path.write_text(json.dumps(settings), encoding="utf-8")

    transcript_dir = agent / "sessions"
    options = []
    source = None
    source_bytes = b""
    if mode != "new":
        transcript_dir.mkdir()
        source = transcript_dir / "2026-12-02T00-00-00-000Z_fixture-source.jsonl"
        timestamp = "2026-12-02T00:00:00Z"
        saved_tools = [
            {"name": name, "description": "Previous tool", "parameters": {"type": "object"}}
            for name in ("read", "write", "rosclaw_deliver")
        ]
        entries = [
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
                "id": "system",
                "parentId": "model",
                "timestamp": timestamp,
                "message": {
                    "role": "system",
                    "timestamp": 1,
                    "content": "Prior synthetic prompt",
                    "toolsAdded": saved_tools,
                },
            },
            {
                "type": "message",
                "id": "user",
                "parentId": "system",
                "timestamp": timestamp,
                "message": {"role": "user", "timestamp": 2, "content": "Prior synthetic turn"},
            },
        ]
        source_bytes = "\n".join(json.dumps(entry) for entry in entries).encode("utf-8") + b"\n"
        source.write_bytes(source_bytes)
        options += ["--resume", "fixture-source"]
        if mode == "fork":
            options += ["--provider", "journey-fake", "--model", "fake-k3"]

    policy = tmp_path / "policy.json"
    raw_policy = (
        '{"allowedTools":["read"],"maxTotalCalls":1,"exactPaths":{"read":["fixture.txt"]}'
        if scoped else '{"allowedTools":[],"maxTotalCalls":-0.00E+999'
    )
    policy.write_text(
        raw_policy + ',"visibleBudget":true,"visibleBudgetMode":"compact"}',
        encoding="utf-8",
    )
    policy_arg = policy
    if mode == "new":
        policy_arg = tmp_path / "selected-policy.json"
        policy_arg.symlink_to(policy.name)
    session = PtySession(
        [
            sys.executable,
            "-m",
            "rosclaw.entrypoint",
            "chat",
            *options,
            "--tool-call-policy",
            str(policy_arg),
        ],
        env,
        log_path=tmp_path / "zero-tool.log",
        cwd=workdir,
    )
    try:
        session.expect(b"ROSClaw Native Agent", timeout=20)
        session.send("Answer the local fixture turn.\r")
        session.expect("任务完成。".encode(), timeout=25)
        turn_payloads = [body for body in fake.fake.requests if body.get("stream")]
        assert len(turn_payloads) == 3
        for body in turn_payloads:
            assert [tool["function"]["name"] for tool in body.get("tools", [])] == (["read"] if scoped else [])
            system = "\n".join(
                message["content"] for message in body["messages"] if message["role"] == "system"
            )
            if scoped:
                marker = "ROSCLAW_TOOL_POLICY_JSON:"
                [notice] = [line for line in system.splitlines() if line.startswith(marker)]
                snapshot = json.loads(notice.removeprefix(marker))
                assert snapshot["exactPaths"] == {"read": [str(workdir.resolve() / "fixture.txt")]}
                assert snapshot["maxTotalCalls"] == 1
                assert "ROSCLAW_TOOL_BUDGET_COMPACT_JSON:" not in system
            else:
                assert system.count("ROSCLAW_TOOL_BUDGET_COMPACT_JSON:") == 1
        assert not (workdir / "note.txt").exists()
        for _ in range(20):
            if session.proc.poll() is not None:
                break
            session.send("/quit\r")
            try:
                session.proc.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                continue
        assert session.proc.wait(timeout=8) == 0
        assert not list(transcript_dir.glob("*.owner.json"))
        paths = list(transcript_dir.glob("*.jsonl"))
        if mode == "fork":
            assert source.read_bytes() == source_bytes
            [active] = [path for path in paths if path != source]
        else:
            [active] = paths
            if mode == "resume":
                assert active == source
                assert active.stat().st_size > len(source_bytes)
        transcript = active.read_text(encoding="utf-8")
        assert "ROSCLAW_TOOL_BUDGET_COMPACT_JSON:" not in transcript
        entries = [json.loads(line) for line in transcript.splitlines()]
        if mode == "fork":
            assert entries[0]["parentSession"] == str(source)
        messages = [entry.get("message", {}) for entry in entries]
        assert [
            (message["toolCallId"], message["isError"])
            for message in messages
            if message.get("role") == "toolResult"
        ] == [("call_write", True), ("call_art", True)]
    finally:
        session.stop()
