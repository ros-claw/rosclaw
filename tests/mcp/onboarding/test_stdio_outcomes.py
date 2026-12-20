"""Protocol faults are not successful health checks, or evidence for a later RPC."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from rosclaw.mcp.onboarding.source_installer import install_from_local_path
from rosclaw.mcp.onboarding.stdio_client import (
    McpServerSession,
    McpStdioClient,
    McpStdioError,
    health_smoke,
)

BOOT = """import json, sys, time, subprocess, signal
def send(i, **kw):
    print(json.dumps(dict(jsonrpc='2.0', id=i, **kw)), flush=True)
def read():
    return json.loads(sys.stdin.readline())
read()
send(1, result=dict(protocolVersion='2024-11-05', capabilities={}))
read()
"""


def install(tmp_path: Path, body: str) -> None:
    path = tmp_path / "fixture"
    path.mkdir()
    (path / "mcp_server.py").write_text(body)
    result = install_from_local_path(path, home=tmp_path, no_install_deps=True)
    assert result.success, result.errors


@pytest.mark.parametrize(
    "bad",
    [
        "send(2,error={'code': -1, 'message':'unavailable'})",
        "send(2,result={})",
        "send(2,result={'tools':[{}]})",
        "send(2,result={'tools':[{'name':'x'},{'name':'x'}]})",
        "send(2,result={'tools':[], 'nextCursor':'next'})",
        "send(2,result={'tools':[]},error={'code':-1})",
        """print('{"jsonrpc":"2.0","id":9,"id":2,"result":{"tools":[]}}', flush=True)""",
        "send(3,result={'tools':[]}); send(2,result={'tools':[]})",
        "send(2,method='ping', result={'tools':[]})",
    ],
)
def test_no_false_healthy(tmp_path, bad):
    install(tmp_path, BOOT + "read()\n" + bad)
    data = health_smoke("fixture", tmp_path, timeout=0.6)
    assert data["healthy"] is False and data["error"]


def test_health_reports_every_page(tmp_path):
    install(
        tmp_path,
        BOOT
        + """read()
send(2, result=dict(tools=[dict(name='first')], nextCursor='page2'))
assert read()['params']['cursor'] == 'page2'
send(3, result=dict(tools=[dict(name='second')]))
""",
    )
    assert health_smoke("fixture", tmp_path, timeout=1)["tools"] == ["first", "second"]


@pytest.mark.parametrize(
    "outcome",
    [
        {"isError": True, "content": []},
        {"isError": "no", "content": []},
        {},
        {"content": 0},
        {"content": [], "structuredContent": 1},
    ],
)
def test_session_rejects_invalid_or_negative_tool_results(tmp_path, outcome):
    install(tmp_path, BOOT + f"read()\nsend(2, result={outcome!r})")
    with McpServerSession("fixture", tmp_path) as session, pytest.raises(McpStdioError):
        session.call("check", timeout=0.5)


@pytest.mark.parametrize(
    "bad",
    [
        "send(1,result={})",
        "send(1,result=dict(protocolVersion='unknown'))",
    ],
)
def test_no_handshake_without_agreed_version(bad):
    body = BOOT.split("send(1,")[0] + bad
    client = McpStdioClient(sys.executable, ["-c", body])
    try:
        with pytest.raises(McpStdioError):
            client.start(timeout=0.6)
    finally:
        client.stop()


@pytest.mark.parametrize("blocked", ["write", "orphan"])
def test_deadline_covers_write_and_descendant_cleanup(blocked):
    # Bound the fixture itself so an older client cannot hang the suite.
    body = BOOT + (
        "time.sleep(2)"
        if blocked == "write"
        else """
read()
subprocess.Popen([sys.executable, '-c', 'import signal,time;signal.signal(signal.SIGTERM, signal.SIG_IGN);time.sleep(2)'])
"""
    )
    client = McpStdioClient(sys.executable, ["-c", body])
    client.start(timeout=1)
    process = client._proc
    start = time.monotonic()
    try:
        with pytest.raises(McpStdioError):
            client.call_tool(
                "status", {"key": "a" * (500000 if blocked == "write" else 2)}, timeout=0.15
            )
    finally:
        client.stop(timeout=0.1)
    assert process is not None and process.poll() is not None
    assert time.monotonic() - start < 1.0


@pytest.mark.parametrize("status", ["installed", "disabled"])
def test_default_health_checks_local_registration_without_starting_source(
    tmp_path, monkeypatch, capsys, status
):
    import argparse
    import json

    from rosclaw.adapter_registry import InstalledRegistry
    from rosclaw.mcp.onboarding.cli import dispatch_mcp_health

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    marker = tmp_path / "was-started"
    install(
        tmp_path,
        f"open({str(marker)!r}, 'w').close()\n" + BOOT + "read()\nsend(2, result={'tools':[]})",
    )
    InstalledRegistry(tmp_path).update_status("fixture", status)
    args = argparse.Namespace(server_name="fixture", full=False, json=True)
    assert dispatch_mcp_health(args) == (0 if status == "installed" else 1)
    assert not marker.exists()
    (report,) = json.loads(capsys.readouterr().out)
    assert report["scope"] == "installation" and report["healthy"] == (status == "installed")
    args.full = True
    assert dispatch_mcp_health(args) == (0 if status == "installed" else 1)
    assert marker.exists() == (status == "installed")
    assert json.loads(capsys.readouterr().out)[0]["scope"] == "protocol"


def test_session_does_not_accept_a_response_sent_before_its_request(tmp_path):
    install(
        tmp_path,
        BOOT
        + """read()
sys.stdout.write(json.dumps(dict(jsonrpc="2.0", id=2, result=dict(tools=[]))) + "\\n" +
                 json.dumps(dict(jsonrpc="2.0", id=3, result=dict(content=[]))) + "\\n")
sys.stdout.flush()
read()
""",
    )
    with McpServerSession("fixture", tmp_path) as session:
        session.list_tools(timeout=1)
        with pytest.raises(McpStdioError):
            session.call("status", timeout=1)


def test_client_answers_server_ping_without_confusing_response_identity(tmp_path):
    install(
        tmp_path,
        BOOT
        + """read()
send(2, method="ping")
assert read() == {"jsonrpc": "2.0", "id": 2, "result": {}}
send(2, result={"tools":[{"name":"ping_test"}]})
""",
    )
    data = health_smoke("fixture", tmp_path, timeout=1)
    assert data["healthy"] and data["tools"] == ["ping_test"]
