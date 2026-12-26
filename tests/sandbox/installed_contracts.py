"""Run outside the checkout against the installed distribution in the physics job."""

import asyncio
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import distribution
from pathlib import Path
from threading import Event

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from rosclaw.agent.tool_catalog import HARNESS_TOOL_NAMES
from rosclaw.daemon.client import DaemonClient
from rosclaw.sandbox.validation import submit_validation
from rosclaw.sandbox.verification_plugins import VerificationPluginRegistry

pytest_plugins = ["test_numeric_verification"]


def test_installed_numeric_verifier(numeric, tmp_path):
    request, artifact, source, trust = numeric
    package = tmp_path / "package"
    package.mkdir()
    for name in ("interval_example.py", "interval_example.rosclaw-verifier.json"):
        shutil.copyfile(source / name, package / name)
    (package / "pyproject.toml").write_text(
        """[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
[project]
name = "interval-verifier"
version = "0.4.2"
[project.entry-points."rosclaw.verification_plugins"]
interval = "interval_example:verify"
[tool.hatch.build.targets.wheel]
only-include = ["interval_example.py", "interval_example.rosclaw-verifier.json"]
"""
    )
    target = tmp_path / "installed"
    target.mkdir()
    registry = VerificationPluginRegistry(target, trust)
    subprocess.run(["uv", "build", "--wheel"], cwd=package, check=True)
    (wheel,) = (package / "dist").glob("*.whl")

    def check(expected):
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = submit_validation(pool, request, artifact, plugins=registry)
            result = job.result(timeout=30)
            assert job.status() == result["verdict"] == expected
            assert result["usable_for_real_execution"] is False
            if expected == "UNSUPPORTED":
                assert result["properties"][0]["reason"] == "PLUGIN_MISSING"

    check("UNSUPPORTED")

    def pip(command, *args):
        subprocess.run(
            ["uv", "pip", command, "--python", sys.executable, "--target", target, *args],
            check=True,
        )

    pip("install", "--no-deps", wheel)
    assert registry.discover()[0]["status"] == "READY"
    check("PASS")
    with ThreadPoolExecutor(max_workers=1) as pool:
        gate = Event()
        pool.submit(gate.wait, 10)
        try:
            job = submit_validation(pool, request, artifact, plugins=registry)
            assert job.status() == "QUEUED"
            job.cancel()
        finally:
            gate.set()
        assert job.result(timeout=15)["verdict"] == job.status() == "CANCELLED"
    pip("uninstall", "interval-verifier")
    assert not registry.discover()
    check("UNSUPPORTED")
    assert "interval_example" not in sys.modules


async def test_console_scripts_share_one_daemon(tmp_path):
    dist = distribution("rosclaw")
    commands = {ep.name for ep in dist.entry_points if ep.group == "console_scripts"}
    assert commands == {"rosclaw", "rosclawd", "rosclaw-mcp", "rosclaw-mcp-serve"}
    sock = tmp_path / "run" / "daemon.sock"
    env = dict(os.environ, ROSCLAW_HOME=str(tmp_path), ROSCLAW_DAEMON_SOCKET=str(sock))
    env.pop("PYTHONPATH", None)
    bin_dir = Path(sys.executable).parent
    client = DaemonClient(socket_path=sock)
    daemon = await asyncio.create_subprocess_exec(
        bin_dir / "rosclawd", "--socket", sock, "--robot-id", "sim_ur5e", env=env
    )
    try:
        async with asyncio.timeout(30):
            while not sock.exists():
                assert daemon.returncode is None
                await asyncio.sleep(0.05)
        before = client.get_runtime_status()
        assert before["daemon_pid"] == daemon.pid
        for script in ("rosclaw", "rosclaw-mcp", "rosclaw-mcp-serve"):
            params = StdioServerParameters(
                command=str(bin_dir / script),
                args=["mcp", "serve"] if script == "rosclaw" else [],
                env=env,
            )
            async with (
                asyncio.timeout(30),
                stdio_client(params) as (reader, writer),
                ClientSession(reader, writer) as session,
            ):
                assert (await session.initialize()).server_info.version == dist.version
                assert {t.name for t in (await session.list_tools()).tools} == set(
                    HARNESS_TOOL_NAMES
                )
                status = await session.call_tool("get_runtime_status", {})
                assert (
                    status.structured_content["data"]["daemon_instance_id"]
                    == before["daemon_instance_id"]
                )
                if script == "rosclaw":
                    response = await session.call_tool(
                        "request_action",
                        {
                            "body_id": "sim_ur5e",
                            "body_snapshot_hash": "fixture-body-digest",
                            "capability_id": "fixture.missing_executor",
                            "arguments": {},
                            "wait_timeout_sec": 5.0,
                        },
                    )
                    receipt = response.structured_content["data"]["receipt"]
                    assert receipt["final_state"] == "FAILED"
                    assert receipt["errors"][0]["code"] == "EXECUTOR_UNAVAILABLE"
                result = await session.call_tool(
                    "get_execution_receipt", {"run_reference": receipt["action_id"]}
                )
                assert result.structured_content["data"]["receipt"] == receipt
                assert client.get_execution_receipt(receipt["action_id"])["receipt"] == receipt
        after = client.get_runtime_status()
        assert after["daemon_pid"] == daemon.pid
        assert after["queue"]["FINISHED"] == 1
        assert after["hardware_actions_executed"] == 0
    finally:
        if daemon.returncode is None:
            daemon.terminate()
            try:
                await asyncio.wait_for(daemon.wait(), timeout=10)
            except TimeoutError:
                daemon.kill()
                await daemon.wait()
