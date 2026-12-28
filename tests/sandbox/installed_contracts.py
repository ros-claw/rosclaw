"""Run outside the checkout against the installed distribution in the physics job."""

import asyncio
import hashlib
import inspect
import json
import os
import select
import shutil
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from rosclaw.agent.tool_catalog import HARNESS_TOOL_NAMES
from rosclaw.daemon.client import DaemonClient
from rosclaw.sandbox import validation
from rosclaw.sandbox.validation import submit_validation
from rosclaw.sandbox.verification_plugins import VerificationPluginRegistry

pytest_plugins = ["test_numeric_verification"]


def _core_inventory():
    """Hash both wheel-owned files and any extra files placed in the Core package."""
    dist = distribution("rosclaw")
    assert dist.files
    files = {str(f): f.locate() for f in dist.files}
    package = dist.locate_file("rosclaw")
    for path in package.rglob("*"):
        if path.is_file():
            files[path.relative_to(package.parent).as_posix()] = path
    records = [
        (name, hashlib.sha256(path.read_bytes()).hexdigest())
        for name, path in sorted(files.items()) if path.suffix not in {".pyc", ".pyo"}
    ]
    return {"files": len(records), "sha256": hashlib.sha256(json.dumps(records).encode()).hexdigest()}


def test_installed_numeric_verifier(numeric, tmp_path, request):
    validation_request, artifact, source, trust = numeric
    before = _core_inventory()
    lifecycle = []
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
            job = submit_validation(pool, validation_request, artifact, plugins=registry)
            result = job.result(timeout=30)
            assert job.status() == result["verdict"] == expected
            lifecycle.append(result["verdict"])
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
    installed = _core_inventory()
    assert registry.discover()[0]["status"] == "READY"
    check("PASS")
    with ThreadPoolExecutor(max_workers=1) as pool:
        gate = Event()
        pool.submit(gate.wait, 10)
        try:
            job = submit_validation(pool, validation_request, artifact, plugins=registry)
            assert job.status() == "QUEUED"
            lifecycle.append(job.status())
            job.cancel()
        finally:
            gate.set()
        assert job.result(timeout=15)["verdict"] == job.status() == "CANCELLED"
        lifecycle.append(job.status())
    pip("uninstall", "interval-verifier")
    assert not registry.discover()
    check("UNSUPPORTED")
    assert "interval_example" not in sys.modules
    after = _core_inventory()
    request.node.user_properties.append(("numeric_lifecycle", json.dumps({
        "core": [before, installed, after],
        "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "states": lifecycle,
    })))
    assert before == installed == after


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


def _probe(credential, fifo, local, address):
    """Exactly the same probes run in the positive control and in each worker."""
    import os
    import socket
    import sys

    def opened(path):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        except OSError:
            return False
        os.close(fd)
        return True

    def connected(family, target):
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.settimeout(1)
            try:
                s.connect(target)
            except OSError:
                return False
            return True

    return {
        "visible": {
            "credential": opened(credential),
            "device_fixture": opened(fifo),
            "inherited_env": "ROSCLAW_FAKE_CREDENTIAL" in os.environ,
            "site_packages": any("site-packages" in path for path in sys.path),
            "unix": connected(socket.AF_UNIX, local),
            "loopback": connected(socket.AF_INET, address),
        },
        "namespaces": {k: os.readlink(f"/proc/self/ns/{k}") for k in ("pid", "mnt", "net")},
    }


_DOMAINS = ("NUMERIC", "REPLAY", "FORMAL", "SIMULATION")


def _installed_probe(domain, numeric, monkeypatch, program):
    if domain == "NUMERIC":
        from test_numeric_verification import _write_plugin

        validation_request, artifact, root, trust = numeric
        _write_plugin(root, trust, source=program + """
def verify(content, assumptions):
    return {"verdict": "UNKNOWN", "reason": "ISOLATION_FIXTURE", "details": probe()}
""")
        report = validation.validate(
            validation_request, artifact, plugins=VerificationPluginRegistry(root, trust)
        )
        return report["verdict"], report["properties"][0]["reason"], report["details"]

    # Swap only the checker body. Exercise the real domain mounts, launcher and teardown.
    code = program + "\nimport json\nprint(json.dumps(probe()))"
    monkeypatch.setattr(validation, "_worker_argv", lambda _: ["-c", code])
    result = validation._run_builtin_worker(b"{}", b"", domain, 10, None)
    if isinstance(result, validation.CheckResult):
        return result.verdict, result.reason, result.details
    return "UNKNOWN", "ISOLATION_FIXTURE", json.loads(result)


@pytest.mark.parametrize("domain", _DOMAINS)
def test_installed_canaries(domain, numeric, tmp_path, request, monkeypatch):
    credential = tmp_path / "synthetic-credential"
    credential.write_bytes(b"test-only")
    fifo = tmp_path / "synthetic-controller"
    os.mkfifo(fifo)
    monkeypatch.setenv("ROSCLAW_FAKE_CREDENTIAL", "test-only")
    with (
        TemporaryDirectory(dir="/tmp") as directory,
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as local,
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as tcp,
    ):
        local.bind(str(Path(directory) / "synthetic.sock"))
        tcp.bind(("127.0.0.1", 0))
        listeners = (local, tcp)
        for listener in listeners:
            listener.listen(1)
        args = (str(credential), str(fifo), local.getsockname(), tcp.getsockname())
        control = _probe(*args)
        assert all(control["visible"].values()), control
        for listener in listeners:
            listener.settimeout(1)
            listener.accept()[0].close()
        program = inspect.getsource(_probe) + f"\ndef probe():\n    return _probe(*{args!r})\n"
        verdict, reason, worker = _installed_probe(domain, numeric, monkeypatch, program)
        assert (verdict, reason) == ("UNKNOWN", "ISOLATION_FIXTURE"), worker
        pending = len(select.select(listeners, [], [], 0)[0])
        request.node.user_properties.append(("isolation", json.dumps({
            "domain": domain, "control": control, "worker": worker, "pending": pending,
        })))
        assert pending == 0
        assert worker["visible"] == dict.fromkeys(control["visible"], False)
        for kind, parent in control["namespaces"].items():
            assert worker["namespaces"][kind] != parent


@pytest.mark.parametrize("domain", _DOMAINS)
def test_installed_refuses_missing_isolation(domain, numeric, monkeypatch):
    monkeypatch.setattr(validation.shutil, "which", lambda *args, **kwargs: None)
    outcome = _installed_probe(domain, numeric, monkeypatch, "def probe(): return {}\n")
    assert outcome[:2] == ("UNSUPPORTED", "VALIDATION_WORKER_ISOLATION_UNAVAILABLE")
