"""Check a new, device-free Compose project from inside its installed Core image."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import distribution
from importlib.util import find_spec

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from rosclaw.agent.tool_catalog import HARNESS_TOOL_NAMES
from rosclaw.e_urdf import EURDFParser
from rosclaw.runtime.eurdf_loader import EURDFLoader
from rosclaw.version_diag import wheel_commit
from rosclaw_receipts import CONTRACT_FILES


def cli(*args: str) -> dict:
    return json.loads(subprocess.check_output(["rosclaw", *args], timeout=20))


async def verify(expected_commit: str, previous: str | None) -> None:
    assert os.getuid() != 0 and wheel_commit() == expected_commit
    for extra in ("mujoco", "scipy", "powercontext", "pyseekdb", "torch", "openai"):
        assert find_spec(extra) is None, extra
    core = distribution("rosclaw")
    for name in CONTRACT_FILES:
        assert core.locate_file(f"rosclaw_receipts/{name}").is_file(), name
    loader = EURDFLoader()
    urdf = loader.zoo_path / "ur5e" / "robot.urdf"
    assert urdf.samefile(core.locate_file("rosclaw/eurdf_zoo_data/ur5e/robot.urdf"))
    model = EURDFParser(str(urdf)).get_model()
    assert len(model.get_joint_limits()) == loader.load("ur5e").embodiment.dof == 6
    suite = cli("simforge", "suite", "validate")
    assert suite["valid"] and len(suite["validated_tasks"]) == 5
    status = cli("daemon", "status", "--json")
    assert status["running"] and status["supervision_state"] == "DISARMED"
    assert status["hardware_actions_executed"] == 0 and not status["privilege_separated"]
    ledger = status["ledger"]
    assert ledger["integrity_verified"] and not ledger["write_failed"]
    assert ledger["head_sequence"] >= 1
    fingerprint = hashlib.sha256(ledger["head_mac"].encode()).hexdigest()
    if previous:
        prior = json.loads(previous)
        assert status["daemon_instance_id"] != prior["instance"]
        assert ledger["key_id"] == prior["key_id"]
        # An idle restart and both read-only probes must preserve the ledger.
        assert ledger["head_sequence"] == prior["sequence"]
        assert fingerprint == prior["fingerprint"]

    scripts = {
        e.name: e.value
        for e in distribution("rosclaw").entry_points
        if e.group == "console_scripts"
    }
    assert scripts == {
        "rosclaw": "rosclaw.entrypoint:main",
        "rosclaw-mcp": "rosclaw.mcp.server:main",
        "rosclaw-mcp-serve": "rosclaw.mcp.server:main",
        "rosclawd": "rosclaw.daemon.cli:main",
    }
    assert status["daemon_peer"]["pid"] == status["daemon_pid"] != os.getpid()
    assert status["daemon_peer"]["uid"] == status["daemon_uid"]
    check = cli("runtime", "status", "--json")
    assert check["daemon_instance_id"] == status["daemon_instance_id"]
    assert check["daemon_peer"] == status["daemon_peer"]
    catalog_digests = {}
    for command, args in (
        ("rosclaw", ["mcp", "serve"]),
        ("rosclaw-mcp", []),
        ("rosclaw-mcp-serve", []),
    ):
        server = StdioServerParameters(
            command=command,
            args=args,
            env={
                key: os.environ[key]
                for key in ("ROSCLAW_HOME", "ROSCLAW_ROBOT_ID", "ROSCLAW_DAEMON_SOCKET")
                if key in os.environ
            },
        )
        async with (
            asyncio.timeout(30),
            stdio_client(server) as (read, write),
            ClientSession(read, write) as client,
        ):
            await client.initialize()
            tools = await client.list_tools()
            assert sorted(t.name for t in tools.tools) == sorted(HARNESS_TOOL_NAMES)
            catalog = json.dumps([t.model_dump(mode="json") for t in tools.tools], sort_keys=True)
            catalog_digests[command] = hashlib.sha256(catalog.encode()).hexdigest()
            reply = await client.call_tool("get_runtime_status", {})
            assert not reply.is_error
            data = json.loads(reply.content[0].text)["data"]
            assert data["usable_for_real_execution"] is False
            for name in ("daemon_instance_id", "supervision_state", "hardware_actions_executed"):
                assert data[name] == status[name]
            denied = await client.call_tool(
                "request_action",
                {"capability_id": "fixture.unavailable", "arguments": {}, "execution_mode": "REAL"},
            )
            assert denied.is_error
            assert json.loads(denied.content[0].text)["error"]["code"] == "INTERACTION_REQUIRED"
    assert len(set(catalog_digests.values())) == 1
    after = cli("daemon", "status", "--json")
    assert after["daemon_instance_id"] == status["daemon_instance_id"]
    assert after["hardware_actions_executed"] == 0
    assert after["ledger"]["head_mac"] == ledger["head_mac"]
    print(
        json.dumps(
            {
                "commit": expected_commit,
                "instance": status["daemon_instance_id"],
                "key_id": ledger["key_id"],
                "sequence": ledger["head_sequence"],
                "fingerprint": fingerprint,
                "state": status["supervision_state"],
                "tool_count": len(tools.tools),
                "daemon_peer": status["daemon_peer"],
                "catalog_digests": catalog_digests,
                "verified_tasks": suite["validated_tasks"],
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(verify(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None))
