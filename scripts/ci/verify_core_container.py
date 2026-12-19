"""Check a new, device-free Compose project from inside its installed Core image."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from importlib.util import find_spec

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from rosclaw.agent.tool_catalog import HARNESS_TOOL_NAMES
from rosclaw.version_diag import wheel_commit


def cli(*args: str) -> dict:
    return json.loads(subprocess.check_output(["rosclaw", *args], timeout=20))


async def verify(expected_commit: str, previous: str | None) -> None:
    assert os.getuid() != 0 and wheel_commit() == expected_commit
    for extra in ("mujoco", "scipy", "powercontext", "pyseekdb", "torch", "openai"):
        assert find_spec(extra) is None, extra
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

    server = StdioServerParameters(command="rosclaw", args=["mcp", "serve"])
    async with (
        asyncio.timeout(30),
        stdio_client(server) as (read, write),
        ClientSession(read, write) as client,
    ):
        await client.initialize()
        tools = await client.list_tools()
        assert sorted(t.name for t in tools.tools) == sorted(HARNESS_TOOL_NAMES)
        reply = await client.call_tool("get_runtime_status", {})
        data = json.loads(reply.content[0].text)["data"]
        assert data["usable_for_real_execution"] is False
        for name in ("daemon_instance_id", "supervision_state", "hardware_actions_executed"):
            assert data[name] == status[name]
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
                "verified_tasks": suite["validated_tasks"],
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(verify(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None))
