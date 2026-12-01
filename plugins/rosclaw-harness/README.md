# ROSClaw Harness

This plugin connects a local coding agent to ROSClaw's daemon-owned robot tools. Install the ROSClaw wheel on the machine running the host and make the `rosclaw` command available there. The host must be able to access the configured daemon socket. REAL actions use the operator confirmation flow.

Begin with the robot state and capability list. Use the action ID to follow the task, cancel it, or read the terminal receipt. Report stop evidence separately from the cancellation request.

## Pi

Pi 1.7.0 connected over stdio and listed the same 11 tools. From an environment with the installed `rosclaw` command, add the server and check discovery.

```sh
pi mcp add rosclaw --env ROSCLAW_AGENT_CLIENT=pi -- rosclaw mcp serve --tool-profile harness
pi mcp list
```

The ROSClaw Native Agent bundles Pi 0.85.1. Its installed CLI uses a separate integration. Pi 1.7.0 has passed discovery, with the model and real-robot journey pending. See the [Pi MCP documentation](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/mcp.md).

## Python SDK

Direct Python callers and MCP share the daemon path. Keep the async client context open while it owns an action. Use the action ID to query status after reconnecting and use `cancel` for explicit cancellation.

```python
from rosclaw.harness import HarnessClient


async def read_robot():
    async with HarnessClient() as robot:
        return await robot.get_robot_state()
```
