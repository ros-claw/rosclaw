"""Use the registered MCP handlers and their JSON envelopes in isolated SIM journeys."""

import json

from rosclaw.mcp import tools
from rosclaw.mcp.schemas.common import MCPError


async def call_simulation_tool(tool, **params):
    """Keep the audited handler boundary, including structured errors and REAL denial."""
    if tool is tools.request_action:
        if params.get("execution_mode") != "SIMULATION":
            raise ValueError("Only explicit SIMULATION actions are allowed in this fixture")
    elif tool not in (
        tools.get_action_status,
        tools.get_runtime_status,
        tools.emergency_stop,
        tools.cancel_action,
    ):
        raise ValueError("Unexpected simulation tool")
    response = json.loads(await tool(**params))
    if response.get("ok") is not True:
        error = response["error"]
        raise MCPError(error["code"], error["message"], details=error.get("details"))
    return response["data"]
