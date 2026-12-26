"""Minimal echo MCP server for testing the stdio protocol handshake.

This server is spawned by tests that want to exercise the real MCP
initialize handshake instead of mocking ``_handshake_stdio``.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

server = MCPServer("echo")


@server.tool()
def echo() -> str:
    """Echo the provided message."""
    return "echo"


if __name__ == "__main__":
    server.run()
