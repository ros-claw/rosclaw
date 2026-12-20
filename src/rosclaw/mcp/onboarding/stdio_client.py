"""Bounded MCP stdio exchanges for adapter discovery and sensor tools."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import selectors
import signal
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import yaml

from rosclaw import __version__
from rosclaw.adapter_checkout import checkout_matches
from rosclaw.adapter_registry import (
    InstalledRecord,
    InstalledRegistry,
    check_server_name,
    check_text,
    install_lock,
)
from rosclaw.mcp.onboarding.runner import launch_digests
from rosclaw.utils.files import parse_json_object, read_regular_file
from rosclaw.utils.yaml import load_unique_yaml


class McpStdioError(Exception):
    """Raised when an MCP stdio interaction fails."""


MAX_MCP_STDIO_LINE_BYTES = 1024 * 1024
_PROTOCOL = "2024-11-05"


def _deadline(timeout: float) -> float:
    if not math.isfinite(timeout) or not 0 < timeout <= 3600:
        raise McpStdioError("Invalid MCP timeout")
    return time.monotonic() + timeout


class McpStdioClient:
    """Single outstanding request per process, with bounded, nonblocking stdio."""

    def __init__(self, command: str, args: list[str], env: dict[str, str] | None = None):
        self.command = command
        self.args = args
        self.env = {**os.environ, **(env or {})}
        self._proc: subprocess.Popen[bytes] | None = None
        self._request_id = 0
        self._exchange_lock = threading.Lock()
        self._buffer = bytearray()

    def start(self, timeout: float = 10.0) -> None:
        if self._proc is not None:
            raise McpStdioError("MCP server is already started")
        deadline = _deadline(timeout)
        self._buffer.clear()
        try:
            process = self._proc = subprocess.Popen(
                [self.command, *self.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=self.env,
                bufsize=0,
                start_new_session=True,
            )
            assert process.stdin and process.stdout
            os.set_blocking(process.stdin.fileno(), False)
            os.set_blocking(process.stdout.fileno(), False)
            response = self._exchange(
                "initialize",
                {
                    "protocolVersion": _PROTOCOL,
                    "capabilities": {},
                    "clientInfo": {"name": "rosclaw-mcp-cli", "version": __version__},
                },
                deadline,
            )
            if response["result"].get("protocolVersion") != _PROTOCOL:
                raise McpStdioError("MCP protocol version mismatch")
            self._write({"jsonrpc": "2.0", "method": "notifications/initialized"}, deadline)
        except OSError as exc:
            self.stop()
            raise McpStdioError(f"Failed to start MCP server: {exc}") from exc
        except BaseException:
            self.stop()
            raise

    def call_tool(
        self, tool_name: str, arguments: dict[str, Any], timeout: float = 30.0
    ) -> dict[str, Any]:
        response = self._exchange(
            "tools/call", {"name": tool_name, "arguments": arguments}, _deadline(timeout)
        )
        result = response["result"]
        if result.get("isError", False) is not False:
            raise McpStdioError(f"MCP tool reported failure: {tool_name}")
        if (
            not isinstance(result.get("content"), list)
            or any(not isinstance(part, dict) for part in result["content"])
            or not isinstance(result.get("structuredContent", {}), dict)
        ):
            raise McpStdioError("Invalid MCP tool result")
        return response

    def list_tools(self, timeout: float = 10.0) -> list[dict[str, Any]]:
        deadline = _deadline(timeout)
        params: dict[str, str] = {}
        seen: set[str] = set()
        tools: dict[str, dict[str, Any]] = {}
        total = 0
        for _ in range(32):
            page = self._exchange("tools/list", params, deadline)["result"]
            total += len(json.dumps(page))
            if not isinstance(page.get("tools"), list) or total > 4 * MAX_MCP_STDIO_LINE_BYTES:
                raise McpStdioError("Invalid or oversized MCP tool list")
            for item in page["tools"]:
                name = item.get("name") if isinstance(item, dict) else None
                if not isinstance(name, str) or not name.strip() or name in tools:
                    raise McpStdioError("Missing or duplicate MCP tool name")
                tools[name] = item
            cursor = page.get("nextCursor")
            if cursor is None:
                return list(tools.values())
            if not isinstance(cursor, str) or not cursor or cursor in seen:
                raise McpStdioError("Invalid MCP tool list cursor")
            seen.add(cursor)
            params = {"cursor": cursor}
        raise McpStdioError("MCP tool list exceeded page limit")

    def stop(self, timeout: float = 0.25) -> None:
        """Keep the leader unreaped until its whole session group has been signalled."""
        process, self._proc = self._proc, None
        if process is None:
            return
        try:
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                if hasattr(os, "waitid"):
                    deadline = time.monotonic() + min(0.25, timeout)
                    while time.monotonic() < deadline:
                        if os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                            break
                        time.sleep(0.005)
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=1)
        finally:
            for stream in (process.stdin, process.stdout):
                if stream:
                    stream.close()

    def _exchange(self, method: str, params: dict[str, Any], deadline: float) -> dict[str, Any]:
        if not self._exchange_lock.acquire(blocking=False):
            raise McpStdioError("MCP session already has an outstanding request")
        try:
            while b"\n" in self._buffer:
                line = self._readline(deadline)
                if line.strip() and self._response(line, deadline) is not None:
                    raise McpStdioError("Unexpected MCP response before request")
            self._request_id += 1
            self._write(
                {"jsonrpc": "2.0", "id": self._request_id, "method": method, "params": params},
                deadline,
            )
            while True:
                line = self._readline(deadline)
                if not line.strip():
                    continue
                message = self._response(line, deadline)
                if message is None:
                    continue
                if (
                    type(message.get("id")) is not int
                    or message["id"] != self._request_id
                    or "method" in message
                ):
                    raise McpStdioError("Unexpected MCP response identity")
                if "error" in message or not isinstance(message.get("result"), dict):
                    raise McpStdioError(f"MCP request failed: {method}")
                return message
        except (OSError, ValueError, TypeError, RecursionError, McpStdioError) as exc:
            self.stop()
            if isinstance(exc, McpStdioError):
                raise
            raise McpStdioError(f"Invalid MCP exchange: {method}") from exc
        finally:
            self._exchange_lock.release()

    def _response(self, line: bytes, deadline: float) -> dict[str, Any] | None:
        message = parse_json_object(line.decode("utf-8"))
        if message.get("jsonrpc") != "2.0":
            raise McpStdioError("Invalid JSON-RPC version")
        if "method" in message and not ({"result", "error"} & message.keys()):
            if "id" not in message:
                return None
            if message["method"] == "ping" and type(message["id"]) in (int, str):
                self._write({"jsonrpc": "2.0", "id": message["id"], "result": {}}, deadline)
                return None
        return message

    @staticmethod
    def _ready(fd: int, event: int, deadline: float) -> None:
        remaining = deadline - time.monotonic()
        with selectors.DefaultSelector() as selector:
            selector.register(fd, event)
            if remaining <= 0 or not selector.select(remaining):
                raise McpStdioError("MCP stdio deadline exceeded")

    def _write(self, message: dict[str, Any], deadline: float) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise McpStdioError("MCP server not started")
        fd = self._proc.stdin.fileno()
        data = memoryview((json.dumps(message, allow_nan=False) + "\n").encode())
        if len(data) > MAX_MCP_STDIO_LINE_BYTES:
            raise McpStdioError("MCP request exceeded the stdio line limit")
        while data:
            self._ready(fd, selectors.EVENT_WRITE, deadline)
            data = data[os.write(fd, data) :]

    def _readline(self, deadline: float) -> bytes:
        if self._proc is None or self._proc.stdout is None:
            raise McpStdioError("MCP server not started")
        fd = self._proc.stdout.fileno()
        while (index := self._buffer.find(b"\n")) < 0:
            if len(self._buffer) >= MAX_MCP_STDIO_LINE_BYTES:
                raise McpStdioError("MCP response exceeded the stdio line limit")
            self._ready(fd, selectors.EVENT_READ, deadline)
            data = os.read(fd, min(65536, MAX_MCP_STDIO_LINE_BYTES - len(self._buffer)))
            if not data:
                raise McpStdioError("MCP response stream ended")
            self._buffer.extend(data)
        line = bytes(self._buffer[:index])
        del self._buffer[: index + 1]
        return line


def _load_transport(
    registry: InstalledRegistry, name: str
) -> tuple[InstalledRecord, dict[str, Any]]:
    record = registry.get(check_server_name(name))
    if record is None or record.status != "installed":
        raise McpStdioError(f"MCP_NOT_ACTIVE {name}")
    root = registry.home / "mcp"
    path = root / "runtime" / f"{name}.yaml"
    raw = read_regular_file(path, max_bytes=1 << 20)
    if (
        record.runtime_config_path != str(path)
        or record.extra.get("runtime_sha256") != hashlib.sha256(raw).hexdigest()
    ):
        raise McpStdioError(f"MCP_RUNTIME_CHANGED reinstall {name} from the reviewed source")
    config = load_unique_yaml(raw, plain=True)
    if not isinstance(config, dict) or any(
        config.get(k) != value
        for k, value in (
            ("server_name", name),
            ("id", record.manifest_id),
            ("name", record.name),
            ("version", record.version),
        )
    ):
        raise ValueError
    transport = config.get("transport")
    if not isinstance(transport, dict) or transport.get("type") != "stdio":
        raise ValueError
    check_text(transport.get("command"))
    args, env = transport.get("args", []), transport.get("env", {})
    if (
        not isinstance(args, list)
        or not isinstance(env, dict)
        or any(not isinstance(x, str) or "\0" in x for x in (*args, *env.values()))
        or any("=" in check_text(key) for key in env)
    ):
        raise ValueError
    if record.artifact_type in ("git", "local_path"):
        installed = root / "installed" / name
        python = record.extra.get("adapter_python")
        if (
            not isinstance(python, str)
            or not Path(python).is_absolute()
            or not Path(python).is_file()
            or not os.access(python, os.X_OK)
        ):
            raise McpStdioError(f"MCP_INTERPRETER_UNAVAILABLE reinstall {name}")
        managed = record.extra.get("managed_environment")
        if managed is not None and (
            not isinstance(managed, str)
            or Path(managed).parent != installed
            or Path(managed) / "bin/python" != Path(python)
            or Path(managed).is_symlink()
            or not (Path(managed) / "pyvenv.cfg").is_file()
        ):
            raise McpStdioError(f"MCP_ENVIRONMENT_CHANGED reinstall {name}")
        wrapper = installed / "run_server.py"
        if (
            args != [str(wrapper)]
            or env.get("ROSCLAW_HOME") != str(registry.home)
            or record.extra.get("source_type") != record.artifact_type
            or record.extra.get("wrapper_sha256") != launch_digests(path, wrapper)["wrapper_sha256"]
        ):
            raise McpStdioError(f"MCP_WRAPPER_CHANGED reinstall {name}")
        source = Path(record.server_dir)
        if record.artifact_type == "git" and (
            source != installed / "source"
            or not checkout_matches(source, record.extra.get("repo_commit", ""))
        ):
            raise McpStdioError(f"MCP_CHECKOUT_CHANGED restore the pinned source of {name}")
        if not source.is_dir():
            raise ValueError
    elif record.artifact_type.lower() not in ("python", "pypi", "pip") or record.extra.get(
        "source_type"
    ):
        raise ValueError
    return record, config


@contextlib.contextmanager
def active_runtime(
    server_name: str, home: Path | str | None = None
) -> Iterator[tuple[InstalledRecord, dict[str, Any]]]:
    """Serialize launch and dispatch with publication, never with model think time."""
    with contextlib.ExitStack() as stack:
        try:
            registry = InstalledRegistry(home)
            stack.enter_context(install_lock(registry.home, read=True))
            config = _load_transport(registry, server_name)
        except (OSError, ValueError, TypeError, RecursionError, yaml.YAMLError) as exc:
            raise McpStdioError(f"MCP_RUNTIME_INVALID check installation of {server_name}") from exc
        yield config


def load_runtime_config(server_name: str, home: Path | str | None = None) -> dict[str, Any]:
    """Inspect the verified runtime configuration for an active installation."""
    with active_runtime(server_name, home) as (_, config):
        return config


def call_server_tool(
    server_name: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    home: Path | str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    with McpServerSession(server_name, home, min(timeout, 20.0)) as session:
        return session.call(tool_name, arguments, timeout)


def list_server_tools(
    server_name: str, home: Path | str | None = None, timeout: float = 20.0
) -> list[dict[str, Any]]:
    with McpServerSession(server_name, home, timeout) as session:
        return session.list_tools(timeout)


def health_smoke(
    server_name: str, home: Path | str | None = None, timeout: float = 20.0
) -> dict[str, Any]:
    """Run a lightweight health smoke test: handshake and list tools."""
    try:
        tools = list_server_tools(server_name, home=home, timeout=timeout)
        return {
            "healthy": True,
            "server_name": server_name,
            "tools_count": len(tools),
            "tools": [t.get("name") for t in tools],
        }
    except Exception as exc:
        return {
            "healthy": False,
            "server_name": server_name,
            "error": str(exc),
        }


class McpServerSession:
    """Stateful session with an installed MCP stdio server.

    Some tools (e.g. ``start_pipeline`` followed by ``capture_aligned_rgbd``)
    require state to persist across calls. This context manager keeps one
    server process alive for the duration of the ``with`` block.
    """

    def __init__(
        self, server_name: str, home: Path | str | None = None, start_timeout: float = 10.0
    ):
        self.home = InstalledRegistry(home).home
        self.server_name = server_name
        self.start_timeout = start_timeout
        self._client: McpStdioClient | None = None
        self._record: InstalledRecord | None = None

    def __enter__(self) -> McpServerSession:
        if self._client is not None:
            raise McpStdioError("Session already started")
        with active_runtime(self.server_name, self.home) as (record, config):
            transport = config["transport"]
            client = McpStdioClient(
                transport["command"], transport.get("args", []), env=transport.get("env", {})
            )
            client.start(timeout=self.start_timeout)
            self._client = client
            self._record = record
        return self

    @contextlib.contextmanager
    def _active(self) -> Iterator[McpStdioClient]:
        if self._client is None:
            raise McpStdioError("Session not started")
        with active_runtime(self.server_name, self.home) as (record, _):
            if record != self._record:
                raise McpStdioError("MCP_RUNTIME_CHANGED restart session")
            yield self._client

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._client is not None:
            self._client.stop()
            self._client = None

    def call(
        self, tool_name: str, arguments: dict[str, Any] | None = None, timeout: float = 30.0
    ) -> dict[str, Any]:
        with self._active() as client:
            response = client.call_tool(tool_name, arguments or {}, timeout=timeout)
        return cast(dict[str, Any], response["result"])

    def list_tools(self, timeout: float = 10.0) -> list[dict[str, Any]]:
        with self._active() as client:
            return client.list_tools(timeout=timeout)
