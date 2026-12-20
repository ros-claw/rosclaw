"""A transport is launchable only while its installation is current."""

import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from rosclaw.adapter_registry import InstalledRegistry
from rosclaw.mcp.onboarding import stdio_client as stdio
from rosclaw.mcp.onboarding.health import HealthRunner
from rosclaw.mcp.onboarding.source_installer import install_from_git

from .test_source_installer_revision import _source_repository


@pytest.fixture
def adapter(installed_unitree, fake_home, unitree_manifest):
    registry = InstalledRegistry(fake_home)
    record = registry.get(unitree_manifest.server_name)
    runtime = Path(record.runtime_config_path)
    record.extra["runtime_sha256"] = hashlib.sha256(runtime.read_bytes()).hexdigest()
    registry.add(record)
    return registry, record, runtime


@pytest.mark.parametrize("cause", ["disabled", "missing", "changed", "deactivated", "unbound"])
@pytest.mark.parametrize("operation", ["list", "session", "call", "health"])
def test_no_launch_after_installation_changes(adapter, unitree_manifest, cause, operation):
    registry, record, runtime = adapter
    name = record.server_name
    session = stdio.McpServerSession(name)
    if cause == "disabled":
        registry.update_status(name, "disabled")
    elif cause == "missing":
        registry.remove(name)
    elif cause == "changed":
        runtime.write_bytes(runtime.read_bytes() + b"\n")
    elif cause == "deactivated":
        record.runtime_config_path = None
        registry.add(record)
    else:
        record.extra.clear()
        registry.add(record)
    with (
        patch.object(stdio, "McpStdioClient") as client,
        patch("rosclaw.mcp.onboarding.health._run_handshake_stdio") as handshake,
    ):
        if operation == "health":
            report = HealthRunner(home=registry.home).check(
                name, manifest=unitree_manifest, full=True
            )
            assert not any(
                row.passed for row in report.checks if row.category in {"install", "protocol"}
            )
        else:
            with pytest.raises(stdio.McpStdioError):
                if operation == "session":
                    with session:
                        pass
                elif operation == "list":
                    stdio.list_server_tools(name)
                else:
                    stdio.call_server_tool(name, "status")
        client.assert_not_called()
        handshake.assert_not_called()


@pytest.mark.parametrize(
    "field, value",
    [
        ("id", "wrong"),
        ("name", "wrong"),
        ("version", "2"),
        ("server_name", "other"),
        ("transport.type", "http"),
        ("transport.command", "  "),
        ("transport.args", "-v"),
        ("transport.env", {"a=b": "x"}),
        ("transport.args", [None]),
        ("transport.env", {"k": None}),
        ("duplicate", "version: 1"),
    ],
)
def test_malformed_transport_cannot_be_launched_with_matching_digest(adapter, field, value):
    registry, record, runtime = adapter
    data = yaml.safe_load(runtime.read_bytes())
    if "." in field:
        data["transport"][field.split(".")[1]] = value
    else:
        data[field] = value
    runtime.write_text(yaml.safe_dump(data) + (value if field == "duplicate" else ""))
    record.extra["runtime_sha256"] = hashlib.sha256(runtime.read_bytes()).hexdigest()
    registry.add(record)
    with pytest.raises(stdio.McpStdioError):
        stdio.load_runtime_config(record.server_name)


def test_session_does_not_follow_rebinding(adapter):
    registry, record, _ = adapter
    name = record.server_name
    with patch.object(stdio, "McpStdioClient") as client:
        with stdio.McpServerSession(name) as session:
            registry.update_status(name, "disabled")
            with pytest.raises(stdio.McpStdioError):
                session.call("status")
            client.return_value.call_tool.assert_not_called()
        client.return_value.stop.assert_called_once()


def test_health_does_not_run_changed_hub_command(adapter, unitree_manifest):
    registry, record, _ = adapter
    unitree_manifest.mcp.transport.args = ["other"]
    with patch("rosclaw.mcp.onboarding.health._run_handshake_stdio") as handshake:
        report = HealthRunner(home=registry.home).check(
            record.server_name, manifest=unitree_manifest, full=True
        )
        handshake.assert_not_called()
        assert not next(row.passed for row in report.checks if row.category == "protocol")


@pytest.mark.parametrize("part", ["wrapper", "source"])
def test_git_launch_binds_wrapper_and_source(tmp_path, fake_home, part):
    repo, first, _ = _source_repository(tmp_path)
    name = "locked-mcp"
    install = install_from_git(
        str(repo), server_name=name, home=fake_home, no_install_deps=True, revision=first
    )
    assert install.success
    config = stdio.load_runtime_config(name)
    path = (
        Path(config["transport"]["args"][0])
        if part == "wrapper"
        else install.local_path / "mcp_server.py"
    )
    path.write_text("print('different')\n")
    with pytest.raises(stdio.McpStdioError):
        stdio.load_runtime_config(name)


def test_reject_path_traversal_without_opening_config(fake_home):
    (fake_home / "mcp/runtime").mkdir(parents=True)
    (fake_home / "mcp/unregistered.yaml").write_text("{}")
    with pytest.raises(stdio.McpStdioError):
        stdio.load_runtime_config("../unregistered")


def test_session_cannot_follow_identical_config_after_reinstall(tmp_path, fake_home):
    repo, first, latest = _source_repository(tmp_path)
    name = "locked-mcp"

    def install(revision):
        result = install_from_git(
            str(repo), server_name=name, home=fake_home, no_install_deps=True, revision=revision
        )
        assert result.success
        return stdio.load_runtime_config(name)

    config = install(first)
    with patch.object(stdio, "McpStdioClient") as client, stdio.McpServerSession(name) as session:
        assert config == install(latest)
        with pytest.raises(stdio.McpStdioError):
            session.list_tools()
        client.return_value.list_tools.assert_not_called()


@pytest.mark.parametrize("entrypoint", ["../other.py", "/tmp/server", "./../other", "a/../b", "-m"])
def test_source_entrypoint_must_be_owned(tmp_path, fake_home, entrypoint):
    from rosclaw.mcp.onboarding.source_installer import install_from_local_path

    source = tmp_path / "sensor"
    source.mkdir()
    (source / "manifest.yaml").write_text(
        yaml.safe_dump({"name": "sensor", "entrypoint": entrypoint})
    )
    result = install_from_local_path(source, "sensor", fake_home, no_install_deps=True)
    assert not result.success
    assert InstalledRegistry(fake_home).get("sensor") is None
