"""The physical daemon does not initialize an optional data service."""

import os
import subprocess
import sys
import textwrap

import pytest


@pytest.mark.parametrize("configured", [False, True])
def test_daemon_starts_and_stops_with_data_and_memory_imports_blocked(tmp_path, configured):
    check = textwrap.dedent("""
        import sys
        from importlib.abc import MetaPathFinder

        class BlockDataPlane(MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "rosclaw.firstboot.wizard" or fullname.split(".")[:2] in (
                    ["rosclaw", "mcp"], ["rosclaw", "feedback"], ["rosclaw", "agent"],
                    ["rosclaw", "storage"], ["rosclaw", "memory"], ["rosclaw", "agentd"],
                    ["rosclaw", "provider"], ["rosclaw", "practice"], ["rosclaw", "sandbox"],
                ) or fullname.split(".")[0] in (
                    "mcp", "pymysql", "pyseekdb", "powercontext", "mujoco", "rosclaw_sandbox_mujoco",
                    "mcap", "torch", "openai", "rosclaw_sandbox_lean",
                ):
                    raise AssertionError(f"physical daemon imported {fullname}")

        sys.meta_path.insert(0, BlockDataPlane())
        from rosclaw.adapter_registry import InstalledRegistry
        import rosclaw.robot_pack.runtime_loader
        assert InstalledRegistry().list() == []
        from rosclaw.daemon.cli import build_daemon_runtime
        from rosclaw.kernel import ActionEnvelope, ExecutionMode
        from rosclaw.core.runtime import RuntimeConfig
        RuntimeConfig()
        runtime = build_daemon_runtime("data-boundary-fixture")
        try:
            assert runtime.sandbox is None
            cfg = runtime.config
            assert cfg.seekdb_url is cfg.storage.structured.dsn is cfg.seekdb_http_url is None
            assert cfg.know_api_key is cfg.knowledge.api_key is cfg.how_api_key is None
            assert cfg.know_url is cfg.knowledge.url is cfg.how_url is None
            assert cfg.knowledge.mode == "disabled" and not cfg.knowledge.enabled
            assert cfg.knowledge.store_path is None and not cfg.knowledge.curated_registry_enabled
            receipt = runtime.submit_action(ActionEnvelope(
                actor_id="fixture", agent_framework="test", session_id="fixture-session",
                body_id="data-boundary-fixture", body_snapshot_hash="sha256:fixture",
                capability_id="fixture.no-permit", arguments={}, execution_mode=ExecutionMode.REAL,
            ))
            assert receipt.errors[0]["code"] == "AUTHORIZATION_REQUIRED"
            stop = runtime.request_emergency_stop(reason="fixture")
            assert stop.errors[0]["code"] == "NO_STOP_TARGETS"
        finally:
            runtime.stop()
    """)
    env = {**os.environ, "ROSCLAW_HOME": str(tmp_path)}
    for name, value in {
        "ROSCLAW_SEEKDB_URL": "mysql://user:test@db.invalid/lab",
        "ROSCLAW_PRACTICE_HTTP_ADAPTER_URL": "http://adapter.invalid",
        "ROSCLAW_KNOWLEDGE_MODE": "service",
        "ROSCLAW_KNOW_SEEKDB_PATH": "/example/service",
        "ROSCLAW_KNOW_CURATED_REGISTRY_ENABLED": "1",
        "ROSCLAW_KNOW_API_KEY": "example",
        "ROSCLAW_HOW_API_KEY": "example",
        "ROSCLAW_KNOW_URL": "http://know.invalid",
        "ROSCLAW_HOW_URL": "http://how.invalid",
    }.items():
        env.pop(name, None)
        if configured:
            env[name] = value
    result = subprocess.run(
        [sys.executable, "-c", check],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "data" / "memory" / "knowledge.sqlite").exists()
