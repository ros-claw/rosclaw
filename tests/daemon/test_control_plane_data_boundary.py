"""The physical daemon does not initialize an optional data service."""

import os
import subprocess
import sys
import textwrap


def test_daemon_starts_and_stops_with_data_and_memory_imports_blocked(tmp_path):
    check = textwrap.dedent("""
        import sys
        from importlib.abc import MetaPathFinder

        class BlockDataPlane(MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[:2] in (
                    ["rosclaw", "storage"], ["rosclaw", "memory"], ["rosclaw", "agentd"],
                    ["rosclaw", "provider"], ["rosclaw", "practice"], ["rosclaw", "sandbox"],
                ) or fullname.split(".")[0] in (
                    "pymysql", "pyseekdb", "powercontext", "mujoco", "rosclaw_sandbox_mujoco",
                    "mcap", "torch", "openai", "rosclaw_sandbox_lean",
                ):
                    raise AssertionError(f"physical daemon imported {fullname}")

        sys.meta_path.insert(0, BlockDataPlane())
        from rosclaw.daemon.cli import build_daemon_runtime
        runtime = build_daemon_runtime("data-boundary-fixture")
        try:
            assert runtime.firewall is not None
            assert runtime.sandbox is None
            stop = runtime.request_emergency_stop(reason="fixture")
            assert stop.errors[0]["code"] == "NO_STOP_TARGETS"
        finally:
            runtime.stop()
    """)
    result = subprocess.run(
        [sys.executable, "-c", check],
        env={**os.environ, "ROSCLAW_HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "data" / "memory" / "knowledge.sqlite").exists()
