"""Regression tests for installed and Python module MCP launchers."""

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "module_name",
    [
        "rosclaw.mcp.server",
        "rosclaw.mcp.minimal_server",
        "rosclaw.mcp.ur5_server",
    ],
)
def test_mcp_module_imports(module_name: str) -> None:
    """Legacy direct imports remain available while their callers migrate."""
    result = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"Failed to import {module_name}: {result.stderr}"


def test_installed_mcp_launchers_use_one_entrypoint() -> None:
    manifest = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = manifest["project"]["scripts"]
    assert scripts["rosclaw-mcp"] == scripts["rosclaw-mcp-serve"] == "rosclaw.mcp.server:main"
    assert "rosclaw-ur5-mcp" not in scripts


def test_legacy_ur5_module_retires_without_loading_ros(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import runpy
import sys

class NoLegacyRuntime:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in {"rclpy", "numpy", "mujoco"}:
            raise RuntimeError(f"Legacy startup imported {fullname}")

sys.meta_path.insert(0, NoLegacyRuntime())
runpy.run_module("rosclaw.mcp.ur5_server", run_name="__main__")
""",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 2, result.stderr
    assert "retired" in result.stderr
    assert "rosclaw mcp serve" in result.stderr
    assert result.stdout == ""
