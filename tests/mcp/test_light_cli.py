"""No physics, data clients, MCP protocol implementation or legacy CLI for local setup."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("args", "status"),
    [
        ("--help", 0),
        ("serve --help", 0),
        ("health --json", 0),
        ("install unitree-g1 --offline --dry-run --json", 0),
        ("list --offline --json", 0),
        ("inspect missing --json", 1),
        ("call sensor reset", 2),
    ],
)
def test_mcp_setup_routes_avoid_server_import(tmp_path: Path, args: str, status: int):
    import rosclaw

    probe = """import sys
class NoRuntime:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {'rosclaw.cli', 'mcp', 'rosclaw.mcp.server', 'rosclaw.core.runtime',
                        'rosclaw.memory', 'rosclaw.practice', 'rosclaw.sandbox',
                        'pyseekdb', 'mujoco', 'powercontext', 'numpy'}:
            raise AssertionError(f"eager import of {fullname}")
sys.meta_path.insert(0, NoRuntime())
from rosclaw.entrypoint import main
sys.exit(main())
"""
    result = subprocess.run(
        [sys.executable, "-c", probe, "mcp", *args.split()],
        cwd=tmp_path,
        timeout=10,
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(rosclaw.__file__).resolve().parents[1]),
            "ROSCLAW_HOME": str(tmp_path / "home"),
        },
    )
    assert result.returncode == status, result.stderr
    assert "Traceback" not in result.stderr
    if "--help" in args:
        assert "--transport" in result.stdout if "serve" in args else "serve" in result.stdout
    elif "inspect" in args:
        assert "missing" in result.stderr
