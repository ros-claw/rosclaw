"""Check real command entry points in fresh interpreters, without timing assertions."""

import json
import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("args", "exit_code", "contains"),
    [
        (["--version"], 0, "rosclaw "),
        (["version", "--json"], 0, "rosclaw_version"),
        (["version", "--verbose", "--json"], 0, "wheel_commit"),
        (["ros", "compile-navigation-body", "--help"], 0, "--policy"),
        (["ros", "review-navigation", "--help"], 0, "--requirements"),
        (["regime"], 1, "regime requires a subcommand"),
        (["regime", "status", "--help"], 0, "--hand"),
        (["regime", "replay", "--help"], 0, "--practice-id"),
        (["how", "replay-patch", "--help"], 0, "--current-params"),
        (["how", "decide", "--help"], 0, "--choreography-contract"),
        (["how", "selective-metrics", "--help"], 0, "--domain"),
        (["regime", "status", "--data-root", "missing"], 2, "error"),
        (["how", "replay-patch", "--practice-id", "missing", "--patch", "bad"], 2, "error"),
    ],
)
def test_entrypoint_does_not_assemble_unrelated_services(tmp_path, args, exit_code, contains):
    code = """
import sys
from rosclaw.entrypoint import main

try:
    rc = main()
except SystemExit as exc:
    rc = exc.code
forbidden = {
    'rosclaw.cli', 'rosclaw.knowledge.facade', 'rosclaw.memory.seekdb_client',
    'rosclaw.how.client', 'rosclaw.core.runtime', 'rosclaw.practice.storage.catalog',
    'rosclaw.simforge', 'mcp', 'mujoco', 'pyseekdb', 'powercontext',
}
assert not forbidden.intersection(sys.modules), sorted(forbidden.intersection(sys.modules))
sys.exit(rc)
"""
    result = subprocess.run(
        [sys.executable, "-c", code, *args],
        env={**os.environ, "ROSCLAW_HOME": str(tmp_path), "ROSCLAW_DISABLE_TELEMETRY": "1"},
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == exit_code, result.stderr
    assert contains in result.stdout
    if "--json" in args:
        from rosclaw import __version__

        assert json.loads(result.stdout)["rosclaw_version"] == __version__


def test_explicit_memory_and_how_exports_keep_their_identity():
    from rosclaw import how, memory
    from rosclaw.how.client import HowClient
    from rosclaw.how.intervention import diagnose
    from rosclaw.memory.seekdb_client import InMemoryStructuredStore

    for package in (memory, how):
        assert set(package.__all__) <= set(dir(package))
        for name in package.__all__:
            assert getattr(package, name) is getattr(package, name)
        with pytest.raises(AttributeError):
            _ = package.missing_export
    assert how.HowClient is HowClient and how.diagnose is diagnose
    assert memory.MemorySeekDB is memory.InMemoryStructuredStore is InMemoryStructuredStore


def test_selective_metrics_rejects_incompatible_store_path(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "rosclaw.entrypoint",
            "how",
            "selective-metrics",
            "--backend",
            "memory",
            "--v2-path",
            "not-a-server",
        ],
        env={**os.environ, "ROSCLAW_HOME": str(tmp_path), "ROSCLAW_DISABLE_TELEMETRY": "1"},
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 2
    assert "[ROSClaw] Local paths require a SeekDB runtime" in result.stderr
    assert "Traceback" not in result.stderr
