"""The CLI may only run ROSClaw's own benchmark resources."""

import argparse
import subprocess
from pathlib import Path

import pytest

from rosclaw.memory import cli


@pytest.mark.parametrize("layout", ["site-packages", "src"])
def test_benchmark_is_bound_to_package_or_source_checkout(layout, tmp_path, monkeypatch):
    package = tmp_path / layout / "rosclaw"
    directory = (tmp_path if layout == "src" else package) / "benchmarks/memory"
    directory.mkdir(parents=True)
    if layout == "src":
        (tmp_path / "pyproject.toml").touch()
    script = directory / "run_benchmark.py"
    script.touch()
    calls = []
    monkeypatch.setattr(cli, "__file__", str(package / "memory/cli.py"))
    monkeypatch.setattr(subprocess, "call", lambda cmd: calls.append(cmd) or 17)
    decoy = package.parent / "benchmarks/memory/run_benchmark.py"
    decoy.parent.mkdir(parents=True)
    decoy.touch()
    monkeypatch.chdir(decoy.parent)
    assert cli.cmd_memory_v2_benchmark(argparse.Namespace()) == 17
    assert Path(calls[0][1]) == script
    script.unlink()
    assert cli.cmd_memory_v2_benchmark(argparse.Namespace()) == 1
    assert len(calls) == 1
