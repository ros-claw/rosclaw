"""Product imports preserve the archive reader and daemon approval boundary."""

from importlib.util import find_spec

import pytest


@pytest.mark.parametrize(
    "name",
    [
        "console",
        "operator.broker",
        "task_kernel.acceptance",
        "task_kernel.coordinator",
        "task_kernel.deliverables",
        "task_kernel.operation_manager",
        "task_kernel.process_identity",
        "task_kernel.projection",
        "task_kernel.run_store",
        "task_kernel.service",
        "task_kernel.task_spec",
        "task_kernel.verifier",
    ],
)
def test_no_native_mission_writers_or_process_managers(name):
    assert find_spec(f"rosclaw.{name}") is None


def test_archive_and_operator_contracts_are_still_available():
    from rosclaw import operator
    from rosclaw.task_kernel import artifact_payload
    from rosclaw.task_kernel.verifier_plugins import TrajectoryVerifier

    assert callable(TrajectoryVerifier.check)
    assert callable(operator.OperatorProposalStore)
    assert callable(artifact_payload.read_regular_file)
    assert callable(artifact_payload.publish_copy)
    assert not hasattr(operator, "OperatorBroker")
    assert not hasattr(artifact_payload, "write_snapshot")


def test_old_install_cannot_extend_core_or_sandbox(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    import rosclaw

    extra = tmp_path / "rosclaw"
    (extra / "sandbox").mkdir(parents=True)
    for root in (extra, extra / "sandbox"):
        (root / "retired.py").write_text("raise AssertionError")
    test = """
import importlib.util
import sys
sys.path[:0] = sys.argv[1:]
import rosclaw
import rosclaw.sandbox
for package in (rosclaw, rosclaw.sandbox):
    assert len(package.__path__) == 1, package.__path__
    assert importlib.util.find_spec(package.__name__ + '.retired') is None
"""
    subprocess.run(
        [sys.executable, "-I", "-c", test, Path(rosclaw.__file__).parents[1], tmp_path],
        check=True,
        cwd=tmp_path,
    )
