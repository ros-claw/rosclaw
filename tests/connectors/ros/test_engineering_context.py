"""ROS engineering evidence must be current and match the observed body."""

from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace

import pytest

from rosclaw.connectors.ros.engineering import compile_engineering_case
from rosclaw.connectors.ros.engineering.context import augment_engineering_sources
from rosclaw.contracts.agent.context import CompilationError, StaleSourceError
from tests.connectors.ros.test_engineering_case_compiler import NOW, setup

_BODY_HASH = "sha256:" + "a" * 64


@dataclass(frozen=True)
class SelfFacts:
    self_snapshot_hash: str = "original-self"
    summary: str = "original self"
    health: str = "OK"


class FixedSelf:
    def get_self(self, body_id):
        return SelfFacts()


@dataclass
class Sources:
    self_source: FixedSelf


def fixture(domain="OBSERVATION", **source_changes):
    model, urdf, requirements = setup()
    mission = SimpleNamespace(body_binding=SimpleNamespace(effective_body_hash=_BODY_HASH))
    source = {
        "schema_version": "rosclaw.sim_source_binding_evidence.v1",
        "result": "MATCHED",
        "ros_runtime_snapshot_hash": model.snapshot_hash,
        "sim_run_id": "a" * 32,
        "body_hash": _BODY_HASH,
        "reviewed_at": NOW.isoformat(),
        "observed_at": NOW.isoformat(),
        **source_changes,
    }
    case = compile_engineering_case(
        model, urdf, requirements, source_ref="fixture:original", now=NOW,
        source_review=source, evidence_domain=domain,
    )
    return Sources(FixedSelf()), model, mission, case


def test_fresh_case_augments_observations_without_mutating_original_source():
    sources, model, mission, case = fixture()
    augmented = augment_engineering_sources(sources, model, case, mission, now=NOW)
    facts = augmented.self_source.get_self(model.robot_id)
    assert facts == augment_engineering_sources(
        sources, model, case, mission, now=NOW
    ).self_source.get_self(model.robot_id)
    assert facts.self_snapshot_hash != "original-self"
    assert '"L1": "NOT_EVALUATED"' in facts.summary
    assert '"authority": "NONE"' in facts.summary
    assert sources.self_source.get_self(model.robot_id) == SelfFacts()


@pytest.mark.parametrize("change", ["historical", "body", "snapshot", "source", "tamper"])
def test_invalid_case_never_enters_live_context(change):
    sources, model, mission, case = fixture(
        domain="SEALED_REPLAY" if change == "historical" else "OBSERVATION",
        **({"body_hash": "wrong"} if change == "body" else {}),
        **({"result": "MISMATCH"} if change == "source" else {}),
    )
    if change == "snapshot":
        model.errors.append("new fact")
        model.seal()
    if change == "tamper":
        case.constraints[0].evidence_refs.append("invented")
    with pytest.raises(CompilationError):
        augment_engineering_sources(sources, model, case, mission, now=NOW)


def test_constraints_must_be_recompiled_for_a_new_review_clock():
    sources, model, mission, case = fixture()
    with pytest.raises(StaleSourceError, match="recompile engineering"):
        augment_engineering_sources(
            sources, model, case, mission, now=NOW + timedelta(milliseconds=1)
        )


def test_ros_context_adapters_import_without_native_agent():
    import subprocess
    import sys

    probe = """
import importlib.abc
import sys

class BlockNativeAgent(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "rosclaw.agentd" or fullname.startswith("rosclaw.agentd."):
            raise ImportError(f"Native Agent unavailable: {fullname}")

sys.meta_path.insert(0, BlockNativeAgent())
from rosclaw.connectors.ros.context.compiler import compile_agent_summary
from rosclaw.connectors.ros.engineering.context import augment_engineering_sources
"""
    subprocess.run([sys.executable, "-c", probe], check=True)
