"""Body-scoped commands must not be redirected to a different active body."""
import sys

import pytest

from rosclaw.body.registry import BodyRegistryError, BodyRegistryManager
from rosclaw.cli import main
from rosclaw.integrations.lerobot import cli
from rosclaw.integrations.lerobot.rollout import loop


@pytest.fixture
def bodies(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    monkeypatch.setenv("ROSCLAW_HOME", str(workspace))
    for name in ("left", "right"):
        monkeypatch.setattr(
            sys, "argv", ["rosclaw", "body", "create", "--robot", "unitree-g1", "--name", name],
        )
        assert main() == 0
    registry = BodyRegistryManager(workspace)
    assert registry.get_current_body_id() == "right"
    return registry


@pytest.mark.parametrize("resolve", [cli._resolve_effective_body_for_mapping, loop._load_body])
def test_mapping_and_rollout_use_selected_body(bodies, resolve):
    assert resolve("left").body_instance_id == "left"
    assert resolve("current").body_instance_id == "right"
    assert resolve(None).body_instance_id == "right"
    assert bodies.get_current_body_id() == "right"


@pytest.mark.parametrize("resolve", [cli._resolve_effective_body_for_mapping, loop._load_body])
def test_removed_body_does_not_default_to_current(bodies, resolve):
    with pytest.raises(BodyRegistryError):
        resolve("removed")
    assert bodies.get_current_body_id() == "right"


@pytest.mark.parametrize("case", ["missing", "conflicting", "execute"])
def test_reject_body_before_acquiring_observation_source(tmp_path, monkeypatch, case):
    from types import SimpleNamespace

    def unexpected(**kwargs):
        pytest.fail("must not open a collector")

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "workspace"))
    monkeypatch.setattr(loop, "BodyObservationSource", unexpected)
    outcome = loop.run_shadow_loop(loop.RolloutConfig(
        mode=loop.RolloutMode.SHADOW, policy_path="offline", body_id="left",
        body_override=SimpleNamespace(body_instance_id="right") if case == "conflicting" else None,
        execute=case == "execute",
    ))
    assert outcome.stop_reason in (
        loop.RolloutStopReason.INCOMPATIBLE_MAPPING, loop.RolloutStopReason.RUNTIME_FAILURE
    )
    assert outcome.errors and outcome.hardware_actions_executed == 0
    assert not outcome.trace_path


@pytest.mark.parametrize("case", ["absent", "missing", "boolean", "nan", "duplicate", "other_robot", "valid"])
def test_no_fabricated_joint_measurements_in_shadow(monkeypatch, case):
    from types import SimpleNamespace

    from rosclaw.integrations.lerobot.rollout import observation_source

    state = SimpleNamespace(
        robot_id="other" if case == "other_robot" else "test",
        joints={"a": {"position_rad": 0.0}, "b": SimpleNamespace(position_rad=1.2)},
        raw={"captured_at_monotonic_ns": 7351},
    )
    if case == "absent":
        state.joints.pop("a")
    elif case in {"missing", "boolean", "nan"}:
        state.joints["b"].position_rad = {"missing": None, "boolean": True, "nan": float("nan")}[case]
    interface = SimpleNamespace(initialize=lambda: None, get_body_state=lambda: state)
    monkeypatch.setattr(observation_source, "SenseInterface", lambda **kw: interface)
    source = loop.BodyObservationSource(
        robot_id="test", body_joint_names=["b", "b"] if case == "duplicate" else ["b", "a"],
    )
    if case == "valid":
        obs = source.get_observation(0)
        assert obs["observation.state"] == [1.2, 0.0]
        assert obs["state_names"] == ["b", "a"]
        assert obs["captured_at_monotonic_ns"] == 7351
    else:
        with pytest.raises(ValueError):
            source.get_observation(0)
