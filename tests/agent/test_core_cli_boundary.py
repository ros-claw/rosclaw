"""The core CLI remains usable with Native Agent modules unavailable."""

import json
import sys

import pytest

from rosclaw.entrypoint import main


def test_core_commands_work_without_native_agent(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setitem(sys.modules, "rosclaw.agentd", None)
    monkeypatch.setattr(sys, "argv", ["rosclaw", "agent", "doctor", "--help"])
    try:
        result = main()
    except SystemExit as exc:
        result = exc.code
    assert result == 0
    assert "rosclaw agent doctor" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["rosclaw", "setup", "status", "--json"])
    assert main() == 0
    status = json.loads(capsys.readouterr().out)
    assert status["model"]["owner"] == "external_host"
    assert status["robot_kit"]["kit_id"]

    monkeypatch.setitem(sys.modules, "mujoco", None)
    monkeypatch.setattr(sys, "argv", ["rosclaw", "doctor", "simulation"])
    assert main() == 1
    assert json.loads(capsys.readouterr().out)["ready"] is False


def test_legacy_simulation_diagnostic_reports_the_same_installed_backend(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    monkeypatch.setitem(sys.modules, "mujoco", None)
    monkeypatch.setattr(sys, "argv", ["rosclaw", "doctor", "simulation"])
    assert main() == 1
    core = json.loads(capsys.readouterr().out)
    monkeypatch.setattr(sys, "argv", ["rosclaw", "agentd", "doctor", "simulation"])
    assert main() == 1
    assert json.loads(capsys.readouterr().out) == core


def test_interactive_firstboot_leaves_model_setup_with_the_host(tmp_path, monkeypatch, capsys):
    from argparse import Namespace

    from rosclaw.firstboot import wizard

    monkeypatch.setattr(wizard, "_is_tty", lambda: False)
    monkeypatch.setattr(wizard, "_write_firstboot", lambda **_: 0)
    prompts = []

    def choose(prompt, default):
        prompts.append(prompt)
        return default

    def reject_native(*_):
        raise AssertionError("Firstboot opened Native onboarding")

    monkeypatch.setattr(wizard, "ask_yes_no", choose)
    monkeypatch.setattr(wizard, "_run_agent_onboarding", reject_native, raising=False)
    args = Namespace(workspace=str(tmp_path), force=False, json=False, dev=False)
    assert wizard.run_firstboot_interactive(args) == 0
    assert not any("Native Agent" in prompt for prompt in prompts)
    assert "rosclaw agent install" in capsys.readouterr().out


def test_simulation_demo_does_not_load_native_or_install_dependencies(tmp_path):
    import subprocess
    import textwrap

    check = textwrap.dedent("""
        import sys
        from pathlib import Path
        sys.modules["rosclaw.agentd"] = None
        from rosclaw.product.demo import run_demo
        home = Path(sys.argv[1])
        receipt, saved = run_demo("ur5e-star", home=home)
        assert receipt.verified and saved.is_file()
        assert not (home / "runtimes").exists()
    """)
    result = subprocess.run(
        [sys.executable, "-c", check, str(tmp_path)], capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "physics_executed,is_safe,frames", [(False, True, 30), (True, False, 30), (True, True, 29)]
)
def test_star_demo_requires_physics_safety_and_render_evidence(
    tmp_path, monkeypatch, physics_executed, is_safe, frames
):
    from rosclaw.product.demo import run_demo
    from rosclaw.sim.trajectory import SimTrajectoryService

    monkeypatch.setattr(
        SimTrajectoryService, "generate_planar_path", lambda *_, **__: {"plan_id": "plan"}
    )
    monkeypatch.setattr(
        SimTrajectoryService,
        "simulate_cartesian_trajectory",
        lambda *_: {
            "trace_id": "trace",
            "physics_executed": physics_executed,
            "is_safe": is_safe,
            "artifacts": {"trace_json": str(tmp_path / "trace.json")},
        },
    )
    monkeypatch.setattr(
        SimTrajectoryService, "render_trace", lambda *_, **__: {"artifact": {"frames": frames}}
    )
    monkeypatch.setattr(
        SimTrajectoryService, "verify_tracking", lambda *_, **__: {"verdict": "PASS"}
    )
    receipt, path = run_demo("ur5e-star", home=tmp_path)
    assert receipt.final_state.value == "FAILED"
    assert receipt.verified is False
    assert path.is_file()
