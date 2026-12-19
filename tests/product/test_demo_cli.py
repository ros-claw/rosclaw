"""Black-box product CLI tests for the first verified receipt journey."""

from __future__ import annotations

import json
import math
from pathlib import Path
from urllib.parse import urlparse

import pytest

from rosclaw.product.cli import dispatch_product_argv
from rosclaw.product.demo import DemoConfigurationError, run_demo


def _artifact_paths(receipt: dict[str, object]) -> list[Path]:
    artifacts = receipt.get("artifacts")
    assert isinstance(artifacts, list)
    return [
        Path(urlparse(uri).path)
        for uri in artifacts
        if isinstance(uri, str) and urlparse(uri).scheme == "file"
    ]


def test_demo_catalog_and_capability_status_are_machine_readable(capsys) -> None:
    assert dispatch_product_argv(["demo", "list", "--json"]) == 0
    catalog = json.loads(capsys.readouterr().out)
    assert catalog["demos"][0]["id"] == "ur5e-reach"
    assert catalog["demos"][0]["mode"] == "SIMULATION"

    assert dispatch_product_argv(["status", "capabilities", "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    from rosclaw import __version__

    assert status["release"]["version"] == __version__
    assert status["golden_paths"]["ur5e_reach"]["dimensions"]["simulation"] == "verified"
    assert status["golden_paths"]["rh56_single_step"]["modes"]["real"] == "developer_observed"


def test_first_verified_receipt_and_explain_latest(tmp_path, capsys) -> None:
    home = str(tmp_path / "home")

    assert dispatch_product_argv(["demo", "run", "ur5e-reach", "--home", home, "--json"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["schema_version"] == "rosclaw.receipt.v1"
    assert receipt["execution_mode"] == "SIMULATION"
    assert receipt["final_state"] == "COMPLETED"
    assert receipt["evidence_level"] == "TASK_VERIFIED"
    assert receipt["verified"] is True
    assert receipt["simulation_result"]["has_physics"] is True
    assert receipt["simulation_result"]["steps"] > 0
    assert receipt["verification_result"]["final_error_m"] <= 0.008

    artifact_paths = _artifact_paths(receipt)
    assert {path.name for path in artifact_paths} >= {
        "live.jsonl",
        "receipt.json",
        "trajectory.json",
    }
    assert all(path.is_file() for path in artifact_paths)

    assert dispatch_product_argv(["explain", "latest", "--home", home, "--json"]) == 0
    explanation = json.loads(capsys.readouterr().out)
    assert explanation["run_id"] == receipt["action_id"]
    assert explanation["policy"]["allowed"] is True
    assert explanation["execution"]["physics_executed"] is True
    assert explanation["observation"]["collision_free"] is True
    assert explanation["verification"]["task_verified"] is True
    assert len(explanation["rosclaw_contribution"]) >= 4


def test_out_of_bounds_demo_is_blocked_before_physics_and_explainable(
    tmp_path,
    capsys,
) -> None:
    home = str(tmp_path / "home")

    assert (
        dispatch_product_argv(
            [
                "demo",
                "run",
                "ur5e-reach",
                "--home",
                home,
                "--target",
                "2.0",
                "0.0",
                "0.5",
                "--json",
            ]
        )
        == 1
    )
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["final_state"] == "BLOCKED"
    assert receipt["verified"] is False
    assert receipt["simulation_result"] is None
    assert receipt["policy_decision"]["reason"] == "target_outside_workspace"

    assert dispatch_product_argv(["explain", "latest", "--home", home, "--json"]) == 0
    explanation = json.loads(capsys.readouterr().out)
    assert explanation["policy"]["allowed"] is False
    assert explanation["execution"]["physics_executed"] is False
    assert explanation["verification"]["task_verified"] is False


def test_explain_missing_run_is_clear_and_nonzero(tmp_path, capsys) -> None:
    assert dispatch_product_argv(["explain", "latest", "--home", str(tmp_path), "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "NOT_FOUND"
    assert "demo run ur5e-reach" in result["error"]


@pytest.mark.parametrize(
    "parameters",
    [
        {"max_steps": 0},
        {"max_steps": 5001},
        {"tolerance_m": 0.0},
        {"tolerance_m": math.nan},
        {"target": (math.nan, 0.0, 0.5)},
    ],
)
def test_invalid_demo_configuration_creates_no_run(tmp_path, parameters) -> None:
    with pytest.raises(DemoConfigurationError):
        run_demo("ur5e-reach", home=tmp_path, **parameters)

    assert not (tmp_path / "runs").exists()


def test_default_install_does_not_require_the_simulation_stack() -> None:
    import tomllib
    from pathlib import Path

    from packaging.requirements import Requirement

    path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
    plugin_path = path.parent / "packages" / "rosclaw-sandbox-mujoco" / "pyproject.toml"
    plugin = tomllib.loads(plugin_path.read_text(encoding="utf-8"))["project"]
    simulation = {"mujoco", "mujoco-menagerie", "imageio", "imageio-ffmpeg", "scipy"}
    core_deps = {Requirement(req).name for req in project["dependencies"]}
    assert not (simulation | {plugin["name"]}) & core_deps
    extras = project["optional-dependencies"]
    dashboard = {"fastapi", "websockets", "opentelemetry-api"}
    assert not (dashboard | {"jieba"}) & core_deps
    assert dashboard <= {Requirement(req).name for req in extras["dashboard-lite"]}
    assert "jieba" in extras["knowledge"]
    assert {Requirement(req).name for req in extras["ros-coverage"]} == {"scipy"}
    assert project["optional-dependencies"]["sim"] == [
        f"{plugin['name']}[render]=={project['version']}"
    ]
    assert plugin["version"] == project["version"]
    headless = {Requirement(req).name for req in plugin["dependencies"]}
    render = {Requirement(req).name for req in plugin["optional-dependencies"]["render"]}
    assert "pyopengl" not in {name.lower() for name in core_deps}
    # macOS native diagnostics check hashes of these exact upstream sources.
    deps = [Requirement(req) for req in plugin["dependencies"]]
    mac = {r.name.lower(): r.specifier for r in deps if not r.marker or r.marker.evaluate({"sys_platform": "darwin"})}
    assert "3.13.0" in mac["mujoco"] and "3.13.1" not in mac["mujoco"]
    assert "3.1.10" in mac["pyopengl"] and "4.0.0" not in mac["pyopengl"]
    assert headless & simulation == {"mujoco"}
    assert simulation <= headless | render


def test_status_without_daemon_is_unavailable_and_does_not_load_runtime(tmp_path):
    import os
    import subprocess
    import sys

    env = {
        **os.environ,
        "ROSCLAW_HOME": str(tmp_path),
        "ROSCLAW_DAEMON_SOCKET": str(tmp_path / "missing.sock"),
        "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from rosclaw.entrypoint import main
code = main()
for name in ("rosclaw.core.runtime","rosclaw.sandbox","rosclaw.cli","mcp","numpy"):
    assert name not in sys.modules, name
raise SystemExit(code)
""",
            "status",
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=12,
    )
    assert result.returncode == 1, result.stderr
    status = json.loads(result.stdout)
    assert status["overall"] == "UNAVAILABLE" and status["error"]["code"] == "DAEMON_UNAVAILABLE"
    assert status["usable_for_real_execution"] is False
    assert "HEALTHY" not in result.stdout


def test_status_reports_daemon_blockers_and_never_grants_authority(capsys, monkeypatch):
    from rosclaw.daemon.client import DaemonClient

    state = {
        "southbound_owner": "rosclawd",
        "daemon_instance_id": "d1",
        "running": True,
        "supervision_state": "DISARMED",
        "process_separated": True,
        "privilege_separated": False,
        "emergency_stop_latched": False,
        "ledger": {"integrity_verified": True, "write_failed": False, "key_path": "private"},
        "recovery": {"required": False},
    }
    monkeypatch.setattr(DaemonClient, "get_runtime_status", lambda _: state)
    assert dispatch_product_argv(["status", "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["overall"] == "BLOCKED" and set(result["daemon_blockers"]) == {
        "supervision_state",
        "privilege_separated",
    }
    assert "private" not in str(result)
    assert result["daemon_blocker_values"] == {
        "supervision_state": "DISARMED",
        "privilege_separated": False,
    }
    assert dispatch_product_argv(["status"]) == 1
    output = capsys.readouterr().out
    assert 'Blocked supervision_state = "DISARMED"' in output
    assert "Blocked privilege_separated = false" in output
    state.update(supervision_state="ARMED", privilege_separated=True)
    assert dispatch_product_argv(["status", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["overall"] == "RUNNING" and result["usable_for_real_execution"] is False
    state["ledger"] = None
    assert dispatch_product_argv(["status", "--json"]) == 1
    assert "ledger.integrity_verified" in json.loads(capsys.readouterr().out)["daemon_blockers"]
