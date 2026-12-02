"""The default wheel dependency contract for the external-host path."""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement


def test_simulation_and_native_dependencies_are_opt_in() -> None:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    project = tomllib.loads(pyproject.read_text())["project"]
    core = {Requirement(item).name.lower() for item in project["dependencies"]}
    assert core.isdisjoint({"mujoco", "mujoco-menagerie", "imageio-ffmpeg", "openai", "fastapi"})
    optional = project["optional-dependencies"]
    simulation = {Requirement(item).name.lower() for item in optional["sim"]}
    native = {Requirement(item).name.lower() for item in optional["native"]}
    assert {"mujoco", "mujoco-menagerie", "imageio-ffmpeg"}.issubset(simulation)
    assert {"openai", "fastapi", "agent-client-protocol"}.issubset(native)
