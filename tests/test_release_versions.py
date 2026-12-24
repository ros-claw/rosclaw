"""Core, plugin dependencies and product metadata must ship in lockstep."""

import re
import tomllib
from pathlib import Path

import yaml

from rosclaw import __version__


def test_release_versions() -> None:
    root = Path.cwd()
    core = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    product = yaml.safe_load((root / "src/rosclaw/product/status.yaml").read_text())
    assert product["release"]["version"] == core["version"] == __version__
    if re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", __version__):
        assert product["release"]["maturity"] == "stable"
    assert f"## [{__version__}]" in (root / "CHANGELOG.md").read_text()
    for name in ("rosclaw-sandbox-lean", "rosclaw-sandbox-mujoco"):
        manifest = root / "packages" / name / "pyproject.toml"
        plugin = tomllib.loads(manifest.read_text())["project"]
        assert plugin["name"] == name
        assert plugin["version"] == __version__
        assert f"rosclaw=={__version__}" in plugin["dependencies"]
    for extra, features in (("sim", "render"), ("gpu", "render,train")):
        pin = f"rosclaw-sandbox-mujoco[{features}]=={__version__}"
        assert pin in core["optional-dependencies"][extra]
