"""Keep explicit Docker build contexts in sync with the Core wheel resources."""

import shlex
import tomllib
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "dockerfile",
    ("Dockerfile", "docker/rosclaw-core.Dockerfile", "scripts/e2e/operator_cross_uid/Dockerfile"),
)
def test_editable_images_include_core_build_inputs(dockerfile):
    root = Path(__file__).resolve().parents[2]
    project = tomllib.loads((root / "pyproject.toml").read_text())
    required = set(project["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"])
    required.update(("src", "pyproject.toml", "README.md", "LICENSE"))
    for line in (root / dockerfile).read_text().splitlines():
        if line.startswith("RUN pip install"):
            break
        if not line.startswith("COPY "):
            continue
        *sources, dest = shlex.split(line)[1:]
        for source in sources:
            path = Path(source)
            assert (root / path).exists()
            assert Path(dest) == (path.parent if len(sources) > 1 else path)
            required = {name for name in required if not Path(name).is_relative_to(path)}
    assert not required, f"Build inputs absent from {dockerfile}: {sorted(required)}"
