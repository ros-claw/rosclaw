"""Keep explicit Docker build contexts in sync with the Core wheel resources."""

import shlex
import tomllib
from pathlib import Path

import pytest
import yaml


@pytest.mark.parametrize(
    "dockerfile",
    ("Dockerfile", "docker/rosclaw-core.Dockerfile", "scripts/e2e/operator_cross_uid/Dockerfile"),
)
def test_editable_images_include_core_build_inputs(dockerfile):
    root = Path(__file__).resolve().parents[2]
    project = tomllib.loads((root / "pyproject.toml").read_text())
    required = set(project["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"])
    required.update(("src", "pyproject.toml", "README.md", "LICENSE", "e-urdf-zoo"))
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


def test_default_stack_runs_the_installed_daemon_and_probes_its_socket():
    root = Path(__file__).resolve().parents[2]
    compose = yaml.safe_load((root / "docker-compose.yml").read_text())
    assert set(compose["services"]) == {"rosclaw"}
    service = compose["services"]["rosclaw"]
    assert service["network_mode"] == "none"
    assert not service.get("ports") and not service.get("devices")
    assert service["read_only"] and service["cap_drop"] == ["ALL"]
    assert service["volumes"] == ["rosclaw-home:/home/rosclaw/.rosclaw"]
    assert service["healthcheck"]["test"][:4] == ["CMD", "rosclaw", "daemon", "status"]
    assert "command" not in service and "entrypoint" not in service
    image = (root / "Dockerfile").read_text()
    assert 'CMD ["daemon", "serve"]' in image and 'ENTRYPOINT ["rosclaw"]' in image
    assert "USER rosclaw" in image


@pytest.mark.parametrize("name", ("Dockerfile", "docker/rosclaw-core.Dockerfile"))
def test_core_images_can_build_without_simulator_or_agent_packages(name):
    image = (Path(__file__).resolve().parents[2] / name).read_text()
    assert not any(token in image for token in (".[dev]", ".[sim]", "rosclaw-sandbox-mujoco"))


def test_default_docker_context_keeps_core_wheel_includes():
    root = Path(__file__).resolve().parents[2]
    project = tomllib.loads((root / "pyproject.toml").read_text())
    includes = project["tool"]["hatch"]["build"]["targets"]["wheel"]["include"]
    # The default context starts empty. Match directory includes recursively
    # and keep file patterns narrow so plugin meshes stay out of Core.
    rules = (root / "Dockerfile.dockerignore").read_text().splitlines()
    assert rules[0] == "**"
    expected = {f"!{p.lstrip('/')}" + ("**" if p.endswith("/") else "") for p in includes}
    assert expected <= set(rules)
