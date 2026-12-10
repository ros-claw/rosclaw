from importlib.metadata import EntryPoint
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rosclaw.sandbox.backends.registry import SandboxBackendRegistry


def test_duplicate_backend_cannot_replace_initial_factory():
    registry = SandboxBackendRegistry()
    expected = Mock()
    registry.register("fixture", expected)

    with pytest.raises(ValueError, match="already registered"):
        registry.register("FIXTURE", Mock())
    assert registry.create("fixture") == expected.return_value


@pytest.mark.parametrize(
    ("names", "versions", "code"),
    [
        (["other"], ["1.3.0"], "PLUGIN_UNTRUSTED"),
        (["rosclaw-sandbox-mujoco"], ["0.1.0"], "PLUGIN_INCOMPATIBLE"),
        (["rosclaw-sandbox-mujoco", "other"], ["1.3.0", "1.3.0"], "PLUGIN_DUPLICATE"),
    ],
)
def test_plugin_metadata_rejected_before_loading(monkeypatch, names, versions, code):
    from rosclaw.sandbox.backends import registry

    load = Mock(side_effect=AssertionError("Rejected plugin code must not run"))
    points = [
        SimpleNamespace(
            dist=SimpleNamespace(metadata={"Name": name}, version=version),
            value="rosclaw_sandbox_mujoco:PLUGIN",
            load=load,
        )
        for name, version in zip(names, versions, strict=True)
    ]
    monkeypatch.setattr(registry.metadata, "entry_points", lambda **kwargs: points)

    with pytest.raises(registry.SandboxPluginError) as exc:
        registry.load_mujoco_plugin()
    assert exc.value.code == code
    load.assert_not_called()


def test_builtin_discovery_has_exact_entry_point():
    from rosclaw.sandbox.backends import registry

    (entry,) = registry.metadata.entry_points(group="rosclaw.sandbox_plugins", name="mujoco")
    assert isinstance(entry, EntryPoint)
    assert entry.value == "rosclaw_sandbox_mujoco:PLUGIN"
