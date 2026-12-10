"""Local contract tests for the optional PowerContext 1.6.2 declarations."""

from pathlib import Path

import pytest

pytest.importorskip("powercontext")

from powercontext.builtin.plugins.manifest import load_plugin

ROOT = Path(__file__).resolve().parents[2] / "plugins" / "powercontext-physical"


def test_powercontext_loads_declarations_and_rejects_claimed_receipt_content():
    source, declaration = load_plugin(ROOT / "rosclaw-physical-source")
    memory, _ = load_plugin(ROOT / "rosclaw-physical-memory")
    assert source.source is not None
    assert memory.artifact.family == "physical-memory"
    assert memory.artifact.inputs.projection == "rosclaw.physical-receipt@1"
    (definition,) = declaration.definitions
    locator = {
        "body_id": "fixture",
        "action_id": "action-1",
        "evidence_domain": "SHADOW",
        "digest_sha256": "a" * 64,
    }
    assert definition.input_class.model_validate(locator).action_id == "action-1"
    with pytest.raises(ValueError):
        definition.input_class.model_validate(locator | {"verified": True})
    with pytest.raises(ValueError):
        definition.input_class.model_validate(locator | {"action_id": "line\nbreak"})
