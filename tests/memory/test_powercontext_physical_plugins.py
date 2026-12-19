"""Local contract tests for the optional PowerContext 1.6.2 declarations."""

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("powercontext")

from powercontext.builtin.plugins.manifest import load_plugin
from powercontext.plugins import ApiError

ROOT = Path(__file__).resolve().parents[2] / "plugins" / "powercontext-physical"


def test_powercontext_loads_declarations_and_rejects_claimed_receipt_content():
    source, declaration = load_plugin(ROOT / "rosclaw-physical-source")
    memory, _ = load_plugin(ROOT / "rosclaw-physical-memory")
    assert source.source is not None
    assert memory.artifact.family == "physical-memory"
    assert memory.artifact.inputs.max_sources == 50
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


def test_source_declines_acknowledgement_when_receipt_store_is_unconfigured(monkeypatch):
    monkeypatch.delenv("ROSCLAW_MEMORY_SEEKDB_URL", raising=False)
    _, declaration = load_plugin(ROOT / "rosclaw-physical-source")
    (definition,) = declaration.definitions
    locator = definition.input_class.model_validate(
        {
            "body_id": "fixture",
            "action_id": "action-1",
            "evidence_domain": "SHADOW",
            "digest_sha256": "a" * 64,
        }
    )

    with pytest.raises(ApiError, match="receipt store is unavailable") as error:
        asyncio.run(definition.resolve(locator))
    assert error.value.status == 424


@pytest.mark.parametrize(
    "fault", ["missing", "ref", "content", "lineage", "replay", "last_missing"]
)
def test_artifact_generation_checks_the_original_source_and_revision(monkeypatch, fault):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock, Mock

    from powercontext.plugins import GenerateRequest, InvalidContent

    from rosclaw.memory.physical_receipt import SOURCE_TYPE, HistoricalReceipt, ReceiptLocator

    monkeypatch.setenv("ROSCLAW_PC_SCOPE", "pc-a")
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "lab")
    _, declaration = load_plugin(ROOT / "rosclaw-physical-memory")
    memory = asyncio.run(declaration.setup(Mock()))
    locator = ReceiptLocator(
        body_id="body", action_id="move", evidence_domain="SHADOW", digest_sha256="a" * 64
    )
    receipt = HistoricalReceipt(
        **locator.model_dump(),
        scope_id="lab",
        evidence_id="b" * 64,
        revision="1",
        capability_id="motion",
        recorded_at="2026-01-01T00:00:00Z",
        final_state="FAILED",
        acknowledgement_stage="REQUEST_ACCEPTED",
    )
    request = GenerateRequest.model_validate(
        {
            "scope_id": "pc-a",
            "reason": "sources",
            "sources": [
                {
                    "ref": {
                        "source_type": SOURCE_TYPE,
                        "source_id": "other" if fault == "ref" else locator.source_id,
                    },
                    "position": 1,
                    "projection": locator.model_dump(mode="json"),
                }
            ],
        }
    )
    read = Mock(return_value=None if fault == "missing" else receipt)
    monkeypatch.setitem(declaration.setup.__globals__, "read_confirmed_receipt", read)
    writer = MagicMock()
    tx = AsyncMock()
    writer.transaction.return_value.__aenter__.return_value = tx
    tx.get.return_value = SimpleNamespace(
        content=receipt.model_dump(mode="json") | ({"revision": "2"} if fault == "content" else {}),
        lineage=SimpleNamespace(sources=() if fault == "lineage" else (request.sources[0].ref,)),
    )
    if fault == "last_missing":
        batch, results = [], []
        for pos in range(1, 51):
            item = locator.model_copy(update={"action_id": f"move-{pos}"})
            batch.append(
                {
                    "position": pos,
                    "ref": {"source_type": SOURCE_TYPE, "source_id": item.source_id},
                    "projection": item.model_dump(mode="json"),
                }
            )
            results.append(
                receipt.model_copy(
                    update={"action_id": item.action_id, "evidence_id": f"{pos:064x}"}
                )
            )
        request = GenerateRequest.model_validate(
            {"scope_id": "pc-a", "reason": "sources", "sources": batch}
        )
        read.side_effect = [*results[:-1], None]
        with pytest.raises(InvalidContent):
            asyncio.run(memory.generate(request, writer))
        assert read.call_count == 50
        writer.transaction.assert_not_called()
    elif fault == "replay":
        asyncio.run(memory.generate(request, writer))
        tx.get.assert_awaited_once()
    else:
        with pytest.raises(InvalidContent):
            asyncio.run(memory.generate(request, writer))
    tx.put.assert_not_awaited()
    if fault == "ref":
        read.assert_not_called()
