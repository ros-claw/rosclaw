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
    "fault",
    ["missing", "ref", "content", "lineage", "replay", "retired", "deprecated", "last_missing"],
)
def test_artifact_generation_checks_the_original_source_and_revision(monkeypatch, fault):
    from unittest.mock import AsyncMock, MagicMock, Mock

    from powercontext.plugins import ArtifactSnapshot, GenerateRequest, InvalidContent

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
    tx.get.return_value = ArtifactSnapshot(
        ref={"family": "physical-memory", "artifact_id": receipt.artifact_id, "revision": 1},
        lifecycle_state=fault if fault in {"retired", "deprecated"} else "active",
        governance_generation=0,
        content=receipt.model_dump(mode="json") | ({"revision": "2"} if fault == "content" else {}),
        lineage={"sources": [] if fault == "lineage" else [request.sources[0].ref]},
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
    elif fault in {"replay", "retired", "deprecated"}:
        asyncio.run(memory.generate(request, writer))
        tx.get.assert_awaited_once()
        tx.set_lifecycle.assert_not_awaited()
        tx.set_tags.assert_not_awaited()
    else:
        with pytest.raises(InvalidContent):
            asyncio.run(memory.generate(request, writer))
    tx.put.assert_not_awaited()
    if fault == "ref":
        read.assert_not_called()


@pytest.mark.parametrize(
    "fault", ["active", "retired", "deprecated", "alias", "source", "derived", "replacement"]
)
def test_search_checks_governance_and_direct_receipt_identity(monkeypatch, fault):
    import hashlib
    from unittest.mock import AsyncMock, Mock

    from powercontext.plugins import ArtifactPage, SearchRequest

    from rosclaw.memory.physical_receipt import FAMILY, SOURCE_TYPE, HistoricalReceipt

    monkeypatch.setenv("ROSCLAW_PC_SCOPE", "pc-a")
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "lab")
    _, declaration = load_plugin(ROOT / "rosclaw-physical-memory")
    ctx = Mock()
    memory = asyncio.run(declaration.setup(ctx))
    receipt = HistoricalReceipt(
        body_id="body",
        action_id="move",
        evidence_domain="SHADOW",
        digest_sha256="a" * 64,
        scope_id="lab",
        evidence_id="b" * 64,
        revision="1",
        capability_id="motion",
        recorded_at="2026-01-01T00:00:00Z",
        final_state="FAILED",
        acknowledgement_stage="REQUEST_ACCEPTED",
    )
    key = hashlib.sha256(f"{FAMILY}\0{receipt.evidence_id}\0".encode()).hexdigest()
    ref = {"family": FAMILY, "artifact_id": "other" if fault == "alias" else key, "revision": 1}
    item = {
        "ref": ref,
        "content": receipt.model_dump(mode="json"),
        "lifecycle_state": fault if fault in {"retired", "deprecated"} else "active",
        "replacement_artifact_id": "other" if fault == "replacement" else None,
        "governance_generation": 1,
        "lineage": {
            "sources": [
                {
                    "source_type": SOURCE_TYPE,
                    "source_id": "other" if fault == "source" else receipt.source_id,
                }
            ],
            "artifacts": [ref] if fault == "derived" else [],
        },
    }
    ctx.reads.return_value.list = AsyncMock(
        return_value=ArtifactPage.model_validate({"items": [item]})
    )
    request = SearchRequest(scope_id="pc-a", search={"query": "move"})
    result = asyncio.run(memory.search_artifacts(request))
    assert len(result.hits) == int(fault == "active")
