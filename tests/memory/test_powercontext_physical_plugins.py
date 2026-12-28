"""Local contract tests for the optional PowerContext 1.6.2 declarations."""

import asyncio
import os
from pathlib import Path

import pytest

pytest.importorskip("powercontext")

from powercontext.builtin.plugins.manifest import load_plugin
from powercontext.plugins import ApiError

ROOT = Path(
    os.environ.get(
        "ROSCLAW_TEST_PC_PLUGINS",
        Path(__file__).resolve().parents[2] / "plugins" / "powercontext-physical",
    )
)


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

    from rosclaw_receipts.physical import SOURCE_TYPE, HistoricalReceipt, ReceiptLocator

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
    read = Mock(return_value=[None if fault == "missing" else receipt])
    monkeypatch.setitem(declaration.setup.__globals__, "read_confirmed_receipts", read)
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
        read.return_value = [*results[:-1], None]
        with pytest.raises(InvalidContent):
            asyncio.run(memory.generate(request, writer))
        read.assert_called_once()
        assert [item.action_id for item in read.call_args.args[2]] == [
            f"move-{n}" for n in range(1, 51)
        ]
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
    "fault",
    [
        "active",
        "retired",
        "deprecated",
        "alias",
        "source",
        "derived",
        "replacement",
        "absent",
        "changed",
        "unavailable",
        "verify_unavailable",
        "verify_absent",
        "verify_wrong_body",
        "verify_no_body",
        "verify_no_domain",
        "verify_bad_mode",
        "withdrawn_during_read",
        "revision_during_read",
        "wrong_body",
        "wrong_domain",
        "budget",
        "filtered_batch",
        "limited_batch",
    ],
)
def test_search_checks_governance_and_direct_receipt_identity(monkeypatch, fault):
    import hashlib
    from unittest.mock import AsyncMock, Mock

    from powercontext.plugins import ArtifactPage, InvalidContent, SearchRequest

    from rosclaw_receipts.physical import (
        FAMILY,
        SOURCE_TYPE,
        HistoricalReceipt,
        ReceiptLocator,
        ReceiptStoreUnavailableError,
    )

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

    reads = ctx.reads.return_value
    confirmed = [receipt]
    items = [item]
    if fault in {"filtered_batch", "limited_batch"}:
        # Same local action ID on two bodies. Only the second fact still exists.
        second = receipt.model_copy(update={"body_id": "sled", "evidence_id": "c" * 64})
        items.append(
            dict(
                item,
                ref=dict(ref, artifact_id=second.artifact_id),
                content=second.model_dump(mode="json"),
                lineage=second.direct_lineage,
            )
        )
        confirmed = [None] if fault == "limited_batch" else [None, second]
    elif fault in ("absent", "verify_absent"):
        confirmed = [None]
    elif fault == "changed":
        confirmed = [receipt.model_copy(update={"revision": "2"})]

    page = ArtifactPage.model_validate({"items": items})
    reads.list = AsyncMock(return_value=page)
    current = {row.ref.artifact_id: row for row in page.items}
    reads.get = AsyncMock(side_effect=current.get)

    def lookup(*args, **kwargs):
        row = page.items[0]
        if fault in ("unavailable", "verify_unavailable", "verify_wrong_body"):
            raise ReceiptStoreUnavailableError("private-reader-details")
        if fault == "withdrawn_during_read":
            current[key] = row.model_copy(update={"lifecycle_state": "deprecated"})
        if fault == "revision_during_read":
            current[key] = row.model_copy(
                update={"ref": row.ref.model_copy(update={"revision": 2})}
            )
        return confirmed

    read = Mock(side_effect=lookup)
    monkeypatch.setitem(declaration.setup.__globals__, "read_confirmed_receipts", read)
    filters = {
        "wrong_body": {"body_id": "other"},
        "verify_wrong_body": {"body_id": "other", "evidence_domain": "SHADOW"},
        "verify_no_body": {"evidence_domain": "SHADOW"},
        "verify_no_domain": {"body_id": "body"},
        "verify_bad_mode": {"body_id": "body", "evidence_domain": "SHADOW"},
        "verify_absent": {"body_id": "body", "evidence_domain": "SHADOW"},
        "verify_unavailable": {"body_id": "body", "evidence_domain": "SHADOW"},
        "wrong_domain": {"evidence_domain": "SIMULATION"},
    }
    mode = "unknown" if fault == "verify_bad_mode" else "verify"
    request = SearchRequest(
        scope_id="pc-a",
        search={
            "query": "move",
            **({"mode": mode} if fault.startswith("verify_") else {}),
            "filters": filters.get(fault, {}),
            "limit": 1 if fault == "limited_batch" else 5,
        },
        max_bytes=1 if fault == "budget" else None,
    )
    if fault in {"verify_no_body", "verify_no_domain", "verify_bad_mode"}:
        with pytest.raises(InvalidContent):
            asyncio.run(memory.search_artifacts(request))
        read.assert_not_called()
        reads.list.assert_not_awaited()
        return
    if fault == "verify_unavailable":
        with pytest.raises(ApiError) as failure:
            asyncio.run(memory.search_artifacts(request))
        assert failure.value.status == 424
        assert failure.value.code == "receipt_store_unavailable"
        assert "private" not in str(failure.value)
        read.assert_called_once()
        reads.get.assert_not_awaited()
        return
    result = asyncio.run(memory.search_artifacts(request))
    if fault in {"active", "filtered_batch"}:
        (hit,) = result.hits
        assert hit.ref == page.items[-1].ref
        assert hit.text == confirmed[-1].render()
    else:
        assert not result.hits
    if fault in {
        "active",
        "filtered_batch",
        "limited_batch",
        "absent",
        "verify_absent",
        "changed",
        "unavailable",
        "withdrawn_during_read",
        "revision_during_read",
    }:
        read.assert_called_once()
        assert read.call_args.args[0] == "lab"
        assert read.call_args.kwargs == {"interactive": True}
        locators = read.call_args.args[2]
        assert [type(row) for row in locators] == [ReceiptLocator] * len(confirmed)
        assert [row.source_id for row in locators] == [
            row.lineage.sources[0].source_id for row in page.items[: len(confirmed)]
        ]
    else:
        read.assert_not_called()
        reads.get.assert_not_awaited()


@pytest.mark.parametrize(
    "fault", ["none", "withdrawn", "changed", "missing", "wrong_scope", "budget"]
)
def test_history_prompt_requires_current_direct_evidence(monkeypatch, fault):
    from unittest.mock import AsyncMock, Mock

    from powercontext.plugins import ArtifactSnapshot, SearchRequest

    from rosclaw_receipts.physical import HistoricalReceipt

    monkeypatch.setenv("ROSCLAW_PC_SCOPE", "pc-a")
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "lab")
    _, declaration = load_plugin(ROOT / "rosclaw-physical-memory")
    ctx = Mock()
    memory = asyncio.run(declaration.setup(ctx))
    receipt = HistoricalReceipt(
        scope_id="lab",
        body_id="sled",
        action_id="slide-2",
        evidence_domain="SHADOW",
        digest_sha256="a" * 64,
        evidence_id="b" * 64,
        revision="41",
        capability_id="lab.slide",
        recorded_at="2026-01-01T00:00:00Z",
        final_state="FAILED",
        acknowledgement_stage="REQUEST_ACCEPTED",
    )
    item = ArtifactSnapshot(
        ref={"family": "physical-memory", "artifact_id": receipt.artifact_id, "revision": 1},
        lifecycle_state="deprecated" if fault == "withdrawn" else "active",
        governance_generation=0,
        content=receipt.model_dump(mode="json")
        | ({"revision": "40"} if fault == "changed" else {}),
        lineage=receipt.direct_lineage,
    )
    reads = ctx.reads.return_value
    reads.get = AsyncMock(return_value=None if fault == "missing" else item)
    latest = Mock(return_value=receipt)
    monkeypatch.setitem(declaration.setup.__globals__, "read_latest_receipt", latest)
    search = {
        "history": {
            "body_id": "sled",
            "evidence_domain": "SHADOW",
            "capability_id": "lab.slide",
            "terms": ["滑动", "slide"],
        },
        "limit": 1,
    }
    for prompt in ["上次滑动的结果如何？", "What was the result of the last slide?"]:
        result = asyncio.run(
            memory.search_artifacts(
                SearchRequest(
                    scope_id="pc-b" if fault == "wrong_scope" else "pc-a",
                    search={**search, "query": prompt},
                    max_bytes=10 if fault == "budget" else 1000,
                )
            )
        )
        assert len(result.hits) == int(fault == "none")
        if result.hits:
            assert receipt.source_id in result.hits[0].text
            assert receipt.digest_sha256 in result.hits[0].text
            assert "FAILED" in result.hits[0].text
    assert latest.call_count == (0 if fault == "wrong_scope" else 2)
    latest.reset_mock()
    for prompt in [
        "现在滑动",
        "上次滑动的结果如何？然后再滑动",
        "上次其他车滑动的结果如何？",
        "不要查上次滑动",
        "last slider",
        "last slide on another body",
        "slide-2",
    ]:
        assert not asyncio.run(
            memory.search_artifacts(
                SearchRequest(scope_id="pc-a", search={**search, "query": prompt})
            )
        ).hits
    latest.assert_not_called()
    assert not asyncio.run(
        memory.search_artifacts(SearchRequest(scope_id="pc-a", search={"query": "无关提问？"}))
    ).hits
    reads.list.assert_not_called()


@pytest.mark.parametrize("role", ["source", "memory"])
@pytest.mark.parametrize(
    "fault", ["none", "different", "stale", "extra", "timeout", "missing", "legacy"]
)
def test_activate_only_with_matching_isolated_reader(tmp_path, monkeypatch, role, fault):
    import hashlib
    import shutil
    import subprocess
    from types import SimpleNamespace

    import rosclaw_receipts

    path = tmp_path / f"rosclaw-physical-{role}"
    path.mkdir()
    shutil.copyfile(ROOT / path.name / "plugin.py", path / "plugin.py")
    contracts = path / "rosclaw_receipts"
    contracts.mkdir()
    for name in ("__init__.py", "physical.py", "states.py"):
        shutil.copyfile(Path(rosclaw_receipts.__file__).parent / name, contracts / name)
    manifest, plugin = load_plugin(path)
    assert manifest.upgrade and plugin.upgrade is not None
    assert manifest.spec.change_timeout_seconds == (5 if role == "memory" else 10)
    expected = hashlib.sha256()
    for name in ("__init__.py", "physical.py", "states.py"):
        expected.update(hashlib.sha256((contracts / name).read_bytes()).digest())
    calls = []

    def run(cmd, **options):
        calls.append(cmd)
        assert cmd == [
            "/core/bin/python",
            "-I",
            "-B",
            "-m",
            "rosclaw.memory.physical_receipt",
            "--contract-digest",
        ]
        assert options["env"] == {}
        assert options["stdin"] == options["stderr"] == subprocess.DEVNULL
        assert options["check"] and 0 < options["timeout"] <= 4
        if fault == "timeout":
            raise subprocess.TimeoutExpired(cmd, 4, stderr=b"private")
        if fault == "legacy":
            raise subprocess.CalledProcessError(2, cmd, stderr=b"private")
        if fault == "stale":
            return SimpleNamespace(stdout=b"a" * 64 + b"\n")
        return SimpleNamespace(
            stdout=expected.hexdigest().encode() + (b"\nextra" if fault == "extra" else b"\n")
        )

    if fault == "different":
        with (contracts / "states.py").open("ab") as f:
            f.write(b"\n# incompatible deployment\n")
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setenv("ROSCLAW_MEMORY_SEEKDB_URL", "private")
    monkeypatch.setenv("ROSCLAW_PC_READ_TOKEN", "private")
    monkeypatch.setenv(
        "ROSCLAW_RECEIPT_PYTHON", "relative" if fault == "missing" else "/core/bin/python"
    )
    ctx = SimpleNamespace(plugin_dir=path)
    if fault == "none":
        assert asyncio.run(plugin.upgrade(ctx)) is None
    else:
        with pytest.raises(RuntimeError, match="reader") as exc:
            asyncio.run(plugin.upgrade(ctx))
        assert "private" not in str(exc.value)
    assert len(calls) == int(fault not in ("missing", "different"))
