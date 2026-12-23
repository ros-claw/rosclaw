"""Project checked ROSClaw receipts into PowerContext's scoped artifact catalog."""

from __future__ import annotations

import asyncio
import hashlib
import os

from powercontext.plugins import (
    ArtifactPlugin,
    ArtifactSnapshot,
    ArtifactWriter,
    ForgetRequest,
    GenerateRequest,
    Inputs,
    InvalidContent,
    PluginContext,
    Rendering,
    RenderRequest,
    SearchHit,
    SearchRequest,
    SearchResult,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rosclaw.kernel.contracts import EvidenceDomain
from rosclaw.memory.physical_receipt import (
    FAMILY,
    PROJECTION,
    SOURCE_TYPE,
    HistoricalReceipt,
    Identifier,
    ReceiptLocator,
    read_confirmed_receipt,
)


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    body_id: Identifier | None = None
    evidence_domain: EvidenceDomain | None = None


class ExactSearch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: Identifier
    filters: SearchFilters = Field(default_factory=SearchFilters)
    limit: int = Field(default=5, strict=True, ge=1, le=16)


def action_tag(action_id: str) -> str:
    return hashlib.sha256(action_id.encode()).hexdigest()


def direct_receipt(item: ArtifactSnapshot) -> HistoricalReceipt | None:
    """Only canonical revisions backed by a single receipt Source qualify."""
    receipt = HistoricalReceipt.model_validate(item.content)
    if (
        item.ref.family != FAMILY
        or item.ref.artifact_id != receipt.artifact_id
        or item.lineage.model_dump(mode="json", exclude_none=True) != receipt.direct_lineage
        or item.content.get("historical") is not True
        or item.content.get("usable_for_real_execution") is not False
        or item.content != receipt.model_dump(mode="json")
    ):
        return None
    return receipt


class PhysicalMemory:
    def __init__(self, ctx: PluginContext, pc_scope: str, receipt_scope: str, url: str):
        self.ctx = ctx
        self.pc_scope = pc_scope
        self.receipt_scope = receipt_scope
        self.url = url

    async def generate(self, request: GenerateRequest, writer: ArtifactWriter) -> None:
        if request.scope_id != self.pc_scope:
            raise InvalidContent("Scope has no physical memory binding")
        checked = []
        for source in request.sources:
            locator = ReceiptLocator.model_validate(source.projection)
            if (
                source.ref.source_type != SOURCE_TYPE
                or source.ref.source_id != locator.source_id
                or source.ref.locator is not None
            ):
                raise InvalidContent("Source identity differs from its receipt locator")
            receipt = await asyncio.to_thread(
                read_confirmed_receipt, self.receipt_scope, self.url, locator
            )
            if receipt is None or receipt.scope_id != self.receipt_scope:
                raise InvalidContent("Committed receipt no longer matches the Source")
            checked.append((receipt, source.ref))
        async with writer.transaction() as tx:
            for receipt, source_ref in checked:
                artifact_id = writer.stable_id(receipt.evidence_id)
                content = receipt.model_dump(mode="json")
                existing = await tx.get(artifact_id)
                if existing is not None:
                    if direct_receipt(existing) != receipt:
                        raise InvalidContent("Artifact revision differs from its physical evidence")
                    continue
                await tx.put(artifact_id, content=content, source_refs=[source_ref])
                await tx.set_tags(artifact_id, [action_tag(receipt.action_id)])

    async def render_artifact(self, request: RenderRequest) -> Rendering:
        receipt = direct_receipt(request.artifact)
        if receipt is None:
            raise InvalidContent("Artifact differs from its physical evidence")
        if request.scope_id != self.pc_scope or receipt.scope_id != self.receipt_scope:
            raise InvalidContent("Scope has no physical memory binding")
        return Rendering(text=receipt.render(), format="text")

    async def forget_artifact(self, request: ForgetRequest, writer: ArtifactWriter) -> None:
        if request.scope_id != self.pc_scope:
            raise InvalidContent("Scope has no physical memory binding")
        async with writer.transaction() as tx:
            await tx.set_lifecycle(request.artifact_id, "deprecated")

    async def search_artifacts(self, request: SearchRequest) -> SearchResult:
        if request.scope_id != self.pc_scope:
            return SearchResult()
        try:
            search = ExactSearch.model_validate(request.search)
        except ValidationError:
            raise InvalidContent(
                "Use an exact action ID, optional body and domain filters, and a limit of 1–16"
            ) from None
        hits = []
        remaining = request.max_bytes
        reads = self.ctx.reads(request.scope_id)
        page = await reads.list(states=("active",), tags=[action_tag(search.query)], limit=64)
        if page.next_cursor:
            raise InvalidContent("Action ID has too many matching receipts")
        for item in page.items:
            if (
                item.lifecycle_state != "active"
                or item.merged_into_id is not None
                or item.replacement_artifact_id is not None
            ):
                continue
            receipt = direct_receipt(item)
            if (
                receipt is None
                or receipt.scope_id != self.receipt_scope
                or receipt.action_id != search.query
                or (
                    search.filters.body_id is not None and receipt.body_id != search.filters.body_id
                )
                or (
                    search.filters.evidence_domain is not None
                    and receipt.evidence_domain != search.filters.evidence_domain
                )
            ):
                continue
            passage = receipt.render()
            size = len(passage.encode())
            if remaining is not None:
                if size > remaining:
                    continue
                remaining -= size
            hits.append(SearchHit(ref=item.ref, text=passage))
            if len(hits) == search.limit:
                break
        return SearchResult(hits=hits)


async def setup(ctx: PluginContext) -> PhysicalMemory:
    return PhysicalMemory(
        ctx,
        os.environ.get("ROSCLAW_PC_SCOPE", ""),
        os.environ.get("ROSCLAW_MEMORY_SCOPE", ""),
        os.environ.get("ROSCLAW_MEMORY_SEEKDB_URL", ""),
    )


plugin = ArtifactPlugin(
    family=FAMILY,
    scopes=(os.environ.get("ROSCLAW_PC_SCOPE") or "rosclaw-unconfigured",),
    inputs=Inputs(source_types=(SOURCE_TYPE,), projection=PROJECTION, max_sources=50),
    on_sources=True,
    timeout_seconds=60,
    transaction_timeout_seconds=10,
    change_timeout_seconds=5,
    setup=setup,
)
