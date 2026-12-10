"""Project checked ROSClaw receipts into PowerContext's scoped artifact catalog."""

from __future__ import annotations

import asyncio
import hashlib
import os

from powercontext.plugins import (
    ArtifactPlugin,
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
)
from rosclaw.memory.runtime_retrieval import build_retrieval_facade
from rosclaw.memory.seekdb_client import SeekDBSQLStore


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


class PhysicalMemory:
    def __init__(self, ctx: PluginContext, pc_scope: str, receipt_scope: str, url: str):
        self.ctx = ctx
        self.pc_scope = pc_scope
        self.receipt_scope = receipt_scope
        self.url = url

    def _retrieve(self, locator: ReceiptLocator) -> HistoricalReceipt | None:
        store = SeekDBSQLStore(self.url, pool_size=1, connect_timeout=2, read_timeout=2)
        try:
            report = build_retrieval_facade().retrieve_action_receipt(
                store,
                trusted_scope_id=self.receipt_scope,
                body_id=locator.body_id,
                action_id=locator.action_id,
                evidence_domain=locator.evidence_domain,
            )
        finally:
            store.disconnect()
        if report["status"] != "FOUND":
            self.ctx.logger.info("Receipt locate status %s", report["status"])
            return None
        if report["evidence"]["digest_sha256"] != locator.digest_sha256:
            return None
        try:
            return HistoricalReceipt.from_history(report)
        except (KeyError, ValidationError):
            self.ctx.logger.warning("Receipt fields do not fit the physical memory projection")
            return None

    async def generate(self, request: GenerateRequest, writer: ArtifactWriter) -> None:
        if request.scope_id != self.pc_scope:
            raise InvalidContent("Scope has no physical memory binding")
        checked = {}
        for source in request.sources:
            locator = ReceiptLocator.model_validate(source.projection)
            receipt = await asyncio.to_thread(self._retrieve, locator)
            if receipt is not None:
                checked[receipt.evidence_id] = (receipt, source.ref)
        async with writer.transaction() as tx:
            for receipt, source_ref in checked.values():
                artifact_id = writer.stable_id(receipt.evidence_id)
                if await tx.get(artifact_id) is None:
                    await tx.put(
                        artifact_id,
                        content=receipt.model_dump(mode="json"),
                        source_refs=[source_ref],
                    )
                    await tx.set_tags(artifact_id, [action_tag(receipt.action_id)])

    async def render_artifact(self, request: RenderRequest) -> Rendering:
        receipt = HistoricalReceipt.model_validate(request.artifact.content)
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
        page = await reads.list(tags=[action_tag(search.query)], limit=64)
        if page.next_cursor:
            raise InvalidContent("Action ID has too many matching receipts")
        for item in page.items:
            receipt = HistoricalReceipt.model_validate(item.content)
            if (
                receipt.scope_id != self.receipt_scope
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
    inputs=Inputs(source_types=(SOURCE_TYPE,), projection=PROJECTION, max_sources=10),
    on_sources=True,
    timeout_seconds=60,
    transaction_timeout_seconds=10,
    change_timeout_seconds=5,
    setup=setup,
)
