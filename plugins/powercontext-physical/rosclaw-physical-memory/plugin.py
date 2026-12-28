"""Project checked ROSClaw receipts into PowerContext's scoped artifact catalog."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
from typing import Literal

from powercontext.plugins import (
    ApiError,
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
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from rosclaw_receipts.physical import (
    FAMILY,
    MAX_BATCH,
    PROJECTION,
    SOURCE_TYPE,
    HistoricalReceipt,
    HistorySelector,
    Identifier,
    ReceiptLocator,
    ReceiptStoreUnavailableError,
    read_confirmed_receipts,
    read_latest_receipt,
    verify_reader,
)
from rosclaw_receipts.states import EvidenceDomain


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    body_id: Identifier | None = None
    evidence_domain: EvidenceDomain | None = None


_ACTION_ID = TypeAdapter(Identifier)


class ExactSearch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=8192)
    filters: SearchFilters = Field(default_factory=SearchFilters)
    mode: Literal["verify"] | None = None
    limit: int = Field(default=5, strict=True, ge=1, le=16)


class HistoryProfile(HistorySelector):
    terms: list[str] = Field(min_length=1, max_length=16)

    def matches(self, prompt: str) -> bool:
        """Only recognize a complete question about the previous result.

        A substring match would attribute a different body's result, a negation,
        or an action request to this profile. Terms are literals, never regexes.
        """
        for term in self.terms:
            if not 2 <= len(term) <= 64 or term != term.strip() or not term.isprintable():
                return False
        names = "|".join(re.escape(term) for term in self.terms)
        return (
            re.fullmatch(
                rf"(?:(?:请问|请查一下|回顾一下)?上(?:一)?次(?:的)?\s*(?:{names})\s*(?:的)?"
                r"(?:执行)?(?:结果|记录|情况)(?:如何|是什么|怎么样|怎样)?"
                rf"|(?:what was the (?:result|outcome) of|show(?: me)?|recall) "
                rf"(?:the )?(?:last|previous) (?:{names})(?: result| outcome)?)"
                r"[?？.。]?",
                prompt.strip(),
                re.IGNORECASE,
            )
            is not None
        )


class HistorySearch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=8192)
    history: HistoryProfile
    limit: int = Field(default=1, strict=True, ge=1, le=16)


def action_tag(action_id: str) -> str:
    return hashlib.sha256(action_id.encode()).hexdigest()


def active_receipt(item: ArtifactSnapshot | None) -> HistoricalReceipt | None:
    if (
        item is None
        or item.lifecycle_state != "active"
        or item.merged_into_id is not None
        or item.replacement_artifact_id is not None
    ):
        return None
    return direct_receipt(item)


def direct_receipt(item: ArtifactSnapshot) -> HistoricalReceipt | None:
    """Only canonical revisions backed by a single receipt Source qualify."""
    try:
        receipt = HistoricalReceipt.model_validate(item.content)
    except ValidationError:
        return None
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
        locators = []
        for source in request.sources:
            locator = ReceiptLocator.model_validate(source.projection)
            if (
                source.ref.source_type != SOURCE_TYPE
                or source.ref.source_id != locator.source_id
                or source.ref.locator is not None
            ):
                raise InvalidContent("Source identity differs from its receipt locator")
            locators.append(locator)
        if not locators:
            return
        receipts = await asyncio.to_thread(
            read_confirmed_receipts, self.receipt_scope, self.url, locators
        )
        checked = []
        for source, receipt in zip(request.sources, receipts, strict=True):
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

    async def _history(self, request: SearchRequest, search: HistorySearch) -> SearchResult:
        if not search.history.matches(search.query):
            return SearchResult()
        selector = HistorySelector.model_validate(search.history.model_dump(exclude={"terms"}))
        try:
            receipt = await asyncio.to_thread(
                read_latest_receipt, self.receipt_scope, self.url, selector
            )
        except ReceiptStoreUnavailableError:
            return SearchResult()
        if receipt is None:
            return SearchResult()
        # Resolve exactly the SQL winner. Never search for a substitute when
        # the latest artifact was withdrawn, replaced or is still being built.
        item = await self.ctx.reads(request.scope_id).get(receipt.artifact_id)
        if active_receipt(item) != receipt:
            return SearchResult()
        passage = receipt.render()
        if request.max_bytes is not None and len(passage.encode()) > request.max_bytes:
            return SearchResult()
        return SearchResult(hits=[SearchHit(ref=item.ref, text=passage)])

    async def search_artifacts(self, request: SearchRequest) -> SearchResult:
        if request.scope_id != self.pc_scope:
            return SearchResult()
        try:
            if "history" in request.search:
                return await self._history(request, HistorySearch.model_validate(request.search))
            search = ExactSearch.model_validate(request.search)
        except ValidationError:
            raise InvalidContent(
                "Use an action ID with optional filters or a configured history profile"
            ) from None
        if search.mode == "verify" and (
            search.filters.body_id is None or search.filters.evidence_domain is None
        ):
            raise InvalidContent("Verification requires a body and an evidence domain")
        # Prepared Context passes the whole prompt to every enabled family.
        # An unrelated prompt must not invalidate the other sections.
        try:
            _ACTION_ID.validate_python(search.query)
        except ValidationError:
            return SearchResult()
        candidates = []
        remaining = request.max_bytes
        reads = self.ctx.reads(request.scope_id)
        page = await reads.list(states=("active",), tags=[action_tag(search.query)], limit=64)
        if page.next_cursor:
            raise InvalidContent("Action ID has too many matching receipts")
        for item in page.items:
            receipt = active_receipt(item)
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
            candidates.append((item, receipt, passage))
            if len(candidates) == search.limit:
                break
        if not candidates:
            return SearchResult()
        # An indexed revision can outlive its SQL fact. Check only the chosen
        # window in one bounded call, without forwarding prompts or annotations.
        locators = [
            ReceiptLocator.model_validate(
                receipt.model_dump(include=set(ReceiptLocator.model_fields))
            )
            for _, receipt, _ in candidates
        ]
        try:
            confirmed = await asyncio.to_thread(
                read_confirmed_receipts, self.receipt_scope, self.url, locators, interactive=True
            )
        except ReceiptStoreUnavailableError:
            # A deployment probe needs to distinguish a failed reader from a missing
            # fact. Ordinary searches must still omit this section without disruption.
            if search.mode == "verify":
                raise ApiError(
                    424, "receipt_store_unavailable", "The physical receipt reader is unavailable"
                ) from None
            return SearchResult()
        hits = []
        for (item, receipt, passage), fact in zip(candidates, confirmed, strict=True):
            # A withdrawal or replacement may have raced the SQL read.
            if fact == receipt and await reads.get(item.ref.artifact_id) == item:
                hits.append(SearchHit(ref=item.ref, text=passage))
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
    inputs=Inputs(source_types=(SOURCE_TYPE,), projection=PROJECTION, max_sources=MAX_BATCH),
    on_sources=True,
    timeout_seconds=60,
    transaction_timeout_seconds=10,
    upgrade=verify_reader,
    upgrade_timeout_seconds=5,
    change_timeout_seconds=5,
    setup=setup,
)
