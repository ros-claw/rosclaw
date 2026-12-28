"""PowerContext capture of exact ROSClaw receipt references."""

import asyncio
import os

from powercontext.plugins import ApiError, InvalidContent, SourcePlugin
from powercontext.sources import Source, SourceMaterialization

from rosclaw_receipts.physical import (
    SOURCE_TYPE,
    ReceiptLocator,
    ReceiptStoreUnavailableError,
    read_confirmed_receipts,
    verify_reader,
)


class ReceiptReference(Source):
    locator: ReceiptLocator


class ReceiptProjection:
    name = SOURCE_TYPE
    version = "1"
    source_class = ReceiptReference
    output_class = ReceiptLocator

    def project(self, source: ReceiptReference, /) -> ReceiptLocator:
        return source.locator


class ReceiptDefinition:
    name = SOURCE_TYPE
    version = "1"
    input_class = ReceiptLocator
    source_class = ReceiptReference
    projections = (ReceiptProjection(),)
    memory_evidence = None

    async def resolve(self, value: ReceiptLocator, /) -> ReceiptReference:
        try:
            (receipt,) = await asyncio.to_thread(
                read_confirmed_receipts,
                os.environ.get("ROSCLAW_MEMORY_SCOPE", ""),
                os.environ.get("ROSCLAW_MEMORY_SEEKDB_URL", ""),
                [value],
            )
        except ReceiptStoreUnavailableError as exc:
            raise ApiError(424, "receipt_store_unavailable", str(exc)) from None
        if receipt is None:
            raise InvalidContent("No compatible committed receipt matches the supplied locator")
        return ReceiptReference(
            name=value.source_id,
            materialization=SourceMaterialization.CAPTURED,
            description="ROSClaw receipt locator",
            locator=value,
        )

    async def read(self, source: ReceiptReference, /) -> ReceiptLocator:
        return source.locator


# An unset deployment binding admits no production Scope.
plugin = SourcePlugin(
    version="1.0.0",
    scopes=(os.environ.get("ROSCLAW_PC_SCOPE") or "rosclaw-unconfigured",),
    upgrade=verify_reader,
    upgrade_timeout_seconds=5,
    change_timeout_seconds=10,
    definitions=(ReceiptDefinition(),),
)
