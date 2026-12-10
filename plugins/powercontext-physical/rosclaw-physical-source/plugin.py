"""PowerContext capture of exact ROSClaw receipt references."""

import os

from powercontext.plugins import SourcePlugin
from powercontext.sources import Source, SourceMaterialization

from rosclaw.memory.physical_receipt import SOURCE_TYPE, ReceiptLocator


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
    definitions=(ReceiptDefinition(),),
)
