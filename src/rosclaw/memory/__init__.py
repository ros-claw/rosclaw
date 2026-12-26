"""
ROSClaw Memory - Experience Grounding Engine

Interface to SeekDB (Shared Knowledge Plane).
Stores and retrieves robot experiences, skills, and world knowledge.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rosclaw.memory.consolidate import ConsolidateResult, MemoryConsolidator
    from rosclaw.memory.distill import (
        DistillResult,
        SessionContext,
        build_candidates,
        distill_events,
        distill_session_dir,
        load_session_events,
    )
    from rosclaw.memory.gate import MemoryDecision, MemoryWriteGate
    from rosclaw.memory.interface import MemoryInterface
    from rosclaw.memory.models import (
        SCHEMA_VERSION,
        EvidenceType,
        GateDecision,
        MemoryEvidence,
        MemoryItem,
        MemoryStatus,
        MemoryType,
    )
    from rosclaw.memory.repository import MemoryRepository
    from rosclaw.memory.seekdb_client import (
        ROSCLAW_STRUCTURED_SCHEMAS,
        SEEKDB_SCHEMAS,
        InMemoryKnowledgeStore,
        InMemoryStructuredStore,
        SeekDBClient,
        SeekDBMemoryClient,
        SeekDBMySQLClient,
        SeekDBSQLStore,
        StructuredStore,
    )
    from rosclaw.memory.types import ArtifactRef, FailureMemory, PraxisEvent

    MemorySeekDB = InMemoryStructuredStore

# Importing a submodule must not construct the service client dependency graph.
_EXPORT_MODULES = {
    "MemoryInterface": ".interface",
    **dict.fromkeys(
        (
            "ROSCLAW_STRUCTURED_SCHEMAS",
            "SEEKDB_SCHEMAS",
            "InMemoryKnowledgeStore",
            "InMemoryStructuredStore",
            "SeekDBClient",
            "SeekDBMemoryClient",
            "SeekDBMySQLClient",
            "SeekDBSQLStore",
            "StructuredStore",
        ),
        ".seekdb_client",
    ),
    **dict.fromkeys(("ArtifactRef", "FailureMemory", "PraxisEvent"), ".types"),
    **dict.fromkeys(("ConsolidateResult", "MemoryConsolidator"), ".consolidate"),
    **dict.fromkeys(
        (
            "DistillResult",
            "SessionContext",
            "build_candidates",
            "distill_events",
            "distill_session_dir",
            "load_session_events",
        ),
        ".distill",
    ),
    **dict.fromkeys(("MemoryDecision", "MemoryWriteGate"), ".gate"),
    **dict.fromkeys(
        (
            "SCHEMA_VERSION",
            "EvidenceType",
            "GateDecision",
            "MemoryEvidence",
            "MemoryItem",
            "MemoryStatus",
            "MemoryType",
        ),
        ".models",
    ),
    "MemoryRepository": ".repository",
}

__all__ = [
    "SeekDBClient",
    "InMemoryKnowledgeStore",
    "SeekDBMySQLClient",
    "SEEKDB_SCHEMAS",
    "ROSCLAW_STRUCTURED_SCHEMAS",
    "MemoryInterface",
    "StructuredStore",
    "InMemoryStructuredStore",
    "SeekDBMemoryClient",
    "MemorySeekDB",
    "SeekDBSQLStore",
    "PraxisEvent",
    "FailureMemory",
    "ArtifactRef",
    "SCHEMA_VERSION",
    "ConsolidateResult",
    "DistillResult",
    "EvidenceType",
    "GateDecision",
    "MemoryConsolidator",
    "MemoryDecision",
    "MemoryEvidence",
    "MemoryItem",
    "MemoryRepository",
    "MemoryStatus",
    "MemoryType",
    "MemoryWriteGate",
    "SessionContext",
    "build_candidates",
    "distill_events",
    "distill_session_dir",
    "load_session_events",
]


def __getattr__(name: str) -> Any:
    target = "InMemoryStructuredStore" if name == "MemorySeekDB" else name
    module = _EXPORT_MODULES.get(target)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), target)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
