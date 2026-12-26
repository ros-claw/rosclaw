"""Thin adapter around the ROSClaw memory interface for MCP tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class MemoryClient:
    """Read-only client that queries experiences from MemoryInterface."""

    def __init__(self, memory: Any) -> None:
        self._memory = memory

    def find_similar_experiences(
        self,
        instruction: str,
        *,
        limit: int = 5,
        outcome_filter: str | None = None,
    ) -> dict[str, Any]:
        """Return experiences similar to the given instruction."""
        results = self._memory.find_similar_experiences(
            instruction=instruction,
            limit=limit,
            outcome_filter=outcome_filter,
        )
        return {
            "experiences": results,
            "count": len(results),
            "mode": "live",
        }

    @classmethod
    def read_archive(cls, home: Path, robot_id: str, **query: Any) -> dict[str, Any]:
        """Only explicit compat sessions read the old workspace experience archive."""
        path = home / "data/memory/knowledge.sqlite"
        source = {"mode": "archive", "historical": True, "usable_for_real_execution": False}
        if not path.exists():
            return {**source, "status": "ARCHIVE_ABSENT", "experiences": [], "count": 0}

        from rosclaw.memory.interface import MemoryInterface
        from rosclaw.memory.runtime_retrieval import build_retrieval_facade
        from rosclaw.storage.legacy_archive import LegacyArchive

        store = LegacyArchive(str(path))
        try:
            store.connect()
            # Select the format before searching. An empty or failed current
            # lookup must never resurrect a withdrawn event from the old table.
            tables = set(store.list_tables())
            current = "memory_items" in tables
            if not current and "experience_graph" not in tables:
                raise ValueError("Unrecognized memory archive")
            if not robot_id.strip():
                raise ValueError("Archive queries require a robot identity")
            memory = MemoryInterface(
                robot_id, seekdb_client=store,
                retrieval_facade=build_retrieval_facade(source_store=store) if current else None,
            )
            results = memory.find_similar_experiences(**query, allow_history=not current)
            return {
                "experiences": results,
                "count": len(results),
                **source,
                "status": "ARCHIVE_READ",
            }
        finally:
            store.disconnect()
