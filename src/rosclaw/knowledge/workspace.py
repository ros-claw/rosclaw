"""Project only references that still match the displayed evidence."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from pydantic import Field

from .contracts import ReferencePackV2, StrictWireModel
from .usage_tracker import pack_snapshot


class ActiveReferenceWorkspaceV1(StrictWireModel):
    reference_pack_ids: list[str] = Field(default_factory=list)
    project_ids: list[str] = Field(default_factory=list)
    open_evidence_ids: list[str] = Field(default_factory=list)
    compatibility_warnings: list[str] = Field(default_factory=list)
    stale: bool = False


class ActiveReferenceWorkspace:
    def __init__(self, *, max_items: int = 50) -> None:
        if max_items <= 0:
            raise ValueError("max_items must be positive")
        self.max_items = max_items
        self._packs: dict[str, str] = {}
        self._lock = threading.Lock()

    def observe_pack(self, pack: ReferencePackV2) -> None:
        key = pack.reference_pack_id
        version = pack_snapshot(pack)
        with self._lock:
            self._packs.pop(key, None)
            if not pack.stale:
                self._packs[key] = version
            if len(self._packs) > self.max_items:
                del self._packs[next(iter(self._packs))]

    def discard(self, key: str) -> None:
        with self._lock:
            self._packs.pop(key, None)

    def snapshot(
        self, read: Callable[[str], ReferencePackV2 | None], *, timeout: float
    ) -> ActiveReferenceWorkspaceV1:
        # Keep no cached excerpts, warnings or project/evidence lists. Rebuild
        # from a currently readable pack, without holding a lock across I/O.
        deadline = time.monotonic() + timeout
        with self._lock:
            versions = self._packs.copy()
        result = ActiveReferenceWorkspaceV1()
        for key, version in versions.items():
            if time.monotonic() >= deadline:
                return ActiveReferenceWorkspaceV1(stale=True)
            try:
                pack = read(key)
                if pack is None or pack.stale or pack_snapshot(pack) != version:
                    with self._lock:
                        if self._packs.get(key) == version:
                            del self._packs[key]
                    result.stale = True
                    continue
            except Exception:
                # A policy outage must not expose even earlier partial results.
                return ActiveReferenceWorkspaceV1(stale=True)
            result.reference_pack_ids.append(key)
            result.compatibility_warnings.extend(pack.warnings)
            for item in pack.items:
                if item.project_id:
                    result.project_ids.append(item.project_id)
                result.open_evidence_ids.extend(e.evidence_id for e in item.evidence_refs)
                result.compatibility_warnings.extend(item.incompatibilities)
            for values in (
                result.project_ids,
                result.open_evidence_ids,
                result.compatibility_warnings,
            ):
                values[:] = list(dict.fromkeys(values))[-self.max_items :]
        with self._lock:
            if time.monotonic() >= deadline or any(
                self._packs.get(k) != versions[k] for k in result.reference_pack_ids
            ):
                return ActiveReferenceWorkspaceV1(stale=True)
        return result


__all__ = ["ActiveReferenceWorkspace", "ActiveReferenceWorkspaceV1"]
