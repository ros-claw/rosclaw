"""Project only references that still match the displayed evidence."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import Field

from .contracts import ReferencePackV2, StrictWireModel
from .usage_tracker import pack_snapshot


class ActiveReferenceWorkspaceV1(StrictWireModel):
    reference_pack_ids: list[str] = Field(default_factory=list)
    project_ids: list[str] = Field(default_factory=list)
    open_evidence_ids: list[str] = Field(default_factory=list)
    compatibility_warnings: list[str] = Field(default_factory=list)
    stale: bool = False


@dataclass(frozen=True, eq=False)
class _Presentation:
    # Two displays of identical evidence still have distinct lifetimes.
    digest: str
    sequence: int


class ActiveReferenceWorkspace:
    def __init__(self, *, max_items: int = 50) -> None:
        if max_items <= 0:
            raise ValueError("max_items must be positive")
        self.max_items = max_items
        self._packs: dict[str, _Presentation] = {}
        self._lock = threading.Lock()
        self._sequence = 0

    def checkpoint(self) -> int:
        with self._lock:
            return self._sequence

    def observe_pack(self, pack: ReferencePackV2, *, through: int | None = None) -> bool:
        key = pack.reference_pack_id
        version = pack_snapshot(pack)
        with self._lock:
            current = self._packs.get(key)
            if current and through is not None and current.sequence > through:
                # A concurrent lookup already completed. A late identical
                # response may be used without replacing the newer display.
                return not pack.stale and current.digest == version
            self._packs.pop(key, None)
            if not pack.stale:
                self._sequence += 1
                self._packs[key] = _Presentation(version, self._sequence)
            if len(self._packs) > self.max_items:
                del self._packs[next(iter(self._packs))]
            return not pack.stale

    def discard_changed(self, key: str, digest: str | None, *, through: int) -> None:
        with self._lock:
            current = self._packs.get(key)
            if current and current.sequence <= through and current.digest != digest:
                del self._packs[key]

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
                if pack is None or pack.stale or pack_snapshot(pack) != version.digest:
                    self.discard_changed(key, None, through=version.sequence)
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
                self._packs.get(k) is not versions[k] for k in result.reference_pack_ids
            ):
                return ActiveReferenceWorkspaceV1(stale=True)
        return result


__all__ = ["ActiveReferenceWorkspace", "ActiveReferenceWorkspaceV1"]
