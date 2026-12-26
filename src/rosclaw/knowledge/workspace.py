"""Project only references that still match the displayed evidence."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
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
class _Observation:
    # Two displays of identical evidence still have distinct lifetimes.
    digest: str | None
    sequence: int
    prior_revision: int


class _SourceRead:
    """The first conflicting observation in a single multi-source read."""

    def __init__(self, keys: Iterable[str]) -> None:
        self.keys = frozenset(keys)
        self.versions: dict[str, str | None] = {}
        self.changed: str | None = None

    def observe(self, key: str, digest: str | None) -> None:
        if self.changed is None and key in self.keys and self.versions.setdefault(key, digest) != digest:
            self.changed = key


class ActiveReferenceWorkspace:
    def __init__(self, *, max_items: int = 50) -> None:
        if max_items <= 0:
            raise ValueError("max_items must be positive")
        self.max_items = max_items
        self._packs: dict[str, _Observation] = {}
        # A conflict must outlive removal of the display, including when
        # the very first search for that source is still in flight.
        self._recent: dict[str, _Observation] = {}
        self._forgotten_through = 0
        self._lock = threading.Lock()
        self._sequence = 0
        self._reads: set[_SourceRead] = set()

    @contextmanager
    def watch_sources(self, keys: Iterable[str]) -> Iterator[_SourceRead]:
        """Track observed changes across reads, independent of display eviction.

        Only active operations retain digests. Never hold the workspace lock
        while fetching evidence or invoking a checker.
        """
        read = _SourceRead(keys)
        with self._lock:
            self._reads.add(read)
        try:
            yield read
        finally:
            with self._lock:
                self._reads.remove(read)

    def checkpoint(self) -> int:
        with self._lock:
            return self._sequence

    def observe_pack(self, pack: ReferencePackV2, *, through: int | None = None) -> bool:
        accepted = self.observe_source(
            pack.reference_pack_id,
            None if pack.stale else pack_snapshot(pack),
            through=through,
            display=True,
        )
        return accepted and not pack.stale

    def observe_source(
        self, key: str, digest: str | None, *, through: int | None, display: bool = False
    ) -> bool:
        """Apply a read unless it contradicts a more recent observation."""
        with self._lock:
            current = self._packs.get(key)
            latest = self._recent.get(key)
            if through is not None:
                if digest is None:
                    # A later display survives a delayed denial. A successful
                    # reread of an older display cannot grant that protection.
                    if current and current.sequence > through:
                        return False
                elif through < self._forgotten_through:
                    # A conflicting observation may have left the bounded history.
                    return False
                elif (
                    latest
                    and latest.sequence > through
                    and (latest.digest != digest or latest.prior_revision > through)
                ):
                    # An old lookup cannot borrow an identical reissue after
                    # an intervening denial or a change to another revision.
                    return False
            for read in self._reads:
                read.observe(key, digest)
            prior = 0
            if latest:
                prior = latest.prior_revision if latest.digest == digest else latest.sequence
            self._sequence += 1
            observed = _Observation(digest, self._sequence, prior)
            self._recent.pop(key, None)
            self._recent[key] = observed
            if len(self._recent) > self.max_items:
                oldest = next(iter(self._recent))
                self._forgotten_through = self._recent.pop(oldest).sequence

            if display or (current and current.digest != digest):
                self._packs.pop(key, None)
            if display and digest is not None:
                self._packs[key] = observed
                if len(self._packs) > self.max_items:
                    del self._packs[next(iter(self._packs))]
            return True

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
                    with self._lock:
                        if self._packs.get(key) is version:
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
                self._packs.get(k) is not versions[k] for k in result.reference_pack_ids
            ):
                return ActiveReferenceWorkspaceV1(stale=True)
        return result


__all__ = ["ActiveReferenceWorkspace", "ActiveReferenceWorkspaceV1"]
