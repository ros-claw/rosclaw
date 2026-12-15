"""Offline search over validated Hub manifests, one snapshot per registry."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from typing import Any

from filelock import FileLock

from rosclaw.firstboot.workspace import detect_platform
from rosclaw.hub.cache import HubCache


def _entry_id(entry: dict[str, Any]) -> str:
    asset = entry["asset"]
    return ":".join(str(asset[k]) for k in ("type", "namespace", "name", "version"))


class CatalogIndex:
    """Publish complete snapshots atomically. Readers never need a write lock."""

    def __init__(self, registry: str, cache: HubCache | None = None) -> None:
        self.registry = registry
        self.cache = cache or HubCache()
        key = hashlib.sha256(registry.encode()).hexdigest()
        self.path = self.cache.indexes_dir / key / "catalog.jsonl"
        self._lock = FileLock(str(self.cache.locks_dir / f"catalog-{key}.lock"))

    def _entries(self) -> Iterator[dict[str, Any]]:
        try:
            with self.path.open(encoding="utf-8") as snapshot:
                for line in snapshot:
                    yield json.loads(line)
        except FileNotFoundError:
            return

    def clear(self) -> None:
        self.index_entries([], replace=True)

    def index_entries(self, entries: list[dict[str, Any]], *, replace: bool = False) -> int:
        with self._lock:
            catalog = {} if replace else {_entry_id(e): e for e in self._entries()}
            catalog.update((_entry_id(e), e) for e in entries)
            snapshot = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in catalog.values())
            self.cache._atomic_write(self.path, snapshot.encode())
        return len(entries)

    def count(self) -> int:
        return sum(1 for _ in self._entries())

    def get(self, ref: str) -> dict[str, Any] | None:
        return next((e for e in self._entries() if _entry_id(e) == ref), None)

    def search(
        self,
        query: str | None = None,
        *,
        asset_type: str | None = None,
        namespace: str | None = None,
        official: bool = False,
        licenses: list[str] | None = None,
        robot: str | None = None,
        compatible: bool = False,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        platform = detect_platform() if compatible else None
        terms = (query or "").casefold().split()
        hits = []
        for entry in self._entries():
            asset = entry["asset"]
            publisher = entry.get("publisher", {})
            compat = entry.get("compatibility", {})
            license_id = entry.get("license", {}).get("spdx")
            if asset_type and asset_type != asset["type"]:
                continue
            if namespace and namespace != asset["namespace"]:
                continue
            if official and publisher.get("trust_level") != "official":
                continue
            if licenses and license_id not in licenses:
                continue
            if platform and any(
                value.casefold() not in {str(v).casefold() for v in _values(compat.get(key))}
                for key, value in (("os", platform.os), ("arch", platform.arch))
            ):
                continue
            body = compat.get("robot", {})
            if robot and not any(
                robot.casefold() in str(v).casefold()
                for v in (body.get("eurdf_profiles", []), body.get("body_kinds", []), asset.get("tags", []))
            ):
                continue
            if terms:
                text = " ".join(map(str, (*asset.values(), *publisher.values(), license_id))).casefold()
                if not all(term in text for term in terms):
                    continue
            hits.append(entry)
            if len(hits) == limit:
                break
        return hits


def _values(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]
