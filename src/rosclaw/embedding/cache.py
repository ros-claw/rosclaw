"""Bounded process-local cache. Only SeekDB owns durable vectors."""

from __future__ import annotations

import hashlib
import math
import threading
from collections import OrderedDict

from .protocol import EmbeddingProfile


class EmbeddingCache:
    def __init__(self, max_entries: int = 512) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self._limit = max_entries
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str], tuple[float, ...]] = OrderedDict()

    @staticmethod
    def _key(profile: EmbeddingProfile, kind: str, text: str) -> tuple[str, str]:
        digest = hashlib.sha256(text.encode()).hexdigest()
        return profile.profile_id, profile.cache_namespace(kind=kind, text_hash=digest)

    def get(self, profile: EmbeddingProfile, kind: str, text: str) -> list[float] | None:
        key = self._key(profile, kind, text)
        with self._lock:
            if key not in self._entries:
                return None
            self._entries.move_to_end(key)
            return list(self._entries[key])

    def put(self, profile: EmbeddingProfile, kind: str, text: str, vector: list[float]) -> None:
        if len(vector) != profile.dimension or not all(map(math.isfinite, vector)):
            return
        key = self._key(profile, kind, text)
        with self._lock:
            self._entries[key] = tuple(vector)
            self._entries.move_to_end(key)
            if len(self._entries) > self._limit:
                self._entries.popitem(last=False)

    def count(self, profile_id: str | None = None) -> int:
        with self._lock:
            if profile_id is None:
                return len(self._entries)
            return sum(pid == profile_id for pid, _ in self._entries)


class CachedEmbeddingProvider:
    """Read-through cache wrapper around another provider."""

    def __init__(self, inner, cache: EmbeddingCache) -> None:
        self._inner = inner
        self._cache = cache

    @property
    def profile(self):
        return self._inner.profile

    def _encode(self, texts: list[str], *, kind: str, encode_fn) -> list[list[float]]:
        out: list[list[float] | None] = [None] * len(texts)
        missing: list[tuple[int, str]] = []
        for i, text in enumerate(texts):
            hit = self._cache.get(self.profile, kind, text)
            if hit is None:
                missing.append((i, text))
            else:
                out[i] = hit
        if missing:
            vectors = encode_fn([t for _, t in missing])
            for (i, text), vector in zip(missing, vectors, strict=True):
                self._cache.put(self.profile, kind, text, vector)
                out[i] = vector
        return [v for v in out if v is not None]

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, kind="document", encode_fn=self._inner.encode_documents)

    def encode_queries(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, kind="query", encode_fn=self._inner.encode_queries)

    def health(self) -> dict:
        status = self._inner.health()
        status["cache_entries"] = self._cache.count(self.profile.profile_id)
        return status
