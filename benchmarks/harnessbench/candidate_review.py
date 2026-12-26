"""Offline host review of two checked artifacts. Never selects or executes either.

Only a trusted checker calls capture. The host keeps both record digests outside
the candidate workspace, in draft/revision order. Call review on readback with
the current authorized context and the bytes actually being considered.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import chain

from rosclaw.contracts.common import fact_digest
from rosclaw.knowledge.contracts import ReferencePackV2
from rosclaw.knowledge.facade import KnowledgeFacade
from rosclaw.knowledge.usage_tracker import pack_snapshot


def _key(key: str) -> bool:
    return isinstance(key, str) and bool(key) and key.strip() == key


@dataclass(frozen=True)
class Context:
    scope: str
    subjects: tuple[str, ...]
    assumptions: dict[str, str]
    checker_digest: str
    required: dict[str, tuple[str, ...]]
    subject_facts: tuple[tuple[str, dict[str, str | bool | int | float]], ...] | None = None

    def binding(self) -> str:
        if (
            not _key(self.scope)
            or not isinstance(self.subjects, tuple)
            or not self.subjects
            or not all(map(_key, self.subjects))
            or len(set(self.subjects)) != len(self.subjects)
            or not self.required
            or not all(
                _key(k) and isinstance(v, tuple) and v and all(map(_key, v))
                for k, v in self.required.items()
            )
            or not all(_key(k) and _key(v) for k, v in self.assumptions.items())
            or not _key(self.checker_digest)
            or len(self.checker_digest) != 64
            or any(c not in "0123456789abcdef" for c in self.checker_digest)
        ):
            raise ValueError("invalid review context")
        facts: dict[str, object] = {
            "scope": self.scope,
            "subjects": sorted(self.subjects),
            "assumptions": self.assumptions,
            "checker": self.checker_digest,
            "required": {k: sorted(set(v)) for k, v in self.required.items()},
        }
        if self.subject_facts is not None:
            rows = self.subject_facts
            if (
                not isinstance(rows, tuple)
                or len(rows) != len(self.subjects)
                or not all(
                    isinstance(row, tuple)
                    and len(row) == 2
                    and _key(row[0])
                    and isinstance(row[1], dict)
                    and row[1]
                    and all(
                        _key(k) and type(v) in (str, bool, int, float) for k, v in row[1].items()
                    )
                    for row in rows
                )
                or {key for key, _ in rows} != set(self.subjects)
            ):
                raise ValueError("invalid subject facts")
            facts["subject_facts"] = dict(rows)
        return fact_digest(facts)


@dataclass(frozen=True)
class Record:
    context_digest: str
    artifact_digest: str
    sources: tuple[tuple[str, str], ...]
    checks: tuple[tuple[str, str], ...]
    checked_at: int
    expires_at: int

    def digest(self) -> str:
        return fact_digest(asdict(self))


@dataclass(frozen=True)
class Review:
    reason: str
    source: str | None = None
    affected: tuple[str, ...] = ()
    improved: tuple[str, ...] = ()
    remaining: tuple[str, ...] = ()


def _source(facade: KnowledgeFacade, key: str) -> ReferencePackV2:
    try:
        pack = facade.get_reference_pack(key)
    except Exception as exc:
        raise ValueError("source_unavailable") from exc
    if pack is None:
        raise ValueError("source_missing")
    if pack.stale or pack.truncated or not pack.items:
        raise ValueError("source_stale")
    return pack


def _recheck(facade: KnowledgeFacade, key: str, version: str | None) -> str | None:
    try:
        if pack_snapshot(_source(facade, key)) == version:
            return None
        return "source_changed"
    except ValueError as exc:
        return str(exc)


def _check_sources(
    facade: KnowledgeFacade, keys: list[str], versions: dict[str, str]
) -> tuple[str, str] | None:
    # A different client may change an earlier pack as the last read completes.
    # Revisit every earlier key once, without rereading the pivot or retrying
    # onto a newer version. This cannot replace a provider snapshot.
    for key in chain(keys, reversed(keys[:-1])):
        reason = _recheck(facade, key, versions.get(key))
        if reason:
            return key, reason
    return None


def _keys(context: Context) -> list[str]:
    return sorted({key for keys in context.required.values() for key in keys})


def capture(
    facade: KnowledgeFacade,
    context: Context,
    artifact: bytes,
    checker: Callable[[bytes, dict[str, ReferencePackV2]], dict[str, str]],
    *,
    checked_at: int,
    expires_at: int,
) -> Record:
    """Record checker output including timeouts and incomplete checks for later audit."""
    binding = context.binding()
    if (
        type(checked_at) is not int
        or type(expires_at) is not int
        or not 0 <= checked_at < expires_at
    ):
        raise ValueError("invalid review window")
    # Pin the exact inputs before running the trusted host checker. Reading
    # sources only after it returns would falsely bind old results to a revision.
    keys = _keys(context)
    with facade.workspace.watch_sources(keys) as observed:
        packs = {key: _source(facade, key).model_copy(deep=True) for key in keys}
        sources = tuple((key, pack_snapshot(pack)) for key, pack in packs.items())
        if type(artifact) is not bytes:
            raise ValueError("expected frozen artifact bytes")
        try:
            checks = checker(artifact, packs)
        except TimeoutError:
            checks = dict.fromkeys(context.required, "TIMEOUT")
        if not all(_key(k) and _key(v) for k, v in checks.items()):
            raise ValueError("invalid check result")
        results = tuple(sorted(checks.items()))
        expected = dict(sources)
        if packs.keys() != expected.keys():
            raise ValueError("source_changed")
        for key, version in sources:
            pack = packs[key]
            if (
                not isinstance(pack, ReferencePackV2)
                or pack.stale
                or pack_snapshot(pack) != version
            ):
                raise ValueError("source_changed")
        if _check_sources(facade, keys, expected):
            raise ValueError("source_changed")
        if context.binding() != binding:
            raise ValueError("context_changed")
    if observed.changed is not None:
        raise ValueError("source_changed")
    return Record(
        binding,
        hashlib.sha256(artifact).hexdigest(),
        sources,
        results,
        checked_at,
        expires_at,
    )


def review(
    facade: KnowledgeFacade,
    context: Context,
    original: Record,
    candidate: Record,
    *,
    original_bytes: bytes,
    candidate_bytes: bytes,
    clock: Callable[[], int],
    trusted: tuple[str, str],
) -> Review:
    """Reject stale comparisons before considering improvements."""
    if trusted != (original.digest(), candidate.digest()):
        return Review("record_changed")

    def current() -> bool:
        now = clock()
        return type(now) is int and all(
            r.checked_at <= now < r.expires_at for r in (original, candidate)
        )

    if not current():
        return Review("outside_window")
    binding = context.binding()
    for record, content in ((original, original_bytes), (candidate, candidate_bytes)):
        if record.context_digest != binding:
            return Review("context_changed")
        if (
            type(content) is not bytes
            or record.artifact_digest != hashlib.sha256(content).hexdigest()
        ):
            return Review("artifact_changed")
    old, new = dict(original.sources), dict(candidate.sources)
    keys = _keys(context)
    failure = None
    with facade.workspace.watch_sources(keys) as observed:
        for key in keys:
            if old.get(key) != new.get(key):
                failure = (key, "source_changed")
                break
        else:
            failure = _check_sources(facade, keys, old)
        if not current():
            return Review("outside_window")
        if context.binding() != binding:
            return Review("context_changed")
    if observed.changed is not None:
        failure = (observed.changed, "source_changed")
    if failure:
        key, reason = failure
        failed = tuple(sorted(k for k, sources in context.required.items() if key in sources))
        return Review(reason, key, failed)
    a, b = dict(original.checks), dict(candidate.checks)
    if (
        a.keys() != b.keys()
        or a.keys() != context.required.keys()
        or any(v not in ("PASS", "FAIL") for r in (a, b) for v in r.values())
    ):
        return Review("incomplete")
    changed = {k for k in a if a[k] != b[k]}
    if changed and original.artifact_digest == candidate.artifact_digest:
        return Review("inconsistent_results", affected=tuple(sorted(changed)))
    regressed = tuple(sorted(k for k in changed if a[k] == "PASS"))
    if regressed:
        return Review("regression", affected=regressed)
    remaining = tuple(sorted(k for k, v in b.items() if v == "FAIL"))
    if not changed:
        return Review("unchanged", remaining=remaining)
    return Review(
        "partial_repair" if remaining else "repaired",
        improved=tuple(sorted(changed)),
        remaining=remaining,
    )
