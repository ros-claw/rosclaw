"""Memory 2.0 unified retrieval API (§6.2, §6.3, §6.8).

Pipeline::

    Query Normalization
        ↓
    Metadata Pre-filter
        ↓
    Lexical Candidate Retrieval  +  Vector Candidate Retrieval
        ↓
    Score Normalization
        ↓
    Fusion (weighted, explainable)
        ↓
    Safety/Validity Filter
        ↓
    Top-K + Explanation

Score semantics are explicit: every :class:`RetrievalResult` carries the
per-source scores and the fusion weights that produced ``fusion_score`` —
"RRF 分数不再冒充 Cosine Similarity".
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import cached_property
from statistics import median_low
from typing import Any

from rosclaw.memory.document import (
    aliases_for,
    device_identifiers,
    extract_exact_terms,
    fault_identifiers,
    historical_note,
    joint_tracking_complaint,
    physical_measurements,
    physical_units,
    unconfirmed_observation,
)
from rosclaw.memory.models import MemoryItem, recovery_hint_text
from rosclaw.memory.repository import MemoryRepository
from rosclaw.memory.tokenizer import expand_tokens, token_set, tokenize

logger = logging.getLogger("rosclaw.memory.v2.retrieval")

# Initial fusion weights (§6.3) — must be tuned by the memory benchmark.
DEFAULT_FUSION_WEIGHTS = {
    "vector": 0.35,
    "lexical": 0.20,
    "metadata": 0.15,
    "recency": 0.10,
    "evidence": 0.10,
    "confidence": 0.10,
}


_SCOPE_FIELDS = (
    "tenant_id", "project_id", "site_id", "robot_id", "body_id", "task_id", "skill_id", "outcome",
)


def _identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value.isprintable() and value.strip() == value


def _finite(value: object) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class InterventionScope:
    """Constraints in addition to the ordinary robot and body filters.

    A task-neutral record can still have a validated applicability envelope
    for the current task. A record explicitly assigned elsewhere cannot.
    """

    task_id: str | None
    skill_id: str | None
    joint_name: str | None
    gesture_name: str | None
    failure_type: str | None = None
    policy_id: str | None = None
    thermal_history: bool = False

    def valid(self) -> bool:
        return isinstance(self.thermal_history, bool) and all(
            value is None or _identifier(value)
            for value in (self.task_id, self.skill_id, self.joint_name, self.gesture_name,
                          self.failure_type, self.policy_id)
        )

    def accepts(self, item: MemoryItem) -> bool:
        return (
            self.valid() and item.policy_id == self.policy_id
            and item.task_id in (None, self.task_id) and item.skill_id in (None, self.skill_id)
            and (not self.joint_name or item.joint_name == self.joint_name)
            and (not self.failure_type or item.failure_type == self.failure_type)
            and (not self.gesture_name or item.gesture_name == self.gesture_name)
        )


@dataclass
class MemoryQuery:
    """Structured memory query (§6.2)."""

    text: str = ""
    memory_types: list[str] = field(default_factory=list)
    tenant_id: str | None = None
    project_id: str | None = None
    site_id: str | None = None
    robot_id: str | None = None
    body_id: str | None = None
    task_id: str | None = None
    skill_id: str | None = None
    outcome: str | None = None
    time_range: tuple[float, float] | None = None
    minimum_confidence: float = 0.0
    limit: int = 10
    safety_filter: bool = False
    require_term_match: bool = False
    intervention_scope: InterventionScope | None = None

    def valid_scope(self) -> bool:
        """Only None omits an identity. An unusable selector must not widen a search."""
        window, scope = self.time_range, self.intervention_scope
        return (
            all((v := getattr(self, key)) is None or _identifier(v) for key in _SCOPE_FIELDS)
            and isinstance(self.memory_types, (list, tuple)) and all(map(_identifier, self.memory_types))
            and (scope is None or (isinstance(scope, InterventionScope) and scope.valid()))
            and (window is None or (
                isinstance(window, (tuple, list)) and len(window) == 2
                and all(map(_finite, window)) and window[0] <= window[1]
            ))
            and _finite(self.minimum_confidence) and 0 <= self.minimum_confidence <= 1
            and isinstance(self.safety_filter, bool) and isinstance(self.require_term_match, bool)
            and type(self.limit) is int
        )

    def snapshot(self) -> MemoryQuery | None:
        """Pin the request before resolving providers or consulting any backend."""
        query = replace(self)
        if isinstance(query.memory_types, (list, tuple)):
            query.memory_types = list(query.memory_types)
        if isinstance(query.time_range, list):
            query.time_range = tuple(query.time_range)
        return query if query.valid_scope() else None

    def accepts(self, item: MemoryItem) -> bool:
        """Apply the same validity and scope checks to source and index hits."""
        if not self.valid_scope() or item.status != "active":
            return False
        if item.expires_at is not None and not float(item.expires_at) > time.time():
            return False
        if self.memory_types and item.memory_type not in self.memory_types:
            return False
        if self.time_range and (
            item.event_time is None or not self.time_range[0] <= item.event_time <= self.time_range[1]
        ):
            return False
        if item.confidence is None:
            if self.minimum_confidence > 0:
                return False
        elif not self.minimum_confidence <= item.confidence <= 1:
            return False
        if self.intervention_scope is not None and (
            not self.intervention_scope.accepts(item)
            or item.tenant_id != self.tenant_id
            or item.project_id != self.project_id
            or item.site_id != self.site_id
        ):
            return False
        if self.safety_filter and not SafetyRetrievalPolicy().evaluate_item(item, self).allowed:
            return False
        return all(
            (value := getattr(self, key)) is None or getattr(item, key) == value for key in _SCOPE_FIELDS
        )

    def filters(self) -> dict[str, Any]:
        if not self.valid_scope():
            raise ValueError("invalid memory query scope")
        return {
            key: value
            for key in _SCOPE_FIELDS
            if (value := getattr(self, key)) is not None
        }


def _matches(tokens: set[str], title: str, document: str) -> tuple[set[str], set[str]]:
    if not tokens:
        return set(), set()
    title_hits = tokens & token_set(title)
    return title_hits | (tokens & token_set(document)), title_hits


def lexical_overlap(tokens: set[str], title: str, document: str) -> float:
    """Give title matches extra weight within the same physical entity."""
    shared, title_hits = _matches(tokens, title, document)
    return (len(shared) + 0.5 * len(title_hits)) / max(1, len(tokens))


@dataclass
class RetrievalResult:
    """One ranked memory with fully explainable scores (§6.2)."""

    memory_id: str
    memory: MemoryItem

    vector_score: float | None
    lexical_score: float | None
    metadata_score: float | None
    temporal_score: float | None
    evidence_score: float | None
    fusion_score: float

    rank: int
    score_type: str
    explanation: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "memory_type": self.memory.memory_type,
            "title": self.memory.title,
            "vector_score": self.vector_score,
            "lexical_score": self.lexical_score,
            "metadata_score": self.metadata_score,
            "temporal_score": self.temporal_score,
            "evidence_score": self.evidence_score,
            "fusion_score": self.fusion_score,
            "rank": self.rank,
            "score_type": self.score_type,
            "explanation": self.explanation,
        }


def score_parts(
    item: MemoryItem, query: MemoryQuery, *, lexical: float, vector: float = 0.0,
    now: float, half_life_s: float = 30 * 86400,
) -> dict[str, float]:
    """Score the same physical evidence for SQL and ACTIVE candidates."""
    parts = {"vector": vector, "lexical": min(1.0, lexical)}
    metadata = 0.0
    if query.task_id and item.task_id == query.task_id:
        metadata += 0.5
    if query.body_id and item.body_id == query.body_id:
        metadata += 0.5
    if not (query.task_id or query.body_id):
        metadata = 0.5  # neutral when no context given
    parts["metadata"] = metadata

    if item.event_time is None:
        parts["recency"] = 0.0
    else:
        age_s = max(now - item.event_time, 0.0)
        parts["recency"] = 0.5 ** (age_s / half_life_s) if half_life_s > 0 else 1.0

    parts["evidence"] = min(1.0, len(item.evidence_refs) / 3.0)
    parts["confidence"] = min(1.0, ((item.confidence or 0.0) + item.importance) / 2.0)
    return parts


# These phrases describe tracking symptoms. They can locate typed history for
# operator review, but never supply an observed fault or enter exact_terms.
_TRACKING_SYMPTOM = re.compile(
    r"(?<![a-z0-9_])(?:jnr|miss(?:ed|ing) (?:its |the )?target|position error)(?![a-z0-9_])"
    r"|够不着|够不到目标|位置误差|角度偏差",
    re.IGNORECASE,
)


# A temperature reading and the name of a remedy do not corroborate a
# tracking failure. A report of drift can only match a record of drift.
_DRIFT = re.compile(r"热漂移|温度漂移|\b(?:thermal|temperature) drift\b", re.IGNORECASE)
_HOT_SESSION = re.compile(r"热机|热退化|\b(?:hot (?:run|session)|thermal degradation)\b", re.I)
_COOLDOWN = re.compile(r"冷却|\bcool[ -]?down\b", re.I)
_NO_COOLING_REVIEW = re.compile(
    r"禁止|不要|无需|无效|预防|正常|冷机|凉机|未冷却|不冷却|"
    r"\b(?:cold|preventive|prophylactic|failed|ineffective|avoid|normal)\b", re.I
)
# C alone is ambiguous. Only bind this shorthand when a thermal history
# request names a temperature, never as a generic unit or device alias.
_SESSION_C = re.compile(r"(?<![\w.+−-])([+−-]?\d+(?:\.\d+)?)C(?![\w/])", re.ASCII)
_NORMAL_POSITION = re.compile(
    r"(?:位置|角度|跟踪|关节)(?:误差|偏差)?\s*(?:正常|无异常)|"
    r"\b(?:position|angle|tracking) (?:error )?(?:is )?(?:normal|fine|ok)\b",
    re.IGNORECASE,
)


def _matches_body(terms: dict[str, list[str]], body: str | None) -> bool:
    bodies = terms.get("bodies")
    hands = terms.get("hands")
    if bodies and bodies != [body]:
        return False
    if not hands:
        return True
    if len(hands) != 1:
        return False
    if bodies:
        return bodies[0].startswith(f"rh56_{hands[0]}_")
    return body == f"rh56_{hands[0]}_01"


def _matches_identity(terms: dict[str, list[str]], item: MemoryItem) -> bool:
    return _matches_body(terms, item.body_id) and all(
        not terms.get(key) or terms[key] == [actual]
        for key, actual in (
            ("failure_types", item.failure_type), ("joints", item.joint_name),
            ("gestures", item.gesture_name),
        )
    )


class QueryTerms:
    """Parse each request once, including retries and lexical fallback."""

    def __init__(self, text: str, *, recency_reference: float | None = None):
        if recency_reference is not None and not math.isfinite(recency_reference):
            raise ValueError("invalid recency reference")
        self._recency_reference = recency_reference
        original = self.original = set(tokenize(text))
        self.tokens = set(expand_tokens(sorted(original)))
        self._weight_terms = len(original) > 1
        self.exact = extract_exact_terms(text)
        self.denied = unconfirmed_observation(text)
        self._normal_position = bool(_NORMAL_POSITION.search(text))
        self._drift = bool(_DRIFT.search(text))
        self._tracking_symptom = bool(_TRACKING_SYMPTOM.search(text)) or (
            len(self.exact.get("joints", ())) == 1 and joint_tracking_complaint(text)
        )
        self.units = physical_units(text)
        self.measurements = physical_measurements(text)
        # A specific position complaint takes its usual, stricter identity
        # path, even when the operator also mentions a recovery technique.
        self.cooling_review = bool(
            not self._tracking_symptom and _COOLDOWN.search(text)
            and (self._drift or _HOT_SESSION.search(text))
        )
        self._temperatures: set[tuple[str, str]] = set()
        if self.cooling_review:
            self._temperatures.update(pair for pair in self.measurements if pair[1] == "°C")
            for raw in _SESSION_C.findall(text):
                self._temperatures.add((raw.replace("−", "-").removeprefix("+"), "°C"))
        self.identifiers = fault_identifiers(text)
        self.devices = device_identifiers(self.identifiers)
        hands = self.exact.get("hands") or []
        bodies = self.exact.get("bodies") or []
        self.wanted_body = bodies[0] if len(bodies) == 1 else None
        if not bodies and len(hands) == 1:
            self.wanted_body = f"rh56_{hands[0]}_01"

    def matches_body(self, body: str | None) -> bool:
        return _matches_body(self.exact, body)

    def matches_literals(self, text: str) -> bool:
        """Bind all requested device IDs, errno values and signed observations together."""
        return (not self.identifiers or self.identifiers <= fault_identifiers(text)) and (
            not self.measurements or self.measurements <= physical_measurements(text)
        )

    def cooling_request_matches(self, text: str, temperature_c: float | None) -> bool:
        """Require a named joint or a temperature-bound drift report."""
        if (
            not self.cooling_review or self._normal_position or self._tracking_symptom
            or self.denied or _NO_COOLING_REVIEW.search(text)
            or re.search(r"[0-9]\s*(?:度|[Ff]|[cC]\s*/)", text)
            or self.identifiers or self.exact.get("failure_types")
        ):
            return False
        temperatures = self._temperatures
        if self.measurements - temperatures or len(temperatures) > 1:
            return False
        if temperatures and float(next(iter(temperatures))[0]) != temperature_c:
            return False
        return len(self.exact.get("joints", ())) == 1 or bool(self._drift and temperatures)

    def _supports_cooling_history(self, item: MemoryItem, text: str) -> bool:
        hint = recovery_hint_text(item.metadata.get("recovery_hint"))
        report = text + "\n" + hint
        return bool(
            item.failure_type == "joint_not_reached" and item.joint_name
            and self._consistent_report(text) and self.cooling_review
            and (_DRIFT.search(text) or (not self._drift and _HOT_SESSION.search(text)))
            and _COOLDOWN.search(hint)
            and not unconfirmed_observation(hint)
            and not _NO_COOLING_REVIEW.search(report)
            and not _NORMAL_POSITION.search(text)
            and self._temperatures <= physical_measurements(text)
        )

    def review_fault(self, query: MemoryQuery) -> str | None:
        """Expand BM25 for scoped history, never the current observed failure."""
        scope = query.intervention_scope
        if scope and scope.thermal_history and self.cooling_review:
            return "joint_not_reached"
        if (
            not self._tracking_symptom
            or self.denied
            or self.exact.get("failure_types")
            or not query.robot_id or query.robot_id == "unknown"
            or not query.body_id or query.body_id == "unknown"
            or not self.matches_body(query.body_id)
            or not scope
            or not scope.joint_name
            or self.exact.get("joints") != [scope.joint_name]
            or scope.failure_type not in (None, "joint_not_reached")
        ):
            return None
        return "joint_not_reached"

    def supports_intervention(
        self, item: MemoryItem, *, query: MemoryQuery | None = None
    ) -> bool:
        """A common body or generic failure word cannot establish the same fault."""
        # Failure memories record the fault. Intervention memories record the
        # recovery attempt, and distillation stores a successful recovery as
        # outcome "success". HOW and the Golden Flywheel both need that record.
        outcome_ok = (
            item.outcome == "failure"
            if item.memory_type == "failure"
            else item.outcome in {"failure", "success"}
        )
        if (
            item.memory_type not in {"failure", "intervention"}
            or not outcome_ok
            or not SafetyRetrievalPolicy().has_evidence(item)
            or not _matches_identity(self.exact, item)
        ):
            return False
        # Typed fields and source descriptions must agree even on a full
        # fault name. Validate before ranking and again at intervention.
        text = f"{item.title}\n{item.document}"
        if not _matches_identity(extract_exact_terms(text), item):
            return False
        if query and query.intervention_scope and query.intervention_scope.thermal_history:
            return self._supports_cooling_history(item, text)
        if item.failure_type == "joint_not_reached" and query and query.intervention_scope:
            if self._normal_position:
                return False
            if not (
                self.exact.get("failure_types")
                or self._tracking_symptom
                or (self._drift and _DRIFT.search(text))
            ):
                return False
        if self._tracking_symptom and query and query.intervention_scope:
            # A symptom beside a different named failure is not evidence
            # that either one's remedy is appropriate for the combination.
            if item.failure_type != "joint_not_reached":
                return False
            if not self.exact.get("failure_types") and not self.review_fault(query):
                return False
            return self._consistent_report(text)
        return self.supports_failure_text(text, structured=True)

    def _consistent_report(self, text: str) -> bool:
        # A title and document can name several devices but give no typed
        # link from a code or reading to its owner. Never combine the two
        # observations for diagnosis, even when every literal is present.
        if (self.identifiers or self.measurements) and len(device_identifiers(fault_identifiers(text))) > 1:
            return False
        return (
            not self.denied and not unconfirmed_observation(text)
            and not historical_note(text) and self.matches_literals(text)
        )

    def supports_failure_text(self, text: str, *, structured: bool = False) -> bool:
        if not self._consistent_report(text):
            return False
        if not structured:
            # Legacy events have no trustworthy typed identity. Require it
            # in the original event when the request names an entity.
            fields = ("bodies", "hands", "joints", "gestures", "failure_types")
            actual = extract_exact_terms(text)
            if any(len(actual.get(key, ())) > 1 for key in fields):
                return False
            # Legacy records have no body column. An explicit instance
            # must agree with its own hand description and the request.
            if (bodies := actual.get("bodies")) and (
                not _matches_body(actual, bodies[0]) or not self.matches_body(bodies[0])
            ):
                return False
            for key in fields:
                wanted = self.exact.get(key)
                if wanted and actual.get(key) != wanted:
                    return False
        if self.exact.get("failure_types") or self.exact.get("error_codes") or self.measurements:
            return True
        # Require corroboration for multi-term symptoms. Count original
        # terms, never a term plus its own bilingual expansion.
        words = token_set(text)
        shared = sum(not words.isdisjoint(expand_tokens([term])) for term in self.symptom_tokens)
        return bool(self.symptom_tokens) and shared >= min(2, len(self.symptom_tokens))

    @cached_property
    def symptom_tokens(self) -> set[str]:
        """For unclassified failures, require a shared symptom beyond the target."""
        excluded = {
            "failure", "failed", "error", "abnormal", "失败", "故障", "异常",
            "恢复", "recovery", "the", "and", "for", "please", "with", "的",
            "hand", "joint", "关节", "finger", "手指", "robot",
            "after", "before", "when", "during", "from", "while", "was", "has", "had",
        }
        for dim in ("joints", "hands", "devices", "gestures"):
            for name in self.exact.get(dim, ()):
                excluded.update(token_set(" ".join(aliases_for(name))))
        excluded.update(device.lower() for device in self.devices)
        return self.original - excluded

    def _overlaps(
        self, items: Iterable[MemoryItem], *, preselected: bool
    ) -> Iterable[tuple[MemoryItem, float, float]]:
        """Yield each record with its lexical score and length-normalization weight."""
        # A single term and its translations have no relative specificity.
        if preselected or not self._weight_terms:
            for item in items:
                yield item, lexical_overlap(self.tokens, item.title, item.document), 0.0
            return

        # Compute statistics only over eligible source records. Keep only
        # query-term counts, not the entire tokenized corpus.
        matches = []
        for item in items:
            words = tokenize(item.document)
            titles = self.tokens & token_set(item.title)
            hits = Counter(word for word in words if word in self.tokens)
            for term in titles | (self.tokens & set(expand_tokens(words))):
                hits.setdefault(term, 1)
            matches.append((item, hits, titles, len(words)))
        if not matches:
            return

        # Short sensor notes rely on coverage and title matches. Ramp in BM25
        # saturation for longer transcripts without a discontinuity in scores.
        # The lower median prevents one large log from changing the regime
        # for a collection of short physical observations.
        typical = median_low([size for _, _, _, size in matches])
        mix = min(1.0, max(0.0, (typical - 32) / 96))
        counts = Counter(term for _, hits, _, _ in matches for term in hits)
        weights = {
            term: (1 - mix) + math.log((len(matches) + 1) / (counts[term] + 0.5))
            for term in self.tokens
        }
        total = math.fsum(weights.values())
        for item, hits, titles, size in matches:
            norm = 1.2 * (0.25 + 0.75 * size / max(1, typical))
            body = math.fsum(
                weights[t] * ((1 - mix) + mix * freq / (freq + norm))
                for t, freq in hits.items()
            )
            yield item, (body + 0.5 * math.fsum(weights[t] for t in titles)) / total, mix

    def rank(
        self, items: Iterable[MemoryItem], query: MemoryQuery, *,
        weights: dict[str, float] | None = None, vectors: dict[str, float] | None = None,
        half_life_s: float = 30 * 86400, recovery_boost: float = 1.0,
        preselected: bool = False,
    ) -> list[tuple[float, dict[str, Any], MemoryItem]]:
        """Fuse eligible items. Preserve input order on equal domain scores."""
        weights = weights or DEFAULT_FUSION_WEIGHTS
        # This instant affects only the recency score. Expiry always uses
        # the live clock in MemoryQuery.accepts and in SQL.
        now = time.time() if self._recency_reference is None else self._recency_reference
        scored = []
        require_match = query.require_term_match and bool(query.text.strip())
        # An explicit reading must match both the signed magnitude and the unit.
        if require_match and (self.measurements or self.exact.get("error_codes")):
            items = (i for i in items if self.matches_literals(f"{i.title}\n{i.document}"))
            # Exact literals already matched, even when the tokenizer split the code.
            require_match = False
        for item, overlap, length_weight in self._overlaps(items, preselected=preselected):
            if require_match and not overlap:
                continue
            parts: dict[str, Any] = score_parts(
                item, query, lexical=overlap, now=now, half_life_s=half_life_s,
                vector=vectors.get(item.memory_id, 0.0) if vectors else 0.0,
            )
            parts["lexical_raw"] = overlap
            parts["length_weight"] = length_weight
            multiplier, note = exact_entity_multiplier(vars(item), self.exact)
            # In comparisons a generic symptom can crowd out a named device.
            # Reward literal matches without requiring both devices on one record.
            if len(self.devices) > 1 and item.memory_type == "failure":
                devices = self.devices & fault_identifiers(f"{item.title}\n{item.document}")
                parts["device_matches"] = sorted(devices)
                if devices:
                    multiplier *= 1.5
            if self.units and item.memory_type == "semantic":
                text = f"{item.title}\n{item.document}"
                matched = self.units & physical_units(text)
                parts["unit_matches"] = sorted(matched)
                parts["historical_note"] = historical_note(text)
                if parts["historical_note"]:
                    multiplier *= 0.5
                if matched:
                    multiplier *= 1.4
            parts["exact_entity"] = multiplier
            if note:
                parts["exact_entity_note"] = note
            score = multiplier * sum(weight * parts[key] for key, weight in weights.items())
            if recovery_boost != 1.0 and str(item.metadata.get("recovery_hint") or "").strip():
                score *= recovery_boost
            if score > 0:
                scored.append((score, parts, item))
        # Break capped lexical ties without letting microsecond recency jitter dominate.
        scored.sort(key=lambda hit: (round(hit[0], 6), hit[1]["lexical_raw"]), reverse=True)
        return scored


class MemoryRetriever:
    """Hybrid retrieval over :class:`MemoryRepository` with optional vector search."""

    def __init__(
        self,
        repository: MemoryRepository,
        *,
        vector_store: Any | None = None,
        embedder: Any | None = None,
        fusion_weights: dict[str, float] | None = None,
        recency_half_life_days: float = 30.0,
    ):
        self._repo = repository
        self._vector_store = vector_store
        self._embedder = embedder
        self._weights = dict(fusion_weights or DEFAULT_FUSION_WEIGHTS)
        self._recency_half_life_s = recency_half_life_days * 86400.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(self, query: MemoryQuery) -> list[RetrievalResult]:
        """Run the full retrieval pipeline and return ranked, explained results."""
        return self._results(query)

    def _results(self, query: MemoryQuery, target: str | None = None) -> list[RetrievalResult]:
        request = query.snapshot()
        if request is None or request.limit <= 0:
            return []
        query = request
        snapshot = self._repo.candidate_snapshot(query)
        candidates = snapshot.items
        if not candidates:
            return []
        terms = QueryTerms(query.text)
        scored = terms.rank(
            candidates, query, vectors=self._vector_scores(candidates, query.text),
            weights=self._weights, half_life_s=self._recency_half_life_s,
        )
        selected = scored[:query.limit]
        if not selected:
            return []
        ids = [item.memory_id for _, _, item in selected]
        current = snapshot.unchanged(self._repo.candidate_records(query, ids=ids))
        results: list[RetrievalResult] = []
        tokens = sorted(terms.tokens)[:20]
        filters = query.filters()
        eligible = (row for row in selected if row[2].memory_id in current and query.accepts(row[2]))
        for rank, (fusion, parts, item) in enumerate(eligible, start=1):
            if target is not None and item.memory_id != target:
                continue
            score_type = self._score_type(parts)
            results.append(
                RetrievalResult(
                    memory_id=item.memory_id,
                    memory=item,
                    vector_score=parts.get("vector"),
                    lexical_score=parts.get("lexical"),
                    metadata_score=parts.get("metadata"),
                    temporal_score=parts.get("recency"),
                    evidence_score=parts.get("evidence"),
                    fusion_score=fusion,
                    rank=rank,
                    score_type=score_type,
                    explanation=self._explain(item, terms, tokens, filters, parts, fusion, rank),
                )
            )
        return results

    def explain(self, memory_id: str, query: MemoryQuery) -> dict[str, Any]:
        """Explain why *memory_id* ranks where it does for *query*."""
        results = self._results(replace(query, limit=500), memory_id)
        if results:
            return results[0].to_dict()
        return {"memory_id": memory_id, "found": False, "reason": "not in result set"}

    # ------------------------------------------------------------------
    # Pipeline stages
    # ------------------------------------------------------------------

    def _vector_scores(
        self, candidates: list[MemoryItem], query_text: str
    ) -> dict[str, float] | None:
        if self._vector_store is None or self._embedder is None or not query_text.strip():
            return None
        try:
            embedding = self._embedder.encode(query_text)
            hits = self._vector_store.search(
                "memory_items", embedding, limit=max(50, len(candidates))
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Vector search failed; falling back to lexical only: %s", exc)
            return None
        candidate_ids = {item.memory_id for item in candidates}
        scores: dict[str, float] = {}
        for hit in hits:
            record_id = hit.get("record_id") or hit.get("id")
            if record_id in candidate_ids:
                scores[record_id] = float(hit.get("score", 0.0))
        return scores

    def _score_type(self, parts: dict[str, float]) -> str:
        used = [name for name in ("vector", "lexical") if parts.get(name, 0.0) > 0.0]
        return "+".join(used) if used else "metadata"

    def _explain(
        self,
        item: MemoryItem,
        terms: QueryTerms,
        tokens: list[str],
        filters: dict[str, Any],
        parts: dict[str, Any],
        fusion: float,
        rank: int,
    ) -> dict[str, Any]:
        return {
            "fusion_weights": dict(self._weights),
            "score_parts": parts,
            "fusion_score": fusion,
            "rank": rank,
            "query_tokens": tokens.copy(),
            "exact_terms": {key: values.copy() for key, values in terms.exact.items()},
            "matched_filters": filters.copy(),
            "evidence_count": len(item.evidence_refs),
            "age_days": (
                None if item.event_time is None else round((time.time() - item.event_time) / 86400.0, 1)
            ),
            "safety_notice": "safety" in item.tags or bool(item.metadata.get("safety")),
        }


# ---------------------------------------------------------------------------
# Safety retrieval policy (§6.8)
# ---------------------------------------------------------------------------

# Priority tiers for knowledge entering KNOW/HOW decision paths.
TIER_HARD_SAFETY = 0  # S4/S3 hard safety rules
TIER_BODY_LIMIT = 1  # deterministic body limits
TIER_HOW_VERIFIED = 2  # verified HOW rules
TIER_KNOW_CURATED = 3  # curated KNOW patterns
TIER_MEMORY = 4  # similar memory experience
TIER_LLM = 5  # LLM suggestions


def exact_entity_multiplier(row: dict[str, Any], exact: dict[str, list[str]]) -> tuple[float, str]:
    """Identical joint, failure and hand weighting for serving and shadow evaluation."""
    mult = 1.0
    notes: list[str] = []
    if row.get("memory_type") == "failure":
        for key, field_name, label, boost, demote in (
            ("joints", "joint_name", "joint", 1.5, 0.25),
            ("failure_types", "failure_type", "failure_type", 1.4, 0.4),
        ):
            requested = exact.get(key) or []
            actual = row.get(field_name)
            if len(requested) == 1 and actual is not None:
                if actual == requested[0]:
                    mult *= boost
                    notes.append(f"{label}={actual} boost")
                else:
                    mult *= demote
                    detail = f" (item has {actual})" if label == "joint" else ""
                    notes.append(f"{label}!={requested[0]} demote{detail}")
    hands = exact.get("hands") or []
    body = row.get("body_id")
    if len(hands) == 1:
        if body == f"rh56_{hands[0]}_01":
            mult *= 1.3
            notes.append(f"hand={hands[0]} boost")
        elif body in ("rh56_left_01", "rh56_right_01"):
            mult *= 0.3
            notes.append(f"hand!={hands[0]} demote (item body {body})")
    return mult, "; ".join(notes)


@dataclass
class PolicyDecision:
    """Result of passing one retrieval result through the safety policy."""

    allowed: bool
    tier: int
    reason: str


class SafetyRetrievalPolicy:
    """Gate retrieval results before they reach KNOW/HOW (§6.8).

    Chain: Hard Safety Rule → Validity → Evidence → Applicability → Memory.

    Memory never overrides hard safety rules: results only enter the
    ``TIER_MEMORY`` tier; the caller (HOW/KNOW) is responsible for ordering
    them below verified rules and body limits.
    """

    def __init__(self, *, min_evidence: int = 1):
        self._min_evidence = min_evidence

    def evaluate(self, result: RetrievalResult, query: MemoryQuery) -> PolicyDecision:
        return self.evaluate_item(result.memory, query)

    def has_evidence(self, item: MemoryItem) -> bool:
        return isinstance(item.evidence_refs, list) and len({
            ref for ref in item.evidence_refs if isinstance(ref, str) and ref.strip()
        }) >= self._min_evidence

    def evaluate_item(self, item: MemoryItem, query: MemoryQuery) -> PolicyDecision:
        # Validity: expired/quarantined/superseded memories never pass.
        if item.status != "active":
            return PolicyDecision(False, TIER_MEMORY, f"status={item.status}")
        if item.expires_at is not None and not float(item.expires_at) > time.time():
            return PolicyDecision(False, TIER_MEMORY, "expired")
        # Declared old guidance remains retrievable for historical inspection.
        if item.memory_type in {"semantic", "failure", "intervention"} and historical_note(
            f"{item.title}\n{item.document}"
        ):
            return PolicyDecision(False, TIER_MEMORY, "historical guidance")
        # Evidence: HOW-impacting types need evidence.
        if (
            item.memory_type in {"intervention", "failure"}
            and not self.has_evidence(item)
        ):
            return PolicyDecision(False, TIER_MEMORY, "insufficient evidence")
        # Applicability: body-specific memory must match the caller's body.
        if query.body_id and item.body_id and item.body_id != query.body_id:
            return PolicyDecision(False, TIER_MEMORY, f"body mismatch: {item.body_id}")
        return PolicyDecision(True, TIER_MEMORY, "eligible memory candidate")

    def filter(self, results: list[RetrievalResult], query: MemoryQuery) -> list[RetrievalResult]:
        """Drop results that fail the policy; never re-orders hard rules."""
        return [r for r in results if self.evaluate(r, query).allowed]
