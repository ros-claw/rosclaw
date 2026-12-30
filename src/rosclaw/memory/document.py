"""Multilingual memory document builder + exact-entity extraction (数据库优化v3 §6).

A MemoryItem's raw fields are NEVER mutated; the builder derives a
``MemoryDocument`` with parallel ZH / EN / CANONICAL sections plus alias
expansion from ``resources/robotics_lexicon.yaml``.  The combined text
feeds BM25 and the embedder; the alias list feeds lexical scoring; the
``exact_terms`` feed hard metadata constraints (§6.3 — an embedding must
never be allowed to treat ``middle`` and ``thumb_rot`` as synonyms).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

_LEXICON_PATH = Path(__file__).parent / "resources" / "robotics_lexicon.yaml"


@dataclass(frozen=True)
class MemoryDocument:
    zh: str
    en: str
    canonical: str
    combined: str
    aliases: list[str] = field(default_factory=list)
    exact_terms: list[str] = field(default_factory=list)


@lru_cache(maxsize=1)
def _lexicon() -> dict[str, Any]:
    with _LEXICON_PATH.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def lexicon_terms() -> dict[str, dict[str, list[str]]]:
    return _lexicon().get("terms", {})


def exact_term_config() -> dict[str, Any]:
    return _lexicon().get("exact_terms", {})


def aliases_for(canonical: str) -> list[str]:
    """All zh+en aliases for a canonical term (including the term itself)."""
    entry = lexicon_terms().get(canonical)
    if not entry:
        return [canonical] if canonical else []
    out = [canonical]
    out.extend(entry.get("zh") or [])
    out.extend(entry.get("en") or [])
    return out


@lru_cache(maxsize=1)
def _fault_pattern() -> re.Pattern[str]:
    names = [*exact_term_config()["error_codes"], *exact_term_config()["devices"]]
    # ASCII boundaries allow adjoining Chinese text but exclude identifiers such as NOT_EIO.
    literals = "|".join(re.escape(name) for name in names)
    # Unlisted model numbers are still binding. Keep a revision suffix
    # attached, so neither D455 nor a loose errno can stand for D455-2.
    model = r"[a-z]+-?[0-9][a-z0-9]*(?:-[a-z0-9]+)*"
    return re.compile(rf"(?<![\w.])(?:{model}|{literals}|-\d{{1,4}})(?!\w|\.\d)", re.ASCII | re.I)


# Keep the sign and exact magnitude. Unit case matters (mA vs MA). Horizontal
# whitespace is allowed, but a unit on a different line belongs to another field.
_UNIT = (
    r"((?:mm|cm|m|rad|°)/s(?:²|\^2|2)?|°C|℃|°F|℉|°|mA|µA|μA|A|mV|V|ms|s|mm|cm|m|"
    r"dB|Hz|N|Pa|kPa|%|摄氏度|毫安|毫伏|毫秒)(?![\w/²³^])"
)
_MEASUREMENT = re.compile(
    r"(?<![\w.+−-])([+−-]?[0-9]+(?:\.[0-9]+)?)[ \t\u00a0\u202f]*" + _UNIT, re.ASCII
)
_UNIT_ALIAS = {
    "℃": "°C",
    "℉": "°F",
    "摄氏度": "°C",
    "毫安": "mA",
    "毫伏": "mV",
    "毫秒": "ms",
    "μA": "µA",
}
# Only unambiguous electrical and temperature symbols for ranking. Bare
# common words or letters in prose should not change ordinary text search.
_PHYSICAL_UNIT = re.compile(
    r"(?<![a-zA-Z_])(°C|℃|°F|℉|mA|µA|μA|mV|V|摄氏度|毫安|毫伏)(?![\w/])", re.ASCII
)
_HAND_INSTANCE = re.compile(r"(?<![a-z0-9_])rh56_(?:left|right)_[0-9]+(?![a-z0-9_])")
_HISTORICAL_NOTE = re.compile(
    r"(?:^|[（(。.;；:：])[ \t]*(?:旧文档|旧版本|已废弃|已弃用|已被[^。！？\n]{0,20}取代|superseded by\b|deprecated\b)",
    re.IGNORECASE | re.MULTILINE,
)


# These terms deny an observation. Preserve positive fault descriptions
# such as "joint not reached" and "no frames". Do not rewrite the source.
_DENIAL = re.compile(
    r"(?<![a-z0-9_])(?:ruled out|false alarm|false positive|excluded|absent|denied|no(?! frames?\b)|not(?! reached\b))"
    r"(?![a-z0-9_])|误报|并非|不是|未出现|未发生|未发现|未检测到|未复现|没有|已排除",
    re.IGNORECASE,
)


def denies_observation(text: str) -> bool:
    """Conservatively withhold intervention when a report denies a symptom."""
    return bool(_DENIAL.search(text))


def physical_units(text: str) -> set[str]:
    return {_UNIT_ALIAS.get(unit, unit) for unit in _PHYSICAL_UNIT.findall(text)}


def historical_note(text: str) -> bool:
    """A lexical ranking hint, never a substitute for repository lifecycle state."""
    return bool(_HISTORICAL_NOTE.search(text))


def physical_measurements(text: str) -> set[tuple[str, str]]:
    """Exact values for strict lookup only. Never infer a unit or convert magnitudes."""
    return {
        (number.replace("−", "-").removeprefix("+"), _UNIT_ALIAS.get(unit, unit))
        for number, unit in _MEASUREMENT.findall(text)
    }


def negative_measurements(text: str) -> set[tuple[str, str]]:
    return {pair for pair in physical_measurements(text) if pair[0].startswith("-")}


def fault_identifiers(text: str) -> set[str]:
    """Literal device names and codes only. A model alias cannot prove device identity."""
    if "-" in text:
        text = _MEASUREMENT.sub(" ", text)
    return {match.upper() for match in _fault_pattern().findall(text)}


def device_identifiers(identifiers: set[str]) -> set[str]:
    """Keep full model revisions. Negative errno values and public codes are not devices."""
    codes = exact_term_config()["error_codes"]
    return {name for name in identifiers if not name.startswith("-") and name not in codes}


@lru_cache(maxsize=1)
def _entity_patterns() -> dict[str, tuple[re.Pattern[str], dict[str, set[str]]]]:
    """Match the longest alias at each position. Preserve ambiguous aliases."""
    patterns = {}
    for dim in ("joints", "gestures", "hands", "devices", "failure_types"):
        names: dict[str, set[str]] = {}
        for value in exact_term_config()[dim]:
            for alias in aliases_for(value):
                # Bare left/right are ambiguous in English.
                if dim == "hands" and alias == value:
                    continue
                names.setdefault(alias.lower(), set()).add(value)
        alternatives = []
        for alias in sorted(names, key=len, reverse=True):
            term = re.escape(alias)
            if alias.isascii():
                # Treat Han characters as boundaries in mixed-language
                # reports, while retaining identifier boundaries elsewhere.
                term = rf"(?:(?<!\w)|(?<=[一-鿿])){term}(?:(?!\w)|(?=[一-鿿]))"
            alternatives.append(term)
        if dim == "hands":
            # A direction alone is ambiguous. Accept "left index", "right-thumb"
            # and similar phrases only before a complete joint alias.
            joint_pattern = patterns["joints"][0].pattern
            for side in exact_term_config()["hands"]:
                names[side] = {side}
                alternatives.append(
                    rf"(?<![a-z0-9_]){re.escape(side)}(?=(?:[ \t]+|-)(?:{joint_pattern}))"
                )
        patterns[dim] = (re.compile("|".join(alternatives)), names)
    return patterns


# Only recognize a position complaint attached to a joint. A bare "不到"
# can describe time and a free-standing error can refer to another sensor.
_UNCONFIRMED = re.compile(
    r"如果|假如|假设|要是|排除|未观察到|未见|否认|并未|未曾|并没有|未出现|并非|"
    r"\b(?:if|assume|assuming|suppose|hypothetical|exclude|without|never)\b",
    re.IGNORECASE,
)
_JOINT_COMPLAINT = re.compile(
    r"[ \t]*(?:(?:关节|指)[ \t]*)?"
    r"(?:(?:又|再次|反复|老是|总是)(?:够?不到了|到不了位|没到目标位置)"
    r"|差一点到位|没到位|误差(?:持续增大|越来越大|增大))"
    r"(?=[。！!.]*\s*$|[ \t]+[0-9]+(?:\.[0-9]+)?(?:度|°C|℃)\s*$)"
)


def unconfirmed_observation(text: str) -> bool:
    return bool(_UNCONFIRMED.search(text)) or denies_observation(text)


def joint_tracking_complaint(text: str) -> bool:
    """Use the alias boundaries of exact extraction without declaring a fault."""
    if unconfirmed_observation(text):
        return False
    joints, _ = _entity_patterns()["joints"]
    lowered = text.lower()
    return any(_JOINT_COMPLAINT.match(lowered, hit.end()) for hit in joints.finditer(lowered))


def extract_exact_terms(text: str) -> dict[str, list[str]]:
    """Return the canonical constraints in lexicon order.

    A rotation alias consumes its nested thumb token. A second, separately
    named thumb is an independent constraint and must survive as well.
    """
    if not text:
        return {}
    cfg = exact_term_config()
    found: dict[str, list[str]] = {}
    lowered = text.lower()
    for dim, (pattern, names) in _entity_patterns().items():
        hits = {name for match in pattern.finditer(lowered) for name in names[match[0]]}
        if hits:
            found[dim] = [name for name in cfg[dim] if name in hits]
    # A canonical instance is one identifier, never just a hand direction.
    if bodies := _HAND_INSTANCE.findall(lowered):
        found["bodies"] = sorted(set(bodies))
    identifiers = fault_identifiers(text)
    codes = [code for code in cfg["error_codes"] if code in identifiers]
    codes.extend(sorted(code for code in identifiers if code.startswith("-")))
    if codes:
        found["error_codes"] = codes
    return found


class MultilingualMemoryDocumentBuilder:
    """Builds ZH/EN/CANONICAL/ALIASES documents from structured fields."""

    def build(
        self,
        *,
        zh: str,
        en: str,
        canonical: str,
        extra_aliases: list[str] | None = None,
        exact_terms: list[str] | None = None,
    ) -> MemoryDocument:
        alias_set: list[str] = []
        for term in extra_aliases or []:
            for alias in aliases_for(term):
                if alias not in alias_set:
                    alias_set.append(alias)
        exact = exact_terms or []
        sections = []
        if zh.strip():
            sections.append(f"[ZH]\n{zh.strip()}")
        if en.strip():
            sections.append(f"[EN]\n{en.strip()}")
        if canonical.strip():
            sections.append(f"[CANONICAL]\n{canonical.strip()}")
        if alias_set:
            sections.append("[ALIASES]\n" + " ".join(alias_set))
        combined = "\n\n".join(sections)
        return MemoryDocument(
            zh=zh.strip(),
            en=en.strip(),
            canonical=canonical.strip(),
            combined=combined,
            aliases=alias_set,
            exact_terms=exact,
        )

    def build_failure(
        self,
        *,
        hand: str,
        joint: str | None,
        gesture: str | None,
        failure_type: str,
        round_index: int | None = None,
        temperature_c: float | None = None,
        robot: str = "RH56",
    ) -> MemoryDocument:
        """Canonical bilingual document for a joint_not_reached-style failure."""
        hand_zh = {"left": "左手", "right": "右手"}.get(hand, "未知手别")
        joint_zh = _zh_alias(joint) if joint else None
        gesture_canonical = _canonical_gesture(gesture)
        gesture_zh = _zh_alias(gesture_canonical) if gesture_canonical else None
        joint_en = joint or "unknown joint"
        gesture_en = gesture_canonical or "unknown gesture"

        zh = f"{robot} {hand_zh}执行{gesture_zh or '手势'}时，{joint_zh or '有关关节'}未到达目标位置。"
        if round_index is not None:
            zh += f"失败发生在第 {round_index} 回合。"
        if temperature_c is not None:
            zh += f"当时温度 {temperature_c:.0f}°C。"

        if joint:
            en = (
                f"{robot} {hand} hand failed to reach the target position on "
                f"{joint_en} while executing {gesture_en}."
            )
        else:
            # Honest non-attribution: the session never recorded which
            # joint failed — do not invent one, do not print "unknown
            # joint" as if it were a joint name.
            en = (
                f"{robot} {hand} hand failed to reach the target position "
                f"while executing {gesture_en} (failing joint not recorded)."
            )
        if round_index is not None:
            en += f" Failure occurred at round {round_index}."
        if temperature_c is not None:
            en += f" Temperature was {temperature_c:.0f}°C."

        canonical_parts = [
            f"robot={robot}",
            f"hand={hand}",
            f"joint={joint or 'unattributed'}",
            f"gesture={gesture_en}",
            f"failure={failure_type}",
        ]
        if round_index is not None:
            canonical_parts.append(f"round={round_index}")
        if temperature_c is not None:
            canonical_parts.append(f"temperature_c={temperature_c:.0f}")

        alias_terms = [failure_type]
        if joint:
            alias_terms.append(joint)
        if gesture_canonical:
            alias_terms.append(gesture_canonical)
        exact = [v for v in (joint, gesture_canonical, failure_type) if v]
        if hand in ("left", "right"):
            exact.append(hand)
        return self.build(
            zh=zh,
            en=en,
            canonical=" ".join(canonical_parts),
            extra_aliases=alias_terms,
            exact_terms=exact,
        )


def _zh_alias(canonical: str | None) -> str | None:
    if not canonical:
        return None
    entry = lexicon_terms().get(canonical)
    if entry and entry.get("zh"):
        return entry["zh"][0]
    return canonical


def _canonical_gesture(gesture: str | None) -> str | None:
    if not gesture:
        return None
    for prefix in ("left_", "right_"):
        if gesture.startswith(prefix):
            return gesture.removeprefix(prefix)
    return gesture
