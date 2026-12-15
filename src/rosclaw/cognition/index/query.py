"""Search the current product files without a mutable index."""

import json
from pathlib import Path

from rosclaw.cognition.index.builder import _zoo_root, product_entities, robot_entities


def health(product_root: Path) -> dict:
    try:
        count = sum(1 for _ in product_entities(product_root))
    except OSError as exc:
        return {"ok": False, "stale": False, "entity_count": 0, "note": str(exc)}
    return {
        "ok": True, "stale": False, "entity_count": count, "index_version": "live",
        "product_root": str(product_root),
    }


def search(product_root: Path, text: str, *, limit: int = 10) -> list[dict]:
    terms = text.casefold().split()
    if limit <= 0 or not terms:
        return []
    hits = []
    for row in product_entities(product_root):
        document = " ".join(row[k] for k in ("name", "canonical_id", "payload_json")).casefold()
        if all(term in document for term in terms):
            hits.append(row)
            if len(hits) == limit:
                break
    return hits


def _robot_id_candidates(robot_id: str) -> list[str]:
    """查询规范化（0903 体验实证：模型按 header 里的 body_id
    "sim/ur5e" 查 robot_chain，索引 canonical_id 是 zoo 目录名
    "ur5e"——miss 报 UNKNOWN_ROBOT）。body_id/资源 id/别名族全试。"""
    q = str(robot_id).strip()
    candidates = [q]
    for sep in ("sim/", "robot:", "real/"):
        if q.startswith(sep):
            candidates.append(q[len(sep):])
    if q.startswith("sim_"):
        candidates.append(q[4:])
    candidates.append(q.replace("-", "_"))
    # 去重保序。
    seen: list[str] = []
    for c in candidates:
        if c and c not in seen:
            seen.append(c)
    return seen


def robot_chain(product_root: Path, robot_id: str) -> dict | None:
    """Resolve only enumerated robots. Never join a caller-supplied path."""
    zoo = _zoo_root(product_root)
    if zoo is None:
        return None
    available = {p.name: p for p in zoo.iterdir() if p.is_dir()}
    for candidate in _robot_id_candidates(robot_id):
        if candidate not in available:
            continue
        robot = next(robot_entities(available[candidate]), None)
        if robot:
            return {
                "robot_id": robot_id, "canonical": True, "source": robot["source"],
                "digest": robot["digest"], "quality": robot["quality"],
                **json.loads(robot["payload_json"])["assets"],
            }
    return None
