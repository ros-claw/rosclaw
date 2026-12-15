"""Discover packaged assets directly from a read-only installation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path


def _sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _zoo_root(product_root: Path) -> Path | None:
    """e-URDF-Zoo 根：product_root/e-urdf-zoo（checkout）→ packaged
    eurdf_zoo_data（wheel 安装布局——R0-1 实证：安装布局下无回落
    会让 N4.1 资源证明误判"无权威 manifest"）。"""
    zoo = product_root / "e-urdf-zoo"
    if zoo.is_dir():
        return zoo
    from rosclaw.runtime.eurdf_loader import _default_zoo_path

    fallback = _default_zoo_path()
    return fallback if fallback.is_dir() else None


def _entity(
    *, kind: str, canonical_id: str, name: str,
    path: str = "", source: str = "", digest: str = "", quality: str = "",
    payload: dict | None = None,
) -> dict:
    return {
        "entity_id": f"{kind}:{canonical_id}", "kind": kind, "canonical_id": canonical_id,
        "name": name, "path": path, "source": source, "digest": digest, "quality": quality,
        "payload_json": json.dumps(payload or {}, ensure_ascii=False),
    }


def robot_entities(robot_dir: Path) -> Iterator[dict]:
    robot_id = robot_dir.name
    eurdf = robot_dir / "robot.eurdf.yaml"
    if not eurdf.is_file():
        return
    assets = {
        "eurdf_path": eurdf,
        "mjcf_path": robot_dir / "robot.mjcf.xml",
        "urdf_path": robot_dir / "robot.urdf",
        "safety_path": robot_dir / "safety.yaml",
        "capabilities_path": robot_dir / "capabilities.yaml",
        "benchmark_path": robot_dir / "benchmark.yaml",
        "semantic_path": robot_dir / "semantic.yaml",
    }
    assets = {k: v for k, v in assets.items() if v.is_file()}
    yield _entity(
        kind="robot", canonical_id=robot_id,
        name=f"robot {robot_id}", source="e-urdf-zoo",
        digest=_sha256(eurdf), quality="production",
        payload={
            "text": f"robot {robot_id} e-urdf canonical profile",
            "assets": {k: str(v) for k, v in assets.items()},
        },
    )
    for key, path in assets.items():
        yield _entity(
            kind="asset",
            canonical_id=f"{robot_id}:{key}",
            name=f"{robot_id} {key}", path=str(path),
            source="e-urdf-zoo", digest=_sha256(path),
            quality="production",
            payload={
                "text": f"{robot_id} {key} asset",
                "robot_id": robot_id, "asset_kind": key,
            },
        )


def product_entities(product_root: Path) -> Iterator[dict]:
    zoo = _zoo_root(product_root)
    if zoo is not None:
        for robot_dir in sorted(zoo.iterdir()):
            if robot_dir.is_dir():
                yield from robot_entities(robot_dir)

    # -- 内置 Skill -------------------------------------------------
    skills_dir = product_root / "plugins" / "rosclaw-harness" / "skills"
    if skills_dir.is_dir():
        for skill_dir in sorted(p for p in skills_dir.iterdir() if p.is_dir()):
            skill_file = skill_dir / "SKILL.md"
            if not skill_file.exists():
                continue
            text = skill_file.read_text(encoding="utf-8")
            yield _entity(
                kind="skill", canonical_id=skill_dir.name,
                name=f"skill {skill_dir.name}", path=str(skill_file),
                source="rosclaw-bundled", digest=_sha256(skill_file),
                quality="production",
                payload={"text": f"skill {skill_dir.name} {text[:2000]}"},
            )

    # -- 文档 -------------------------------------------------------
    for docs_dir_name in ("docs",):
        docs_dir = product_root / docs_dir_name
        if not docs_dir.is_dir():
            continue
        for md in sorted(docs_dir.rglob("*.md"))[:200]:
            text = md.read_text(encoding="utf-8", errors="replace")
            yield _entity(
                kind="doc",
                canonical_id=str(md.relative_to(product_root)),
                name=md.stem, path=str(md), source="product-docs",
                digest=_sha256(md), quality="production",
                payload={"text": f"{md.stem} {text[:2000]}"},
            )

    # -- 产品入口 ----------------------------------------------------
    yield _entity(
        kind="cli", canonical_id="rosclaw",
        name="rosclaw CLI", source="product",
        quality="production",
        payload={"text": "rosclaw mcp serve setup status doctor inspect memory practice"},
    )
