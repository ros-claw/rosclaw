"""Project verified artifact bytes into the current run's outputs view."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from rosclaw.task_kernel.artifact_payload import OWNED_SNAPSHOT, publish_copy, read_artifact_payload
from rosclaw.task_kernel.run_store import ensure_run, zone_of

if TYPE_CHECKING:
    from rosclaw.task_kernel.service import TaskKernel

_LOG = logging.getLogger("rosclaw.projection")


def project_deliverables(kernel: TaskKernel, task_id: str) -> str:
    """把任务登记产物投影到运行 outputs/ 区。返回 OK/DEGRADED。

    0902 复核 H1：只投影**当前 revision**——旧 revision 产物进新
    revision 的 outputs/ 就是 0902 事故的交付面（验收层 fail-closed
    但交付视图 fail-open）。"""
    task = kernel.get_task(task_id)
    if task is None:
        return "DEGRADED"
    revision = int(task["active_revision"])
    try:
        run = ensure_run(kernel._home, task_id, revision)
        outputs = Path(str(run["zones"]["outputs"]))
        if not outputs.is_dir():
            raise OSError(f"outputs 区不是目录：{outputs}")
        degraded = False
        rows = kernel._conn.execute(
            "SELECT artifact_id, path, sha256, size_bytes, metadata_json FROM artifacts "
            "WHERE task_id = ? AND revision = ?",
            (task_id, revision),
        ).fetchall()
        for row in rows:
            src = Path(str(row["path"]))
            try:
                metadata = json.loads(row["metadata_json"])
                owned = metadata.get("payload_storage") == OWNED_SNAPSHOT
                zone = metadata.get("zone") if owned else zone_of(kernel._home, task_id, revision, src)
                if zone == "evidence" or (zone == "outputs" and not owned):
                    continue
                digest, size = str(row["sha256"]), int(row["size_bytes"])
                content = read_artifact_payload(src, digest, size)
                for target in (outputs / src.name, outputs / f"{row['artifact_id']}_{src.name}"):
                    if _matches_view(target, src, digest, size):
                        break
                    if target.exists() or target.is_symlink():
                        continue
                    try:
                        publish_copy(target, content)
                        break
                    except FileExistsError:
                        if _matches_view(target, src, digest, size):
                            break
                else:
                    raise ValueError("ARTIFACT_PROJECTION_CONFLICT")
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                degraded = True
                _LOG.warning("projection failed for %s: %s", src, exc)
        return "DEGRADED" if degraded else "OK"
    except OSError as exc:
        _LOG.warning("projection degraded for %s: %s", task_id, exc)
        return "DEGRADED"


def _matches_view(target: Path, source: Path, digest: str, size: int) -> bool:
    try:
        read_artifact_payload(target, digest, size)
        return not target.samefile(source)
    except (OSError, ValueError):
        return False


__all__ = ["project_deliverables"]
