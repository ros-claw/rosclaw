"""Lossless delivery for large public ROS Expert observations, never task truth."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

from rosclaw.task_kernel.artifact_payload import publish_copy, read_artifact_payload, sync_directory
from rosclaw.task_kernel.run_store import run_dir

if TYPE_CHECKING:
    from rosclaw.agentd.service import AgentService
    from rosclaw.contracts.pi.tool_request import PiToolRequestV1

MAX_OBSERVATION_BYTES = 64 * 1024**2
_PUBLIC_OBSERVATIONS = frozenset(
    {
        "ros_inspect_system",
        "ros_diagnose_system",
        "ros_resolve_task",
        "ros_verify_mission",
    }
)


def project_observation(
    service: AgentService | None,
    request: PiToolRequestV1,
    projection: dict[str, Any],
) -> dict[str, Any]:
    """Store the complete projection in the existing owning task's evidence zone.

    Unsupported or unowned output retains the caller's explicit size rejection.
    No tail fields, original references or UNKNOWN facts are dropped. The small
    pointer requires reading the complete artifact; it asserts no task success.
    """
    if service is None or projection.get("capability_id") not in _PUBLIC_OBSERVATIONS:
        return projection
    kernel = service._task_kernel
    owner = kernel.active_task_for(request.mission_id, request.pi_session_id)
    if owner is None:
        return projection
    task = kernel.get_task(str(owner["task_id"]))
    if task is None:
        return projection
    content = json.dumps(projection, ensure_ascii=False, allow_nan=False, indent=2).encode()
    if len(content) > MAX_OBSERVATION_BYTES:
        raise ValueError("Public observation exceeds bounded artifact size")
    digest = hashlib.sha256(content).hexdigest()
    task_id = str(task["task_id"])
    revision = int(task["active_revision"])
    folder = run_dir(kernel._home.resolve(), task_id, revision) / "evidence"
    path = folder / f"ros-observation-{digest}.json"
    # Preserve the run-zone copy. The ledger registers the captured bytes and
    # exposes its separately owned snapshot to consumers.
    if path.exists() or path.is_symlink():
        read_artifact_payload(path, digest, len(content))
    else:
        try:
            publish_copy(path, content)
        except FileExistsError:
            read_artifact_payload(path, digest, len(content))
    sync_directory(folder)
    ref = kernel.register_artifact(
        task_id=task_id,
        path=str(path),
        media_type="application/json",
        producer="kernel:capability:" + projection["capability_id"],
        metadata={"scope": "public_ROS_observation", "task_success_asserted": False},
        captured_bytes=content,
        captured_sha256=digest,
    )
    if ref["sha256"] != digest or ref["size_bytes"] != len(content):
        raise ValueError("Registered observation differs from captured bytes")
    return {
        "status": projection["status"],
        "capability_id": projection["capability_id"],
        "value": {
            "result_delivery": "registered_lossless_artifact",
            "inline_value_available": False,
            "read_full_result_required": True,
            "task_success_asserted": False,
        },
        "artifact_refs": [
            {
                "artifact_id": ref["artifact_id"],
                "path": str(ref["path"]),
                "sha256": digest,
                "size_bytes": len(content),
                "media_type": "application/json",
                "open_command": "rosclaw artifact open " + ref["artifact_id"],
            }
        ],
    }
