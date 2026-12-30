"""Explicit, read-only replay of pinned exports predating ledger source IDs.

These rows cannot be used as SeekDB facts. The caller supplies an independently
pinned byte digest, the operator scope and optionally a recorded body snapshot.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from time import monotonic
from typing import Any

from rosclaw.contracts.common import canonical_json, fact_time_key
from rosclaw.contracts.physical_memory import PhysicalMemoryQuery
from rosclaw.daemon.receipt_feed import project_legacy_identity, project_receipt
from rosclaw.memory.seekdb_client import validate_receipt_payload
from rosclaw.utils.files import parse_json_object

from .facade import build_retrieval_facade
from .physical import _Read, _recording_match, project_current_body, run_physical_reads

_COMMON = {"scope_id", "id", "body_id", "recorded_at", "evidence_domain", "content_hash"}
_RECEIPT = _COMMON | {"receipt", "source_sequence", "action_id"}
_RECORDING = _COMMON | {"practice_id", "episode_id", "robot_id", "asset"}
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,159}")


def _digest(value: dict) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _validate(row: dict, fields: set[str]) -> None:
    if row.keys() != fields or not _TOKEN.fullmatch(row["id"]):
        raise ValueError("invalid archive envelope")
    fact_time_key(row["recorded_at"])
    if _digest({k: v for k, v in row.items() if k != "content_hash"}) != row["content_hash"]:
        raise ValueError("invalid archived content digest")


def _receipt(row: dict) -> dict:
    _validate(row, _RECEIPT)
    payload = row["receipt"]
    if (
        row["evidence_domain"] not in ("FIXTURE", "SHADOW", "SIMULATION")
        or not isinstance(payload, dict)
        or "final_state" not in payload
    ):
        raise ValueError("unsupported archived receipt")
    validate_receipt_payload(row, payload)
    value = (
        project_receipt(payload, row["action_id"])
        if "schema_version" in payload
        else project_legacy_identity(payload)
    )
    return {
        "status": "FOUND",
        "scope_id": row["scope_id"],
        "body_id": row["body_id"],
        "evidence_domain": row["evidence_domain"],
        "recorded_at": row["recorded_at"],
        "value": value,
        "evidence": {
            "scope_id": row["scope_id"],
            "evidence_id": row["id"],
            "domain": row["evidence_domain"],
            "digest_sha256": row["content_hash"],
            "revision": str(row["source_sequence"]),
        },
    }


def _validate_recording(row: dict) -> None:
    _validate(row, _RECORDING)
    asset = row["asset"]
    if (
        row["evidence_domain"] != "UNKNOWN"
        or not all(_TOKEN.fullmatch(row[k]) for k in ("practice_id", "episode_id", "robot_id"))
        or row["id"] != _digest({k: row[k] for k in ("scope_id", "practice_id", "episode_id")})
        or not isinstance(asset, dict)
        or asset.keys() != {"path", "media_type", "size_bytes", "sha256"}
        or asset["media_type"] != "application/mcap"
        or asset["path"] != f"sessions/{row['practice_id']}/raw/events.mcap"
        or type(asset["size_bytes"]) is not int
        or asset["size_bytes"] <= 0
        or not re.fullmatch("[0-9a-f]{64}", asset["sha256"])
    ):
        raise ValueError("invalid archived recording")


class PhysicalArchive:
    """Exact lookup only. No model, SQL, device, daemon, or process state is consulted."""

    def __init__(self, raw: bytes, *, expected_sha256: str):
        if type(raw) is not bytes or len(raw) > 2 * 1024 * 1024:
            raise ValueError("expected at most 2 MiB of archive bytes")
        self._sha256 = hashlib.sha256(raw).hexdigest()
        if self._sha256 != expected_sha256:
            raise ValueError("archive digest mismatch")
        try:
            self._rows = parse_json_object(raw)
        except RecursionError as exc:
            raise ValueError("archive exceeds JSON nesting limit") from exc
        if not all(isinstance(r, dict) for r in self._rows.values()):
            raise ValueError("expected named archive rows")

    def retrieve(
        self,
        query: PhysicalMemoryQuery,
        *,
        trusted_scope_id: str,
        recordings_root: Path | None = None,
        snapshot: dict[str, Any] | None = None,
        entries: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Optionally limit the offered evidence to an explicit archived batch of named entries."""
        if (
            not re.fullmatch(r"\S{1,160}", trusted_scope_id)
            or query.purpose == "PLAN"
            or query.include_powercontext
            or query.episode_search
            or query.recent_recordings
            or query.practice_id
            or bool(query.recording_id) == bool(query.action_id)
            or (query.recording_id and not query.recording_window)
            or (query.recording_search and query.recording_search.similar_to)
        ):
            raise ValueError("archive requires a scoped exact action or one recording window")
        deadline = monotonic() + query.timeout_ms / 1000
        if entries is not None and (type(entries) is not tuple or len(entries) > 4096):
            raise ValueError("expected a bounded tuple of archive entry names")
        if entries is not None and not all(isinstance(k, str) and k in self._rows for k in entries):
            raise ValueError("unknown archive entry")
        batch = (
            tuple(self._rows[name] for name in entries)
            if entries is not None
            else self._rows.values()
        )
        expert = (
            "task-episodic"
            if query.action_id
            else (query.recording_search.modality if query.recording_search else "recording")
        )

        def read() -> dict:
            field = "action_id" if query.action_id else "id"
            rows = [r for r in batch if r.get(field) == (query.action_id or query.recording_id)]
            if not rows:
                return {"status": "FACT_NOT_FOUND"}
            if any(
                r.get("scope_id") != trusted_scope_id
                or r.get("body_id") != query.body_id
                or r.get("evidence_domain") not in query.allowed_domains
                for r in rows
            ):
                return {"status": "FACT_SCOPE_MISMATCH"}
            if len(rows) != 1:
                return {"status": "FACT_AMBIGUOUS"}
            row = rows[0]
            if query.action_id and any(
                r is not row
                and r.get("scope_id") == trusted_scope_id
                and (
                    r.get("id") == row.get("id")
                    or (
                        "source_sequence" in r
                        and r["source_sequence"] == row.get("source_sequence")
                    )
                )
                for r in batch
            ):
                return {"status": "FACT_IDENTITY_CONFLICT"}
            if query.expected_fact_sha256 and query.expected_fact_sha256 != row.get("content_hash"):
                return {"status": "FACT_DIGEST_MISMATCH"}
            try:
                if query.action_id:
                    result = _receipt(row)
                else:
                    from rosclaw.sandbox.replay_analysis import RecordingBudget

                    _validate_recording(row)
                    result = _recording_match(
                        row, query, recordings_root, RecordingBudget(deadline=deadline), None
                    )
            except (KeyError, TypeError, ValueError):
                return {"status": "FACT_INTEGRITY_ERROR"}
            if result["status"] == "FOUND":
                result["evidence"]["ref"] = f"archive:{self._sha256}:{row['id']}"
            return result

        reads = [_Read(expert, read)]
        if query.compare_current_body:
            body = {
                k: v
                for k, v in (snapshot or {}).items()
                if k
                in (
                    "scope_id",
                    "body_id",
                    "body_snapshot_hash",
                    "evidence_domain",
                    "observation_state",
                )
            }
            reads.append(
                _Read(
                    "body",
                    lambda: project_current_body(
                        {**body, "observation_comparable": False},
                        body_id=query.body_id,
                        trusted_scope_id=trusted_scope_id,
                        allowed_domains=query.allowed_domains,
                    ),
                )
            )
        return run_physical_reads(
            build_retrieval_facade(),
            query,
            trusted_scope_id,
            reads,
            deadline,
            archive_sha256=self._sha256,
        )
