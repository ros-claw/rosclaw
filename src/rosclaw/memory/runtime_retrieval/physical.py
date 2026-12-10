"""Scoped, read-only routing for exact physical evidence."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from concurrent.futures import Future, wait
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore, Thread
from time import monotonic
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from rosclaw.kernel.contracts import EvidenceDomain
from rosclaw.practice.schemas import CaptureInteger
from rosclaw.storage.outbox import _canonical_sha256

if TYPE_CHECKING:
    from .facade import MemoryRetrievalFacade, ReceiptFactReader

logger = logging.getLogger(__name__)

Identifier = Annotated[str, StringConstraints(min_length=1, max_length=160, pattern=r"^\S+$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Domain = Literal["FIXTURE", "SIMULATION", "REPLAY", "SHADOW", "HARDWARE", "UNKNOWN"]
_READ_SLOTS = BoundedSemaphore(8)
_LIVE_FIELDS = {
    "body_id",
    "body_snapshot_hash",
    "evidence_domain",
    "observation_state",
    "age_ms",
    "source",
    "daemon_instance_id",
}


class RecordingWindow(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    start_ns: CaptureInteger
    end_ns: CaptureInteger
    stream_id: Identifier
    clock_id: Identifier
    clock_epoch: CaptureInteger
    frame_id: Identifier
    tf_revision: Identifier
    calibration_revision: Identifier

    @model_validator(mode="after")
    def check_window(self) -> RecordingWindow:
        if self.start_ns > self.end_ns:
            raise ValueError("recording window is inverted")
        return self


class PhysicalMemoryQuery(BaseModel):
    """Only exact selectors belong here. Scope is supplied by the trusted caller."""

    model_config = ConfigDict(strict=True, extra="forbid")

    body_id: Identifier
    allowed_domains: list[Domain] = Field(min_length=1, max_length=len(EvidenceDomain) + 1)
    purpose: Literal["DIAGNOSIS", "HISTORY", "PLAN"] = "DIAGNOSIS"
    action_id: Identifier | None = None
    compare_current_body: bool = False
    recording_id: Digest | None = None
    recording_window: RecordingWindow | None = None
    max_experts: int = Field(default=3, ge=1, le=3)
    top_k: int = Field(default=5, ge=1, le=100)
    max_bytes: int = Field(default=16000, ge=1024, le=262144)
    timeout_ms: int = Field(default=1500, ge=1, le=5000)

    @model_validator(mode="after")
    def check_selectors(self) -> PhysicalMemoryQuery:
        if len(set(self.allowed_domains)) != len(self.allowed_domains):
            raise ValueError("evidence domains must be unique")
        if self.action_id is not None and len(set(self.allowed_domains) - {"UNKNOWN"}) != 1:
            raise ValueError("an exact action requires one execution evidence domain")
        if self.action_id is None and self.recording_id is None and not self.compare_current_body:
            raise ValueError("at least one exact physical selector is required")
        if self.recording_window is not None and self.recording_id is None:
            raise ValueError("a recording window requires an indexed recording")
        return self


class PhysicalFactReader(Protocol):
    def read_receipt_facts(self, filters: dict[str, str]) -> list[dict]: ...

    def read_practice_recording_fact(self, *, scope_id: str, fact_id: str) -> dict | None: ...


@dataclass(frozen=True)
class _Read:
    expert: str
    load: Callable[[], dict[str, Any]]


def _bounded_read(read: _Read) -> Future[dict[str, Any]]:
    future: Future[dict[str, Any]] = Future()
    if not _READ_SLOTS.acquire(blocking=False):
        future.set_result({"status": "READ_CAPACITY_EXHAUSTED"})
        return future

    def run() -> None:
        try:
            future.set_result(read.load())
        except Exception as exc:
            # Registration is trusted. Only the error type may cross the data boundary.
            logger.debug("Physical memory read %s failed (%s)", read.expert, type(exc).__name__)
            future.set_result({"status": "SOURCE_UNAVAILABLE"})
        finally:
            _READ_SLOTS.release()

    try:
        Thread(target=run, daemon=True, name=f"physical-memory:{read.expert}").start()
    except RuntimeError:
        _READ_SLOTS.release()
        future.set_result({"status": "READ_CAPACITY_EXHAUSTED"})
    return future


def _load_recording(
    store: PhysicalFactReader, query: PhysicalMemoryQuery, scope: str, root: Path | None
) -> dict[str, Any]:
    assert query.recording_id is not None
    if "UNKNOWN" not in query.allowed_domains:
        return {"status": "DOMAIN_NOT_ALLOWED"}
    try:
        fact = store.read_practice_recording_fact(scope_id=scope, fact_id=query.recording_id)
    except ValueError:
        return {"status": "FACT_INTEGRITY_ERROR"}
    if fact is None:
        return {"status": "FACT_NOT_FOUND"}
    if (fact.get("scope_id"), fact.get("id"), fact.get("body_id"), fact.get("evidence_domain")) != (
        scope,
        query.recording_id,
        query.body_id,
        "UNKNOWN",
    ):
        return {"status": "FACT_SCOPE_MISMATCH"}
    digest = fact.get("content_hash")
    identity = {k: fact.get(k) for k in ("scope_id", "practice_id", "episode_id")}
    asset = fact.get("asset")
    if (
        _canonical_sha256({k: v for k, v in fact.items() if k != "content_hash"}) != digest
        or _canonical_sha256(identity) != fact["id"]
        or not isinstance(asset, dict)
        or asset.get("media_type") != "application/mcap"
        or not re.fullmatch(r"[0-9a-f]{64}", str(asset.get("sha256")))
        or type(asset.get("size_bytes")) is not int
        or asset["size_bytes"] <= 0
    ):
        return {"status": "FACT_INTEGRITY_ERROR"}
    result: dict[str, Any] = {
        "status": "FOUND",
        "recorded_at": fact.get("recorded_at"),
        "evidence": {
            "scope_id": scope,
            "evidence_id": fact["id"],
            "revision": digest,
            "domain": "UNKNOWN",
            "digest_sha256": digest,
            "ref": f"seekdb:practice-recording:{fact['id']}",
        },
        "value": {
            "body_id": query.body_id,
            "practice_id": fact["practice_id"],
            "episode_id": fact["episode_id"],
            "asset": {k: asset[k] for k in ("sha256", "media_type", "size_bytes")},
        },
    }
    if query.recording_window is not None:
        window = _load_window(query.recording_window, fact, root)
        if window["status"] != "FOUND":
            return window
        result["value"]["window"] = window["value"]
    return result


def _load_window(query: RecordingWindow, fact: dict[str, Any], root: Path | None) -> dict[str, Any]:
    from rosclaw.sandbox.replay_analysis import MAX_RECORDING_BYTES, check_recording
    from rosclaw.storage.practice_recording_facts import read_verified_recording

    if root is None:
        return {"status": "RECORDINGS_ROOT_NOT_CONFIGURED"}
    if fact["asset"]["size_bytes"] > MAX_RECORDING_BYTES:
        return {"status": "RECORDING_SIZE_LIMIT"}
    try:
        content = read_verified_recording(root, fact, byte_limit=MAX_RECORDING_BYTES)
    except (OSError, ValueError, KeyError):
        return {"status": "RECORDING_INTEGRITY_ERROR"}
    details = {
        "robot_id": fact.get("robot_id"),
        "practice_id": fact["practice_id"],
        "start_ns": query.start_ns,
        "end_ns": query.end_ns,
        "match": {
            **query.model_dump(exclude={"start_ns", "end_ns"}),
            "body_id": fact["body_id"],
        },
    }
    checked = check_recording(content, details, fact["content_hash"], summarize_matched_only=True)
    if checked.verdict != "PASS":
        return {"status": checked.reason}
    return {
        "status": "FOUND",
        "value": {**checked.details, "selector": details["match"], "time_basis": "MCAP_LOG_TIME"},
    }


def _load_current_body(
    query: PhysicalMemoryQuery,
    current_body: Callable[[], dict[str, Any]] | None,
) -> dict[str, Any]:
    value = current_body() if current_body is not None else {}
    if not value.get("body_id"):
        return {"status": "CURRENT_BODY_UNAVAILABLE"}
    if value["body_id"] != query.body_id:
        return {"status": "CURRENT_BODY_SCOPE_MISMATCH"}
    domain = value.get("evidence_domain") or "UNKNOWN"
    if domain != "UNKNOWN" and domain not in query.allowed_domains:
        return {"status": "CURRENT_BODY_DOMAIN_NOT_ALLOWED"}
    body = {k: v for k, v in value.items() if k in _LIVE_FIELDS}
    body["observation_comparable"] = domain != "UNKNOWN" and value.get("observation_state") in {
        "live",
        "replay",
    }
    return {"status": "FOUND", "value": body}


def _read_receipt(
    facade: MemoryRetrievalFacade, store: ReceiptFactReader, query: PhysicalMemoryQuery, scope: str
) -> dict[str, Any]:
    assert query.action_id is not None
    domain = next(domain for domain in query.allowed_domains if domain != "UNKNOWN")
    return facade.retrieve_action_receipt(
        store,
        trusted_scope_id=scope,
        body_id=query.body_id,
        action_id=query.action_id,
        evidence_domain=EvidenceDomain(domain),
    )


def retrieve_physical(
    facade: MemoryRetrievalFacade,
    query: PhysicalMemoryQuery,
    *,
    trusted_scope_id: str,
    store: PhysicalFactReader | None = None,
    current_body: Callable[[], dict[str, Any]] | None = None,
    recordings_root: Path | None = None,
) -> dict[str, Any]:
    if not re.fullmatch(r"\S{1,160}", trusted_scope_id):
        raise ValueError("a bounded trusted scope is required")
    deadline = monotonic() + query.timeout_ms / 1000
    reads: list[_Read] = []
    unavailable = {"status": "HISTORY_CONNECTION_NOT_CONFIGURED"}
    if query.action_id is not None:
        reads.append(
            _Read(
                "task-episodic",
                lambda: (
                    _read_receipt(facade, store, query, trusted_scope_id)
                    if store is not None
                    else unavailable
                ),
            )
        )
    if query.compare_current_body:
        reads.append(_Read("body", lambda: _load_current_body(query, current_body)))
    if query.recording_id is not None:
        reads.append(
            _Read(
                "recording",
                lambda: (
                    _load_recording(store, query, trusted_scope_id, recordings_root)
                    if store is not None
                    else unavailable
                ),
            )
        )
    selected = reads[: query.max_experts]
    omissions = {read.expert: "EXPERT_BUDGET" for read in reads[query.max_experts :]}
    futures = {read.expert: _bounded_read(read) for read in selected if monotonic() < deadline}
    finished, _ = wait(futures.values(), timeout=max(0.0, deadline - monotonic()))
    results = {
        read.expert: futures[read.expert].result()
        if futures.get(read.expert) in finished
        else {"status": "TIMEOUT"}
        for read in selected
    }
    statuses = {expert: data["status"] for expert, data in results.items()}
    omissions.update({key: status for key, status in statuses.items() if status != "FOUND"})
    report: dict[str, Any] = {
        "schema_version": "rosclaw.physical-memory-result.v1",
        "scope_id": trusted_scope_id,
        "body_id": query.body_id,
        "purpose": query.purpose,
        "status": "PARTIAL",
        "authorization_granted": False,
        "selected_experts": list(results),
        "expert_status": statuses,
        "current_body": results.get("body", {}).get("value"),
        "hits": [],
        "omissions": omissions,
    }
    if _size(report) > query.max_bytes and report["current_body"] is not None:
        report["current_body"] = None
        omissions["body"] = "CONTEXT_BUDGET_INSUFFICIENT"
    for expert, result in results.items():
        if expert == "body" or result["status"] != "FOUND":
            continue
        hit = {
            "experts": [expert],
            "evidence": result["evidence"],
            "historical": True,
            "usable_for_real_execution": False,
            "recorded_at": result["recorded_at"],
            "value": result["value"],
        }
        if expert == "task-episodic" and report["current_body"] is not None:
            hit["experts"].append("body")
            hit["compatibility"] = facade.body_history_compatibility(result, report["current_body"])
        if len(report["hits"]) >= query.top_k:
            omissions[expert] = "TOP_K_BUDGET"
            continue
        report["hits"].append(hit)
        if _size(report) > query.max_bytes:
            report["hits"].pop()
            omissions[expert] = "CONTEXT_BUDGET_INSUFFICIENT"
    if _size(report) > query.max_bytes:
        return {
            "schema_version": report["schema_version"],
            "scope_id": trusted_scope_id,
            "body_id": query.body_id,
            "status": "CONTEXT_BUDGET_INSUFFICIENT",
            "authorization_granted": False,
        }
    if report["hits"] or report["current_body"] is not None:
        report["status"] = "PARTIAL" if omissions else "FOUND"
    else:
        report["status"] = "ABSTAIN"
    return report


def _size(value: dict[str, Any]) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))
