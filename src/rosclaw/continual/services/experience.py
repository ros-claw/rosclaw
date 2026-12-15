"""Persistent four-partition experience service replayed from its durable journal."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rosclaw.continual.boundary_feedback import BoundaryReplayRequest
from rosclaw.continual.contracts import ExperiencePartition
from rosclaw.continual.experience import (
    ContinualExperienceStore,
    ExperienceBatch,
    ExperienceBufferConfig,
    ExperienceRecord,
)
from rosclaw.continual.serde import experience_record_from_dict, experience_record_to_dict
from rosclaw.continual.services.persistence import (
    DurableEventLog,
    require_external_service_root,
)
from rosclaw.feedback.contracts import canonical_hash


class ExperienceService:
    """Append-only truth plus recoverable catalog and bounded replay cache."""

    def __init__(
        self,
        root: Path,
        *,
        source_checkout: Path,
        config: ExperienceBufferConfig | None = None,
    ) -> None:
        self.root = require_external_service_root(root, source_checkout) / "experience"
        self.root.mkdir(parents=True, exist_ok=True)
        self.log = DurableEventLog(self.root / "journal", service="experience")
        self.store = ContinualExperienceStore(config)
        self._records: dict[str, ExperienceRecord] = {}
        self._boundary: dict[str, tuple[BoundaryReplayRequest, str | None]] = {}
        self._legacy_completion_quarantine_count = 0
        for event in self.log.events:
            self._apply(event.kind, dict(event.payload))

    def close(self) -> None:
        """The journal closes each append before returning."""

    def __enter__(self) -> ExperienceService:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def append(self, record: ExperienceRecord) -> str:
        if not record.trajectory.strict_replay:
            raise ValueError("persistent experience requires strict-replay trajectory truth")
        if record.record_hash in self._records:
            raise ValueError("experience record is already durably cataloged")
        event = self.log.append(
            "EXPERIENCE_APPENDED",
            {"envelope": experience_record_to_dict(record)},
        )
        self._apply(event.kind, dict(event.payload))
        return record.record_hash

    def sample(self, *, batch_size: int, learner_version: int, seed: int) -> ExperienceBatch:
        return self.store.sample(
            batch_size=batch_size,
            learner_version=learner_version,
            seed=seed,
        )

    def enqueue_boundary(self, request: BoundaryReplayRequest) -> str:
        if request.request_hash in self._boundary:
            raise ValueError("boundary replay request is already cataloged")
        event = self.log.append("BOUNDARY_QUEUED", {"request": request.to_dict()})
        self._apply(event.kind, dict(event.payload))
        return request.request_hash

    def complete_boundary(self, request_hash: str, *, record: ExperienceRecord) -> None:
        entry = self._boundary.get(request_hash)
        if entry is None:
            raise KeyError("unknown boundary replay request")
        if entry[1] is not None:
            raise RuntimeError("boundary replay request is already complete")
        if record.partition is not ExperiencePartition.BOUNDARY:
            raise ValueError("boundary completion requires a Boundary experience record")
        if not record.trajectory.strict_replay:
            raise ValueError("boundary completion requires strict replay")
        _validate_boundary_completion(
            request_hash=request_hash,
            request=entry[0],
            record=record,
        )
        if record.record_hash not in self._records:
            self.append(record)
        event = self.log.append(
            "BOUNDARY_COMPLETED",
            {
                "request_hash": request_hash,
                "request_commitment": entry[0].request_hash,
                "record_hash": record.record_hash,
                "completion_commitment": _boundary_completion_commitment(
                    request_hash=request_hash,
                    record_hash=record.record_hash,
                ),
            },
        )
        self._apply(event.kind, dict(event.payload))

    @property
    def pending_boundary_requests(self) -> tuple[BoundaryReplayRequest, ...]:
        return tuple(request for request, completed in self._boundary.values() if completed is None)

    def catalog_counts(self) -> Mapping[ExperiencePartition, int]:
        values = dict.fromkeys(ExperiencePartition, 0)
        for record in self._records.values():
            values[record.partition] += 1
        return values

    def audit_receipt(self) -> dict[str, Any]:
        return {
            "schema_version": "rosclaw.continual.experience_service_receipt.v1",
            "event_count": len(self.log.events),
            "last_event_hash": self.log.last_hash,
            "catalog_counts": {
                partition.value: count for partition, count in self.catalog_counts().items()
            },
            "cache_counts": {
                partition.value: count for partition, count in self.store.counts().items()
            },
            "pending_boundary_count": len(self.pending_boundary_requests),
            "legacy_completion_quarantine_count": self._legacy_completion_quarantine_count,
            "registry_write_count": 0,
            "dds_opened": False,
            "hardware_authorized": False,
        }

    def _apply(self, kind: str, payload: dict[str, Any]) -> None:
        if kind == "EXPERIENCE_APPENDED":
            record = experience_record_from_dict(_mapping(payload, "envelope"))
            if record.record_hash in self._records:
                raise ValueError("append-only experience log contains a duplicate record")
            self.store.append(record)
            self._records[record.record_hash] = record
            return
        if kind == "BOUNDARY_QUEUED":
            request = _boundary_request(_mapping(payload, "request"))
            if request.request_hash in self._boundary:
                raise ValueError("append-only log contains a duplicate boundary request")
            self._boundary[request.request_hash] = (request, None)
            return
        if kind == "BOUNDARY_COMPLETED":
            request_hash = str(payload["request_hash"])
            record_hash = str(payload["record_hash"])
            if record_hash not in self._records:
                raise ValueError("boundary completion references missing durable experience")
            request, completed = self._boundary[request_hash]
            if completed is not None:
                raise ValueError("append-only log completes a boundary request more than once")
            expected_completion = _boundary_completion_commitment(
                request_hash=request_hash,
                record_hash=record_hash,
            )
            if (
                payload.get("request_commitment") != request.request_hash
                or payload.get("completion_commitment") != expected_completion
            ):
                # Pre-hardening completions cannot prove which queued request
                # their record satisfied. Keep the request pending.
                self._legacy_completion_quarantine_count += 1
                return
            _validate_boundary_completion(
                request_hash=request_hash,
                request=request,
                record=self._records[record_hash],
            )
            self._boundary[request_hash] = (request, record_hash)
            return
        raise ValueError(f"unsupported experience service event: {kind}")


def _mapping(value: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    item = value.get(key)
    if not isinstance(item, Mapping):
        raise ValueError(f"{key} must be a mapping")
    return item


def _boundary_request(value: Mapping[str, Any]) -> BoundaryReplayRequest:
    request = BoundaryReplayRequest(
        scenario_id=str(value["scenario_id"]),
        scenario_commitment=str(value["scenario_commitment"]),
        replay_partition=str(value["replay_partition"]),
        parent_policy_hash=str(value["parent_policy_hash"]),
        candidate_policy_hash=str(value["candidate_policy_hash"]),
        parent_status=str(value["parent_status"]),
        candidate_status=str(value["candidate_status"]),
        critical_signals=tuple(str(item) for item in value["critical_signals"]),
        source_evidence_hash=str(value["source_evidence_hash"]),
        schema_version=str(value["schema_version"]),
    )
    if value.get("request_hash") != request.request_hash:
        raise ValueError("boundary replay request hash mismatch")
    return request


def _validate_boundary_completion(
    *,
    request_hash: str,
    request: BoundaryReplayRequest,
    record: ExperienceRecord,
) -> None:
    if record.boundary_request_hash != request_hash:
        raise ValueError("boundary completion record does not bind its request commitment")
    trajectory = record.trajectory
    first = trajectory.segments[0]
    if first.episode_id != request.scenario_id:
        raise ValueError("boundary completion episode does not match its request")
    if first.regime_hash != request.scenario_commitment:
        raise ValueError("boundary completion scenario commitment does not match its request")
    if trajectory.policy.version_hash != request.candidate_policy_hash:
        raise ValueError("boundary completion must replay the request's candidate policy")
    cost_names = {
        "fall": "fall",
        "joint_limit": "joint_limit",
        "torque_limit": "torque",
    }
    for signal in request.critical_signals:
        cost_name = cost_names.get(signal)
        if cost_name is None or not any(
            getattr(segment.cost, cost_name) > 0.0 for segment in trajectory.segments
        ):
            raise ValueError(f"boundary completion does not reproduce critical signal: {signal}")


def _boundary_completion_commitment(*, request_hash: str, record_hash: str) -> str:
    return canonical_hash(
        {
            "schema_version": "rosclaw.continual.boundary_completion.v2",
            "request_hash": request_hash,
            "record_hash": record_hash,
        }
    )


__all__ = ["ExperienceService"]
