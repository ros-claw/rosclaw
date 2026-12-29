"""Practice distillation: turn raw events into structured knowledge.

``EpisodeFactExtractor`` reads a practice session's events and produces distilled
artifacts such as body cognition, failure summaries, how-interventions,
candidate policies, and promotion results. These artifacts can then be ingested
into SeekDB by ``PracticeFactIngestor``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rosclaw.practice.artifact_store import ArtifactStore
from rosclaw.practice.ids import generate_asset_id, generate_candidate_id
from rosclaw.practice.storage.events import IncidentLinks, RecordingStream, owner_fields
from rosclaw.practice.storage.layout import PracticeLayout


@dataclass
class EpisodeFactBundle:
    practice_id: str
    session_id: str
    episode_id: str | None
    body_cognition: dict[str, Any] = field(default_factory=dict)
    failures: list[dict[str, Any]] = field(default_factory=list)
    how_interventions: list[dict[str, Any]] = field(default_factory=list)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    promotion_results: list[dict[str, Any]] = field(default_factory=list)
    sim2real_deltas: list[dict[str, Any]] = field(default_factory=list)
    artifact_refs: dict[str, str] = field(default_factory=dict)
    events_sha256: str = ""
    event_count: int = 0
    ownership: dict[str, str] = field(default_factory=dict)
    other_body_cognition: list[dict[str, Any]] = field(default_factory=list)

    def cognitions(self) -> list[dict[str, Any]]:
        return [self.body_cognition, *self.other_body_cognition] if self.body_cognition else []


@dataclass
class _BodyObservations:
    contacts: dict[str, int] = field(default_factory=dict)
    forces: dict[str, dict[str, Any]] = field(default_factory=dict)
    temperatures: dict[str, float] = field(default_factory=dict)
    observed_at: str | float | None = None

    def observe(self, kind: str, payload: dict[str, Any]) -> None:
        event = payload.get("primary_event" if kind == "physical_feedback_event" else "event_type", "unknown")
        self.contacts[event] = self.contacts.get(event, 0) + 1
        if kind != "physical_feedback_event":
            return
        for dof, value in (payload.get("force_net") or {}).items():
            if value is not None:
                stats = self.forces.setdefault(dof, {"sum": 0, "count": 0, "min": value, "max": value})
                stats["count"] += 1
                stats["sum"] += value
                stats["min"] = min(stats["min"], value)
                stats["max"] = max(stats["max"], value)
        for dof, value in (payload.get("temperature") or {}).items():
            if value is not None:
                self.temperatures[dof] = max(self.temperatures.get(dof, value), value)

    def finish(self, body_id: str | None, digest: str) -> dict[str, Any]:
        for stats in self.forces.values():
            stats["mean"] = stats.pop("sum") / stats["count"]
        traits = {
            "no_contact": "no_contact_region", "desired_contact": "desired_contact_region",
            "over_contact": "over_contact_risk", "temperature_limited": "thermal_limit",
        }
        return {
            "cognition_id": f"cog_{digest}",
            "body_id": body_id,
            "schema_version": "rosclaw.body.cognition.v1",
            "updated_at": self.observed_at,
            "known_traits": [trait for kind, trait in traits.items() if kind in self.contacts],
            "force_model": self.forces,
            "thermal_limits": self.temperatures,
            "contact_distribution": self.contacts,
        }


class EpisodeFactExtractor:
    """Extract the facts of what happened from a finished practice session.

    Canonical name (PR-DF-04 / ADR-0010 §6): Practice owns *facts* —
    episode summary, failure facts, body observations, intervention facts,
    sim2real facts, candidate/promotion facts, artifact refs.  Deciding what
    is worth *remembering* belongs to Memory (MemoryDistiller / WriteGate),
    not here.  Output: :class:`EpisodeFactBundle`.
    """

    def __init__(self, data_root: Path | str):
        self._data_root = Path(data_root)
        self._layout = PracticeLayout(self._data_root)
        self._artifact_store = ArtifactStore(self._data_root, layout=self._layout)

    def extract(self, practice_id: str, **kwargs: Any) -> EpisodeFactBundle:
        """Canonical verb (PR-DF-04): extract the EpisodeFactBundle."""
        return self.distill(practice_id, **kwargs)

    def distill(
        self,
        practice_id: str,
        *,
        body_id: str | None = None,
        write_artifacts: bool = True,
    ) -> EpisodeFactBundle:
        """Distill one practice session."""
        practice = self._layout.recorded_practice(practice_id)
        if practice is None:
            raise ValueError(f"practice {practice_id} not found in catalog")

        result = self.extract_recording(practice, body_id=body_id)
        if write_artifacts:
            self._write_distilled_artifacts(result)

        return result

    @staticmethod
    def extract_recording(
        practice: dict[str, Any], *, body_id: str | None = None
    ) -> EpisodeFactBundle:
        """Read the event stream against a single snapshot of the recording index."""
        if body_id is not None and (
            not isinstance(body_id, str) or not body_id.strip() or practice.get("body_id") not in (None, body_id)
        ):
            raise ValueError("conflicting primary body")
        body_id = body_id or practice.get("body_id")
        result = EpisodeFactBundle(
            practice_id=practice["practice_id"],
            session_id=practice.get("session_id") or practice["practice_id"],
            episode_id=practice.get("episode_id"),
        )

        bodies: dict[str | None, _BodyObservations] = {}
        links = IncidentLinks()
        groups = {
            "failure_event": result.failures,
            "how_intervention_event": result.how_interventions,
            "candidate_policy_event": result.candidates,
            "promotion_result_event": result.promotion_results,
            "sim2real_delta_event": result.sim2real_deltas,
        }
        stream = RecordingStream(practice)
        for ev in stream.events():
            result.event_count += 1
            if not ev.get("event_type") or not isinstance(ev.get("payload"), dict):
                raise ValueError("invalid event envelope")
            event_type = ev["event_type"]
            payload = ev["payload"]
            body = links.observe(ev, body_id)
            body_id = body_id or body
            timestamp = ev.get("timestamp_utc")
            if not timestamp and ev.get("timestamp_ns"):
                timestamp = ev["timestamp_ns"] / 1e9
            if body == body_id or event_type in {"physical_feedback_event", "contact_event"}:
                if body not in bodies:
                    bodies[body] = _BodyObservations()
                if timestamp:
                    bodies[body].observed_at = timestamp
            if event_type in groups:
                if body != body_id and event_type in {"failure_event", "how_intervention_event"}:
                    payload["body_id"] = body
                payload.setdefault("timestamp", timestamp)
                groups[event_type].append(payload)
            elif event_type in {"physical_feedback_event", "contact_event"}:
                bodies[body].observe(event_type, payload)

        result.ownership = owner_fields(stream.identity)
        result.events_sha256 = stream.events_sha256
        primary = bodies.pop(body_id, _BodyObservations())
        result.body_cognition = primary.finish(body_id, result.events_sha256)
        for other, stats in bodies.items():
            if other is None:
                if stats.contacts:
                    raise ValueError("unattributed body observations")
                continue
            digest = hashlib.sha256((result.events_sha256 + other).encode()).hexdigest()
            result.other_body_cognition.append(stats.finish(other, digest))
        return result

    def _write_distilled_artifacts(self, result: EpisodeFactBundle) -> None:
        session_id = result.session_id
        episode_id = result.episode_id

        for index, cognition in enumerate(result.cognitions()):
            record = self._artifact_store.write_yaml(
                f"body_cognition_{cognition['cognition_id']}",
                cognition,
                session_id=session_id,
                episode_id=episode_id,
                artifact_type="body_cognition",
            )
            key = "body_cognition" if index == 0 else f"body_cognition_{index}"
            result.artifact_refs[key] = record.path

        if result.failures:
            record = self._artifact_store.write_yaml(
                f"failures_{generate_asset_id()}",
                {"failures": result.failures},
                session_id=session_id,
                episode_id=episode_id,
                artifact_type="failures",
            )
            result.artifact_refs["failures"] = record.path

        if result.how_interventions:
            record = self._artifact_store.write_yaml(
                f"how_interventions_{generate_asset_id()}",
                {"interventions": result.how_interventions},
                session_id=session_id,
                episode_id=episode_id,
                artifact_type="how_interventions",
            )
            result.artifact_refs["how_interventions"] = record.path

        if result.candidates:
            record = self._artifact_store.write_yaml(
                f"candidates_{generate_candidate_id()}",
                {"candidates": result.candidates},
                session_id=session_id,
                episode_id=episode_id,
                artifact_type="candidates",
            )
            result.artifact_refs["candidates"] = record.path

        if result.promotion_results:
            record = self._artifact_store.write_yaml(
                f"promotion_results_{generate_asset_id()}",
                {"promotion_results": result.promotion_results},
                session_id=session_id,
                episode_id=episode_id,
                artifact_type="promotion_results",
            )
            result.artifact_refs["promotion_results"] = record.path

        if result.sim2real_deltas:
            record = self._artifact_store.write_yaml(
                f"sim2real_deltas_{generate_asset_id()}",
                {"deltas": result.sim2real_deltas},
                session_id=session_id,
                episode_id=episode_id,
                artifact_type="sim2real_deltas",
            )
            result.artifact_refs["sim2real_deltas"] = record.path


# ADR-0010 compatibility aliases (PR-DF-04): pre-rename names.
PracticeDistiller = EpisodeFactExtractor
DistillationResult = EpisodeFactBundle
