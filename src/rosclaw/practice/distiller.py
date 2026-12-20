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

from rosclaw.contracts.common import recording_domain
from rosclaw.practice.artifact_store import ArtifactStore
from rosclaw.practice.ids import generate_asset_id, generate_candidate_id
from rosclaw.practice.storage.events import iter_recording_events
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
        body_id = body_id or practice.get("body_id")
        result = EpisodeFactBundle(
            practice_id=practice["practice_id"],
            session_id=practice.get("session_id") or practice["practice_id"],
            episode_id=practice.get("episode_id"),
        )

        contact_distribution: dict[str, int] = {}
        forces: dict[str, dict[str, Any]] = {}
        temperatures: dict[str, float] = {}
        digest = hashlib.sha256()
        observed_at = None
        groups = {
            "failure_event": result.failures,
            "how_intervention_event": result.how_interventions,
            "candidate_policy_event": result.candidates,
            "promotion_result_event": result.promotion_results,
            "sim2real_delta_event": result.sim2real_deltas,
        }
        for ev in iter_recording_events(Path(practice["events_jsonl_path"]), on_line=digest.update):
            result.event_count += 1
            recording_domain(practice, ev.get("quality", {}))
            if any(
                ev.get(k) and practice.get(k) and ev[k] != practice[k]
                for k in ("robot_id", "session_id", "episode_id")
            ):
                raise ValueError("event identity conflicts with the recording")
            if not ev.get("event_type") or not isinstance(ev.get("payload"), dict):
                raise ValueError("invalid event envelope")
            event_type = ev["event_type"]
            payload = ev["payload"]
            body_id = body_id or ev.get("body_id") or payload.get("body_id")
            timestamp = ev.get("timestamp_utc")
            if not timestamp and ev.get("timestamp_ns"):
                timestamp = ev["timestamp_ns"] / 1e9
            observed_at = timestamp or observed_at
            if event_type in groups:
                payload.setdefault("timestamp", timestamp)
                groups[event_type].append(payload)
            elif event_type == "physical_feedback_event":
                primary = payload.get("primary_event", "unknown")
                contact_distribution[primary] = contact_distribution.get(primary, 0) + 1
                for dof, value in (payload.get("force_net") or {}).items():
                    if value is not None:
                        stats = forces.setdefault(
                            dof, {"sum": 0, "count": 0, "min": value, "max": value}
                        )
                        stats["count"] += 1
                        stats["sum"] += value
                        stats["min"] = min(stats["min"], value)
                        stats["max"] = max(stats["max"], value)
                for dof, value in (payload.get("temperature") or {}).items():
                    if value is not None:
                        temperatures[dof] = max(temperatures.get(dof, value), value)
            elif event_type == "contact_event":
                kind = payload.get("event_type", "unknown")
                contact_distribution[kind] = contact_distribution.get(kind, 0) + 1

        if practice.get("event_count") not in (None, result.event_count):
            raise ValueError("recording event count mismatch")
        result.events_sha256 = digest.hexdigest()
        for stats in forces.values():
            stats["mean"] = stats.pop("sum") / stats["count"]

        known_traits: list[str] = []
        if "no_contact" in contact_distribution:
            known_traits.append("no_contact_region")
        if "desired_contact" in contact_distribution:
            known_traits.append("desired_contact_region")
        if "over_contact" in contact_distribution:
            known_traits.append("over_contact_risk")
        if "temperature_limited" in contact_distribution:
            known_traits.append("thermal_limit")

        result.body_cognition = {
            "cognition_id": f"cog_{result.events_sha256}",
            "body_id": body_id,
            "schema_version": "rosclaw.body.cognition.v1",
            "updated_at": observed_at,
            "known_traits": known_traits,
            "force_model": forces,
            "thermal_limits": temperatures,
            "contact_distribution": contact_distribution,
        }
        return result

    def _write_distilled_artifacts(self, result: EpisodeFactBundle) -> None:
        session_id = result.session_id
        episode_id = result.episode_id

        if result.body_cognition:
            record = self._artifact_store.write_yaml(
                f"body_cognition_{result.body_cognition['cognition_id']}",
                result.body_cognition,
                session_id=session_id,
                episode_id=episode_id,
                artifact_type="body_cognition",
            )
            result.artifact_refs["body_cognition"] = record.path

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
