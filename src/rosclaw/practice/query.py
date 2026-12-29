"""Query ingested Practice data through the configured domain store."""

from __future__ import annotations

import json
import math
from collections.abc import Generator
from contextlib import closing
from pathlib import Path
from typing import Any

from rosclaw.contracts.common import recording_domain
from rosclaw.memory.seekdb_client import SeekDBSQLStore, StructuredStore
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.utils.files import parse_json_object


def _metadata(row: dict[str, Any]) -> dict[str, Any]:
    metadata = row.get("metadata")
    if isinstance(metadata, str):
        return parse_json_object(metadata)
    if not isinstance(metadata, dict):
        raise ValueError("missing practice metadata")
    return metadata


def _timestamp(value: Any) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("invalid observation time")
    return float(value)


def _linked(how: dict[str, Any], failure: dict[str, Any], episode: dict[str, Any]) -> bool:
    """A reference is useful only in the episode where both facts were observed."""
    if (
        how.get("failure_id") != failure.get("id")
        or how.get("episode_id") != failure.get("episode_id")
        or how.get("episode_id") != episode.get("id")
        or any(how.get(k) != row.get(k) for k in ("task_id", "robot_id") for row in (episode, failure))
    ):
        return False
    try:
        if _timestamp(failure.get("timestamp")) > _timestamp(how.get("timestamp")):
            return False
        h, f, e = map(_metadata, (how, failure, episode))
        recording_domain(e, f, h)
    except (ValueError, RecursionError, OverflowError):
        return False
    if any(e.get(k) != doc.get(k) for k in ("tenant_id", "project_id", "site_id") for doc in (f, h)):
        return False
    for doc in (f, h):
        for key, expected in (
            ("failure_id", failure["id"]), ("episode_id", episode["id"]), ("robot_id", episode["robot_id"]),
            ("task_id", episode.get("task_id")), ("session_id", e.get("session_id")),
            ("practice_id", e.get("practice_id")), ("body_id", failure.get("body_id")),
        ):
            if doc.get(key) is not None and doc[key] != expected:
                return False
    if h.get("intervention_id", how["id"]) != how["id"] or h.get("trace_id") != f.get("trace_id"):
        return False
    if h.get("body_id", e.get("body_id")) != failure.get("body_id"):
        return False
    how["metadata"] = h
    return True


class PracticeQuery:
    """Query practice episodes, failures, cognition, candidates, and interventions."""

    def __init__(
        self,
        data_root: Path | str,
        *,
        seekdb_client: StructuredStore | None = None,
        layout: PracticeLayout | None = None,
    ):
        # Retain positional compatibility without touching a recorder directory.
        if seekdb_client is None:
            from .config import practice_store

            seekdb_client = practice_store()
        self._client = seekdb_client
        self._owns_connection = not self._client.is_connected()
        if self._owns_connection:
            self._client.connect()

    def close(self) -> None:
        if self._owns_connection:
            self._client.disconnect()

    def __enter__(self) -> PracticeQuery:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def list_episodes(
        self,
        body_id: str | None = None,
        skill_id: str | None = None,
        outcome: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Only ingested episodes are visible, even with a local recorder."""
        if limit <= 0:
            return []
        if isinstance(self._client, SeekDBSQLStore):
            candidates = self._client.read_episodes(body_id, skill_id, outcome, limit)
        else:
            # Explicit test stores have no SQL JSON operators.
            candidates = self._client.query(
                "episodes",
                filters={"outcome": outcome} if outcome is not None else None,
                order_by="-started_at",
                limit=self._client.count("episodes"),
            )
        results: list[dict[str, Any]] = []
        for ep in candidates:
            meta = ep.get("metadata")
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except json.JSONDecodeError:
                    meta = {}
            if not isinstance(meta, dict):
                meta = {}
            if body_id is not None and meta.get("body_id") != body_id:
                continue
            if skill_id is not None and meta.get("skill_id") != skill_id:
                continue
            results.append({**meta, **ep, "episode_id": ep["id"]})
            if len(results) >= limit:
                break
        return results

    def list_failures(
        self,
        body_id: str | None = None,
        failure_type: str | None = None,
        robot_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query distilled failure records from SeekDB."""
        filters: dict[str, Any] = {}
        if failure_type:
            filters["failure_type"] = failure_type
        if robot_id:
            filters["robot_id"] = robot_id
        if body_id:
            filters["body_id"] = body_id
        return self._client.query(
            "failures",
            filters=filters if filters else None,
            order_by="-timestamp",
            limit=limit,
        )

    def list_how_interventions(
        self,
        failure_type: str | None = None,
        failure_id: str | None = None,
        outcome: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Limit the results after matching the exact incident and recording."""
        return self._responses(failure_type, failure_id, None, outcome, limit)

    def _responses(
        self, failure_type: str | None, failure_id: str | None, episode_id: str | None,
        outcome: str | None, limit: int,
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        if isinstance(self._client, SeekDBSQLStore):
            links = self._client.intervention_links(failure_type, failure_id, episode_id, outcome, limit)
        else:
            links = self._memory_links(failure_type, failure_id, episode_id, outcome)
        result = []
        with closing(links):
            for how, failure, episode in links:
                if _linked(how, failure, episode):
                    result.append(how)
                    if len(result) == limit:
                        break
        return result

    def _memory_links(
        self, failure_type: str | None, failure_id: str | None, episode_id: str | None,
        outcome: str | None,
    ) -> Generator[tuple[dict, dict, dict], None, None]:
        def rows(table: str) -> list[dict]:
            return self._client.query(table, limit=self._client.count(table))

        failures = {f["id"]: f for f in rows("failures") if failure_type in (None, f.get("failure_type"))}
        episodes = {e["id"]: e for e in rows("episodes")}
        observations = [
            row for row in rows("how_interventions") if type(row.get("timestamp")) in (int, float)
        ]
        for row in sorted(observations, key=lambda r: (-r["timestamp"], r["id"])):
            fid, eid = row.get("failure_id"), row.get("episode_id")
            if (
                failure_id in (None, fid) and episode_id in (None, eid) and outcome in (None, row.get("outcome"))
                and fid in failures and eid in episodes
            ):
                yield row, failures[fid], episodes[eid]

    def list_body_cognition(
        self,
        body_id: str | None = None,
        cognition_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query distilled body-cognition records from SeekDB."""
        filters: dict[str, Any] = {}
        if body_id:
            filters["body_id"] = body_id
        if cognition_type:
            filters["cognition_type"] = cognition_type
        return self._client.query(
            "body_cognition",
            filters=filters if filters else None,
            order_by="-timestamp",
            limit=limit,
        )

    def list_sim2real_deltas(
        self,
        body_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query sim2real delta records from SeekDB."""
        filters: dict[str, Any] = {"body_id": body_id} if body_id else {}
        return self._client.query(
            "sim2real_deltas",
            filters=filters if filters else None,
            order_by="-timestamp",
            limit=limit,
        )

    def list_candidates(
        self,
        skill_id: str | None = None,
        status: str | None = None,
        policy_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query candidate policy records from SeekDB."""
        filters: dict[str, Any] = {}
        if skill_id:
            filters["skill_id"] = skill_id
        if status:
            filters["status"] = status
        if policy_id:
            filters["policy_id"] = policy_id
        return self._client.query(
            "skill_candidates",
            filters=filters if filters else None,
            order_by="-timestamp",
            limit=limit,
        )

    def list_promotion_results(
        self,
        candidate_id: str | None = None,
        policy_id: str | None = None,
        passed: bool | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query promotion gate results from SeekDB."""
        filters: dict[str, Any] = {}
        if candidate_id:
            filters["candidate_id"] = candidate_id
        if policy_id:
            filters["policy_id"] = policy_id
        if passed is not None:
            filters["passed"] = 1 if passed else 0
        return self._client.query(
            "promotion_results",
            filters=filters if filters else None,
            order_by="-timestamp",
            limit=limit,
        )

    def explain_failure(
        self,
        failure_id: str,
    ) -> dict[str, Any] | None:
        """Return a failure plus its linked how-interventions."""
        failures = self._client.query("failures", filters={"id": failure_id}, limit=1)
        if not failures:
            return None
        failure = dict(failures[0])
        failure["interventions"] = self._responses(None, failure_id, failure.get("episode_id"), None, 100)
        return failure

    def explain_episode(
        self,
        episode_id: str,
    ) -> dict[str, Any]:
        """Return a snapshot of everything SeekDB knows about an episode."""
        return {
            "episode_id": episode_id,
            "failures": self._client.query(
                "failures", filters={"episode_id": episode_id}, order_by="-timestamp", limit=100
            ),
            "how_interventions": self._responses(None, None, episode_id, None, 100),
            "body_cognition": self._client.query(
                "body_cognition",
                filters={"episode_id": episode_id},
                order_by="-timestamp",
                limit=10,
            ),
            "sim2real_deltas": self._client.query(
                "sim2real_deltas",
                filters={"episode_id": episode_id},
                order_by="-timestamp",
                limit=100,
            ),
            "skill_candidates": self._client.query(
                "skill_candidates",
                filters={"episode_id": episode_id},
                order_by="-timestamp",
                limit=100,
            ),
            "promotion_results": self._client.query(
                "promotion_results",
                filters={"episode_id": episode_id},
                order_by="-timestamp",
                limit=100,
            ),
        }
