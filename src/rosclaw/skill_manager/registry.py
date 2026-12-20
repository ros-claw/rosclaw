"""Skill Registry - Skill registration, versioning, championing, and rollback."""

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from semver import Version

from rosclaw.core.event_bus import Event, EventBus, EventPriority
from rosclaw.core.lifecycle import LifecycleMixin
from rosclaw.core.outcome import finite_reward, success_consistent

logger = logging.getLogger("rosclaw.skill_manager.registry")


def _version_key(entry: "SkillEntry") -> tuple[bool, Version, str]:
    # Keep legacy catalog labels inspectable, below actual release versions.
    try:
        return True, Version.parse(entry.version), entry.version
    except ValueError:
        return False, Version(0, 0, 0), entry.version


@dataclass
class SkillEntry:
    """Represents a registered skill with versioning support."""

    name: str
    description: str
    skill_type: str  # "programmed", "learned", "hybrid"
    parameters: dict[str, Any] = field(default_factory=dict)
    preconditions: list[str] = field(default_factory=list)
    success_criteria: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    execution_count: int = 0
    success_rate: float = 0.0
    handler: Callable[..., Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # v1.5 champion / versioning fields
    version: str = "1.0.0"
    lineage_id: str = ""
    parent_skill_id: str = ""
    champion_level: str = (
        "baseline_champion"  # baseline | sim | sandbox | real_candidate | real | deprecated
    )
    # body-system compatibility requirements (optional)
    requirements: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "skill_type": self.skill_type,
            "parameters": self.parameters,
            "preconditions": self.preconditions,
            "success_criteria": self.success_criteria,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "execution_count": self.execution_count,
            "success_rate": self.success_rate,
            "metadata": self.metadata,
            "version": self.version,
            "lineage_id": self.lineage_id,
            "parent_skill_id": self.parent_skill_id,
            "champion_level": self.champion_level,
            "requirements": self.requirements,
        }


class SkillRegistry(LifecycleMixin):
    """Central registry for all robot skills with versioning and champion support."""

    def __init__(self, event_bus: EventBus | None = None):
        super().__init__()
        self.event_bus = event_bus
        self._stats_lock = threading.Lock()
        # Keyed by full skill_id (name@version)
        self._skills: dict[str, SkillEntry] = {}
        # Quick lookup: name -> list of versions
        self._by_name: dict[str, list[str]] = {}
        # Champion lookup: name -> champion_level -> skill_id
        self._champions: dict[str, dict[str, str]] = {}
        # Rollback history: skill_id -> list of previous skill_ids
        self._rollback_history: dict[str, list[dict[str, Any]]] = {}

    def _do_initialize(self) -> None:
        logger.info("SkillRegistry initialized")
        if self.event_bus is not None:
            self.event_bus.subscribe("praxis.completed", self._on_praxis_completed)
            self.event_bus.subscribe("praxis.failed", self._on_praxis_failed)
            self.event_bus.subscribe("skill.execution.complete", self._on_skill_complete)

    def _do_stop(self) -> None:
        if self.event_bus is not None:
            self.event_bus.unsubscribe("praxis.completed", self._on_praxis_completed)
            self.event_bus.unsubscribe("praxis.failed", self._on_praxis_failed)
            self.event_bus.unsubscribe("skill.execution.complete", self._on_skill_complete)

    @staticmethod
    def _make_id(name: str, version: str) -> str:
        return f"{name}@{version}"

    def register(self, entry: SkillEntry) -> str:
        """Register a skill. Returns the full skill_id."""
        if not isinstance(entry, SkillEntry):
            raise TypeError(f"Expected SkillEntry, got {type(entry).__name__}")
        if not entry.name or not isinstance(entry.name, str):
            raise ValueError(f"Skill name must be a non-empty string, got {entry.name!r}")
        if not entry.version:
            entry.version = "1.0.0"
        if not entry.lineage_id:
            entry.lineage_id = f"lineage_{entry.name}"

        skill_id = self._make_id(entry.name, entry.version)

        # Save rollback history
        if skill_id in self._skills:
            old = self._skills[skill_id]
            self._rollback_history.setdefault(skill_id, []).append(old.to_dict())
            logger.info("Overwriting skill: %s (was %s)", skill_id, old.version)

        self._skills[skill_id] = entry
        self._by_name.setdefault(entry.name, [])
        if skill_id not in self._by_name[entry.name]:
            self._by_name[entry.name].append(skill_id)

        logger.info(
            "Registered skill: %s (%s) level=%s", skill_id, entry.skill_type, entry.champion_level
        )
        if self.event_bus is not None:
            self.event_bus.publish(
                Event(
                    topic="skill.registered",
                    payload={
                        "skill_name": entry.name,
                        "skill_id": skill_id,
                        "skill_type": entry.skill_type,
                        "version": entry.version,
                        "champion_level": entry.champion_level,
                    },
                    source="skill_registry",
                    priority=EventPriority.NORMAL,
                )
            )
        return skill_id

    def unregister(self, skill_id: str) -> bool:
        """Remove a skill by full skill_id or by bare name."""
        target_id = skill_id
        if target_id not in self._skills:
            # Backward compatibility: treat as bare name and remove latest version
            entry = self.get_by_name(skill_id)
            if entry is None:
                return False
            target_id = self._make_id(entry.name, entry.version)
        entry = self._skills[target_id]
        del self._skills[target_id]
        if target_id in self._by_name.get(entry.name, []):
            self._by_name[entry.name].remove(target_id)
        return True

    def get(self, skill_id: str) -> SkillEntry | None:
        """Retrieve a skill by full skill_id (name@version) or by name."""
        entry = self._skills.get(skill_id)
        if entry is not None:
            return entry
        # Backward compatibility: allow lookup by bare name
        return self.get_by_name(skill_id)

    def get_by_name(self, name: str, version: str | None = None) -> SkillEntry | None:
        """Retrieve a skill by name and optional version."""
        if version:
            return self._skills.get(self._make_id(name, version))
        active = (
            self._skills[key]
            for key in self._by_name.get(name, [])
            if self._skills[key].champion_level != "deprecated"
        )
        return max(active, key=_version_key, default=None)

    def has_multiple_versions(self, name: str) -> bool:
        return len(self._by_name.get(name, [])) > 1

    def list_skills(
        self,
        skill_type: str | None = None,
        champion_level: str | None = None,
        return_entries: bool = False,
        full_ids: bool = False,
    ) -> "list[str] | list[SkillEntry]":
        """List all registered skills with optional filtering.

        By default returns bare skill names for backward compatibility.
        Set full_ids=True to receive name@version identifiers.
        """
        skills = list(self._skills.values())
        if skill_type:
            skills = [s for s in skills if s.skill_type == skill_type]
        if champion_level:
            skills = [s for s in skills if s.champion_level == champion_level]
        if return_entries:
            return skills
        if full_ids:
            return [self._make_id(s.name, s.version) for s in skills]
        # Backward compatibility: return unique bare names
        seen = set()
        names = []
        for s in skills:
            if s.name not in seen:
                seen.add(s.name)
                names.append(s.name)
        return names

    def find_by_precondition(self, precondition: str) -> list[SkillEntry]:
        """Find skills matching a precondition."""
        return [s for s in self._skills.values() if precondition in s.preconditions]

    def promote(self, skill_id: str, to_level: str) -> bool:
        """Promote a skill to a higher champion level."""
        entry = self._skills.get(skill_id)
        if entry is None:
            logger.warning("Promote failed: skill %s not found", skill_id)
            return False
        entry.champion_level = to_level
        entry.updated_at = time.time()
        self._champions.setdefault(entry.name, {})[to_level] = skill_id
        logger.info("Promoted %s to %s", skill_id, to_level)
        if self.event_bus is not None:
            self.event_bus.publish(
                Event(
                    topic="skill.champion.promoted",
                    payload={
                        "skill_id": skill_id,
                        "skill_name": entry.name,
                        "version": entry.version,
                        "champion_level": to_level,
                    },
                    source="skill_registry",
                    priority=EventPriority.HIGH,
                )
            )
        return True

    def get_champion(self, name: str, level: str = "real_champion") -> SkillEntry | None:
        """Get the champion skill for a task at a given level."""
        skill_id = self._champions.get(name, {}).get(level)
        if skill_id:
            entry = self._skills.get(skill_id)
            if entry is not None and entry.champion_level == level:
                return entry
        # Fallback: search directly
        for entry in self._skills.values():
            if entry.name == name and entry.champion_level == level:
                return entry
        return None

    def list_champions(self, name: str | None = None) -> list[SkillEntry]:
        """List all champion skills."""
        champions = [s for s in self._skills.values() if s.champion_level != "deprecated"]
        if name:
            champions = [s for s in champions if s.name == name]
        return champions

    def rollback(self, name: str, to_version: str) -> bool:
        """Rollback a skill to a previous version."""
        target_id = self._make_id(name, to_version)
        target = self._skills.get(target_id)
        if target is None:
            logger.warning("Rollback failed: %s not found", target_id)
            return False
        # Release selection and rollback must use the same precedence.
        target_version = _version_key(target)
        for sid in self._by_name[name]:
            entry = self._skills[sid]
            if (
                sid != target_id
                and entry.champion_level != "deprecated"
                and _version_key(entry) >= target_version
            ):
                entry.champion_level = "deprecated"
                entry.updated_at = time.time()
        target.champion_level = "baseline_champion"
        target.updated_at = time.time()
        logger.info("Rolled back %s to version %s", name, to_version)
        if self.event_bus is not None:
            self.event_bus.publish(
                Event(
                    topic="skill.rollback",
                    payload={"skill_name": name, "to_version": to_version, "skill_id": target_id},
                    source="skill_registry",
                    priority=EventPriority.HIGH,
                )
            )
        return True

    def list_lineage(self, name: str) -> list[dict[str, Any]]:
        """Return version history for a skill name."""
        versions = self._by_name.get(name, [])
        result = []
        for skill_id in sorted(versions, key=lambda v: _version_key(self._skills[v])):
            entry = self._skills.get(skill_id)
            if entry:
                result.append(entry.to_dict())
        return result

    def update_stats(self, name: str | SkillEntry, success: bool) -> None:
        """Count the exact version used, even if registration changed mid-call."""
        entry = name if isinstance(name, SkillEntry) else self.get(name)
        if entry is None:
            return
        with self._stats_lock:
            entry.execution_count += 1
            entry.success_rate = (
                entry.success_rate * (entry.execution_count - 1) + int(success)
            ) / entry.execution_count
            entry.updated_at = time.time()

    def _on_praxis_completed(self, event: Event) -> None:
        payload = event.payload if isinstance(event.payload, dict) else {}
        skill_name = payload.get("skill_name")
        outcome = payload.get("outcome", {})
        if (
            isinstance(skill_name, str)
            and success_consistent(outcome)
            and finite_reward(outcome.get("reward", 1.0))
        ):
            self.update_stats(skill_name, success=True)

    def _on_praxis_failed(self, event: Event) -> None:
        payload = event.payload if isinstance(event.payload, dict) else {}
        skill_name = payload.get("skill_name")
        if isinstance(skill_name, str):
            self.update_stats(skill_name, success=False)

    def _on_skill_complete(self, event: Event) -> None:
        if event.source == "skill_executor":
            # The source already updated its own version-specific entry.
            return
        payload = event.payload if isinstance(event.payload, dict) else {}
        if payload.get("praxis_pending"):
            return
        skill_name = payload.get("skill_name")
        result = payload.get("result", {})
        if isinstance(skill_name, str) and isinstance(result, dict):
            self.update_stats(
                skill_name,
                success=result.get("status") == "success" and success_consistent(result),
            )

    def get_stats(self) -> dict[str, Any]:
        total = len(self._skills)
        if total == 0:
            return {"total_skills": 0, "total_executions": 0, "average_success_rate": 0.0}
        total_exec = sum(s.execution_count for s in self._skills.values())
        avg_success = sum(s.success_rate for s in self._skills.values()) / total
        by_type: dict[str, Any] = {}
        by_level: dict[str, Any] = {}
        for s in self._skills.values():
            by_type.setdefault(s.skill_type, {"count": 0, "executions": 0})
            by_type[s.skill_type]["count"] += 1
            by_type[s.skill_type]["executions"] += s.execution_count
            by_level.setdefault(s.champion_level, 0)
            by_level[s.champion_level] += 1
        return {
            "total_skills": total,
            "total_executions": total_exec,
            "average_success_rate": round(avg_success, 4),
            "by_type": by_type,
            "by_champion_level": by_level,
        }

    @property
    def count(self) -> int:
        return len(self._skills)
