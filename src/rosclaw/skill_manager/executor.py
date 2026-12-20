"""Skill Executor - Executes skills with parameter binding and validation."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from typing import Any

from rosclaw.body.resolver import BodyResolver
from rosclaw.core.event_bus import Event, EventBus, EventPriority
from rosclaw.core.lifecycle import LifecycleMixin
from rosclaw.core.outcome import success_consistent
from rosclaw.runtime.plugin import RuntimeSkillPlugin, get_runtime_plugin
from rosclaw.skill_manager.registry import SkillEntry, SkillRegistry

logger = logging.getLogger("rosclaw.skill_manager.executor")


def _outcome(reply: object) -> dict[str, Any]:
    """Require an explicit handler outcome. Retain the legacy boolean contracts."""
    if isinstance(reply, dict):
        status = reply.get("status")
        flags = [reply[k] for k in ("ok", "done") if k in reply]
        if "status" not in reply and flags:
            status = "success" if all(flag is True for flag in flags) else "error"
        if status == "success" and not success_consistent(reply):
            status = "error"
        if status in ("success", "error", "blocked", "degraded"):
            result = {"status": status, "handler_result": reply}
            for key in ("reason", "message", "error"):
                if isinstance(reply.get(key), str):
                    result[key] = reply[key]
            return result
    return {"status": "error", "error": "INVALID_SKILL_HANDLER_RESULT"}


class SkillExecutor(LifecycleMixin):
    """Run one registered local handler and report its outcome to observers.

    Physical commands still require daemon admission and a separate receipt.
    """

    def __init__(
        self,
        event_bus: EventBus,
        registry: SkillRegistry,
        seekdb_client: Any | None = None,
        sense_interface: Any | None = None,
        body_resolver: BodyResolver | None = None,
        tracer: Any | None = None,
        *,
        runtime_plugin: RuntimeSkillPlugin | None = None,
    ):
        super().__init__()
        self.event_bus = event_bus
        self.registry = registry
        self._seekdb = seekdb_client
        self._sense_interface = sense_interface
        self._skill_requirements_adapter: Any | None = None
        if sense_interface is not None:
            try:
                from rosclaw.sense.adapters.skill_requirements import SkillRequirementsAdapter

                self._skill_requirements_adapter = SkillRequirementsAdapter(sense_interface)
            except Exception:
                logger.warning("Failed to initialize SkillRequirementsAdapter", exc_info=True)
        self._body_resolver = body_resolver
        if tracer is None:
            from rosclaw.observability.tracer import get_tracer

            tracer = get_tracer(event_bus)
        self._tracer = tracer
        self._active: dict[str, str] = {}
        self._active_lock = threading.Lock()
        # A supplied registry is scoped to this executor. Never import global
        # entry points or dispatch another session's handlers into it.
        self._runtime_plugin = (
            runtime_plugin if runtime_plugin is not None else get_runtime_plugin()
        )
        if runtime_plugin is None:
            try:
                self._runtime_plugin.discover_handlers()
            except Exception:
                logger.warning("Failed to discover runtime skill handlers", exc_info=True)

    def _do_initialize(self) -> None:
        logger.info("Initialized")

    def execute(
        self,
        skill_name: str,
        parameters: dict[str, Any] | None = None,
        *,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute one skill under a structured Skill span."""

        with self._tracer.start_span(
            "skill.execute",
            "SKILL",
            source="skill_executor",
            operation=skill_name,
            trace_id=trace_id,
            attributes={"skill.name": skill_name},
        ) as span:
            span.set_input(parameters or {})
            result = self._execute_skill(skill_name, parameters)
            span.set_output(result)
            status = str(result.get("status", "")).lower()
            if status in {"blocked", "precondition_failed"}:
                span.set_status("BLOCKED", result.get("message") or result.get("reason"))
            elif status in {"error", "degraded"}:
                span.set_status("ERROR", result.get("error") or result.get("message"))
            result.setdefault("trace_id", span.trace_id)
            return result

    def _execute_skill(
        self, skill_name: str, parameters: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """
        Execute a skill by name.

        Args:
            skill_name: Name of registered skill
            parameters: Runtime parameters to override defaults

        Returns:
            Execution result with status and metadata
        """
        skill = self.registry.get(skill_name)
        if skill is None:
            return {"status": "error", "message": f"Skill not found: {skill_name}"}
        if skill.champion_level == "deprecated":
            return {"status": "blocked", "reason": "SKILL_DEPRECATED", "skill": skill_name}

        # Body compatibility check (new P0)
        body_check = self._check_body_compatibility(skill)
        if body_check.get("status") == "blocked":
            return {
                "status": "blocked",
                "message": body_check.get("reason", "Body compatibility check failed"),
                "body_check": body_check,
            }

        # Merge parameters
        params = {**skill.parameters, **(parameters or {})}

        # Validate preconditions
        precheck = self._check_preconditions(skill)
        if not precheck["ok"]:
            return {"status": "precondition_failed", "message": precheck["reason"]}

        # Body sense readiness gate (new)
        sense_check = self._check_body_sense(skill)
        if not sense_check["ok"]:
            self.event_bus.publish(
                Event(
                    topic="rosclaw.sense.capability.blocked",
                    payload={
                        "capability": skill.name,
                        "reason": sense_check["reason"],
                        "failed_requirements": sense_check.get("failed_requirements", []),
                    },
                    source="skill_executor",
                    priority=EventPriority.HIGH,
                )
            )
            self.event_bus.publish(
                Event(
                    topic="skill.execution.blocked",
                    payload={
                        "skill_name": skill.name,
                        "reason": "blocked_by_body_sense",
                        "message": sense_check["reason"],
                        "failed_requirements": sense_check.get("failed_requirements", []),
                    },
                    source="skill_executor",
                    priority=EventPriority.HIGH,
                )
            )
            return {
                "status": "blocked",
                "reason": "blocked_by_body_sense",
                "message": sense_check["reason"],
                "failed_requirements": sense_check.get("failed_requirements", []),
                **(
                    {"body_sense_check": bsc}
                    if (bsc := sense_check.get("body_sense_check"))
                    else {}
                ),
            }

        episode = f"ep_skill_{uuid.uuid4().hex}"
        result = {"episode_id": episode, "skill": skill_name, "body_check": body_check}
        if "body_sense_check" in sense_check:
            result["body_sense_check"] = sense_check["body_sense_check"]
        with self._active_lock:
            self._active[episode] = skill_name
        try:
            return self._run(skill, params, result)
        finally:
            with self._active_lock:
                del self._active[episode]

    def _run(
        self,
        skill: SkillEntry,
        params: dict[str, Any],
        result: dict[str, Any],
    ) -> dict[str, Any]:
        context = {"skill_name": result["skill"], "episode_id": result["episode_id"]}
        handler = self._resolve_handler(skill, result["skill"])
        try:
            self.event_bus.publish(
                Event(
                    topic="skill.execution.start",
                    payload={**context, "parameters": params, "skill_type": skill.skill_type},
                    source="skill_executor",
                    priority=EventPriority.HIGH,
                )
            )
        except Exception as exc:
            return {**result, "status": "error", "error": str(exc)}

        start = time.monotonic()
        if handler is None:
            result.update(status="blocked", reason="SKILL_HANDLER_UNAVAILABLE")
        else:
            try:
                reply = handler(params)
                result.update(_outcome(reply))
            except Exception as exc:
                result.update(status="error", error=str(exc))
        duration = time.monotonic() - start
        result["duration_sec"] = duration
        self.registry.update_stats(skill, success=result["status"] == "success")
        if self._seekdb is not None:
            try:
                self._write_skill_metadata(skill, result, duration)
                result["metadata_persisted"] = True
            except Exception:
                logger.warning("Skill metadata unavailable for %s", skill.name, exc_info=True)
                result["metadata_persisted"] = False

        try:
            self.event_bus.publish(
                Event(
                    topic="skill.execution.complete",
                    payload={**context, "result": dict(result), "duration_sec": duration},
                    source="skill_executor",
                    priority=EventPriority.NORMAL,
                )
            )
        except Exception:
            logger.warning("Skill completion event unavailable for %s", skill.name, exc_info=True)
            result["completion_published"] = False
        return result

    def _write_skill_metadata(
        self,
        skill: SkillEntry,
        result: dict[str, Any],
        duration_sec: float,
    ) -> None:
        """Serialize first use and subsequent updates across worker connections."""
        # A digest keeps case-sensitive identities distinct on case-insensitive servers.
        identity = json.dumps([skill.name, skill.version], separators=(",", ":")).encode()
        key = hashlib.sha256(identity).hexdigest()
        success = result["status"] == "success"
        record: dict[str, Any] = {
            "id": key,
            "skill_id": skill.name,
            "name": skill.name,
            "description": skill.description,
            "category": skill.skill_type,
            "source": "skill_executor",
            "success_count": int(success),
            "failure_count": int(not success),
            "avg_duration_sec": duration_sec,
            "last_used": time.time(),
            "prerequisites": skill.preconditions,
            "metadata": {**skill.metadata, "skill_version": skill.version},
        }
        with self._seekdb.row_transaction():
            if self._seekdb.claim_row("skill_metadata", record):
                return
            (row,) = self._seekdb.query("skill_metadata", filters={"id": key}, limit=1)
            if (
                row["skill_id"] != skill.name
                or row["metadata"].get("skill_version") != skill.version
            ):
                raise ValueError("Skill metadata identity mismatch")
            n = row["success_count"] + row["failure_count"]
            record["success_count"] += row["success_count"]
            record["failure_count"] += row["failure_count"]
            record["avg_duration_sec"] = (row["avg_duration_sec"] * n + duration_sec) / (n + 1)
            record["last_used"] = max(row["last_used"], record["last_used"])
            self._seekdb.insert("skill_metadata", record)

    def _check_body_compatibility(self, skill: SkillEntry) -> dict[str, Any]:
        """Check skill against the current effective body if body is linked."""
        if self._is_receipt_reader(skill):
            # This exact handler reads a completed action and verifies its original
            # body identity. Today's active body cannot establish a historical fact.
            return {"status": "historical", "source": "rosclawd"}
        try:
            resolver = self._body_resolver or BodyResolver()
            if not resolver.is_linked():
                return {
                    "status": "ok"
                }  # no body linked — allow execution with backward compatibility
            result = resolver.check_skill_compatibility(skill.name, skill.version)
            if result.status == "blocked":
                return {"status": "blocked", "reason": result.reason}
            if result.status not in ("compatible", "degraded"):
                return {
                    "status": "blocked",
                    "reason": "Skill compatibility unknown — run `rosclaw body inspect --skills`",
                }
            return {"status": "ok", "result": result.to_dict()}
        except Exception as exc:
            logger.warning("Body compatibility check failed for %s: %s", skill.name, exc)
            return {
                "status": "blocked",
                "reason": f"Body compatibility check error: {exc}",
            }

    def _check_body_sense(self, skill: SkillEntry) -> dict[str, Any]:
        """Check skill against body sense readiness if the skill declares requirements."""
        requirements = skill.metadata.get("requires_body_sense") if skill.metadata else None
        if not requirements:
            result: dict[str, Any] = {"ok": True}
            return self._enrich_with_body_sense_check(skill, result)
        if self._sense_interface is None:
            result = {
                "ok": False,
                "reason": "Skill requires body sense but Sense module is not available",
                "failed_requirements": [],
            }
            return self._enrich_with_body_sense_check(skill, result)
        try:
            readiness = self._sense_interface.get_readiness(
                task=skill.name, requirements=requirements
            )
            item = readiness.capabilities.get(skill.name)
            if item is None or item.capability != skill.name:
                raise ValueError("No matching readiness observation")
            result = {
                "ok": item.status == "ready",
                "reason": f"Body sense not ready for {skill.name}: {item.reasons}",
                "failed_requirements": [req.to_dict() for req in item.failed_requirements],
                "body_sense_check": {
                    "task": skill.name,
                    "status": item.status,
                    "reasons": item.reasons,
                },
            }
        except Exception:
            return {"ok": False, "reason": f"Body sense unavailable for {skill.name}"}
        return result

    def _enrich_with_body_sense_check(
        self, skill: SkillEntry, result: dict[str, Any]
    ) -> dict[str, Any]:
        """Attach a lightweight body-sense readiness check for observability."""
        if self._skill_requirements_adapter is None:
            return result
        try:
            return self._skill_requirements_adapter.apply(
                {
                    "task": skill.name,
                    **result,
                }
            )
        except Exception:
            logger.warning(
                "SkillRequirementsAdapter failed; returning body-sense result unchanged",
                exc_info=True,
            )
            return result

    def _check_preconditions(self, skill: SkillEntry) -> dict[str, Any]:
        """Check if skill preconditions are met."""
        for pre in skill.preconditions:
            # Simple string preconditions - can be extended
            if pre.startswith("skill:"):
                required = pre.split(":", 1)[1]
                if self.registry.get(required) is None:
                    return {"ok": False, "reason": f"Required skill not available: {required}"}
        return {"ok": True}

    @staticmethod
    def _is_receipt_reader(skill: SkillEntry) -> bool:
        if skill.name != "realsense_capture_rgbd":
            return False
        from rosclaw.skill.builtins.realsense_capture_rgbd.runner import run

        return skill.handler is run

    def _resolve_handler(self, skill: SkillEntry, requested: str) -> Any:
        """Unversioned plugins apply only to unambiguous unpinned requests."""
        if self._is_receipt_reader(skill):
            return skill.handler
        runtime_handler = self._runtime_plugin.get_handler(f"{skill.name}@{skill.version}")
        if (
            runtime_handler is None
            and requested == skill.name
            and not self.registry.has_multiple_versions(skill.name)
        ):
            runtime_handler = self._runtime_plugin.get_handler(skill.name)
        if runtime_handler is not None:
            return runtime_handler
        return skill.handler

    def is_executing(self) -> bool:
        return self.current_skill is not None

    @property
    def current_skill(self) -> str | None:
        with self._active_lock:
            return next(reversed(self._active.values()), None)
