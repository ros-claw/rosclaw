"""Python compatibility helpers. Every stdio launcher uses the harness server."""

from __future__ import annotations

import os
from functools import cached_property

from mcp.types import Tool, ToolAnnotations

from rosclaw import __version__


class ROSClawMinimalMCPServer:
    """Retain legacy in-process diagnostics without registering a second transport."""

    @cached_property
    def server(self):
        from rosclaw.mcp.server import build_server

        return build_server(
            transport="stdio",
            host="127.0.0.1",
            port=9090,
            robot_id=os.getenv("ROSCLAW_ROBOT_ID"),
            profile=os.getenv("ROSCLAW_PROFILE", "default"),
            project_root=os.getenv("ROSCLAW_PROJECT_ROOT", "."),
            log_level="INFO",
            fixture_mode=os.getenv("ROSCLAW_MCP_FIXTURE", "").lower() in {"1", "true", "yes", "on"},
        )

    @cached_property
    def event_bus(self):
        from rosclaw.core.event_bus import EventBus

        return EventBus()

    @cached_property
    def hub(self):
        from rosclaw.mcp.legacy_hub import MCPHub

        hub = MCPHub(event_bus=self.event_bus, robot_id="rosclaw_default")
        hub.initialize()
        return hub

    def _system_tools(self) -> list[Tool]:
        read_only = ToolAnnotations(read_only_hint=True)
        return [
            Tool(
                name="system.list_robots",
                annotations=read_only,
                description="List all available robots in the e-URDF-Zoo registry",
                input_schema={"type": "object", "properties": {}},
            ),
            Tool(
                name="system.list_providers",
                annotations=read_only,
                description="List all registered capability providers (llm, vlm, skill, critic, etc.)",
                input_schema={"type": "object", "properties": {}},
            ),
            Tool(
                name="system.run_sandbox_task",
                description=(
                    "Run a deterministic mock fixture after a policy check and record "
                    "synthetic evidence; this is not physics or real execution"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "robot_id": {
                            "type": "string",
                            "description": "Robot identifier (e.g., ur5e, g1, turtlebot)",
                        },
                        "task": {
                            "type": "string",
                            "description": "Task name (e.g., pid_move, reach, g1_walk)",
                        },
                        "world": {
                            "type": "string",
                            "enum": ["mock"],
                            "description": (
                                "Legacy deterministic fixture world. Use canonical "
                                "sandbox_run for MuJoCo."
                            ),
                            "default": "mock",
                        },
                        "parameters": {
                            "type": "object",
                            "description": "Task parameters",
                            "default": {},
                        },
                    },
                    "required": ["robot_id", "task"],
                },
            ),
            Tool(
                name="system.query_memory",
                annotations=read_only,
                description="Query ROSClaw Memory for past experiences, failures, or success patterns",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language query or task description",
                        },
                        "query_type": {
                            "type": "string",
                            "enum": ["experience", "failure", "success_pattern", "similar"],
                            "default": "similar",
                        },
                        "limit": {"type": "integer", "description": "Max results", "default": 5},
                    },
                    "required": ["query"],
                },
            ),
            Tool(
                name="system.explain_failure",
                annotations=read_only,
                description="Explain the most recent failure and get recovery suggestions from Memory/How",
                input_schema={
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "string", "description": "Optional task ID filter"},
                        "episode_id": {"type": "string", "description": "Optional episode ID"},
                    },
                },
            ),
            Tool(
                name="system.compile_asset_bundle",
                description="Compile an Asset Bundle (Skill Manifest + Provider Manifest + Tests) for a new capability",
                input_schema={
                    "type": "object",
                    "properties": {
                        "sdk_doc": {
                            "type": "string",
                            "description": "SDK documentation or capability description",
                        },
                        "bundle_name": {"type": "string", "description": "Name for the new bundle"},
                        "staging": {
                            "type": "boolean",
                            "description": "Install to staging only",
                            "default": True,
                        },
                    },
                    "required": ["sdk_doc", "bundle_name"],
                },
            ),
            Tool(
                name="system.get_version",
                annotations=read_only,
                description="Get ROSClaw version and system status",
                input_schema={"type": "object", "properties": {}},
            ),
        ]

    async def _handle_system_tool(self, name: str, arguments: dict) -> dict:
        if name == "system.list_robots":
            try:
                from rosclaw.runtime import RobotRegistry

                reg = RobotRegistry()
                robots = reg.list_available()
                return {"robots": robots, "count": len(robots)}
            except Exception as e:
                return {"robots": [], "count": 0, "error": str(e)}
        elif name == "system.list_providers":
            try:
                from rosclaw.provider.core.registry import ProviderRegistry

                reg = ProviderRegistry()
                providers = reg.list_providers() if hasattr(reg, "list_providers") else []
                return {"providers": providers, "count": len(providers)}
            except Exception as e:
                return {"providers": [], "count": 0, "error": str(e)}
        elif name == "system.run_sandbox_task":
            return await self._handle_run_sandbox_task(arguments)
        elif name == "system.query_memory":
            return await self._handle_query_memory(arguments)
        elif name == "system.explain_failure":
            return await self._handle_explain_failure(arguments)
        elif name == "system.compile_asset_bundle":
            return await self._handle_compile_asset_bundle(arguments)
        elif name == "system.get_version":
            return {
                "name": "rosclaw",
                "version": __version__,
                "status": "ready",
                "modules": {
                    "mcp_hub": "hub" in self.__dict__ and self.hub.is_ready,
                    "event_bus": True,
                },
            }
        return {"error": f"Unknown system tool: {name}"}

    async def _handle_run_sandbox_task(self, arguments: dict) -> dict:
        """Run a deterministic fixture without claiming simulation or execution."""
        robot_id = arguments.get("robot_id", "rosclaw_default")
        task = arguments.get("task", "unknown")
        world = arguments.get("world", "mock")
        parameters = arguments.get("parameters", {})
        metadata = {
            "execution_mode": "FIXTURE",
            "trust_level": "SYNTHETIC",
            "usable_for_real_execution": False,
            "command_dispatched": False,
            "physics_executed": False,
        }
        if world != "mock":
            return {
                "status": "UNSUPPORTED",
                "error_code": "LEGACY_FIXTURE_ONLY",
                "message": (
                    "system.run_sandbox_task supports only the deterministic mock fixture; "
                    "use canonical sandbox_run for MuJoCo."
                ),
                "requested_world": world,
                **metadata,
            }
        if not isinstance(parameters, dict):
            return {
                "status": "ERROR",
                "error_code": "INVALID_PARAMETERS",
                "message": "parameters must be an object",
                **metadata,
            }

        # Step 1: Firewall validation
        try:
            from rosclaw.sandbox.firewall.gate import FirewallGate

            gate = FirewallGate(robot_id=robot_id, world_id=world)
            action = {"type": task, "parameters": parameters, "robot_id": robot_id}
            decision = gate.check(action)
            if not decision.is_allowed:
                return {
                    "status": "BLOCKED",
                    "robot_id": robot_id,
                    "task": task,
                    "risk_score": decision.risk_score,
                    "violations": decision.violated_constraints,
                    "replay_id": decision.replay_id,
                    **metadata,
                }
        except Exception as e:
            return {
                "status": "ERROR",
                "phase": "firewall",
                "error": str(e),
                **metadata,
            }

        # Step 2: Produce deterministic fixture output.
        import time

        start_time = time.time()
        try:
            if task == "pid_move":
                result = {"final_position": parameters.get("target", 1.0), "final_error": 0.0}
            elif task == "reach":
                result = {
                    "final_pose": parameters.get("target_pose", [0.5, 0.0, 0.3]),
                    "fixture_condition_met": True,
                }
            elif task == "g1_walk":
                result = {"distance": parameters.get("distance", 3.0), "falls": 0}
            else:
                result = {"message": f"Deterministic fixture result for {task}"}
            duration = time.time() - start_time
        except Exception as e:
            return {
                "status": "ERROR",
                "phase": "fixture",
                "error": str(e),
                **metadata,
            }

        # Step 3: Record episode
        episode_id = f"ep_fixture_{time.time_ns()}"
        try:
            from rosclaw.core.event_bus import Event, EventBus
            from rosclaw.practice.episode_recorder import EpisodeRecorder

            bus = EventBus()
            recorder = EpisodeRecorder(robot_id, event_bus=bus)
            recorder._do_initialize()
            bus.publish(
                Event(
                    topic="skill.execution.start",
                    payload={
                        "episode_id": episode_id,
                        "skill_name": task,
                        "parameters": parameters,
                        **metadata,
                    },
                    source="mcp_fixture",
                )
            )
            bus.publish(
                Event(
                    topic="skill.execution.complete",
                    payload={
                        "episode_id": episode_id,
                        "result": result,
                        "duration_sec": duration,
                        "final_status": "FIXTURE_COMPLETED",
                        **metadata,
                    },
                    source="mcp_fixture",
                )
            )
            bus.publish(
                Event(
                    topic="praxis.completed",
                    payload={
                        "episode_id": episode_id,
                        "outcome": {
                            "reward": 0.0,
                            "status": "FIXTURE_COMPLETED",
                            "trust_level": "SYNTHETIC",
                        },
                        **metadata,
                    },
                    source="mcp_fixture",
                )
            )
        except Exception as e:
            return {
                "status": "ERROR",
                "phase": "recording",
                "error": str(e),
                **metadata,
            }

        return {
            "status": "FIXTURE_COMPLETED",
            "robot_id": robot_id,
            "task": task,
            "requested_world": world,
            "effective_world": "deterministic_fixture",
            "duration_sec": round(duration, 3),
            "episode_id": episode_id,
            "firewall": "ALLOWED",
            "risk_score": decision.risk_score if "decision" in dir() else 0.0,
            "result": result,
            **metadata,
        }

    async def _handle_query_memory(self, arguments: dict) -> dict:
        """Query ROSClaw Memory."""
        query = arguments.get("query", "")
        query_type = arguments.get("query_type", "similar")
        limit = arguments.get("limit", 5)
        try:
            from rosclaw.memory.interface import workspace_memory

            with workspace_memory("mcp") as mem:
                if query_type == "failure":
                    result = mem.explain_last_failure()
                    return {"query": query, "type": query_type, "result": result}
                elif query_type == "similar":
                    results = mem.find_similar_experiences(query, limit=limit)
                    return {
                        "query": query,
                        "type": query_type,
                        "results": results,
                        "count": len(results),
                    }
                else:
                    stats = mem.get_statistics()
                    return {"query": query, "type": query_type, "statistics": stats}
        except Exception as e:
            return {"query": query, "type": query_type, "error": str(e)}

    async def _handle_explain_failure(self, arguments: dict) -> dict:
        """Explain the most recent failure."""
        task_id = arguments.get("task_id")
        try:
            from rosclaw.memory.interface import workspace_memory

            with workspace_memory("mcp") as mem:
                failure = mem.explain_last_failure(task_id=task_id)
                if failure:
                    return {
                        "status": "found",
                        "failure_id": failure.get("id"),
                        "failure_type": failure.get("failure_type"),
                        "root_cause": failure.get("root_cause"),
                        "recovery_hint": failure.get("recovery_hint"),
                        "sandbox_intervened": failure.get("sandbox_intervened"),
                    }
                return {"status": "not_found", "message": "No failure records found"}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    async def _handle_compile_asset_bundle(self, arguments: dict) -> dict:
        """Compile an Asset Bundle using Forge BundleCompiler."""
        sdk_doc = arguments.get("sdk_doc", "")
        bundle_name = arguments.get("bundle_name", "")
        staging = arguments.get("staging", True)
        try:
            from rosclaw.forge.bundle_compiler import BundleCompiler

            compiler = BundleCompiler()
            bundle = compiler.compile(sdk_doc, bundle_name)
            return {
                "status": "generated",
                "bundle_name": bundle_name,
                "staging": staging,
                "staging_ready": bundle.staging_ready,
                "production_ready": bundle.production_ready,
                "files": list(bundle.files.keys()),
                "validation": bundle.validation,
                "next_step": "Run critic validation before promoting to production",
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    async def run(self) -> None:
        await self.server.run_stdio_async()


def main() -> int:
    from rosclaw.mcp.server import main as serve_mcp

    return serve_mcp()


if __name__ == "__main__":
    raise SystemExit(main())
