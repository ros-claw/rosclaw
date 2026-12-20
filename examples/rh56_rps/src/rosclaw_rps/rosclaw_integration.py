"""ROSClaw-native integration layer for the RH56 RPS demo.

This module wires the existing RPS game logic into the ROSClaw runtime:

- EventBus / RuntimeBus for all key game events.
- PracticeCoordinator + PracticeRecorder for the data flywheel.
- SkillRegistry + SkillExecutor so the demo is executed as a ROSClaw skill.
- Optional SeekDB SQL backend for knowledge-plane persistence.

This entrypoint uses software controllers only. Physical RH56 operations
require a verified Robot Pack, an operator and the guarded daemon path.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

# ROSClaw runtime / practice / skill / memory
from rosclaw.body.resolver import BodyResolver
from rosclaw.core.event_bus import EventBus
from rosclaw.practice.config import (
    PracticeConfig,
    RecorderConfig,
    SeekDBConfig,
    SourceConfig,
    resolve_data_root,
)
from rosclaw.practice.coordinator import PracticeCoordinator
from rosclaw.practice.recorder import PracticeRecorder
from rosclaw.practice.schemas import PracticeEventEnvelope
from rosclaw.runtime.bus import RuntimeBus
from rosclaw.runtime.event import RuntimeEvent
from rosclaw.runtime.plugin import RuntimeSkillPlugin
from rosclaw.skill_manager.executor import SkillExecutor
from rosclaw.skill_manager.loader import SkillLoader
from rosclaw.skill_manager.registry import SkillRegistry
from rosclaw.storage.factory import StoreFactory, workspace_store

# RPS demo modules
from .demo_config import _referee_enabled, load_configs
from .game_engine import GameEngine
from .gesture_schema import GestureConfig, GestureExecutionResult, RPSRound
from .hand.gesture_executor import GestureExecutor, GestureVerifier
from .hand.rh56_controller import MockHandController

logger = logging.getLogger("rosclaw_rps.integration")


def _telemetry_summary(telemetry) -> dict[str, Any]:
    if telemetry is None:
        return {}
    currents = [v for v in telemetry.current_ma.values() if v is not None]
    forces = [abs(v) for v in telemetry.force_act.values() if v is not None]
    temps = [v for v in telemetry.temperature_c.values() if v is not None]
    return {
        "current_peak": max(currents) if currents else 0,
        "force_peak": max(forces) if forces else 0,
        "temperature_max": max(temps) if temps else 0,
    }


def _hand_telemetry_to_dict(telemetry) -> dict[str, Any]:
    """Convert a HandTelemetry snapshot to a JSON-serializable dict."""
    if telemetry is None:
        return {}
    return {
        "timestamp": telemetry.timestamp,
        "angle_actual": telemetry.angle_actual,
        "angle_set": telemetry.angle_set,
        "force_act": telemetry.force_act,
        "current_ma": telemetry.current_ma,
        "temperature_c": telemetry.temperature_c,
        "error": telemetry.error,
        "status": telemetry.status,
        "summary": _telemetry_summary(telemetry),
    }


def _gesture_summary(result: GestureExecutionResult) -> dict[str, Any]:
    return {
        "gesture_name": result.gesture_name,
        "command_success": result.command_success,
        "verified": result.verified,
        "failure_reason": result.failure_reason,
        "duration_s": round(result.duration_s, 3),
        "telemetry_summary": _telemetry_summary(result.telemetry),
    }


def _load_demo_skill_manifest(
    loader: SkillLoader, manifest_path: Path, local_skill_id: str
) -> None:
    """Load the demo's skill-package manifest into the SkillRegistry.

    The bundled ``skill.yaml`` uses the skill-PACKAGE schema
    (``kind: Skill`` + ``metadata``/``identity``/``execution``), while
    :class:`rosclaw.body.schema.SkillManifest` (used by ``load_skill_manifest``)
    is a flat body-requirements schema (``skill_id``/``requires``).  Translate
    the package format here instead of weakening the shared schema.

    The registry entry is registered under the demo's LOCAL skill id
    (``practice.skill_id``, e.g. ``rh56_rps``) — that is the name the
    SkillExecutor and the runtime plugin handler are wired to.  The canonical
    package id (``identity.skill_id``, e.g. ``ros-claw/rh56_rps``) is kept in
    the entry metadata.
    """
    import yaml

    from rosclaw.body.schema import SkillManifest
    from rosclaw.skill_manager.registry import SkillEntry

    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    if "skill_id" in data and "kind" not in data:
        loader.load_skill_manifest(manifest_path)
        return
    metadata = data.get("metadata", {}) if isinstance(data, dict) else {}
    identity = data.get("identity", {}) if isinstance(data, dict) else {}
    manifest = SkillManifest(
        skill_id=local_skill_id,
        skill_version=str(metadata.get("version") or "1.0.0"),
        display_name=str(metadata.get("display_name") or metadata.get("name") or ""),
        schema_version=str(data.get("schema_version") or "rosclaw.skill.v1"),
        requires=dict(data.get("requires") or {}),
        degradation_policy=dict(data.get("degradation_policy") or {}),
        runtime_policy=dict(data.get("runtime_policy") or {}),
    )
    # Wrap in a SkillEntry exactly like SkillLoader.load_skill_manifest does.
    entry = SkillEntry(
        name=manifest.skill_id,
        description=manifest.display_name or manifest.skill_id,
        skill_type="programmed",
        metadata={
            "manifest_path": str(manifest_path),
            "manifest": manifest.to_dict(),
            "package_skill_id": str(identity.get("skill_id") or ""),
            "package_name": str(identity.get("package_name") or ""),
        },
        version=manifest.skill_version,
        requirements=manifest.requires,
    )
    loader.registry.register(entry)


class RosclawRpsSession:
    """Owns the ROSClaw runtime objects for one RPS demo run."""

    def __init__(self, config_dir: Path, rosclaw_config: dict[str, Any]):
        self.config_dir = Path(config_dir)
        self.rosclaw_config = rosclaw_config
        self.gestures: dict[str, GestureConfig] = {}
        self.referee_gestures: dict[str, GestureConfig] = {}
        self.demo_config: dict[str, Any] = {}
        self._load_demo_configs()

        self.event_bus: EventBus | None = None
        self.runtime_bus: RuntimeBus | None = None
        self.recorder: PracticeRecorder | None = None
        self.coordinator: PracticeCoordinator | None = None
        self.registry: SkillRegistry | None = None
        self.skill_executor: SkillExecutor | None = None
        self.seekdb_client: Any | None = None
        self._skill_handler: RpsSkillHandler | None = None

    def _load_demo_configs(self) -> None:
        self.gestures, self.referee_gestures, self.demo_config = load_configs(self.config_dir)

    @property
    def robot_id(self) -> str:
        return self.rosclaw_config.get("practice", {}).get("robot_id", "rh56_rps_robot")

    @property
    def skill_id(self) -> str:
        return self.rosclaw_config.get("practice", {}).get("skill_id", "rh56_rps")

    @property
    def task_id(self) -> str | None:
        return self.rosclaw_config.get("practice", {}).get("task_id")

    def initialize(self) -> None:
        """Initialize the full ROSClaw runtime stack."""
        resolver = BodyResolver(workspace=self.config_dir)
        body = resolver.get_effective_body(recompile_if_stale=False)
        pc = self.rosclaw_config.get("practice", {})
        if pc.get("body_id", body.body_instance_id) != body.body_instance_id:
            raise ValueError("practice.body_id does not match the demo Body")

        mem_cfg = self.rosclaw_config.get("memory", {})
        seekdb_cfg = self.rosclaw_config.get("seekdb", {})

        # SeekDB backend -----------------------------------------------------
        backend = mem_cfg.get("backend", "memory")
        if backend not in {"memory", "seekdb", "mysql"}:
            raise ValueError("Configure memory.backend as seekdb or memory")
        if seekdb_cfg.get("enabled") or backend != "memory":
            self.seekdb_client = workspace_store()
        else:
            self.seekdb_client = StoreFactory.create_structured_store(backend="memory")
        self.seekdb_client.connect()

        # Buses --------------------------------------------------------------
        self.event_bus = EventBus()
        self.runtime_bus = RuntimeBus(event_bus=self.event_bus)

        # Recorder -----------------------------------------------------------
        data_root = str(resolve_data_root(pc.get("data_root")))
        recorder_cfg = RecorderConfig(**self.rosclaw_config.get("practice", {}).get("recorder", {}))
        self.recorder = PracticeRecorder(
            self.runtime_bus,
            data_root=data_root,
            publish_to_event_bus=True,
            auto_start_on_skill=True,
            config=recorder_cfg,
        )
        self.recorder.initialize()

        # Coordinator --------------------------------------------------------
        practice_config = PracticeConfig(
            body_id=body.body_instance_id,
            mock=True,
            robot_id=pc.get("robot_id", "rh56_rps_robot"),
            robot_type=pc.get("robot_type", "dual_rh56"),
            task_id=pc.get("task_id", "rh56_rps"),
            task_name=pc.get("task_name", "RH56 Rock-Paper-Scissors"),
            skill_id=pc.get("skill_id", "rh56_rps"),
            session_name=pc.get("session_name"),
            data_root=data_root,
            sources=SourceConfig(**pc.get("sources", {})),
            recorder=RecorderConfig(**pc.get("recorder", {})),
            seekdb=SeekDBConfig(**pc.get("seekdb", {})),
            publish_to_event_bus=True,
            event_bus=self.event_bus,
        )
        self.coordinator = PracticeCoordinator(
            config=practice_config,
            runtime_bus=self.runtime_bus,
            recorder=self.recorder,
        )
        self.coordinator.initialize()

        # Skill registry -----------------------------------------------------
        self.registry = SkillRegistry(event_bus=self.event_bus)
        self.registry.initialize()

        manifest_path = self.config_dir / self.rosclaw_config.get(
            "skill_manifest", "skills/rh56_rps.skill.yaml"
        )
        loader = SkillLoader(self.registry)
        if manifest_path.exists():
            _load_demo_skill_manifest(loader, manifest_path, self.skill_id)
        else:
            loader.create_programmed_skill(
                self.skill_id,
                "RH56 Rock-Paper-Scissors demo skill",
                handler=None,
            )

        # Runtime handler ----------------------------------------------------
        self._skill_handler = RpsSkillHandler(self)
        handlers = RuntimeSkillPlugin()
        handlers.register(self.skill_id, self._skill_handler.run)

        # Skill executor -----------------------------------------------------
        self.skill_executor = SkillExecutor(
            event_bus=self.event_bus,
            registry=self.registry,
            seekdb_client=self.seekdb_client,
            body_resolver=resolver,
            runtime_plugin=handlers,
        )
        self.skill_executor.initialize()

        logger.info("RosclawRpsSession initialized for skill %s", self.skill_id)

    def start(self) -> None:
        if self.recorder is not None:
            self.recorder.start()
        if self.coordinator is not None:
            self.coordinator.start()

    def stop(self) -> None:
        if self.coordinator is not None:
            try:
                self.coordinator.stop()
            except Exception:
                logger.exception("Coordinator stop failed")
        if self.recorder is not None:
            try:
                self.recorder.stop()
            except Exception:
                logger.exception("Recorder stop failed")
        if self.skill_executor is not None:
            try:
                self.skill_executor.stop()
            except Exception:
                logger.exception("SkillExecutor stop failed")
        if self.registry is not None:
            try:
                self.registry.stop()
            except Exception:
                logger.exception("Registry stop failed")
        if self.seekdb_client is not None:
            try:
                self.seekdb_client.disconnect()
            except Exception:
                logger.exception("SeekDB disconnect failed")

    @property
    def active_practice_id(self) -> str | None:
        if self.coordinator is not None and self.coordinator.session is not None:
            return self.coordinator.session.practice_id
        return None

    def run_skill(self, parameters: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.skill_executor is None:
            raise RuntimeError("Session not initialized")
        return self.skill_executor.execute(self.skill_id, parameters=parameters)


class RpsSkillHandler:
    """Runtime handler for the ``rh56_rps`` skill.

    Runs mock rounds with session-local handlers and Practice events.
    """

    def __init__(self, session: RosclawRpsSession):
        self.session = session
        self._telemetry_thread: threading.Thread | None = None
        self._telemetry_stop: threading.Event | None = None
        self._telemetry_lock = threading.Lock()
        self._telemetry_executors: tuple[Any | None, Any | None] = (None, None)

    @property
    def runtime_bus(self) -> RuntimeBus:
        return self.session.runtime_bus  # type: ignore[return-value]

    @property
    def coordinator(self) -> PracticeCoordinator:
        return self.session.coordinator  # type: ignore[return-value]

    def _telemetry_config(self) -> tuple[bool, float]:
        recorder = self.session.recorder
        if recorder is None:
            return False, 0.0
        cfg = recorder.config
        return cfg.telemetry_enabled, cfg.telemetry_hz

    def _start_telemetry(self, executor: Any, ref_executor: Any | None) -> None:
        enabled, hz = self._telemetry_config()
        if not enabled or hz <= 0:
            return
        self._stop_telemetry()
        with self._telemetry_lock:
            self._telemetry_executors = (executor, ref_executor)
        self._telemetry_stop = threading.Event()
        self._telemetry_thread = threading.Thread(
            target=self._telemetry_loop,
            args=(hz,),
            name="rps_telemetry",
            daemon=True,
        )
        self._telemetry_thread.start()
        logger.debug("Started RPS telemetry sampler at %.1f Hz", hz)

    def _stop_telemetry(self) -> None:
        if self._telemetry_stop is not None:
            self._telemetry_stop.set()
        if self._telemetry_thread is not None and self._telemetry_thread.is_alive():
            self._telemetry_thread.join(timeout=2.0)
            if self._telemetry_thread.is_alive():
                logger.warning("Telemetry sampler thread did not stop cleanly")
        with self._telemetry_lock:
            self._telemetry_executors = (None, None)
        self._telemetry_thread = None
        self._telemetry_stop = None

    def _telemetry_loop(self, hz: float) -> None:
        interval = 1.0 / hz
        stop_event = self._telemetry_stop
        assert stop_event is not None
        while not stop_event.wait(interval):
            try:
                with self._telemetry_lock:
                    executor, ref_executor = self._telemetry_executors
                iter_start = time.time()
                right = self._read_hand_telemetry(executor, "right")
                left = self._read_hand_telemetry(ref_executor, "left")
                payload: dict[str, Any] = {
                    "timestamp": time.time(),
                    "practice_id": self._practice_id(),
                }
                if right:
                    payload["right"] = right
                if left:
                    payload["left"] = left
                if right or left:
                    self._emit_runtime(
                        "rps.telemetry",
                        payload,
                        source="rps_demo",
                        tags=["rps", "telemetry", "joint_state"],
                    )
                # Pace to the configured rate: the wait at the top of the
                # loop alone would add the ~0.2 s of serial work on top of
                # the interval (5 Hz configured -> 2.4 Hz effective).
                elapsed = time.time() - iter_start
                if elapsed < interval:
                    stop_event.wait(interval - elapsed)
            except Exception:
                logger.exception("Telemetry sampler iteration failed")

    @staticmethod
    def _read_hand_telemetry(executor: Any | None, label: str) -> dict[str, Any] | None:
        if executor is None or not hasattr(executor, "hand"):
            return None
        try:
            telemetry = executor.hand.read_telemetry()
            return _hand_telemetry_to_dict(telemetry)
        except Exception as exc:
            logger.debug("Failed to read %s hand telemetry: %s", label, exc)
            return None

    def _practice_id(self) -> str:
        return self.session.active_practice_id or "unknown"

    def _emit_runtime(
        self,
        event_type: str,
        payload: dict[str, Any],
        source: str = "rps_demo",
        tags: list[str] | None = None,
    ) -> None:
        self.runtime_bus.publish(
            RuntimeEvent(
                type=event_type,
                source=source,
                robot=self.session.robot_id,
                payload=payload,
                metadata={
                    "source": "runtime",
                    "tags": tags or [event_type],
                    "trace_id": self._practice_id(),
                    "task_id": self.session.task_id,
                    "skill_id": self.session.skill_id,
                },
            )
        )

    def _emit_practice(
        self,
        event_type: str,
        payload: dict[str, Any],
        source: str = "agent",
        tags: list[str] | None = None,
    ) -> None:
        practice_id = self._practice_id()
        self.coordinator.emit_event(
            PracticeEventEnvelope(
                practice_id=practice_id,
                robot_id=self.session.robot_id,
                source=source,
                event_type=event_type,
                payload=payload,
                tags=tags or [event_type],
                trace_id=practice_id,
                task_id=self.session.task_id,
                skill_id=self.session.skill_id,
            )
        )

    def run(self, parameters: dict[str, Any]) -> dict[str, Any]:
        mode = parameters.get("mode", "mock")
        if mode != "mock":
            return {
                "status": "blocked",
                "message": "This example supports mock mode only. Use a verified RH56 Robot Pack through rosclawd for hardware.",
            }
        rounds = parameters.get("rounds")
        if rounds is None:
            rounds = self.session.demo_config["demo"]["rounds"]
        auto = parameters.get("auto", False)
        if type(rounds) is not int or rounds <= 0 or type(auto) is not bool:
            return {"status": "blocked", "message": "Require positive rounds and boolean auto"}

        self._emit_runtime(
            "rps.run.started",
            {"mode": mode, "rounds": rounds, "auto": auto, "headless": True},
            source="rps_demo",
            tags=["rps", "run", "started"],
        )

        try:
            summary = self._run_mock(rounds=rounds, auto=auto)
        except Exception as exc:
            logger.exception("RPS skill run failed")
            self._emit_runtime(
                "rps.run.failed",
                {"mode": mode, "error": str(exc)},
                source="rps_demo",
                tags=["rps", "run", "failed"],
            )
            return {"status": "error", "mode": mode, "error": str(exc)}
        finally:
            self._stop_telemetry()

        complete = (
            summary.get("rounds_total") == rounds
            and summary.get("valid_rounds") == rounds
            and summary.get("robot_gesture_verified_rate") == 1
        )
        self._emit_practice(
            "rps.run.summary",
            {"mode": mode, "summary": summary},
            source="agent",
            tags=["rps", "run", "summary"],
        )
        self._emit_runtime(
            "rps.run.completed" if complete else "rps.run.failed",
            {"mode": mode, "summary": summary},
            source="rps_demo",
            tags=["rps", "run", "completed"],
        )
        return {
            "status": "success" if complete else "error",
            "mode": mode,
            "summary": summary,
            "hardware_actions_executed": 0,
            "execution_mode": "MOCK",
            "usable_for_real_execution": False,
            **({} if complete else {"error": "Incomplete or unverified mock rounds"}),
        }

    # ------------------------------------------------------------------
    # Mock mode
    # ------------------------------------------------------------------
    def _run_mock(self, rounds: int, auto: bool) -> dict[str, Any]:
        demo = self.session.demo_config
        gestures = self.session.gestures
        referee_gestures = self.session.referee_gestures

        hand = MockHandController()
        executor = GestureExecutor(hand, gestures, GestureVerifier())
        ref_executor: GestureExecutor | None = None
        if _referee_enabled(demo):
            ref_executor = GestureExecutor(
                MockHandController(), referee_gestures, GestureVerifier()
            )

        self._start_telemetry(executor, ref_executor)

        from .vision.hand_gesture_recognizer import KeyboardRecognizer, MockRecognizer

        recognizer = MockRecognizer() if auto else KeyboardRecognizer()
        engine = GameEngine()
        rounds_played: list[RPSRound] = []

        self._execute_and_emit(executor, "ready")
        if ref_executor:
            self._execute_and_emit(ref_executor, "left_ready")

        for i in range(rounds):
            round_id = engine.new_round_id()
            self._emit_practice(
                "rps.round.started",
                {"round_id": round_id, "sequence": i + 1, "total": rounds},
                tags=["rps", "round"],
            )

            if not self._wait_for_start(auto):
                break

            commit = engine.commit_robot_choice(round_id)
            self._emit_runtime(
                "rps.robot_choice_committed",
                {
                    "round_id": round_id,
                    "robot_choice": commit.robot_choice,
                    "commit_hash": commit.commit_hash,
                },
                tags=["rps", "robot", "commit"],
            )

            pred = recognizer.predict(None)
            self._emit_runtime(
                "rps.human.gesture_detected",
                {
                    "round_id": round_id,
                    "label": pred.label,
                    "confidence": pred.confidence,
                },
                tags=["rps", "human"],
            )

            robot_result = self._execute_and_emit(executor, commit.robot_choice)
            round_obj = engine.resolve_round(round_id, commit, pred, robot_result)

            result_gesture = engine.result_gesture_map.get(round_obj.result, "error")
            self._execute_and_emit(executor, result_gesture)
            if ref_executor:
                self._execute_and_emit(
                    ref_executor,
                    round_obj.referee_gesture,
                    event_type="rps.referee.gesture_executed",
                )

            rounds_played.append(round_obj)
            self._emit_practice(
                "rps.round.resolved",
                {"round": round_obj.to_dict()},
                tags=["rps", "round", "resolved"],
            )

        self._execute_and_emit(executor, "error")
        if ref_executor:
            self._execute_and_emit(ref_executor, "left_error")

        return engine.summary(rounds_played)

    def _wait_for_start(self, auto: bool) -> bool:
        if auto:
            return True
        try:
            input("Press Enter to start next round (Ctrl-C to quit)...")
            return True
        except (EOFError, KeyboardInterrupt):
            return False

    def _execute_and_emit(
        self,
        executor: GestureExecutor,
        name: str,
        event_type: str = "rps.gesture.executed",
    ) -> GestureExecutionResult:
        result = executor.execute(name)
        self._emit_runtime(
            event_type,
            _gesture_summary(result),
            source="rps_demo",
            tags=["rps", "gesture", name],
        )
        if result.command_success is not True or result.verified is not True:
            raise RuntimeError(f"Mock gesture {name} unverified")
        return result
