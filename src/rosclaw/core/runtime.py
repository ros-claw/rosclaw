"""ROSClaw Runtime - Central Orchestrator

The Runtime is the OS kernel of ROSClaw. It:
1. Owns the EventBus (all communication flows through it)
2. Manages all grounding engines (firewall, memory, practice, swarm, skill)
3. Provides the AgentRuntime with a unified interface to the physical world
4. Handles lifecycle coordination across all modules

Architecture:
    Agent Runtime (LLM/MCP)
         |
         v
    ROSClaw Runtime (this file)
    |-- EventBus
    |-- FirewallValidator (Action Grounding)
    |-- MemoryInterface (Experience Grounding)
    |-- UnifiedTimeline (Timeline Grounding)
    |-- SwarmRuntimeManager (Collaboration Grounding)
    |-- SkillManager (Skill Grounding)
    |-- EURDFParser (Physical Grounding)
    |-- MCPDrivers (Hardware abstraction)
         |
         v
    Physical World (Robot)
"""

import contextlib
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from rosclaw.core.event_bus import Event, EventBus, EventPriority
from rosclaw.core.lifecycle import LifecycleMixin, LifecycleState
from rosclaw.firstboot.workspace import get_rosclaw_home

if TYPE_CHECKING:
    from rosclaw.kernel.action_gateway import DispatchAdmission
    from rosclaw.sense.collectors.base import BodyStateCollector

logger = logging.getLogger("rosclaw.core.runtime")


def _seekdb_http_url_from_env() -> str | None:
    """Resolve the HTTP bridge URL without treating SQL DSNs as HTTP endpoints."""
    dedicated = os.environ.get("ROSCLAW_PRACTICE_HTTP_ADAPTER_URL")
    if dedicated:
        return dedicated
    legacy = os.environ.get("ROSCLAW_SEEKDB_URL")
    if legacy and legacy.lower().startswith(("http://", "https://")):
        return legacy
    return None


@dataclass
class RuntimeConfig:
    """Configuration for ROSClaw Runtime."""

    workspace_home: str | None = field(default_factory=lambda: os.environ.get("ROSCLAW_HOME"))
    robot_id: str = "rosclaw_default"
    robot_model_path: str | None = None
    robot_zoo_path: str | None = None
    default_eurdf_robot: str | None = "ur5e"
    enable_firewall: bool = True
    enable_memory: bool = True
    enable_practice: bool = True
    enable_swarm: bool = False
    enable_skill_manager: bool = True
    enable_knowledge: bool = True  # KnowledgeInterface (KNOW module)
    enable_how: bool = True  # HeuristicEngine (HOW module)
    # PR-DF-08 (flywheel §23): wire the RecoveryLoop into the Runtime
    # lifecycle.  The loop only learns from verified physics outcomes;
    # REAL recovery still flows through the full gateway path (§24).
    enable_recovery_loop: bool = True
    # Versioned Know/How integration. ``disabled`` preserves the legacy
    # adapters as a rollback path; v2 never receives Memory's store.
    knowledge_v2_mode: str = field(
        default_factory=lambda: os.environ.get("ROSCLAW_KNOWLEDGE_MODE", "disabled")
    )
    know_url: str | None = field(default_factory=lambda: os.environ.get("ROSCLAW_KNOW_URL"))
    know_api_key: str | None = field(default_factory=lambda: os.environ.get("ROSCLAW_KNOW_API_KEY"))
    knowledge_timeout: float = 15.0
    know_store_mode: str = field(
        default_factory=lambda: os.environ.get("ROSCLAW_KNOW_STORE_MODE", "embedded")
    )
    know_store_path: str | None = field(
        default_factory=lambda: os.environ.get("ROSCLAW_KNOW_SEEKDB_PATH")
    )
    enable_auto: bool = True  # Self-Evolution Control Plane (AUTO module)
    # PR-DF-13 (flywheel §39): Darwin evaluation pressure as a first-class
    # Runtime module.  Off by default — benchmarks are expensive.
    enable_darwin: bool = False
    darwin: Any = None  # rosclaw.config.DarwinConfig | dict | None (PR-DF-18)
    enable_provider: bool = True
    enable_data_plane: bool = True
    enable_sandbox: bool = True
    joint_dof: int = 6
    sampling_rate_hz: int = 1000
    safety_level: str = "MODERATE"  # STRICT | MODERATE | LENIENT
    timeline_output_dir: str = "./practice_data"
    enable_mcap: bool = False
    # Knowledge-store backend for Memory/Knowledge/HOW/Auto modules.
    # Supported: "memory" (ephemeral), "sqlite" (local file), "mysql" (SeekDB/OceanBase SQL).
    # Default matches the canonical firstboot/rosclaw.yaml path so Runtime behavior is
    # consistent whether a config file is present or not.
    seekdb_backend: str = "sqlite"
    seekdb_path: str = field(
        default_factory=lambda: str(get_rosclaw_home() / "data" / "memory" / "knowledge.sqlite")
    )
    # SQL DSN for sqlite/mysql knowledge-store backends.
    # Examples: "sqlite:///home/user/.rosclaw/memory/knowledge.sqlite"
    #           "mysql://root@127.0.0.1:2881/rosclaw"
    seekdb_url: str | None = field(default_factory=lambda: os.environ.get("ROSCLAW_SEEKDB_URL"))
    # HTTP URL for the optional rosclaw_practice SeekDB bridge (ExperienceCommitter).
    # This is NOT a SQL DSN; it targets the rosclaw_practice HTTP adapter.
    seekdb_http_url: str | None = field(default_factory=_seekdb_http_url_from_env)
    seekdb_fallback_dir: str = field(
        default_factory=lambda: os.environ.get(
            "ROSCLAW_SEEKDB_FALLBACK_DIR",
            str(get_rosclaw_home() / "data" / "practice" / "fallback"),
        )
    )
    embodied_memory: Any | None = None  # powermem.EmbodiedMemory instance
    providers_dir: str | None = None  # Directory to scan for provider.yaml files
    # GPU model microservice endpoints (auto-registered as HTTP providers)
    gpu_sam3_endpoint: str | None = None  # e.g. "http://localhost:8001"
    gpu_vggt_endpoint: str | None = None  # e.g. "http://localhost:8002"
    gpu_minicpm_endpoint: str | None = None  # e.g. "http://localhost:8003"
    gpu_cosmos_endpoint: str | None = None  # e.g. "http://localhost:8004"
    event_bus: Any | None = None  # External EventBus instance
    # HOW service client (optional). When set, Runtime talks to a local/private
    # rosclaw-how HTTP service instead of the built-in HeuristicEngine.
    how_url: str | None = field(default_factory=lambda: os.environ.get("ROSCLAW_HOW_URL"))
    how_api_key: str | None = field(default_factory=lambda: os.environ.get("ROSCLAW_HOW_API_KEY"))
    how_timeout: float = 10.0
    how_fallback_to_local: bool = True
    # KNOW optional integration with private rosclaw_know curated registry.
    know_curated_registry_enabled: bool = field(
        default_factory=lambda: (
            os.environ.get("ROSCLAW_KNOW_CURATED_REGISTRY_ENABLED", "").lower()
            in ("1", "true", "yes", "on")
        )
    )
    # Sense / BodySense module configuration
    enable_sense: bool = True
    sense_collector: str = "unconfigured"
    sense_update_hz: float = 1.0
    sense_robot_profile: str | None = None
    sense_thresholds_path: str | None = None
    sense_replay_path: str | None = None
    sense_ros2_topics: dict[str, dict[str, Any]] | None = None
    sense_ros2_use_sim_time: bool = False
    # Truthful sandbox execution configuration.
    sandbox_engine: str = "mujoco"
    sandbox_world_id: str = "empty"
    sandbox_artifact_root: str | None = None
    # Storage-layer tunables (Phase 1+).  Keys: pool_size, vector_enabled,
    # outbox_enabled, outbox_max_records, outbox_flush_interval_sec.
    # PR-DF-18 (phase-II §15): canonical form is the typed StorageConfig;
    # a dict (or None) is folded once by __post_init__ via
    # rosclaw.config.compat, together with the flat seekdb_* fields above.
    storage: Any = None
    # Typed canonical configs (PR-DF-18 §15.2).  ``None`` means "derive
    # from the legacy flat fields"; an explicitly passed model always wins.
    knowledge: Any = None  # rosclaw.config.KnowledgeConfig | dict | None
    evolution: Any = None  # rosclaw.config.EvolutionConfig | dict | None
    # Persist all EventBus events to ~/.rosclaw/events/live.jsonl for dashboard tail
    enable_event_persistence: bool = True
    # Structured ROSClaw Trace. Model/tool I/O is redacted by default.
    enable_tracing: bool = True
    trace_capture_mode: str = field(
        default_factory=lambda: os.environ.get("ROSCLAW_TRACE_MODE", "standard")
    )
    trace_queue_size: int = 4096
    trace_rotate_mb: float = 64.0
    trace_home: str | None = None

    def __post_init__(self) -> None:
        """Fold legacy shapes into the typed configs exactly once (PR-DF-18 §15.4).

        After this runs, Runtime internals read ONLY the typed models
        (``storage.structured.*``, ``knowledge.*``, ``evolution.*``,
        ``darwin.*``).  The legacy flat fields are then mirrored FROM the
        typed models so pre-DF-18 readers keep observing consistent values.
        """
        from rosclaw.config import (
            normalize_darwin_config,
            normalize_evolution_config,
            normalize_knowledge_config,
            normalize_storage_config,
        )

        self.storage = normalize_storage_config(self.storage, legacy=self)
        self.knowledge = normalize_knowledge_config(self.knowledge, legacy=self)
        self.evolution = normalize_evolution_config(self.evolution, legacy=self)
        self.darwin = normalize_darwin_config(self.darwin, legacy=self)

        # Mirror back onto the legacy flat fields (ADR-0010 compat).
        self.seekdb_backend = self.storage.structured.backend
        if self.storage.structured.path:
            self.seekdb_path = self.storage.structured.path
        self.seekdb_url = self.storage.structured.dsn
        self.know_store_mode = self.knowledge.store_mode
        self.know_store_path = self.knowledge.store_path
        self.enable_knowledge = self.knowledge.enabled
        self.enable_auto = self.evolution.enabled
        self.enable_darwin = self.darwin.enabled


class Runtime(LifecycleMixin):
    """
    Central runtime orchestrator for ROSClaw.

    This is the main entry point for the ROSClaw OS. It coordinates
    all grounding engines and provides a unified interface for
    agent runtimes to interact with the physical world.
    """

    def __init__(self, config: RuntimeConfig | None = None, event_bus: EventBus | None = None):
        super().__init__()
        self.config = config or RuntimeConfig()

        # Core infrastructure: accept external EventBus or create one
        self.event_bus = event_bus or self.config.event_bus or EventBus()
        self._event_sink: Any | None = None
        from rosclaw.observability.tracer import get_tracer

        self._tracer = get_tracer(self.event_bus)
        self._trace_exporter: Any | None = None
        from rosclaw.kernel import ActionGateway

        self._action_gateway = ActionGateway(event_bus=self.event_bus, tracer=self._tracer)

        # Grounding engines (initialized on demand)
        self._firewall: Any | None = None
        self._memory: Any | None = None
        self._practice: Any | None = None
        self._swarm: Any | None = None
        self._skill_manager: Any | None = None
        self._knowledge: Any | None = None
        self._knowledge_v2: Any | None = None
        self._knowledge_v2_manager: Any | None = None
        self._knowledge_batch: Any | None = None
        self._knowledge_assets: Any | None = None
        self._how: Any | None = None
        self._auto: Any | None = None
        self._sense: Any | None = None
        self._e_urdf: Any | None = None
        self._robot_profile: Any | None = None
        self._sandbox: Any | None = None
        self._episode_recorder: Any | None = None
        self._sandbox_practice_bridge: Any | None = None
        self._seekdb_bridge: Any | None = None
        self._data_plane: Any | None = None  # DataPlaneContext (PR-DF-03)
        self._memory_repository: Any | None = None  # Memory v2 canonical (PR-DF-05)
        self._memory_gate: Any | None = None
        self._projection_worker: Any | None = None  # PR-DF-07
        self._recovery_loop: Any | None = None  # PR-DF-08
        self._knowledge_usage_tracker: Any | None = None  # PR-DF-10
        self._memory_insights: Any | None = None  # PR-DF-11
        self._darwin: Any | None = None  # PR-DF-13
        self._lineage: Any | None = None  # PR-DF-14
        self._receipt_projector: Any | None = None
        self._memory_distillation: Any | None = None  # PR-DF-16B
        self._mcp_drivers: dict[str, Any] = {}
        self._emergency_stop_receipts: dict[str, Any] = {}
        self._emergency_stop_latched = False
        self._emergency_stop_generation = 0

        # Provider layer
        self._provider_registry: Any | None = None
        self._capability_router: Any | None = None
        self._guard_pipeline: Any | None = None

        # Internal state
        self._modules: list[LifecycleMixin] = []

        # Module lifecycle lock
        import threading

        self._module_lock = threading.RLock()
        self._emergency_stop_lock = threading.RLock()

    def _do_initialize(self) -> None:
        """Initialize all enabled grounding engines."""
        logger.info(f"Initializing ROSClaw Runtime for {self.config.robot_id}")
        workspace_home = (
            Path(self.config.workspace_home).expanduser().resolve()
            if self.config.workspace_home
            else get_rosclaw_home().expanduser().resolve()
        )
        default_home = get_rosclaw_home().expanduser().resolve()
        structured_cfg = self.config.storage.structured
        if Path(structured_cfg.path).expanduser().resolve() == (
            default_home / "data" / "memory" / "knowledge.sqlite"
        ):
            structured_cfg.path = str(workspace_home / "data" / "memory" / "knowledge.sqlite")
            # keep the legacy mirror consistent for pre-DF-18 readers
            self.config.seekdb_path = structured_cfg.path
        if Path(self.config.seekdb_fallback_dir).expanduser().resolve() == (
            default_home / "data" / "practice" / "fallback"
        ):
            self.config.seekdb_fallback_dir = str(workspace_home / "data" / "practice" / "fallback")
        timeline_output_dir = (
            workspace_home / "data" / "practice"
            if self.config.timeline_output_dir == "./practice_data"
            else Path(self.config.timeline_output_dir).expanduser().resolve()
        )

        # PR-DF-03 (ADR-0009 §2): the data plane is assembled exactly once.
        # Modules receive their parts from the context by dependency
        # injection; the bare ``seekdb`` local below is kept ONLY so the
        # pre-DF-03 call sites in this method stay readable, and always
        # points at ``data_plane.structured_store``.
        if self.config.enable_data_plane:
            self._data_plane = self._create_data_plane(workspace_home)
        data_plane = self._data_plane or SimpleNamespace(
            structured_store=None,
            memory_retrieval=None,
            memory_projection=None,
            practice_sink=None,
        )

        # Legacy store shared by Memory, Auto, SkillManager, and rollback-only
        # Know/How adapters. Know/How v2 never receives this object.
        seekdb: Any | None = data_plane.structured_store

        # Initialize EventBus subscriptions for internal coordination
        self._setup_internal_subscriptions()

        # Attach persistent JSONL sink so dashboards can tail live events
        if self.config.enable_event_persistence:
            from rosclaw.core.event_sink import JsonlEventSink

            self._event_sink = JsonlEventSink(home=workspace_home)
            self._event_sink.attach(self.event_bus)

        # Trace persistence has its own bounded writer thread: observation
        # cannot block a provider, sandbox, or robot-control call.
        if self.config.enable_tracing:
            from rosclaw.observability.exporters.jsonl import JsonlTraceExporter
            from rosclaw.observability.schema import ObservabilityConfig

            try:
                trace_config = ObservabilityConfig(
                    enabled=True,
                    capture_mode=self.config.trace_capture_mode,
                    home=self.config.trace_home or str(workspace_home),
                    queue_size=self.config.trace_queue_size,
                    rotate_mb=self.config.trace_rotate_mb,
                )
                self._trace_exporter = JsonlTraceExporter(
                    home=trace_config.home,
                    filename=trace_config.filename,
                    queue_size=trace_config.queue_size,
                    rotate_mb=trace_config.rotate_mb,
                )
                self._tracer.configure(trace_config, exporters=[self._trace_exporter])
            except Exception as exc:  # noqa: BLE001
                logger.warning("Trace persistence unavailable; keeping live spans only: %s", exc)
                self._tracer.configure(ObservabilityConfig(enabled=True), exporters=[])
        else:
            from rosclaw.observability.schema import ObservabilityConfig

            self._tracer.configure(ObservabilityConfig(enabled=False), exporters=[])

        # Initialize Physical Grounding (e-URDF)
        self._load_e_urdf()

        # Initialize Action Grounding (FirewallValidator)
        if self.config.enable_firewall and self._e_urdf is not None:
            try:
                from rosclaw.firewall.validator import FirewallValidator

                self._firewall = FirewallValidator(
                    robot_model=self._e_urdf.get_model(),
                    event_bus=self.event_bus,
                    mujoco_model_path=self.config.robot_model_path,
                    safety_level=self.config.safety_level,
                    tracer=self._tracer,
                )
                self._modules.append(self._firewall)
                logger.info("Action Grounding (FirewallValidator) initialized")
            except ImportError as e:
                logger.info(f"FirewallValidator not available: {e}")

        if self.config.enable_sandbox:
            self._setup_sandbox(workspace_home)

        # Initialize Body Sense (after e-URDF/Sandbox, before SkillManager)
        if self.config.enable_sense:
            try:
                from rosclaw.sense.config import SenseConfig
                from rosclaw.sense.runtime import SenseRuntime

                self._sense = SenseRuntime(
                    config=SenseConfig(
                        robot_id=self.config.robot_id,
                        collector=self.config.sense_collector,
                        robot_profile=self.config.sense_robot_profile,
                        thresholds_path=self.config.sense_thresholds_path,
                        replay_path=self.config.sense_replay_path,
                        update_hz=self.config.sense_update_hz,
                        extra={
                            "ros2_topics": self.config.sense_ros2_topics,
                            "ros2_use_sim_time": self.config.sense_ros2_use_sim_time,
                        },
                    ),
                    event_bus=self.event_bus,
                )
                self._modules.append(self._sense)
                logger.info("Body Sense (SenseRuntime) initialized")
            except ImportError as e:
                logger.info(f"Sense module not available: {e}")

        # Initialize Experience Grounding (Memory)
        if self.config.enable_memory:
            try:
                from rosclaw.memory.interface import MemoryInterface

                retrieval_facade = data_plane.memory_retrieval
                self._memory = MemoryInterface(
                    robot_id=self.config.robot_id,
                    event_bus=self.event_bus,
                    seekdb_client=seekdb,
                    embodied_memory=self.config.embodied_memory,
                    retrieval_facade=retrieval_facade,
                )
                # PR-DF-05 (flywheel §12-14): the canonical Memory write path
                # — MemoryItem -> WriteGate -> Repository over the SAME
                # structured store.  Built once here; failures degrade to the
                # legacy experience_graph projection only.
                self._memory_repository = None
                self._memory_gate = None
                try:
                    from rosclaw.memory.gate import MemoryWriteGate
                    from rosclaw.memory.repository import MemoryRepository

                    if data_plane.structured_store is not None:
                        self._memory_repository = MemoryRepository(
                            data_plane.structured_store,
                            projection=data_plane.memory_projection,
                        )
                        self._memory_gate = MemoryWriteGate(self._memory_repository)
                except Exception as gate_exc:  # noqa: BLE001
                    logger.info("Memory canonical write path unavailable: %s", gate_exc)
                # PR-DF-16B (phase-II §5.12): normal session closes now
                # distill into Memory 2.0 automatically (async, queued).
                self._memory_distillation = None
                if self._memory_repository is not None and self._memory_gate is not None:
                    try:
                        from rosclaw.memory.distillation_service import (
                            MemoryDistillationService,
                        )

                        self._memory_distillation = MemoryDistillationService(
                            self.event_bus,
                            self._memory_repository,
                            self._memory_gate,
                            lineage=self._lineage,
                        )
                        self._memory_distillation.subscribe()
                        logger.info("Memory distillation service subscribed")
                    except Exception as distill_exc:  # noqa: BLE001
                        logger.info("Memory distillation unavailable: %s", distill_exc)
                self._modules.append(self._memory)
                if self._sense is not None:
                    self._memory.set_sense_runtime(self._sense)
                em_label = "+EmbodiedMemory" if self.config.embodied_memory else "SeekDB-only"
                logger.info(f"Experience Grounding (Memory) initialized [{em_label}]")
            except ImportError as e:
                logger.info(f"Memory module not available: {e}")

        # Initialize Timeline Grounding (UnifiedTimeline)
        if self.config.enable_practice:
            try:
                from rosclaw.practice.timeline import UnifiedTimeline

                self._practice = UnifiedTimeline(
                    robot_id=self.config.robot_id,
                    event_bus=self.event_bus,
                    output_dir=str(timeline_output_dir),
                    enable_mcap=self.config.enable_mcap,
                )
                self._modules.append(self._practice)
                logger.info("Timeline Grounding (UnifiedTimeline) initialized")
            except ImportError as e:
                logger.info(f"UnifiedTimeline not available: {e}")

            # Practice event sink + outbox come from the data plane (PR-DF-03).
            self._seekdb_bridge = data_plane.practice_sink
            seekdb_bridge = self._seekdb_bridge

            # Initialize EpisodeRecorder for artifact management
            try:
                from rosclaw.practice.episode_recorder import EpisodeRecorder

                self._episode_recorder = EpisodeRecorder(
                    robot_id=self.config.robot_id,
                    event_bus=self.event_bus,
                    artifact_base_dir=str(workspace_home / "artifacts"),
                    seekdb_bridge=seekdb_bridge,
                    sense_runtime=self._sense,
                )
                self._modules.append(self._episode_recorder)
                logger.info("EpisodeRecorder initialized")
            except ImportError as e:
                logger.info(f"EpisodeRecorder not available: {e}")

            try:
                from rosclaw.practice.bridges import SandboxPracticeBridge

                self._sandbox_practice_bridge = SandboxPracticeBridge(
                    robot_id=self.config.robot_id,
                    event_bus=self.event_bus,
                    output_dir=str(timeline_output_dir),
                )
                self._modules.append(self._sandbox_practice_bridge)
                logger.info("SandboxPracticeBridge initialized")
            except ImportError as e:
                logger.info(f"SandboxPracticeBridge not available: {e}")

            # Initialize Critic for automatic success detection
            try:
                from rosclaw.critic.basic_critic import BasicCritic

                self._critic = BasicCritic(
                    robot_id=self.config.robot_id,
                    event_bus=self.event_bus,
                )
                self._modules.append(self._critic)
                logger.info("Critic (BasicCritic) initialized")
            except ImportError as e:
                logger.info(f"Critic not available: {e}")

        # Initialize Collaboration Grounding (Swarm)
        if self.config.enable_swarm:
            try:
                from rosclaw.swarm.manager import SwarmRuntimeManager

                self._swarm = SwarmRuntimeManager(event_bus=self.event_bus)
                self._modules.append(self._swarm)
                logger.info("Collaboration Grounding (Swarm) initialized")
            except ImportError as e:
                logger.info(f"Swarm module not available: {e}")

        # Initialize Skill Grounding (SkillManager)
        if self.config.enable_skill_manager:
            try:
                from rosclaw.skill_manager.executor import SkillExecutor
                from rosclaw.skill_manager.registry import SkillRegistry

                registry = SkillRegistry(event_bus=self.event_bus)
                self._skill_manager = SkillExecutor(
                    self.event_bus,
                    registry,
                    seekdb_client=seekdb,
                    sense_interface=self._sense,
                    tracer=self._tracer,
                )
                self._modules.append(registry)
                self._modules.append(self._skill_manager)
                logger.info("Skill Grounding (SkillManager) initialized")
            except ImportError as e:
                logger.info(f"SkillManager module not available: {e}")

        knowledge_cfg = self.config.knowledge
        v2_mode = str(knowledge_cfg.mode).casefold().strip()
        if v2_mode not in {"disabled", "service", "inprocess"}:
            logger.warning("Invalid knowledge_v2_mode=%r; disabling v2", v2_mode)
            v2_mode = "disabled"
        if v2_mode != "disabled" and (knowledge_cfg.enabled or self.config.enable_how):
            try:
                from rosclaw.knowledge import KnowledgeFacade
                from rosclaw.knowledge.service_manager import (
                    KnowledgeServiceConfig,
                    KnowledgeServiceManager,
                )

                know_path = knowledge_cfg.store_path or str(
                    workspace_home / "data" / "know" / "seekdb"
                )
                # PR-DF-09 (flywheel §28): Knowledge keeps its own logical
                # store, but the federation coordinates are now actually
                # passed — shared ID/lineage/evidence references resolve
                # against the Runtime's data plane instead of env defaults.
                federation: dict[str, Any] = {}
                if self._data_plane is not None and self._data_plane.structured_store is not None:
                    federation["memory_path"] = structured_cfg.path
                    dsn = structured_cfg.dsn
                    if dsn:
                        from urllib.parse import urlparse

                        db = urlparse(str(dsn)).path.lstrip("/")
                        if db:
                            federation["memory_database"] = db
                federation["practice_path"] = str(workspace_home / "data" / "practice")
                service_config = KnowledgeServiceConfig(
                    mode=v2_mode,
                    know_url=knowledge_cfg.url,
                    how_url=self.config.how_url,
                    know_api_key=knowledge_cfg.api_key or "",
                    how_api_key=self.config.how_api_key or "",
                    timeout=knowledge_cfg.timeout,
                    know_store_mode=knowledge_cfg.store_mode,
                    know_store_path=know_path,
                    **federation,
                )
                self._knowledge_v2_manager = KnowledgeServiceManager(service_config)
                self._knowledge_v2 = KnowledgeFacade(
                    self._knowledge_v2_manager, event_bus=self.event_bus
                )
                # PR-DF-10 (flywheel §29-31): automatic ReferencePack → Advice
                # → Receipt → Feedback loop; conservative verdicts only.
                try:
                    from rosclaw.knowledge.usage_ledger import KnowledgeUsageLedger
                    from rosclaw.knowledge.usage_tracker import KnowledgeUsageTracker

                    # PR-DF-21 (§32): durable usage observation when a
                    # structured store exists; None keeps DF-10 behavior.
                    usage_ledger = (
                        KnowledgeUsageLedger(data_plane.structured_store)
                        if data_plane.structured_store is not None
                        else None
                    )
                    self._knowledge_usage_tracker = KnowledgeUsageTracker(
                        self.event_bus, self._knowledge_v2, usage_ledger=usage_ledger
                    )
                    self._knowledge_usage_tracker.subscribe()
                except Exception as track_exc:  # noqa: BLE001
                    logger.info("Knowledge usage tracker unavailable: %s", track_exc)
                logger.info(
                    "Knowledge v2 orchestration initialized (mode=%s, federation=%s)",
                    v2_mode,
                    sorted(federation),
                )
            except Exception as exc:  # noqa: BLE001 - optional integration
                logger.warning("Knowledge v2 initialization degraded: %s", exc)

        # Rollback-only local KnowledgeInterface. v2 never receives Memory's store.
        if knowledge_cfg.enabled and v2_mode == "disabled":
            try:
                from rosclaw.knowledge.legacy.interface import KnowledgeInterface
                from rosclaw.knowledge.legacy.storage import seed_knowledge_graph

                # Modules take the data plane's structured store explicitly
                # (PR-DF-18 §15.6 — no bare `seekdb` compat locals); the
                # Memory-held client is the same object when a data plane
                # exists, and stays the fallback when it does not.
                structured_store = data_plane.structured_store or (
                    getattr(self._memory, "seekdb_client", None)
                    if self._memory is not None
                    else None
                )
                self._knowledge = KnowledgeInterface(
                    robot_id=self.config.robot_id,
                    event_bus=self.event_bus,
                    seekdb_client=structured_store,
                    use_rosclaw_know_registry=knowledge_cfg.curated_registry_enabled,
                    memory_interface=self._memory,
                )
                self._modules.append(self._knowledge)
                logger.info("Knowledge Grounding (KnowledgeInterface) initialized")
                # Seed knowledge_graph with baseline data
                if structured_store is not None:
                    seed_knowledge_graph(structured_store)

                # Spawn KnowledgeBatchEngine + AssetsLoader.  Both
                # are inert when rosclaw-know is not installed; failures
                # here MUST NOT kill the runtime — the query side keeps
                # working with its hard-coded fallback patterns.
                try:
                    from rosclaw.knowledge.legacy.batch_engine import KnowledgeBatchEngine

                    self._knowledge_batch = KnowledgeBatchEngine(
                        runtime=self,
                        assets_path="data/knowledge_assets",
                    )
                    self._modules.append(self._knowledge_batch)
                    logger.info(
                        "Knowledge Batch Engine initialized (active=%s)",
                        self._knowledge_batch.is_active,
                    )
                except Exception as e:  # noqa: BLE001
                    logger.info(f"KnowledgeBatchEngine not initialized: {e}")

                try:
                    from rosclaw.knowledge.legacy.assets_loader import AssetsLoader

                    self._knowledge_assets = AssetsLoader(
                        runtime=self,
                        assets_path="data/knowledge_assets",
                    )
                    self._modules.append(self._knowledge_assets)
                    logger.info("Knowledge AssetsLoader initialized")
                except Exception as e:  # noqa: BLE001
                    logger.info(f"AssetsLoader not initialized: {e}")
            except ImportError as e:
                logger.info(f"Knowledge module not available: {e}")

        # Rollback-only local How path. How v2 is advisory through KnowledgeFacade.
        if self.config.enable_how and v2_mode == "disabled":
            try:
                structured_store = data_plane.structured_store or (
                    getattr(self._memory, "seekdb_client", None)
                    if self._memory is not None
                    else None
                )
                self._how = self._create_how_engine(structured_store)
                if self._how is not None:
                    self._modules.append(self._how)
            except Exception as e:  # noqa: BLE001
                logger.info(f"Heuristic grounding not available: {e}")

        # PR-DF-11 (flywheel §25-27): the publisher half of
        # rosclaw.memory.insight — recurring failures with proven recoveries
        # become typed insights that Auto turns into memory-guided Proposals.
        self._memory_insights = None
        if self._memory is not None and data_plane.structured_store is not None:
            try:
                from rosclaw.memory.insights import MemoryInsightService

                self._memory_insights = MemoryInsightService(
                    self.event_bus,
                    data_plane.structured_store,
                    robot_id=self.config.robot_id,
                    failure_threshold=self.config.evolution.trigger_failure_threshold,
                    lineage_repository=self._lineage,
                )
                self._memory_insights.subscribe()
            except Exception as exc:  # noqa: BLE001
                logger.info("MemoryInsightService not available: %s", exc)

        # PR-DF-08 (flywheel §23): the RecoveryLoop closes
        # failure → hint → retry → VERIFIED physics outcome → rule efficacy.
        # It only learns — it never dispatches motion, and REAL recovery
        # proposals still re-enter through the ActionGateway/permit path
        # (§24), so the safety control plane is never bypassed.
        self._recovery_loop = None
        if (
            self.config.enable_how
            and self.config.enable_recovery_loop
            and self._memory is not None
            and self._how is not None
        ):
            try:
                from rosclaw.how.recovery_loop import RecoveryLoop

                self._recovery_loop = RecoveryLoop(self.event_bus, self._memory, self._how)
                self._recovery_loop.subscribe()
                logger.info("RecoveryLoop subscribed (How recovery learning active)")
            except Exception as exc:  # noqa: BLE001
                logger.info("RecoveryLoop not available: %s", exc)

        # Initialize Auto Self-Evolution Control Plane
        if self.config.evolution.enabled:
            try:
                from rosclaw.evolution.orchestrator.plugin import AutoPlugin

                # Evolution state goes to the data plane's structured store
                # when one exists (LocalStore degrades to its spool, DF-12);
                # the Memory-held client is the same object, or the fallback.
                structured_store = data_plane.structured_store or (
                    getattr(self._memory, "seekdb_client", None)
                    if self._memory is not None
                    else None
                )
                auto_storage = "hybrid" if structured_store is not None else "local"
                self._auto = AutoPlugin(
                    config={
                        "local_store_path": str(workspace_home / "data" / "auto"),
                        "storage_backend": auto_storage,
                    },
                    event_bus=self.event_bus,
                    seekdb_client=structured_store,
                    skill_registry=getattr(self._skill_manager, "registry", None)
                    if self._skill_manager
                    else None,
                    sense_runtime=self._sense,
                    lineage_repository=self._lineage,
                )
                self._modules.append(self._auto)
                logger.info("Self-Evolution Control Plane (Auto) initialized")
            except ImportError as e:
                logger.info(f"Auto module not available: {e}")

        # PR-DF-13 (flywheel §39-40): Darwin enters the Runtime lifecycle,
        # sharing the event bus and the data plane's structured store so
        # Evolution experiments land as darwin_benchmarks rows with full
        # provenance.  Off by default.
        self._darwin = None
        if self.config.darwin.enabled:
            try:
                from rosclaw.darwin.plugin import DarwinPlugin

                self._darwin = DarwinPlugin(
                    config={
                        "default_seeds": self.config.darwin.seeds,
                        "default_episodes": self.config.darwin.episodes,
                    },
                    event_bus=self.event_bus,
                    seekdb_client=data_plane.structured_store,
                )
                self._modules.append(self._darwin)
                logger.info("Darwin evaluation plane initialized")
            except ImportError as e:
                logger.info(f"Darwin module not available: {e}")

        # Initialize Provider Layer (Capability Router + Guard)
        if self.config.enable_provider:
            try:
                from rosclaw.provider.core.registry import ProviderRegistry
                from rosclaw.provider.core.router import CapabilityRouter
                from rosclaw.provider.guard.action_guard import ActionGuard
                from rosclaw.provider.guard.pipeline import GuardPipeline
                from rosclaw.provider.guard.schema_guard import SchemaGuard

                self._provider_registry = ProviderRegistry(event_bus=self.event_bus)
                self._guard_pipeline = GuardPipeline()
                self._guard_pipeline.add(SchemaGuard())
                self._guard_pipeline.add(ActionGuard())
                # Create router early so it's always available even if
                # some provider registrations fail downstream.
                self._capability_router = CapabilityRouter(
                    self._provider_registry, tracer=self._tracer
                )
                # Register providers — non-fatal if individual steps fail
                try:
                    self._register_builtin_providers()
                except Exception as e:
                    logger.info(f"Built-in provider registration warning: {e}")
                try:
                    self._register_robot_capabilities()
                except Exception as e:
                    logger.info(f"Robot capability registration warning: {e}")
                try:
                    self._load_external_providers()
                except Exception as e:
                    logger.info(f"External provider loading warning: {e}")
                logger.info("Provider Layer (Registry + Router + Guard) initialized")
            except Exception as e:
                logger.info(f"Provider layer not available: {e}")

        # Initialize all module lifecycles
        for module in self._modules:
            if isinstance(module, LifecycleMixin):
                module.initialize()

        if self._sandbox is not None:
            from rosclaw.kernel import ExecutionMode

            self._action_gateway.register_executor(
                "sandbox.reach",
                ExecutionMode.SIMULATION,
                self._sandbox.execute_action,
            )
            self._action_gateway.register_executor(
                "sandbox.reach",
                ExecutionMode.FIXTURE,
                self._sandbox.execute_action,
            )

        logger.info("Initialization complete")

    def _setup_sandbox(self, workspace_home: Path) -> None:
        try:
            from rosclaw.sandbox.runtime_adapter import SandboxRuntimeAdapter

            robot_id = self.config.robot_id
            with contextlib.suppress(Exception):
                from rosclaw.runtime.eurdf_loader import RobotRegistry

                profile = RobotRegistry().get(robot_id)
                if profile is not None:
                    robot_id = profile.robot_id
            self._sandbox = SandboxRuntimeAdapter(
                config={
                    "engine": self.config.sandbox_engine,
                    "world_id": self.config.sandbox_world_id,
                    "robot_id": robot_id,
                    "artifact_root": self.config.sandbox_artifact_root
                    or str(workspace_home / "artifacts" / "sandbox"),
                },
                event_bus=self.event_bus,
                e_urdf_model=self._e_urdf,
                runtime=self,
            )
            self._modules.append(self._sandbox)
            logger.info("Sandbox (Digital Twin + Physics) initialized")
        except ImportError as exc:
            logger.info("Sandbox not available: %s", exc)

    def _create_data_plane(self, workspace_home: Any) -> Any:
        """Assemble the :class:`DataPlaneContext` exactly once (PR-DF-03).

        Every piece is best-effort: a data-plane failure must never take the
        robot down (ADR-0009 §4) — the affected field stays None and the
        corresponding module degrades exactly as it did before this context
        existed.
        """
        from rosclaw.storage.context import DataPlaneContext

        ctx = DataPlaneContext()
        try:
            ctx.structured_store = self._create_seekdb_client()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Data plane: structured store unavailable: %s", exc)
        store = ctx.structured_store
        retrieval_cfg = self.config.storage.retrieval
        outbox_cfg = self.config.storage.outbox
        http_url = self.config.seekdb_http_url
        if outbox_cfg.enabled and (http_url or (store is not None and retrieval_cfg.enabled)):
            from rosclaw.storage.outbox import OutboxStore

            path = outbox_cfg.path or str(workspace_home / "storage" / "outbox.sqlite")
            try:
                ctx.outbox = OutboxStore(db_path=path, max_records=outbox_cfg.max_records)
                ctx.outbox.connect()
            except Exception as exc:  # noqa: BLE001
                if ctx.outbox is not None:
                    ctx.outbox.close()
                    ctx.outbox = None
                logger.warning("Data plane: configured outbox unavailable: %s", exc)
        if store is not None:
            try:
                # PR-MEM-5: unified retrieval facade — the canonical ACTIVE
                # index serves Memory/KNOW/HOW queries when the knowledge
                # backend is native SeekDB; the SQLite store is the declared
                # lexical fallback.  Construction never loads model weights
                # and never fails memory init.
                from rosclaw.memory.runtime_retrieval import build_retrieval_facade
                from rosclaw.memory.seekdb_client import SQLiteStructuredStore
                from rosclaw.storage.seekdb_native import SeekDBRetrievalStore
                from rosclaw.storage.versioned_projection import ActiveProjection

                if isinstance(store, SeekDBRetrievalStore):
                    ctx.retrieval_store = store
                    ctx.memory_projection = ActiveProjection(store)
                sqlite = store if isinstance(store, SQLiteStructuredStore) else None
                if ctx.retrieval_store is not None or sqlite is not None:
                    ctx.memory_retrieval = build_retrieval_facade(
                        native_store=ctx.retrieval_store, sqlite_store=sqlite
                    )
            except Exception as facade_exc:  # noqa: BLE001
                logger.info("Retrieval facade not available: %s", facade_exc)
            # PR-DF-07 (flywheel §17-18): when the structured store is the
            # SQLite source of truth and a retrieval backend is configured,
            # maintain the native SeekDB retrieval projection of
            # memory_items — rebuildable, never the source of truth.  All
            # best-effort: a missing pyseekdb or a dead native store leaves
            # the fields None and changes nothing else.
            try:
                from rosclaw.memory.seekdb_client import SQLiteStructuredStore as _SQLite

                if retrieval_cfg.enabled and isinstance(store, _SQLite):
                    from rosclaw.storage.seekdb_native import SeekDBEmbeddedRetrievalStore
                    from rosclaw.storage.seekdb_projection import (
                        PROJECTION_TARGET,
                        MemoryRetrievalProjection,
                        MemoryRetrievalProjectionCommitter,
                    )

                    native_path = retrieval_cfg.path or str(workspace_home / "data" / "seekdb")
                    ctx.retrieval_store = SeekDBEmbeddedRetrievalStore(path=native_path)
                    projection_outbox = ctx.outbox
                    if projection_outbox is not None:
                        # Target-filtered worker: drains ONLY projection
                        # records off the shared outbox (the practice
                        # bridge's worker owns its own target), so the two
                        # pipelines never race each other's rows.
                        from rosclaw.storage.outbox import OutboxWorker

                        self._projection_worker = OutboxWorker(
                            projection_outbox,
                            MemoryRetrievalProjectionCommitter(
                                ctx.retrieval_store, source_store=store
                            ),
                            target=PROJECTION_TARGET,
                            name="memory-projection-worker",
                            interval_sec=outbox_cfg.flush_interval_sec,
                            batch_size=outbox_cfg.batch_size,
                        )
                        self._projection_worker.start()
                    # Preserve the durable delivery choice when an explicitly
                    # configured outbox cannot open. The source still commits
                    # canonical memory, which can be rebuilt into the index.
                    if not outbox_cfg.enabled or projection_outbox is not None:
                        ctx.memory_projection = MemoryRetrievalProjection(
                            ctx.retrieval_store, outbox=projection_outbox, source_store=store
                        )
                        logger.info(
                            "Memory retrieval projection: native SeekDB at %s (outbox=%s)",
                            native_path,
                            projection_outbox is not None,
                        )
            except Exception as proj_exc:  # noqa: BLE001
                logger.info("Memory retrieval projection not available: %s", proj_exc)
        # PR-DF-14 (flywheel §21/§36): receipt projection + lineage graph.
        # Async index only — the authorization path never consults it.
        try:
            from rosclaw.storage.lineage import LineageRepository
            from rosclaw.storage.receipts import ReceiptProjector

            if ctx.structured_store is not None:
                self._lineage = LineageRepository(ctx.structured_store)
                self._receipt_projector = ReceiptProjector(
                    self.event_bus, ctx.structured_store, lineage=self._lineage
                )
                self._receipt_projector.subscribe()
        except Exception as exc:  # noqa: BLE001
            logger.info("Receipt projection unavailable: %s", exc)
        if http_url and (not outbox_cfg.enabled or ctx.outbox is not None):
            try:
                from rosclaw.practice.seekdb_bridge import SeekDBBridge

                ctx.practice_sink = SeekDBBridge(
                    seekdb_url=http_url,
                    fallback_dir=self.config.seekdb_fallback_dir,
                    outbox=ctx.outbox,
                    outbox_interval_sec=outbox_cfg.flush_interval_sec,
                    outbox_batch_size=outbox_cfg.batch_size,
                )
                logger.info("SeekDBBridge initialized at %s", http_url)
            except ImportError as e:
                logger.info(f"rosclaw_practice not installed, SeekDB integration disabled: {e}")
            except Exception as e:
                logger.warning(f"SeekDBBridge initialization failed: {e}")
        return ctx

    def _create_seekdb_client(self) -> Any:
        """Create the legacy Memory/Auto/Skill store (not the Know v2 store).

        Delegates to :class:`rosclaw.storage.factory.StoreFactory` so backend
        selection, URL validation, and future pooling/vector extensions live in
        one place.
        """
        from rosclaw.storage.factory import StoreFactory

        structured = self.config.storage.structured
        client = StoreFactory.create_structured_store(
            backend=structured.backend,
            url=structured.dsn,
            path=structured.path,
            pool_size=structured.pool_size,
            vector_enabled=self.config.storage.retrieval.enabled,
        )
        capabilities = StoreFactory.capabilities(client)
        logger.info(
            "Knowledge store backend: %s (persistent=%s, vector=%s)",
            type(client).__name__,
            capabilities["persistent"],
            capabilities["vector"],
        )
        return client

    def _create_how_engine(self, seekdb: Any | None) -> Any | None:
        """Return a HOW engine: HowClient when configured, else HeuristicEngine."""
        if self.config.how_url:
            try:
                from rosclaw.how.client import HowClient

                client = HowClient(
                    self.config.how_url,
                    api_key=self.config.how_api_key,
                    timeout=self.config.how_timeout,
                )
                self._run_async(client.initialize())
                logger.info(
                    "Heuristic Grounding (HowClient) initialized at %s", self.config.how_url
                )
                return client
            except Exception as exc:  # noqa: BLE001
                logger.warning("HowClient initialization failed: %s", exc)
                if not self.config.how_fallback_to_local:
                    return None
                logger.info("Falling back to local HeuristicEngine")

        if seekdb is None:
            logger.info("HeuristicEngine skipped: no SeekDB client (memory not enabled)")
            return None

        from rosclaw.how.engine import HeuristicEngine

        engine = HeuristicEngine(
            seekdb_client=seekdb,
            knowledge_interface=self._knowledge,
            event_bus=self.event_bus,
            sense_runtime=self._sense,
            memory_interface=self._memory,
        )
        self._run_async(engine.initialize())
        self._run_async(engine.seed_defaults())
        logger.info("Heuristic Grounding (HeuristicEngine) initialized")
        return engine

    def _do_start(self) -> None:
        """Start all modules."""
        logger.info("Starting all modules...")
        with self._module_lock:
            for module in self._modules:
                if isinstance(module, LifecycleMixin) and module.is_ready:
                    module.start()
        self.event_bus.publish(
            Event(
                topic="runtime.status",
                payload={"state": "running", "robot_id": self.config.robot_id},
                source="runtime",
                priority=EventPriority.HIGH,
            )
        )
        logger.info("All modules started")

    def _do_stop(self) -> None:
        """Stop all modules gracefully."""
        logger.info("Shutting down...")
        if self._event_sink is not None:
            self._event_sink.close()
            self._event_sink = None
        # PR-DF-16B: drain + stop the distillation worker first.
        if self._memory_distillation is not None:
            try:
                self._memory_distillation.unsubscribe()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Distillation unsubscribe failed (non-fatal): %s", exc)
            self._memory_distillation = None
        # PR-DF-14: receipt projector off the bus.
        if self._receipt_projector is not None:
            try:
                self._receipt_projector.unsubscribe()
            except Exception as exc:  # noqa: BLE001
                logger.warning("ReceiptProjector unsubscribe failed (non-fatal): %s", exc)
            self._receipt_projector = None
        # PR-DF-11: insight service off the bus.
        if self._memory_insights is not None:
            try:
                self._memory_insights.unsubscribe()
            except Exception as exc:  # noqa: BLE001
                logger.warning("MemoryInsightService unsubscribe failed (non-fatal): %s", exc)
            self._memory_insights = None
        # PR-DF-10: usage tracker off the bus.
        if self._knowledge_usage_tracker is not None:
            try:
                self._knowledge_usage_tracker.unsubscribe()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Usage tracker unsubscribe failed (non-fatal): %s", exc)
            self._knowledge_usage_tracker = None
        # PR-DF-08: RecoveryLoop off the bus first (no learning mid-shutdown).
        if self._recovery_loop is not None:
            try:
                self._recovery_loop.unsubscribe()
            except Exception as exc:  # noqa: BLE001
                logger.warning("RecoveryLoop unsubscribe failed (non-fatal): %s", exc)
            self._recovery_loop = None
        # PR-DF-07: flush + stop the projection worker before the bridge.
        if self._projection_worker is not None:
            try:
                self._projection_worker.flush(timeout=5.0)
                self._projection_worker.stop()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Projection worker stop failed (non-fatal): %s", exc)
            self._projection_worker = None
        # Close SeekDB bridge (and any owned outbox worker) before stopping modules.
        if self._seekdb_bridge is not None and hasattr(self._seekdb_bridge, "close"):
            try:
                self._seekdb_bridge.close()
            except Exception as exc:
                logger.warning("SeekDBBridge close failed (non-fatal): %s", exc)
            self._seekdb_bridge = None
        if self._data_plane is not None and self._data_plane.outbox is not None:
            try:
                self._data_plane.outbox.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Data plane outbox close failed: %s", exc)
        if self._knowledge_v2_manager is not None:
            try:
                self._knowledge_v2_manager.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Knowledge v2 close failed (non-fatal): %s", exc)
            self._knowledge_v2_manager = None
        self.event_bus.publish(
            Event(
                topic="runtime.status",
                payload={"state": "shutting_down", "robot_id": self.config.robot_id},
                source="runtime",
                priority=EventPriority.CRITICAL,
            )
        )
        # Stop in reverse order
        with self._module_lock:
            for module in reversed(self._modules):
                if isinstance(module, LifecycleMixin):
                    module.stop()
        if self._tracer is not None:
            self._tracer.close()
            self._trace_exporter = None
        logger.info("Shutdown complete")

    def _setup_internal_subscriptions(self) -> None:
        """Set up internal EventBus subscriptions for runtime coordination."""
        self.event_bus.subscribe("safety.violation", self._on_safety_violation)
        self.event_bus.subscribe("agent.command", self._on_agent_command)
        self.event_bus.subscribe("robot.emergency_stop", self._on_emergency_stop)
        self.event_bus.subscribe("firewall.action_blocked", self._on_firewall_action_blocked)
        self.event_bus.subscribe("rosclaw.sandbox.episode.failed", self._on_sandbox_episode_failed)
        self.event_bus.subscribe("rosclaw.sandbox.action.blocked", self._on_sandbox_action_blocked)
        self.event_bus.subscribe(
            "rosclaw.runtime.execution.failed", self._on_runtime_execution_failed
        )
        # Auto-sync critic judgments to Memory for closed-loop experience retention
        self.event_bus.subscribe("rosclaw.critic.judgment", self._on_critic_judgment)
        # Route capability requests from MCPHub through Provider layer via EventBus
        self.event_bus.subscribe("agent.capability.request", self._on_capability_request)

    def _on_safety_violation(self, event: Event) -> None:
        """Handle safety violation events."""
        logger.info(f"SAFETY VIOLATION: {event.payload}")
        self.request_emergency_stop(
            str(event.payload),
            request_id=event.event_id,
            source="safety.violation",
        )

    def _on_firewall_action_blocked(self, event: Event) -> None:
        """Handle firewall action blocked: query heuristic recovery.

        When Firewall blocks an agent command, this handler queries the
        HeuristicEngine for a recovery suggestion and publishes it on
        the EventBus so the agent can attempt recovery before escalating.
        """
        if self._how is None:
            return
        if event.payload.get("recovery_owner") == "runtime.closed_loop":
            return
        try:
            request_id = event.payload.get("request_id", "")
            violations = event.payload.get("violations", [])
            error_log = "; ".join(v.get("description", "") for v in violations)
            recovery = self._run_async(
                self._how.suggest_recovery(error_log, context={"request_id": request_id})
            )
            if recovery:
                from rosclaw.how.recovery import RecoveryFormatter

                payload = RecoveryFormatter.to_event_payload(
                    recovery, request_id=request_id, source="heuristic_engine"
                )
                self.event_bus.publish(
                    Event(
                        topic="heuristic.recovery_suggested",
                        payload=payload,
                        source="runtime",
                        priority=EventPriority.HIGH,
                    )
                )
                logger.info(f"Heuristic recovery suggested for {request_id}: {recovery['action']}")
        except Exception as e:
            logger.info(f"Heuristic recovery failed: {e}")

    def _run_async(self, coro):
        """Run an async coroutine from a sync context.

        Delegates to ``rosclaw.core.async_utils.run_sync`` so we never call
        ``asyncio.run`` from inside an already-running event loop.
        """
        from rosclaw.core.async_utils import run_sync

        return run_sync(coro)

    def _on_sandbox_episode_failed(self, event: Event) -> None:
        """Handle sandbox episode failure: generate recovery hint."""
        if self._how is None:
            return
        try:
            from rosclaw.how.recovery import RecoveryEngine

            failure_type = event.payload.get("failure_type", "")
            request_id = event.payload.get("request_id", "")
            re = RecoveryEngine(self._how)
            hint = self._run_async(
                re.generate_recovery_hint(
                    failure_type,
                    context={"request_id": request_id, "source": "sandbox"},
                    sources=["sandbox_episode"],
                    request_id=request_id,
                    previous_scores=event.payload.get("previous_scores"),
                    current_iteration=event.payload.get("current_iteration"),
                )
            )
            if hint:
                payload = re.format_for_eventbus(hint, request_id=request_id)
                self.event_bus.publish(
                    Event(
                        topic="rosclaw.how.recovery_hint.generated",
                        payload=payload,
                        source="runtime",
                        priority=EventPriority.HIGH,
                    )
                )
                logger.info(
                    f"RecoveryHint generated for sandbox failure {request_id}: {hint['hint']}"
                )
        except Exception as e:
            logger.info(f"RecoveryHint generation failed: {e}")

    def _on_sandbox_action_blocked(self, event: Event) -> None:
        """Handle sandbox action blocked: generate recovery hint."""
        if self._how is None:
            return
        try:
            from rosclaw.how.recovery import RecoveryEngine

            failure_type = event.payload.get("reason", "")
            request_id = event.payload.get("request_id", "")
            re = RecoveryEngine(self._how)
            hint = self._run_async(
                re.generate_recovery_hint(
                    failure_type,
                    context={"request_id": request_id, "source": "sandbox"},
                    sources=["sandbox_action"],
                    request_id=request_id,
                    previous_scores=event.payload.get("previous_scores"),
                    current_iteration=event.payload.get("current_iteration"),
                )
            )
            if hint:
                payload = re.format_for_eventbus(hint, request_id=request_id)
                self.event_bus.publish(
                    Event(
                        topic="rosclaw.how.recovery_hint.generated",
                        payload=payload,
                        source="runtime",
                        priority=EventPriority.HIGH,
                    )
                )
                logger.info(
                    f"RecoveryHint generated for blocked action {request_id}: {hint['hint']}"
                )
        except Exception as e:
            logger.info(f"RecoveryHint generation failed: {e}")

    def _on_runtime_execution_failed(self, event: Event) -> None:
        """Handle runtime execution failure: generate recovery hint."""
        if self._how is None:
            return
        try:
            from rosclaw.how.recovery import RecoveryEngine

            failure_type = event.payload.get("error_type", "")
            request_id = event.payload.get("request_id", "")
            re = RecoveryEngine(self._how)
            hint = self._run_async(
                re.generate_recovery_hint(
                    failure_type,
                    context={"request_id": request_id, "source": "runtime"},
                    sources=["runtime_execution"],
                    request_id=request_id,
                    previous_scores=event.payload.get("previous_scores"),
                    current_iteration=event.payload.get("current_iteration"),
                )
            )
            if hint:
                payload = re.format_for_eventbus(hint, request_id=request_id)
                self.event_bus.publish(
                    Event(
                        topic="rosclaw.how.recovery_hint.generated",
                        payload=payload,
                        source="runtime",
                        priority=EventPriority.HIGH,
                    )
                )
                logger.info(
                    f"RecoveryHint generated for execution failure {request_id}: {hint['hint']}"
                )
        except Exception as e:
            logger.info(f"RecoveryHint generation failed: {e}")

    def _on_critic_judgment(self, event: Event) -> None:
        """Auto-sync critic judgment to Memory for experience retention.

        This closes the loop: Critic evaluates → Memory remembers →
        Future queries can recall "what happened" for similar tasks.
        """
        if self._memory is None:
            return
        try:
            payload = event.payload if isinstance(event.payload, dict) else {}
            episode_id = payload.get("episode_id", "unknown")
            status = payload.get("status", "UNKNOWN")
            reward = payload.get("reward", 0.0)
            reason = payload.get("reason", "")
            context = payload.get("context", {})

            # Extract skill_name from outcome inside context (BasicCritic passes full event payload as context)
            outcome = context.get("outcome", {}) if isinstance(context, dict) else {}
            skill_name = outcome.get("skill_name", "unknown")
            instruction = context.get("instruction", "") if isinstance(context, dict) else ""

            # Build tags for semantic search
            tags = [skill_name, self.config.robot_id, status.lower()]
            if reason:
                tags.append(reason.replace(" ", "_"))

            # PR-DF-05: the canonical write — CriticJudgment becomes an
            # evidence-backed MemoryItem through the WriteGate.  The legacy
            # store_experience call below stays as the compatibility
            # projection (Phase A of the experience_graph retirement, §15).
            self._store_critic_memory_item(
                episode_id=episode_id,
                status=status,
                reward=reward,
                reason=reason,
                skill_name=skill_name,
                instruction=instruction,
                tags=tags,
            )
            self._memory.store_experience(
                event_id=episode_id,
                event_type="praxis",
                instruction=instruction or f"{skill_name} task",
                outcome=status.lower(),
                duration_sec=0.0,
                error_details=reason if status != "SUCCESS" else None,
                tags=tags,
                metadata={
                    "critic_reward": reward,
                    "critic_status": status,
                    "skill_name": skill_name,
                    "auto_synced": True,
                    "source": "critic_judgment",
                },
            )
            logger.info(
                f"Critic judgment auto-synced to Memory: {episode_id} ({status}, r={reward})"
            )
        except Exception as e:
            logger.info(f"Critic judgment Memory sync failed (non-fatal): {e}")

    def _store_critic_memory_item(
        self,
        *,
        episode_id: str,
        status: str,
        reward: float,
        reason: str,
        skill_name: str,
        instruction: str,
        tags: list[str],
    ) -> str | None:
        """Write one critic judgment as an evidence-backed MemoryItem (PR-DF-05 §14).

        The WriteGate decides STORE/MERGE/UPDATE/IGNORE/QUARANTINE exactly as
        the session distiller's candidates; application mirrors
        ``distill_events``.  Idempotent: repository content-hash dedup makes
        a repeated judgment a no-op.  Returns the memory_id or None.
        """
        if self._memory_gate is None or self._memory_repository is None:
            return None
        try:
            from rosclaw.memory.models import MemoryItem, MemoryType

            failed = status != "SUCCESS"
            memory_type = MemoryType.FAILURE.value if failed else MemoryType.EPISODIC.value
            title = f"Critic: {skill_name} {status}" + (f" — {reason}" if failed and reason else "")
            document = (
                f"Critic judgment for skill '{skill_name}' (robot {self.config.robot_id}): "
                f"status={status} reward={reward}."
                + (f" Reason: {reason}." if reason else "")
                + (f" Instruction: {instruction}." if instruction else "")
            )
            item = MemoryItem(
                memory_type=memory_type,
                robot_id=self.config.robot_id,
                title=title,
                document=document,
                episode_id=episode_id,
                skill_id=skill_name if skill_name != "unknown" else None,
                outcome=status,
                reward=reward,
                failure_type=(reason or None) if failed else None,
                evidence_refs=[f"critic_result:{episode_id}"],
                tags=list(tags),
                metadata={
                    "source_event_type": "critic_judgment",
                    "evidence_type": "critic_result",
                    "source": "runtime_critic",
                },
            )
            decision = self._memory_gate.evaluate(item)
            if decision.decision == "STORE":
                return self._memory_repository.store(item)
            if decision.decision == "MERGE" and decision.target_memory_id:
                self._memory_repository.merge_into(decision.target_memory_id, item)
                return decision.target_memory_id
            if decision.decision == "UPDATE" and decision.target_memory_id:
                self._memory_repository.supersede(decision.target_memory_id, item)
                return decision.target_memory_id
            if decision.decision == "QUARANTINE":
                item.status = "quarantined"
                return self._memory_repository.store(item)
            return None  # IGNORE
        except Exception as exc:  # noqa: BLE001 — memory write never breaks the loop
            logger.info("Critic MemoryItem write failed (non-fatal): %s", exc)
            return None

    def _on_agent_command(self, event: Event) -> None:
        """Handle agent commands - route to appropriate module."""
        command = event.payload.get("action", "")
        logger.info(f"Agent command received: {command}")

    def _on_emergency_stop(self, event: Event) -> None:
        """Handle externally published emergency-stop requests."""
        payload = event.payload if isinstance(event.payload, dict) else {}
        if payload.get("runtime_managed"):
            return
        self.request_emergency_stop(
            str(payload.get("reason", "external emergency-stop event")),
            request_id=str(payload.get("request_id") or event.event_id),
            source=str(payload.get("source") or event.source),
        )

    def request_emergency_stop(
        self,
        reason: str,
        *,
        request_id: str | None = None,
        timeout_sec: float = 1.0,
        source: str = "runtime",
    ) -> Any:
        """Fan out an emergency stop and return evidence without optimistic claims."""
        from rosclaw.kernel import EmergencyStopReceipt, EmergencyStopStatus
        from rosclaw.kernel.contracts import utc_now

        stop_id = request_id or f"estop_{uuid.uuid4().hex}"
        with self._emergency_stop_lock:
            existing = self._emergency_stop_receipts.get(stop_id)
            if existing is not None:
                return existing

            requested_at = utc_now()
            targets = sorted(
                name
                for name, driver in self._mcp_drivers.items()
                if callable(getattr(driver, "emergency_stop", None))
            )
            self._emergency_stop_latched = True
            self._emergency_stop_generation += 1
            executor = (
                ThreadPoolExecutor(max_workers=len(targets), thread_name_prefix="rosclaw-estop")
                if targets
                else None
            )
            futures = (
                {name: executor.submit(self._mcp_drivers[name].emergency_stop) for name in targets}
                if executor is not None
                else {}
            )
            deadline = time.monotonic() + max(0.0, timeout_sec)
            # Synchronous event consumers must never delay dispatch to a stop target.
            self.event_bus.publish(
                Event(
                    topic="robot.emergency_stop",
                    payload={
                        "request_id": stop_id,
                        "reason": reason,
                        "source": source,
                        "targets": targets,
                        "runtime_managed": True,
                    },
                    source="runtime",
                    priority=EventPriority.CRITICAL,
                )
            )

            if not targets:
                receipt = EmergencyStopReceipt(
                    request_id=stop_id,
                    reason=reason,
                    requested_at=requested_at,
                    targets=[],
                    request_dispatched=False,
                    driver_acknowledged=False,
                    acknowledged_drivers=[],
                    unacknowledged_drivers=[],
                    physical_stop_observed=False,
                    observed_velocity=None,
                    observed_joint_velocity=None,
                    verification_source=None,
                    timeout=False,
                    timeout_sec=timeout_sec,
                    final_status=EmergencyStopStatus.FAILED,
                    errors=[
                        {
                            "code": "NO_STOP_TARGETS",
                            "message": "No registered driver exposes emergency_stop().",
                        }
                    ],
                )
                self._record_emergency_stop_receipt(receipt)
                return receipt

            acknowledged: list[str] = []
            unacknowledged: list[str] = []
            driver_results: dict[str, dict[str, Any]] = {}
            errors: list[dict[str, Any]] = []
            any_timeout = False

            for name, future in futures.items():
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    raw_result = future.result(timeout=remaining)
                    if isinstance(raw_result, dict):
                        result = dict(raw_result)
                    elif raw_result is not None and hasattr(raw_result, "to_dict"):
                        result = dict(raw_result.to_dict())
                    else:
                        result = {
                            "acknowledged": False,
                            "physical_stop_observed": False,
                            "note": "Driver returned no acknowledgement evidence.",
                        }
                except FutureTimeoutError:
                    any_timeout = True
                    result = {
                        "acknowledged": False,
                        "physical_stop_observed": False,
                        "timeout": True,
                    }
                    errors.append(
                        {
                            "code": "DRIVER_ACK_TIMEOUT",
                            "driver": name,
                            "message": f"Driver did not answer within {timeout_sec:.3f}s.",
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    result = {
                        "acknowledged": False,
                        "physical_stop_observed": False,
                        "error": str(exc),
                    }
                    errors.append(
                        {
                            "code": "DRIVER_STOP_FAILED",
                            "driver": name,
                            "message": str(exc),
                        }
                    )
                driver_results[name] = result
                if bool(result.get("acknowledged", False)):
                    acknowledged.append(name)
                else:
                    unacknowledged.append(name)

            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
            all_acknowledged = len(acknowledged) == len(targets)
            all_physically_observed = all(
                bool(driver_results[name].get("physical_stop_observed", False)) for name in targets
            )
            observed_velocity: float | None = None
            observed_joint_velocity: list[float] | None = None
            verification_sources: list[str] = []
            execution_modes: set[str] = set()
            for result in driver_results.values():
                if result.get("observed_velocity") is not None:
                    observed_velocity = float(result["observed_velocity"])
                if isinstance(result.get("observed_joint_velocity"), list):
                    observed_joint_velocity = [
                        float(value) for value in result["observed_joint_velocity"]
                    ]
                if result.get("verification_source"):
                    verification_sources.append(str(result["verification_source"]))
                if result.get("execution_mode"):
                    execution_modes.add(str(result["execution_mode"]).upper())

            execution_mode = next(iter(execution_modes)) if len(execution_modes) == 1 else "UNKNOWN"

            if all_physically_observed:
                final_status = EmergencyStopStatus.PHYSICALLY_VERIFIED
            elif all_acknowledged:
                final_status = EmergencyStopStatus.ACKNOWLEDGED
            elif acknowledged:
                final_status = EmergencyStopStatus.PARTIALLY_ACKNOWLEDGED
            else:
                final_status = EmergencyStopStatus.UNVERIFIED

            receipt = EmergencyStopReceipt(
                request_id=stop_id,
                reason=reason,
                requested_at=requested_at,
                targets=targets,
                request_dispatched=True,
                driver_acknowledged=all_acknowledged,
                acknowledged_drivers=acknowledged,
                unacknowledged_drivers=unacknowledged,
                physical_stop_observed=all_physically_observed,
                observed_velocity=observed_velocity,
                observed_joint_velocity=observed_joint_velocity,
                verification_source=(
                    ",".join(sorted(set(verification_sources))) if verification_sources else None
                ),
                timeout=any_timeout,
                timeout_sec=timeout_sec,
                final_status=final_status,
                execution_mode=execution_mode,
                driver_results=driver_results,
                errors=errors,
            )
            self._record_emergency_stop_receipt(receipt)
            return receipt

    def _record_emergency_stop_receipt(self, receipt: Any) -> None:
        self._emergency_stop_receipts[receipt.request_id] = receipt
        self.event_bus.publish(
            Event(
                topic="robot.emergency_stop.receipt",
                payload=receipt.to_dict(),
                source="runtime",
                priority=EventPriority.CRITICAL,
            )
        )

    def _on_capability_request(self, event: Event) -> None:
        """Handle capability requests from MCPHub via EventBus.

        Routes through CapabilityRouter and publishes response back
        to EventBus.  This removes direct MCPHub -> Runtime coupling.
        """
        if self._capability_router is None:
            return
        payload = event.payload or {}
        request_id = payload.get("request_id", "")
        capability = payload.get("capability", "")
        inputs = payload.get("inputs", {})
        context = dict(payload.get("context", {}))
        if event.trace_id:
            context.setdefault("trace_id", event.trace_id)

        try:
            from rosclaw.provider.core.request import ProviderRequest

            req = ProviderRequest(
                request_id=request_id,
                capability=capability,
                inputs=inputs,
                context=context,
                constraints=payload.get("constraints", {}),
            )
            result = self._run_async(self._capability_router.invoke(req))
            self.event_bus.publish(
                Event(
                    topic="agent.capability.response",
                    payload={
                        "request_id": request_id,
                        "result": {
                            "status": "ok" if result.is_ok else "failed",
                            "capability": capability,
                            "provider": getattr(result, "provider", ""),
                            "result": getattr(result, "result", {}),
                        },
                    },
                    source="runtime",
                    trace_id=event.trace_id,
                )
            )
        except Exception as e:
            self.event_bus.publish(
                Event(
                    topic="agent.capability.response",
                    payload={
                        "request_id": request_id,
                        "result": {"status": "error", "error": str(e)},
                    },
                    source="runtime",
                    trace_id=event.trace_id,
                )
            )

    def register_driver(self, name: str, driver: Any) -> None:
        """Register an MCP driver with the runtime."""
        self._mcp_drivers[name] = driver
        logger.info(f"Driver registered: {name}")

    def get_driver(self, name: str) -> Any | None:
        """Get a registered driver by name."""
        return self._mcp_drivers.get(name)

    @property
    def driver_names(self) -> tuple[str, ...]:
        """Return registered southbound driver names for daemon status."""

        return tuple(sorted(self._mcp_drivers))

    @property
    def emergency_stop_latched(self) -> bool:
        """Report whether the Runtime has latched an emergency stop."""

        return self._emergency_stop_latched

    @property
    def emergency_stop_generation(self) -> int:
        """Increment before each distinct stop fanout; never a resume token."""
        return self._emergency_stop_generation

    def submit_action(
        self, action: Any, *, admit_dispatch: "DispatchAdmission | None" = None
    ) -> Any:
        """Submit one canonical ActionEnvelope through the action gateway."""
        from rosclaw.kernel import ExecutionMode

        if self._emergency_stop_latched and action.execution_mode in {
            ExecutionMode.SHADOW,
            ExecutionMode.REAL,
        }:
            return self._action_gateway.reject(
                action,
                code="EMERGENCY_STOP_LATCHED",
                message=(
                    "Real or shadow execution remains blocked after emergency stop; "
                    "an authorized operator must reinitialize the runtime."
                ),
            )
        return self._action_gateway.submit(action, admit_dispatch=admit_dispatch)

    @property
    def action_gateway(self) -> Any:
        """Return the canonical physical action gateway."""

        return self._action_gateway

    @property
    def firewall(self) -> Any | None:
        return self._firewall

    @property
    def memory(self) -> Any | None:
        if self._memory is None:
            return None
        return _MemoryProxy(self._memory, event_bus=self.event_bus)

    @property
    def practice(self) -> Any | None:
        return self._practice

    @property
    def swarm(self) -> Any | None:
        return self._swarm

    @property
    def skill_manager(self) -> Any | None:
        return self._skill_manager

    @property
    def knowledge(self) -> Any | None:
        return self._knowledge_v2 or self._knowledge

    @property
    def knowledge_v2(self) -> Any | None:
        """Return the v2 orchestration facade, never a knowledge algorithm."""

        return self._knowledge_v2

    @property
    def how(self) -> Any | None:
        if self._how is None:
            return None
        return _HowProxy(self._how, self._run_async, event_bus=self.event_bus)

    @property
    def auto(self) -> Any | None:
        return self._auto

    @property
    def sense(self) -> Any | None:
        return self._sense

    def configure_read_only_sense(
        self, collector: "BodyStateCollector", *, max_age_ms: int
    ) -> None:
        """Attach a verified daemon collector before the Runtime starts."""
        from rosclaw.sense.config import SenseConfig
        from rosclaw.sense.runtime import SenseRuntime

        with self._module_lock:
            if self.state != LifecycleState.READY or self._sense is not None:
                raise RuntimeError(
                    "A verified observation collector must attach before daemon start"
                )
            sense = SenseRuntime(
                SenseConfig(
                    robot_id=self.config.robot_id, collector=collector.name, publish_events=False
                ),
                self.event_bus,
                collector=collector,
                observation_max_age_ms=max_age_ms,
            )
            sense.initialize()
            self._modules.append(sense)
            self._sense = sense

    @property
    def e_urdf(self) -> Any | None:
        return self._e_urdf

    @property
    def status(self) -> dict:
        """Get comprehensive runtime status (alias for get_status)."""
        return self.get_status()

    @property
    def provider_registry(self) -> Any | None:
        return self._provider_registry

    @property
    def capability_router(self) -> Any | None:
        return self._capability_router

    @property
    def guard_pipeline(self) -> Any | None:
        return self._guard_pipeline

    @property
    def tracer(self) -> Any:
        """Return the shared structured tracer for runtime integrations."""

        return self._tracer

    @property
    def sandbox(self) -> Any | None:
        """Return the physics sandbox / digital-twin adapter."""
        return self._sandbox

    @property
    def episode_recorder(self) -> Any | None:
        """Return the practice episode recorder."""
        return self._episode_recorder

    def _load_external_providers(self) -> None:
        """Scan providers_dir for provider.yaml files and load them."""
        try:
            from rosclaw.provider.loader import ProviderLoader

            loader = ProviderLoader(self._provider_registry)
            if self.config.providers_dir:
                loaded = loader.scan_directory(self.config.providers_dir)
                if loaded:
                    logger.info(f"Loaded external providers: {loaded}")
            hub_loaded = loader.scan_hub_registry()
            if hub_loaded:
                logger.info(f"Loaded hub-installed providers: {hub_loaded}")
        except Exception as e:
            logger.info(f"Failed to load external providers: {e}")

    def _register_builtin_providers(self) -> None:
        """Register built-in mock providers for out-of-box capability support."""
        from rosclaw.provider.builtins import (
            DeepSeekProvider,
            MockCriticProvider,
            MockSkillProvider,
            MockVLMProvider,
        )
        from rosclaw.provider.core.manifest import ProviderManifest

        # Subscribe to provider lifecycle events before registering builtins
        self.event_bus.subscribe("provider_registered", self._on_provider_event)
        self.event_bus.subscribe("provider_unregistered", self._on_provider_event)
        self.event_bus.subscribe("provider_health_changed", self._on_provider_health_changed)

        self._provider_registry.register(
            ProviderManifest.from_dict(
                {
                    "name": "mock_vlm",
                    "version": "0.1.0",
                    "type": "vlm",
                    "capabilities": ["vlm.object_grounding", "vlm.scene_understanding"],
                    "modalities": {"input": ["image", "text"], "output": ["object_list"]},
                    "safety": {"executable": False, "requires_guard": False},
                    "implementation_kind": "mock",
                    "execution_mode": "FIXTURE",
                    "verified_environment": False,
                }
            ),
            lambda m: MockVLMProvider(m),
            auto_load=False,
        )
        self._provider_registry.set_provider_health("mock_vlm", ok=True)
        self._provider_registry.set_provider_readiness(
            "mock_vlm", loaded=True, verified_environment=True
        )

        self._provider_registry.register(
            ProviderManifest.from_dict(
                {
                    "name": "mock_skill",
                    "version": "0.1.0",
                    "type": "skill",
                    "capabilities": ["skill.grasp", "skill.place", "skill.pick_and_place"],
                    "embodiment": {"supported_robots": []},
                    "safety": {"executable": False, "requires_guard": True},
                    "implementation_kind": "mock",
                    "execution_mode": "FIXTURE",
                    "verified_environment": False,
                }
            ),
            lambda m: MockSkillProvider(m),
            auto_load=False,
        )
        self._provider_registry.set_provider_health("mock_skill", ok=True)
        self._provider_registry.set_provider_readiness(
            "mock_skill", loaded=True, verified_environment=True
        )

        self._provider_registry.register(
            ProviderManifest.from_dict(
                {
                    "name": "mock_critic",
                    "version": "0.1.0",
                    "type": "critic",
                    "capabilities": ["critic.success_detection", "critic.retry_advice"],
                    "safety": {"executable": False, "requires_guard": False},
                    "implementation_kind": "mock",
                    "execution_mode": "FIXTURE",
                    "verified_environment": False,
                }
            ),
            lambda m: MockCriticProvider(m),
            auto_load=False,
        )
        self._provider_registry.set_provider_health("mock_critic", ok=True)
        self._provider_registry.set_provider_readiness(
            "mock_critic", loaded=True, verified_environment=True
        )

        # Register DeepSeek LLM provider (requires DEEPSEEK_API_KEY)
        self._provider_registry.register(
            ProviderManifest.from_dict(
                {
                    "name": "deepseek",
                    "version": "1.0.0",
                    "type": "llm",
                    "capabilities": ["llm.task_planning", "llm.summary", "llm.chat"],
                    "safety": {"executable": False, "requires_guard": False},
                    "implementation_kind": "remote_service",
                    "execution_mode": "DRY_RUN",
                    "requires_credentials": True,
                }
            ),
            lambda m: DeepSeekProvider(m),
            auto_load=False,
        )
        # Health check: verify API key AND ping endpoint
        import os

        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        healthy = False
        if api_key:
            try:
                import urllib.request

                req = urllib.request.Request(
                    f"{os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com')}/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    healthy = resp.status == 200
            except Exception:
                healthy = False
        self._provider_registry.set_provider_health("deepseek", ok=healthy)
        self._provider_registry.set_provider_readiness(
            "deepseek", loaded=healthy, verified_environment=healthy
        )

        # ─── GPU Model Microservice Providers ───────────────────────────────
        self._register_gpu_providers()

    def _register_gpu_providers(self) -> None:
        """Register GPU model microservices as HTTP-backed GenericProviders.

        Each service is a FastAPI container exposing model-specific endpoints.
        Endpoint URLs come from RuntimeConfig or environment variable fallbacks.
        """
        import os

        from rosclaw.provider.adapters.generic import GenericProvider
        from rosclaw.provider.core.manifest import ProviderManifest

        gpu_configs = [
            {
                "name": "gpu_sam3",
                "endpoint": self.config.gpu_sam3_endpoint
                or os.getenv("SAM3_ENDPOINT", "http://localhost:8001"),
                "capabilities": ["segmentation.mask", "segmentation.track"],
                "type": "segmentation",
                "modalities": {"input": ["image"], "output": ["mask", "bbox"]},
            },
            {
                "name": "gpu_vggt",
                "endpoint": self.config.gpu_vggt_endpoint
                or os.getenv("VGGT_ENDPOINT", "http://localhost:8002"),
                "capabilities": ["geometry.depth", "geometry.pose", "geometry.point_cloud"],
                "type": "geometry",
                "modalities": {"input": ["image"], "output": ["depth", "pointcloud", "pose"]},
            },
            {
                "name": "gpu_minicpm",
                "endpoint": self.config.gpu_minicpm_endpoint
                or os.getenv("MINICPM_ENDPOINT", "http://localhost:8003"),
                "capabilities": ["vlm.vqa", "vlm.scene_understanding", "vlm.object_grounding"],
                "type": "vlm",
                "modalities": {"input": ["image", "text"], "output": ["text", "bbox"]},
            },
            {
                "name": "gpu_cosmos",
                "endpoint": self.config.gpu_cosmos_endpoint
                or os.getenv("COSMOS_ENDPOINT", "http://localhost:8004"),
                "capabilities": [
                    "reasoning.physical",
                    "reasoning.risk_explain",
                    "critic.risk",
                    "world.risk",
                ],
                "type": "reasoning",
                "modalities": {"input": ["image", "text"], "output": ["text", "risk_score"]},
            },
        ]

        for cfg in gpu_configs:
            endpoint = cfg["endpoint"]
            if not endpoint:
                continue
            try:
                manifest = ProviderManifest.from_dict(
                    {
                        "name": cfg["name"],
                        "version": "1.0.0",
                        "type": cfg["type"],
                        "capabilities": cfg["capabilities"],
                        "modalities": cfg["modalities"],
                        "runtime": {
                            "backend": "http",
                            "protocol": "http",
                            "endpoint": endpoint,
                            "device": "cuda",
                        },
                        "safety": {"executable": False, "requires_guard": True},
                        "implementation_kind": "remote_service",
                        "execution_mode": "DRY_RUN",
                    }
                )
                self._provider_registry.register(
                    manifest,
                    lambda m: GenericProvider(m),
                    auto_load=False,
                )
                # Health check: ping /health endpoint
                healthy = False
                try:
                    import urllib.request

                    req = urllib.request.Request(f"{endpoint}/health", method="GET")
                    with urllib.request.urlopen(req, timeout=2) as resp:
                        healthy = resp.status == 200
                except Exception:
                    healthy = False
                self._provider_registry.set_provider_health(cfg["name"], ok=healthy)
                self._provider_registry.set_provider_readiness(
                    cfg["name"], loaded=healthy, verified_environment=healthy
                )
                status = "healthy" if healthy else "unreachable"
                logger.info(f"GPU provider '{cfg['name']}' registered ({status}) @ {endpoint}")
            except Exception as e:
                logger.info(f"Failed to register GPU provider '{cfg['name']}': {e}")

    def _load_e_urdf(self) -> None:
        """Load robot e-URDF from file path or e-URDF Zoo."""
        if self.config.robot_model_path:
            from rosclaw.e_urdf.parser import EURDFParser

            self._e_urdf = EURDFParser(self.config.robot_model_path)
            logger.info(f"Physical Grounding (e-URDF) loaded: {self.config.robot_model_path}")
            return
        try:
            from rosclaw.runtime.eurdf_loader import EURDFLoader

            loader = EURDFLoader(self.config.robot_zoo_path)
            robot_id = self.config.default_eurdf_robot
            if robot_id is None:
                return
            self._robot_profile = loader.load(robot_id)
            robot_dir = loader.zoo_path / robot_id
            # EURDFParser expects XML (URDF/MJCF), not YAML
            xml_path = robot_dir / "robot.urdf"
            mjcf_path = robot_dir / "robot.mjcf.xml"
            model_path = xml_path if xml_path.exists() else mjcf_path
            if model_path.exists():
                from rosclaw.e_urdf.parser import EURDFParser

                self._e_urdf = EURDFParser(str(model_path))
            self.event_bus.publish(
                Event(
                    topic="rosclaw.runtime.robot_loaded",
                    payload={
                        "robot_id": robot_id,
                        "profile": self._robot_profile.to_dict(),
                    },
                    source="runtime",
                    priority=EventPriority.HIGH,
                )
            )
            logger.info(f"Robot '{robot_id}' loaded from e-URDF Zoo")
        except Exception as e:
            logger.info(f"Failed to load robot from zoo: {e}")

    def _register_robot_capabilities(self) -> None:
        """Register e-URDF capabilities as a provider in the registry."""
        if self._robot_profile is None or self._provider_registry is None:
            return
        cap_profile = self._robot_profile.capability
        if not cap_profile or not cap_profile.capabilities:
            return
        from rosclaw.provider.core.manifest import ProviderManifest
        from rosclaw.provider.core.provider import Provider
        from rosclaw.provider.core.request import ProviderRequest
        from rosclaw.provider.core.response import ProviderResponse

        robot_id = self.config.robot_id
        cap_names = []
        for c in cap_profile.capabilities:
            name = c.get("name") or c.get("id", "")
            if name:
                cap_names.append(name)

        class RobotCapabilityProvider(Provider):
            name = "robot_capabilities"
            capabilities = cap_names

            async def infer(self, request: ProviderRequest) -> ProviderResponse:
                return ProviderResponse(
                    request_id=request.request_id,
                    provider=self.name,
                    capability=request.capability,
                    result={
                        "declared": True,
                        "available": False,
                        "execution_ready": False,
                        "robot_id": robot_id,
                        "reason": (
                            "Capability is declared by the e-URDF profile; no executable "
                            "driver has been bound and verified."
                        ),
                    },
                )

            async def health(self):
                return {"ok": True}

        self._provider_registry.register(
            ProviderManifest.from_dict(
                {
                    "name": "robot_capabilities",
                    "version": "1.0",
                    "type": "robot",
                    "capabilities": cap_names,
                    "safety": {"executable": False, "requires_guard": True},
                    "implementation_kind": "metadata_catalog",
                    "execution_mode": "DRY_RUN",
                }
            ),
            lambda m: RobotCapabilityProvider(m),
            auto_load=False,
        )
        self._provider_registry.set_provider_health("robot_capabilities", ok=True)
        self._provider_registry.set_provider_readiness(
            "robot_capabilities", loaded=True, verified_environment=True
        )
        logger.info(f"Registered {len(cap_names)} robot capabilities from e-URDF")

    def _on_provider_event(self, event: Event) -> None:
        """Handle provider_registered / provider_unregistered events."""
        logger.info(f"Provider event: {event.topic} — {event.payload}")

    def _on_provider_health_changed(self, event: Event) -> None:
        """Handle provider_health_changed events."""
        payload = event.payload
        name = payload.get("provider", "unknown")
        ok = payload.get("ok", False)
        reason = payload.get("reason", "")
        status = "healthy" if ok else "unhealthy"
        logger.info(f"Provider '{name}' is now {status} ({reason})")

    # ------------------------------------------------------------------
    # Physical World APIs (delegate to MemoryInterface / EmbodiedMemory)
    # ------------------------------------------------------------------

    def add_world_object(self, obj: Any) -> str | None:
        """Add a world object. Requires EmbodiedMemory."""
        if self._memory is None:
            return None
        return self._memory.add_world_object(obj)

    def get_world_object(self, obj_id: str) -> Any | None:
        """Get a world object by ID."""
        if self._memory is None:
            return None
        return self._memory.get_world_object(obj_id)

    def update_world_object_pose(self, obj_id: str, pose: Any, state: str | None = None) -> bool:
        """Update world object pose and optional state."""
        if self._memory is None:
            return False
        return self._memory.update_world_object_pose(obj_id, pose, state)

    def search_world_objects(
        self, center: Any, radius: float, scene_id: str | None = None
    ) -> list[Any]:
        """Search world objects within spatial radius."""
        if self._memory is None:
            return []
        return self._memory.search_world_objects(center, radius, scene_id)

    def get_scene_graph(self, scene_id: str) -> tuple[list[Any], list[Any]]:
        """Get scene graph: (objects, relations)."""
        if self._memory is None:
            return [], []
        return self._memory.get_scene_graph(scene_id)

    def sync_scene_objects(
        self,
        scene_id: str,
        detections: list[Any],
        timestamp_sec: float,
        occlusion_radius: float = 0.5,
    ) -> Any | None:
        """Sync sensor detections with world model (Object Permanence)."""
        if self._memory is None:
            return None
        return self._memory.sync_scene_objects(
            scene_id, detections, timestamp_sec, occlusion_radius
        )

    def cognitive_search(
        self,
        query: str,
        spatial_center: Any | None = None,
        spatial_radius: float = 2.0,
        temporal_interval: Any | None = None,
        limit: int = 10,
    ) -> list[Any]:
        """Cognitive search: semantic + spatial + temporal."""
        if self._memory is None:
            return []
        return self._memory.cognitive_search(
            query, spatial_center, spatial_radius, temporal_interval, limit
        )

    def record_trajectory(self, content: str, waypoints: list[tuple[Any, float]]) -> int | None:
        """Record a trajectory. Returns memory_id or None."""
        if self._memory is None:
            return None
        return self._memory.record_trajectory(content, waypoints)

    def search_similar_trajectories(
        self,
        query_waypoints: list[tuple[Any, float]],
        top_k: int = 5,
        max_dtw_distance: float | None = None,
    ) -> list[tuple[Any, float]]:
        """Search for similar trajectories using DTW."""
        if self._memory is None:
            return []
        return self._memory.search_similar_trajectories(query_waypoints, top_k, max_dtw_distance)

    # ------------------------------------------------------------------
    # Integration APIs — v1.0 Minimum Closed-Loop
    # ------------------------------------------------------------------

    @staticmethod
    def _knowledge_evidence_refs(result: dict[str, Any] | None) -> list[str]:
        """Build stable, non-secret evidence references for one KNOW result."""

        if not result:
            return []
        robot_id = str(result.get("robot_id") or "unknown")
        capability = str(result.get("capability") or "unknown")
        refs = [f"know://robot/{robot_id}/capability/{capability}"]
        if result.get("safety_limits"):
            refs.append(f"know://robot/{robot_id}/safety-limits")
        known_risk = result.get("known_risk")
        if isinstance(known_risk, dict) and known_risk.get("pattern_id"):
            refs.append(f"know://pattern/{known_risk['pattern_id']}")
        return list(dict.fromkeys(refs))

    @staticmethod
    def _memory_evidence_refs(result: dict[str, Any] | None) -> list[str]:
        """Build stable evidence references for retrieved experience summaries."""

        if not result:
            return []
        experiences = result.get("experiences", [])
        if not isinstance(experiences, list):
            return []
        return [
            f"memory://experience/{experience['id']}"
            for experience in experiences
            if isinstance(experience, dict) and experience.get("id")
        ]

    def _trace_knowledge_preflight(
        self,
        capability_name: str,
        invocation_context: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Query KNOW once and expose the capability/safety evidence as a span."""

        if self._knowledge is None:
            return None
        with self._tracer.start_span(
            "knowledge.preflight",
            "CONTEXT",
            source="know",
            operation="provider.preflight",
            attributes={
                "capability": capability_name,
                "robot.id": self.config.robot_id,
            },
            robot_id=self.config.robot_id,
            episode_id=invocation_context.get("episode_id"),
            mission_id=invocation_context.get("task_id"),
        ) as span:
            span.set_input(
                {
                    "capability": capability_name,
                    "robot_id": self.config.robot_id,
                }
            )
            try:
                result = self._knowledge.query_for_provider_selection(
                    capability_name, self.config.robot_id
                )
            except Exception as exc:  # noqa: BLE001 - grounding is non-fatal
                span.set_output({"status": "error", "error": str(exc)})
                span.set_status("ERROR", str(exc))
                logger.info("KNOW pre-check failed (non-fatal): %s", exc)
                return None

            evidence_refs = self._knowledge_evidence_refs(result)
            span.set_output(result)
            for reference in evidence_refs:
                span.add_evidence(reference)
            logger.info(
                "KNOW pre-check for %s: has_capability=%s",
                capability_name,
                result.get("has_capability", False),
            )
            self.event_bus.publish(
                Event(
                    topic="rosclaw.knowledge.pre_check",
                    payload={
                        "capability": capability_name,
                        "robot_id": self.config.robot_id,
                        "result": result,
                        "evidence_refs": evidence_refs,
                        "prechecked": True,
                    },
                    source="runtime",
                    priority=EventPriority.NORMAL,
                )
            )
            return result

    @staticmethod
    def _summarize_experience(record: dict[str, Any]) -> dict[str, Any]:
        """Return model-useful experience evidence without saved private CoT."""

        summary: dict[str, Any] = {
            key: record[key]
            for key in (
                "id",
                "event_type",
                "instruction",
                "outcome",
                "duration_sec",
                "error_details",
                "tags",
            )
            if key in record
        }
        metadata = record.get("metadata")
        if isinstance(metadata, dict):
            for key in ("reason_summary", "recovery_hint", "critic_status"):
                if metadata.get(key) is not None:
                    summary[key] = metadata[key]
        return summary

    def _trace_memory_retrieval(
        self,
        instruction: str,
        invocation_context: dict[str, Any],
        *,
        limit: int = 3,
    ) -> dict[str, Any] | None:
        """Retrieve prior experiences and expose only bounded evidence summaries."""

        if self._memory is None or not instruction.strip():
            return None
        with self._tracer.start_span(
            "memory.retrieve_experiences",
            "MEMORY",
            source="memory",
            operation="experience.search",
            attributes={"robot.id": self.config.robot_id, "retrieval.limit": limit},
            robot_id=self.config.robot_id,
            episode_id=invocation_context.get("episode_id"),
            mission_id=invocation_context.get("task_id"),
        ) as span:
            span.set_input({"query": instruction, "limit": limit})
            try:
                records = self._memory.find_similar_experiences(instruction, limit=limit)
            except Exception as exc:  # noqa: BLE001 - retrieval is non-fatal
                span.set_output({"status": "error", "error": str(exc)})
                span.set_status("ERROR", str(exc))
                logger.info("Memory retrieval failed (non-fatal): %s", exc)
                return None

            summaries = [
                self._summarize_experience(record)
                for record in records[:limit]
                if isinstance(record, dict)
            ]
            result = {
                "query": instruction,
                "count": len(summaries),
                "experiences": summaries,
            }
            evidence_refs = self._memory_evidence_refs(result)
            result["evidence_refs"] = evidence_refs
            span.set_output(result)
            for reference in evidence_refs:
                span.add_evidence(reference)
            return result

    def capability_invoke(
        self,
        capability_name: str,
        inputs: dict[str, Any],
        *,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Invoke a provider capability and return the result.

        Auto-initializes the provider layer if available but not yet set up.
        Falls back to mock responses for known capability patterns when
        the provider layer is unavailable.

        v1.0 KNOW integration: queries KnowledgeInterface before routing
        to check robot capability match and safety limits.

        Example:
            result = rt.capability_invoke(
                "vlm.object_grounding", {"image": "red_cup.jpg"}
            )
        """
        invocation_context = dict(context or {})
        invocation_context.setdefault("robot", self.config.robot_id)
        instruction = str(
            invocation_context.get("instruction")
            or inputs.get("instruction")
            or inputs.get("text")
            or inputs.get("query")
            or capability_name
        )
        know_result = self._trace_knowledge_preflight(capability_name, invocation_context)
        memory_result = self._trace_memory_retrieval(instruction, invocation_context)
        evidence_refs = list(
            dict.fromkeys(
                self._knowledge_evidence_refs(know_result)
                + self._memory_evidence_refs(memory_result)
            )
        )
        grounding = {
            "knowledge": know_result,
            "memory": memory_result,
            "evidence_refs": evidence_refs,
        }
        invocation_context["grounding"] = grounding
        provider_constraints: dict[str, Any] = {"safety_level": self.config.safety_level}
        if know_result is not None:
            provider_constraints["knowledge_has_capability"] = know_result.get("has_capability")
            if know_result.get("safety_limits"):
                provider_constraints["knowledge_safety_limits"] = know_result["safety_limits"]

        def with_grounding(result: dict[str, Any]) -> dict[str, Any]:
            if know_result is not None:
                result["knowledge_context"] = know_result
            if memory_result is not None:
                result["memory_context"] = memory_result
            if evidence_refs:
                result["grounding_evidence_refs"] = evidence_refs
            return result

        if self.config.enable_provider and self._capability_router is None:
            try:
                from rosclaw.provider.core.registry import ProviderRegistry
                from rosclaw.provider.core.router import CapabilityRouter

                self._provider_registry = ProviderRegistry(event_bus=self.event_bus)
                self._capability_router = CapabilityRouter(
                    self._provider_registry, tracer=self._tracer
                )
                self._register_builtin_providers()
                logger.info("Provider layer auto-initialized on first capability_invoke")
            except Exception as e:
                logger.info(f"Provider auto-init failed: {e}")

        if self._capability_router is None:
            # Graceful fallback: return mock responses for known capability families
            if capability_name.startswith("vlm."):
                return with_grounding(
                    {
                        "capability": capability_name,
                        "status": "ok",
                        "result": {
                            "mock": True,
                            "objects": [{"label": "mock_object", "confidence": 0.95}],
                        },
                        "provider": "mock_fallback",
                        "note": "CapabilityRouter not initialized — mock fallback used",
                    }
                )
            elif capability_name.startswith("skill."):
                return with_grounding(
                    {
                        "capability": capability_name,
                        "status": "ok",
                        "result": {"mock": True, "action": capability_name.replace("skill.", "")},
                        "provider": "mock_fallback",
                        "note": "CapabilityRouter not initialized — mock fallback used",
                    }
                )
            return with_grounding(
                {
                    "error": "CapabilityRouter not initialized",
                    "capability": capability_name,
                    "status": "error",
                    "hint": "Set enable_provider=True in RuntimeConfig, or ensure rosclaw.provider is installed",
                }
            )

        try:
            from rosclaw.provider.core.request import ProviderRequest

            request = ProviderRequest(
                capability=capability_name,
                inputs=inputs,
                request_id=f"cap_{uuid.uuid4().hex[:8]}",
                context=invocation_context,
                constraints=provider_constraints,
            )
            response = self._run_async(self._capability_router.invoke(request))
            return with_grounding(
                {
                    "capability": capability_name,
                    "status": "ok" if response.is_ok else "error",
                    "result": response.result
                    if response.is_ok
                    else {"error": "; ".join(response.errors) or response.status},
                    "provider": response.provider,
                    "confidence": response.confidence,
                    "evidence": response.evidence,
                    "model_info": response.model_info,
                    "provider_trace": response.trace,
                    "warnings": response.warnings,
                    "errors": response.errors,
                }
            )
        except Exception as e:
            return with_grounding(
                {"error": str(e), "capability": capability_name, "status": "error"}
            )

    def plan_action(self, instruction: str, perception_result: dict[str, Any]) -> dict[str, Any]:
        """Build and publish a structured decision summary under a Planner span."""

        with self._tracer.start_span(
            "agent.plan_action",
            "PLANNER",
            source="runtime",
            operation="action.plan",
            attributes={"robot.id": self.config.robot_id},
            robot_id=self.config.robot_id,
        ) as span:
            span.set_input({"instruction": instruction, "perception": perception_result})
            result = self._plan_action(instruction, perception_result)
            action = result.get("action") if isinstance(result, dict) else None
            summary = self._build_decision_summary(
                instruction=instruction,
                action=action,
                context=perception_result,
                reason_summary=(
                    "Selected the plan produced by the configured skill planner."
                    if self._skill_manager is not None and hasattr(self._skill_manager, "plan")
                    else "Used the deterministic fallback plan grounded to the first observed target."
                ),
            )
            result["decision_summary"] = summary.to_dict()
            span.set_output(result)
            for reference in summary.evidence_refs:
                span.add_evidence(reference)
            if result.get("status") == "error":
                span.set_status("ERROR", result.get("error"))
            self.event_bus.publish(
                Event(
                    topic="rosclaw.agent.decision.made",
                    payload=summary.to_dict(),
                    source="runtime",
                    priority=EventPriority.NORMAL,
                )
            )
            return result

    def _build_decision_summary(
        self,
        *,
        instruction: str,
        action: Any,
        context: dict[str, Any],
        reason_summary: str,
    ) -> Any:
        """Build an auditable decision summary without private model reasoning."""

        from rosclaw.observability.schema import DecisionSummary

        payload = context.get("result", context)
        if not isinstance(payload, dict):
            payload = {}
        objects = payload.get("objects", context.get("objects", []))
        if not isinstance(objects, list):
            objects = []
        observations = [
            str(item.get("label", item)) if isinstance(item, dict) else str(item)
            for item in objects[:20]
        ]
        knowledge_context = context.get("knowledge_context")
        if isinstance(knowledge_context, dict):
            capability = knowledge_context.get("capability", "unknown")
            declared = knowledge_context.get("has_capability")
            observations.append(f"knowledge: {capability} declared={declared}")
            known_risk = knowledge_context.get("known_risk")
            if isinstance(known_risk, dict) and known_risk.get("pattern_id"):
                observations.append(
                    f"knowledge risk {known_risk['pattern_id']}: "
                    f"{known_risk.get('symptom', 'unspecified')}"
                )
        memory_context = context.get("memory_context")
        if isinstance(memory_context, dict):
            experiences = memory_context.get("experiences", [])
            if isinstance(experiences, list):
                observations.extend(
                    f"memory: {item.get('outcome', 'unknown')} experience {item.get('id')}"
                    for item in experiences[:5]
                    if isinstance(item, dict) and item.get("id")
                )
        provider_status = context.get("status")
        if not observations and provider_status:
            observations.append(f"provider_status={provider_status}")

        constraints = [f"safety_level={self.config.safety_level}", "sandbox_validation=required"]
        for supplied_constraints in (
            context.get("constraints", []),
            payload.get("constraints", []),
        ):
            if isinstance(supplied_constraints, list):
                constraints.extend(str(item) for item in supplied_constraints[:20])
        if isinstance(knowledge_context, dict):
            constraints.append(
                f"knowledge_has_capability={knowledge_context.get('has_capability')}"
            )
            safety_limits = knowledge_context.get("safety_limits")
            if isinstance(safety_limits, dict):
                constraints.extend(
                    f"knowledge_safety.{key}={value}"
                    for key, value in list(safety_limits.items())[:10]
                )
        constraints = list(dict.fromkeys(constraints))

        confidence = context.get("confidence", payload.get("confidence"))
        if not isinstance(confidence, (int, float)) or not 0.0 <= confidence <= 1.0:
            confidence = None

        if isinstance(action, dict):
            decision = {
                key: self._tracer.redactor.redact(action[key])
                for key in (
                    "type",
                    "action",
                    "skill_name",
                    "capability",
                    "target",
                    "parameters",
                )
                if key in action
            }
            if not decision:
                decision = {"action": "structured_action"}
        else:
            decision = action

        selected_candidate = payload.get("decision")
        if selected_candidate is not None:
            selected_candidate = self._tracer.redactor.redact(selected_candidate)
            decision = (
                {
                    "selected_candidate": selected_candidate,
                    "executed_action": decision,
                }
                if decision is not None
                else {"selected_candidate": selected_candidate}
            )

        supplied_candidates = payload.get("candidates", context.get("candidates", []))
        if isinstance(supplied_candidates, list):
            candidates = [
                self._tracer.redactor.redact(candidate)
                for candidate in supplied_candidates[:20]
                if isinstance(candidate, dict)
            ]
        else:
            candidates = []
        if not candidates and decision is not None:
            candidates = [{"action": decision}]

        evidence_refs = [
            str(item.get("artifact_ref"))
            for item in objects
            if isinstance(item, dict) and item.get("artifact_ref")
        ]
        for explicit_refs in (
            context.get("evidence_refs", []),
            payload.get("evidence_refs", []),
            context.get("grounding_evidence_refs", []),
        ):
            if isinstance(explicit_refs, list):
                evidence_refs.extend(str(reference) for reference in explicit_refs[:50])
        for evidence in context.get("evidence", []):
            if isinstance(evidence, str):
                evidence_refs.append(evidence)
            elif isinstance(evidence, dict):
                reference = evidence.get("artifact_ref") or evidence.get("ref")
                if reference:
                    evidence_refs.append(str(reference))

        return DecisionSummary(
            goal=instruction,
            observations=observations,
            constraints=constraints,
            candidates=candidates,
            decision=decision,
            reason_summary=reason_summary,
            confidence=confidence,
            evidence_refs=list(dict.fromkeys(evidence_refs)),
        )

    def _trace_execution_decision(
        self,
        *,
        instruction: str,
        action: dict[str, Any],
        provider_result: dict[str, Any],
    ) -> dict[str, Any]:
        """Record the actual closed-loop action decision inside the mission trace."""

        payload = provider_result.get("result", {})
        provider_reason = payload.get("reason_summary") if isinstance(payload, dict) else None
        if not isinstance(provider_reason, str) or not provider_reason.strip():
            provider_reason = None

        with self._tracer.start_span(
            "agent.execution_decision",
            "PLANNER",
            source="runtime",
            operation="action.select",
            attributes={
                "robot.id": self.config.robot_id,
                "provider": provider_result.get("provider", ""),
                "provider.status": provider_result.get("status", "unknown"),
            },
            robot_id=self.config.robot_id,
        ) as span:
            span.set_input(
                {
                    "instruction": instruction,
                    "requested_action": action,
                    "provider_result": provider_result,
                }
            )
            summary = self._build_decision_summary(
                instruction=instruction,
                action=action,
                context=provider_result,
                reason_summary=(
                    provider_reason
                    or (
                        "Selected the requested action after provider planning; sandbox validation "
                        "is required before execution."
                        if provider_result.get("status") == "ok"
                        else "Kept the deterministic requested action after provider planning was "
                        "unavailable; sandbox validation is required before execution."
                    )
                ),
            )
            output = {"decision_summary": summary.to_dict()}
            span.set_output(output)
            for reference in summary.evidence_refs:
                span.add_evidence(reference)
            self.event_bus.publish(
                Event(
                    topic="rosclaw.agent.decision.made",
                    payload=summary.to_dict(),
                    source="runtime",
                    priority=EventPriority.NORMAL,
                )
            )
            return output["decision_summary"]

    def _plan_action(self, instruction: str, perception_result: dict[str, Any]) -> dict[str, Any]:
        """Plan a robot action from natural language instruction + perception.

        Returns a structured action dict ready for sandbox_check().
        """
        try:
            # Try SkillManager plan if available
            if self._skill_manager is not None and hasattr(self._skill_manager, "plan"):
                plan = self._run_async(self._skill_manager.plan(instruction, perception_result))
                return {
                    "status": "ok",
                    "instruction": instruction,
                    "action": plan,
                }
            # Fallback: heuristic action composition
            objects = perception_result.get("result", {}).get("objects", [])
            target = objects[0] if objects else {"label": "unknown"}
            action = {
                "type": "pick_and_place",
                "target": target.get("label", "unknown"),
                "trajectory": [
                    [0.0, -1.57, 1.57, 0.0, 0.0, 0.0],
                    [0.1, -1.4, 1.4, 0.0, 0.1, 0.0],
                ],
                "grip_force": 20.0,
            }
            return {
                "status": "ok",
                "instruction": instruction,
                "action": action,
            }
        except Exception as e:
            return {"error": str(e), "instruction": instruction, "status": "error"}

    def sandbox_check(self, action: dict[str, Any]) -> dict[str, Any]:
        """Trace and evaluate one action against the sandbox/firewall boundary."""

        with self._tracer.start_span(
            "sandbox.validate_action",
            "SANDBOX",
            source="runtime",
            operation=str(action.get("type") or action.get("action") or "validate"),
            trace_id=str(action.get("request_id") or "") or None,
            attributes={"safety.level": self.config.safety_level},
            robot_id=self.config.robot_id,
        ) as span:
            span.set_input(action)
            result = self._sandbox_check(action)
            span.set_output(result)
            if result.get("decision") == "BLOCK":
                span.set_status("BLOCKED", result.get("reason"))
            return result

    def _sandbox_check(self, action: dict[str, Any]) -> dict[str, Any]:
        """Check an action against the sandbox firewall.

        Returns:
            {"decision": "ALLOW" | "BLOCK", "reason": str, "violations": list}
        """
        if self._firewall is None:
            return {"decision": "ALLOW", "reason": "firewall_disabled", "violations": []}
        try:
            from rosclaw.firewall.validator import ValidationRequest

            trajectory = action.get("trajectory", [])
            request = ValidationRequest(
                request_id=action.get("request_id", "sandbox_check_001"),
                robot_id=self.config.robot_id,
                trajectory=trajectory,
                source="runtime",
                metadata=action,
            )
            response = self._firewall.validate(request)
            if response.is_safe:
                return {"decision": "ALLOW", "reason": "safe", "violations": []}
            return {
                "decision": "BLOCK",
                "reason": "; ".join(v.description for v in response.violations),
                "violations": [
                    {"layer": str(v.layer), "severity": v.severity, "description": v.description}
                    for v in response.violations
                ],
            }
        except Exception as e:
            return {"decision": "BLOCK", "reason": str(e), "violations": []}

    def _trace_trajectory_execution(
        self,
        action: dict[str, Any],
        sandbox_result: dict[str, Any],
        execution_context: dict[str, Any],
    ) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
        """Apply a validated trajectory in the digital twin, never to hardware."""

        initially_blocked = sandbox_result.get("decision") == "BLOCK"
        has_sandbox_validator = self._sandbox is not None and hasattr(
            self._sandbox, "validate_trajectory"
        )
        has_real_physics = bool(
            has_sandbox_validator and getattr(self._sandbox, "has_physics", False)
        )
        mode = (
            "blocked_before_actuation"
            if initially_blocked
            else ("digital_twin_physics" if has_real_physics else "simulation_fallback")
        )
        with self._tracer.start_span(
            "robot.simulate_trajectory",
            "ROBOT_ACTION",
            source="runtime",
            operation="trajectory.simulate",
            attributes={
                "robot.id": self.config.robot_id,
                "execution.mode": mode,
                "physical_actuation": False,
            },
            robot_id=self.config.robot_id,
        ) as span:
            span.set_input(
                {
                    "trajectory": action.get("trajectory", []),
                    "sandbox_decision": sandbox_result,
                }
            )
            trajectory_data: list[dict[str, Any]] = []
            is_blocked = initially_blocked
            if is_blocked:
                result = {
                    "status": "blocked",
                    "decision": "BLOCK",
                    "reason": sandbox_result.get("reason", "firewall"),
                    "violations": sandbox_result.get("violations", []),
                    "source": "firewall",
                }
            elif has_sandbox_validator:
                try:
                    raw_trajectory = action.get("trajectory", [])
                    if not raw_trajectory:
                        raw_trajectory = self._generate_trajectory(action)

                    try:
                        validation = self._sandbox.validate_trajectory(
                            raw_trajectory,
                            event_context={
                                **execution_context,
                                "recovery_owner": "runtime.closed_loop",
                            },
                        )
                    except TypeError as exc:
                        # Preserve compatibility with third-party sandbox
                        # adapters that implement the older one-argument API.
                        if "event_context" not in str(exc):
                            raise
                        validation = self._sandbox.validate_trajectory(raw_trajectory)
                    dt = 0.01
                    for index, waypoint in enumerate(raw_trajectory):
                        if has_real_physics:
                            state = self._sandbox.simulate_step(waypoint)
                            if state:
                                joint_positions = state.get("qpos", waypoint)[: len(waypoint)]
                                timestamp = state.get("time", index * dt)
                            else:
                                joint_positions = waypoint
                                timestamp = index * dt
                        else:
                            joint_positions = waypoint
                            timestamp = index * dt
                        trajectory_data.append(
                            {
                                "timestamp": timestamp,
                                "joint_positions": joint_positions,
                                "phase": (
                                    "approach"
                                    if index < len(raw_trajectory) * 0.3
                                    else (
                                        "grasp" if index < len(raw_trajectory) * 0.6 else "retract"
                                    )
                                ),
                            }
                        )

                    if validation.get("is_safe", True):
                        result = {
                            "status": "ok",
                            "trajectory": raw_trajectory,
                            "trajectory_data": trajectory_data,
                            "validation": validation,
                            "final_position": raw_trajectory[-1] if raw_trajectory else [],
                            "source": "sandbox",
                        }
                    else:
                        result = {
                            "status": "blocked",
                            "decision": "BLOCK",
                            "reason": validation.get("reason", "unsafe"),
                            "violations": validation.get("violations", []),
                            "validation": validation,
                            "source": "sandbox",
                        }
                        is_blocked = True
                except Exception as exc:  # noqa: BLE001 - captured in execution result
                    result = {"status": "error", "error": str(exc), "source": "sandbox"}
            else:
                raw_trajectory = self._generate_trajectory(action)
                for index, waypoint in enumerate(raw_trajectory):
                    trajectory_data.append(
                        {
                            "timestamp": index * 0.01,
                            "joint_positions": waypoint,
                            "phase": "mock",
                        }
                    )
                result = {
                    "status": "ok",
                    "trajectory": raw_trajectory,
                    "trajectory_data": trajectory_data,
                    "source": "fallback",
                    "note": "No sandbox physics -- mock trajectory used",
                }

            span.set_output(result)
            if result.get("status") == "blocked":
                span.set_status("BLOCKED", result.get("reason"))
            elif result.get("status") == "error":
                span.set_status("ERROR", result.get("error"))
            validation = result.get("validation")
            if isinstance(validation, dict) and validation.get("replay_id"):
                span.add_evidence(f"sandbox://replay/{validation['replay_id']}")
            return result, trajectory_data, is_blocked

    def _trace_execution_state(
        self,
        result: dict[str, Any],
        trajectory_data: list[dict[str, Any]],
    ) -> None:
        """Record the observed digital-twin outcome without claiming physical feedback."""

        with self._tracer.start_span(
            "robot.observe_execution_result",
            "ROBOT_STATE",
            source="runtime",
            operation="execution.observe",
            attributes={
                "robot.id": self.config.robot_id,
                "state.source": result.get("source", "unknown"),
                "physical_observation": False,
            },
            robot_id=self.config.robot_id,
        ) as span:
            state = {
                "status": result.get("status", "unknown"),
                "source": result.get("source", "unknown"),
                "trajectory_waypoints": len(trajectory_data),
                "final_position": result.get("final_position", []),
                "violations": result.get("violations", []),
            }
            span.set_output(state)
            if state["status"] == "blocked":
                span.set_status("BLOCKED", result.get("reason"))
            elif state["status"] == "error":
                span.set_status("ERROR", result.get("error"))

    def _trace_how_recovery(
        self,
        failure_type: str,
        context: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Generate one HOW recovery hint and link its rule/analogy evidence."""

        if self._how is None:
            return None
        with self._tracer.start_span(
            "how.generate_recovery_hint",
            "RECOVERY",
            source="how",
            operation=failure_type,
            attributes={
                "robot.id": self.config.robot_id,
                "failure.type": failure_type,
            },
            robot_id=self.config.robot_id,
            episode_id=context.get("episode_id"),
            mission_id=context.get("task_id"),
        ) as span:
            span.set_input({"failure_type": failure_type, "context": context})
            try:
                hint = self._run_async(
                    self._how.generate_recovery_hint(failure_type, context=context)
                )
            except Exception as exc:  # noqa: BLE001 - recovery is non-fatal
                span.set_output({"status": "error", "error": str(exc)})
                span.set_status("ERROR", str(exc))
                logger.info("How recovery hint failed (non-fatal): %s", exc)
                return None

            if not hint:
                span.set_output({"status": "no_hint"})
                return None
            hint = dict(hint)
            rule_id = str(hint.get("rule_id") or "")
            source = str(hint.get("source") or "")
            evidence_refs = [
                reference
                for reference in hint.get("evidence_refs", [])
                if isinstance(reference, str)
            ]
            if rule_id:
                evidence_refs.insert(0, f"how://rule/{rule_id}")
            if source == "memory_analogy" and rule_id.startswith("analogy_"):
                evidence_refs.append(f"memory://experience/{rule_id.removeprefix('analogy_')}")
            elif source == "knowledge_analogy" and rule_id.startswith("analogy_"):
                evidence_refs.append(f"know://pattern/{rule_id.removeprefix('analogy_')}")
            evidence_refs = list(dict.fromkeys(evidence_refs))
            hint["evidence_refs"] = evidence_refs
            span.set_output(hint)
            for reference in evidence_refs:
                span.add_evidence(reference)
            return hint

    def _trace_critic_evaluation(
        self,
        result: dict[str, Any],
        trajectory_data: list[dict[str, Any]],
        *,
        is_blocked: bool,
        episode_id: str,
        task_id: str,
    ) -> tuple[float, str]:
        """Evaluate the execution result under a dedicated Critic span."""

        with self._tracer.start_span(
            "critic.evaluate_execution",
            "CRITIC",
            source="critic",
            operation="execution.evaluate",
            attributes={"robot.id": self.config.robot_id},
            robot_id=self.config.robot_id,
            episode_id=episode_id,
            mission_id=task_id,
        ) as span:
            span.set_input(
                {
                    "execution_status": result.get("status"),
                    "trajectory_waypoints": len(trajectory_data),
                    "blocked": is_blocked,
                }
            )
            reward = 0.0
            status = "UNKNOWN"
            max_joint_delta = 0.0
            if result.get("status") == "ok":
                reward = 1.0
                status = "SUCCESS"
                if len(trajectory_data) > 2:
                    for index in range(1, len(trajectory_data)):
                        previous = trajectory_data[index - 1].get("joint_positions", [])
                        current = trajectory_data[index].get("joint_positions", [])
                        if previous and current and len(previous) == len(current):
                            delta = sum(
                                abs(before - after)
                                for before, after in zip(previous, current, strict=False)
                            )
                            max_joint_delta = max(max_joint_delta, delta)
                    if max_joint_delta > 0.5:
                        reward -= 0.2
            elif is_blocked:
                reward = -1.0
                status = "BLOCKED"
            else:
                reward = -1.0
                status = "FAILED"

            span.set_output(
                {
                    "reward": reward,
                    "status": status,
                    "max_joint_delta": max_joint_delta,
                }
            )
            return reward, status

    def execute(self, action: dict[str, Any]) -> dict[str, Any]:
        """Execute one mission under a root Agent span."""

        traced_action = dict(action)
        traced_action.setdefault("request_id", str(uuid.uuid4())[:8])
        with self._tracer.start_span(
            "runtime.execute",
            "MISSION",
            source="runtime",
            operation="agent.closed_loop",
            trace_id=str(traced_action["request_id"]),
            attributes={
                "skill.name": traced_action.get("skill_name", "unknown"),
                "capability": traced_action.get("capability", ""),
            },
            robot_id=self.config.robot_id,
            mission_id=str(traced_action.get("task_id") or traced_action["request_id"]),
        ) as span:
            span.set_input(traced_action)
            result = self._execute_closed_loop(traced_action)
            span.episode_id = result.get("episode_id")
            span.set_output(result)
            status = str(result.get("status", "")).lower()
            if status == "blocked":
                span.set_status("BLOCKED", result.get("reason"))
            elif status in {"error", "failed"}:
                span.set_status("ERROR", result.get("error"))
            result.setdefault("trace_id", span.trace_id)
            return result

    def _execute_closed_loop(self, action: dict[str, Any]) -> dict[str, Any]:
        """Execute an action through the **full closed loop**.

        1. Publish ``skill.execution.start``
        2. Query provider for action plan (capability_invoke)
        3. Sandbox firewall check
        4. Publish ``provider.inference.completed``
        5. Generate real joint trajectory via sandbox physics
        6. Publish ``sandbox.episode.started`` + ``sandbox.action.allowed``
        7. Publish ``skill.execution.complete``
        8. Critic evaluation
        9. Publish ``praxis.completed`` / ``praxis.failed``
        10. Memory auto-ingest via ``praxis.recorded``
        11. Publish ``dashboard.trace.updated``

        Returns execution result dict.
        """
        import time
        import uuid

        request_id = action.get("request_id", str(uuid.uuid4())[:8])
        instruction = action.get("instruction", "")
        skill_name = action.get("skill_name", "unknown")
        t0 = time.time()
        episode_id = f"ep_{int(t0)}_{uuid.uuid4().hex[:6]}"

        # 1. skill.execution.start
        self.event_bus.publish(
            Event(
                topic="skill.execution.start",
                payload={
                    "episode_id": episode_id,
                    "request_id": request_id,
                    "skill_name": skill_name,
                    "instruction": instruction,
                    "parameters": action.get("parameters", {}),
                    "robot_id": self.config.robot_id,
                    "agent_request": action,
                },
                source="runtime",
                priority=EventPriority.HIGH,
                trace_id=request_id,
            )
        )

        # 2. Provider inference (action plan)
        provider_result: dict[str, Any] = {}
        try:
            capability = action.get("capability", f"skill.{skill_name}")
            provider_inputs = action.get("parameters", {})
            provider_result = self.capability_invoke(
                capability,
                provider_inputs,
                context={
                    "instruction": instruction,
                    "episode_id": episode_id,
                    "task_id": action.get("task_id", request_id),
                    "request_id": request_id,
                },
            )
        except Exception as e:
            provider_result = {"status": "error", "error": str(e)}

        # Record the actual action choice as an auditable reasoning summary in
        # the same mission trace. This is structured evidence, not private CoT.
        decision_summary = self._trace_execution_decision(
            instruction=instruction,
            action=action,
            provider_result=provider_result,
        )

        # 3. Sandbox firewall check
        sandbox_result = self.sandbox_check(action)
        is_blocked = sandbox_result.get("decision") == "BLOCK"

        # 4. provider.inference.completed
        self.event_bus.publish(
            Event(
                topic="rosclaw.provider.inference.completed",
                payload={
                    "episode_id": episode_id,
                    "request_id": request_id,
                    "capability": action.get("capability", ""),
                    "provider": provider_result.get("provider", ""),
                    "status": provider_result.get("status", "unknown"),
                    "latency_ms": int((time.time() - t0) * 1000),
                },
                source="runtime",
                priority=EventPriority.NORMAL,
            )
        )

        # 5. Apply the trajectory only in the digital twin. The dedicated
        # ROBOT_ACTION span states physical_actuation=False so a simulated
        # validation run can never be mistaken for a hardware command.
        result, trajectory_data, is_blocked = self._trace_trajectory_execution(
            action,
            sandbox_result,
            {
                "episode_id": episode_id,
                "request_id": request_id,
                "task_id": action.get("task_id", request_id),
                "skill_id": skill_name,
            },
        )
        self._trace_execution_state(result, trajectory_data)

        duration = time.time() - t0

        # 6. sandbox events
        recovery_hint: dict[str, Any] | None = None
        if is_blocked:
            failure_violations = result.get("violations") or sandbox_result.get("violations", [])
            failure_reason = result.get("reason") or sandbox_result.get("reason", "")
            failure_text = " ".join(
                [
                    str(failure_reason),
                    *[
                        (
                            str(violation.get("description", ""))
                            if isinstance(violation, dict)
                            else str(violation)
                        )
                        for violation in failure_violations
                    ],
                ]
            ).lower()
            if "joint" in failure_text and "limit" in failure_text:
                sandbox_failure_type = "joint_limit_exceeded"
            elif "collision" in failure_text:
                sandbox_failure_type = "collision_detected"
            elif "workspace" in failure_text or "out of bounds" in failure_text:
                sandbox_failure_type = "workspace_boundary_exceeded"
            else:
                sandbox_failure_type = "firewall_blocked"

            validation = result.get("validation")
            failure_event_already_published = bool(
                isinstance(validation, dict) and validation.get("event_published")
            )
            if not failure_event_already_published:
                self.event_bus.publish(
                    Event(
                        topic="firewall.action_blocked",
                        payload={
                            "episode_id": episode_id,
                            "request_id": request_id,
                            "task_id": action.get("task_id", request_id),
                            "robot_id": self.config.robot_id,
                            "skill_id": skill_name,
                            "failure_type": sandbox_failure_type,
                            "action": action,
                            "violations": failure_violations,
                            "reason": failure_reason,
                            "recovery_owner": "runtime.closed_loop",
                        },
                        source="sandbox",
                        priority=EventPriority.HIGH,
                        trace_id=request_id,
                    )
                )
            # Memory auto-ingests firewall.action_blocked via EventBus subscription
            # (see MemoryInterface._on_firewall_action_blocked)
            # Runtime owns recovery for this closed loop. The marker above
            # prevents Runtime/HOW EventBus subscribers from issuing duplicate
            # suggestions for the same failure.
            recovery_hint = self._trace_how_recovery(
                sandbox_failure_type,
                {
                    "episode_id": episode_id,
                    "task_id": action.get("task_id", request_id),
                    "request_id": request_id,
                    "skill_name": skill_name,
                    "instruction": instruction,
                    "violations": failure_violations,
                    "reason": failure_reason,
                },
            )
            if recovery_hint:
                result["recovery_hint"] = recovery_hint
                self.event_bus.publish(
                    Event(
                        topic="rosclaw.how.recovery_hint.generated",
                        payload={
                            "episode_id": episode_id,
                            "failure_id": episode_id,
                            "request_id": request_id,
                            "task_id": action.get("task_id", request_id),
                            "robot_id": self.config.robot_id,
                            "skill_id": skill_name,
                            "hint": recovery_hint.get("hint", ""),
                            "rule_id": recovery_hint.get("rule_id", ""),
                            "source": recovery_hint.get("source", ""),
                            "failure_type": sandbox_failure_type,
                            "evidence_refs": recovery_hint.get("evidence_refs", []),
                        },
                        source="how",
                        priority=EventPriority.HIGH,
                    )
                )
        else:
            self.event_bus.publish(
                Event(
                    topic="rosclaw.sandbox.episode.started",
                    payload={
                        "episode_id": episode_id,
                        "request_id": request_id,
                        "world_id": getattr(self._sandbox, "_world_id", "empty")
                        if self._sandbox
                        else "empty",
                        "robot_id": self.config.robot_id,
                    },
                    source="sandbox",
                    priority=EventPriority.NORMAL,
                )
            )
            self.event_bus.publish(
                Event(
                    topic="rosclaw.sandbox.action.allowed",
                    payload={
                        "episode_id": episode_id,
                        "request_id": request_id,
                        "risk_score": sandbox_result.get("risk_score", 0.0),
                    },
                    source="sandbox",
                    priority=EventPriority.NORMAL,
                )
            )

        # 7. skill.execution.complete
        self.event_bus.publish(
            Event(
                topic="skill.execution.complete",
                payload={
                    "episode_id": episode_id,
                    "request_id": request_id,
                    "skill_name": skill_name,
                    "result": result,
                    "duration_sec": duration,
                    "trajectory_waypoints": len(trajectory_data),
                    # The Runtime publishes an explicit praxis terminal event
                    # after critic evaluation; standalone skills do not.
                    "praxis_pending": True,
                },
                source="runtime",
                priority=EventPriority.HIGH,
            )
        )

        # 8. Critic evaluation
        critic_reward, critic_status = self._trace_critic_evaluation(
            result,
            trajectory_data,
            is_blocked=is_blocked,
            episode_id=episode_id,
            task_id=str(action.get("task_id", request_id)),
        )

        self.event_bus.publish(
            Event(
                topic="rosclaw.critic.success.detected",
                payload={
                    "episode_id": episode_id,
                    "request_id": request_id,
                    "reward": critic_reward,
                    "status": critic_status,
                    "skill_name": skill_name,
                },
                source="critic",
                priority=EventPriority.NORMAL,
            )
        )

        # 9. praxis.completed / praxis.failed
        final_event_topic = "praxis.completed" if result.get("status") == "ok" else "praxis.failed"
        self.event_bus.publish(
            Event(
                topic=final_event_topic,
                payload={
                    "episode_id": episode_id,
                    "event_type": "success" if result.get("status") == "ok" else "failure",
                    "correlation_id": request_id,
                    "request_id": request_id,
                    "task_id": action.get("task_id", request_id),
                    "robot_id": self.config.robot_id,
                    "skill_id": skill_name,
                    "skill_name": skill_name,
                    "instruction": instruction,
                    "initial_state": action.get("initial_state"),
                    "final_state": result,
                    "duration_sec": duration,
                    "outcome": {"reward": critic_reward, "status": critic_status},
                    "trajectory": trajectory_data,
                    "recovery_owner": "runtime.closed_loop" if is_blocked else None,
                },
                source="runtime",
                priority=EventPriority.NORMAL,
            )
        )

        # 10. Memory auto-ingest
        if self._memory is not None:
            with self._tracer.start_span(
                "memory.store_experience",
                "MEMORY",
                source="memory",
                operation="experience.store",
                attributes={"robot.id": self.config.robot_id},
                robot_id=self.config.robot_id,
                episode_id=episode_id,
                mission_id=str(action.get("task_id", request_id)),
            ) as memory_span:
                tags = [skill_name, self.config.robot_id]
                if is_blocked:
                    tags.append("blocked")
                if result.get("status") == "ok":
                    tags.append("success")
                else:
                    tags.append("failure")
                retrieved = provider_result.get("memory_context")
                retrieved_experience_ids = []
                if isinstance(retrieved, dict):
                    retrieved_experience_ids = [
                        item["id"]
                        for item in retrieved.get("experiences", [])
                        if isinstance(item, dict) and item.get("id")
                    ]
                grounding_refs = provider_result.get("grounding_evidence_refs", [])
                memory_span.set_input(
                    {
                        "event_id": episode_id,
                        "instruction": instruction,
                        "outcome": "success" if result.get("status") == "ok" else "failure",
                        "tags": tags,
                        "retrieved_experience_ids": retrieved_experience_ids,
                    }
                )
                try:
                    record_id = self._memory.store_experience(
                        event_id=episode_id,
                        event_type="praxis",
                        instruction=instruction,
                        outcome="success" if result.get("status") == "ok" else "failure",
                        duration_sec=duration,
                        error_details=(result.get("reason") if is_blocked else result.get("error")),
                        tags=tags,
                        metadata={
                            "request_id": request_id,
                            "trace_id": request_id,
                            "skill_name": skill_name,
                            "critic_reward": critic_reward,
                            "critic_status": critic_status,
                            "trajectory_waypoints": len(trajectory_data),
                            "sandbox_blocked": is_blocked,
                            "provider": provider_result.get("provider", ""),
                            "validation": sandbox_result,
                            "decision_summary": decision_summary,
                            "grounding_evidence_refs": grounding_refs,
                            "retrieved_experience_ids": retrieved_experience_ids,
                            "recovery_hint": recovery_hint,
                        },
                    )
                    reference = f"memory://experience/{record_id}"
                    memory_span.set_output(
                        {"status": "stored", "record_id": record_id, "reference": reference}
                    )
                    memory_span.add_evidence(reference)
                except Exception as exc:  # noqa: BLE001 - persistence is non-fatal
                    memory_span.set_output({"status": "error", "error": str(exc)})
                    memory_span.set_status("ERROR", str(exc))
                    logger.info("Memory auto-ingest failed (non-fatal): %s", exc)

        # KNOW post-execution recording
        if self._knowledge is not None:
            with self._tracer.start_span(
                "knowledge.record_usage",
                "CONTEXT",
                source="know",
                operation="knowledge.usage.record",
                attributes={"robot.id": self.config.robot_id},
                robot_id=self.config.robot_id,
                episode_id=episode_id,
                mission_id=str(action.get("task_id", request_id)),
            ) as knowledge_span:
                knowledge_context = provider_result.get("knowledge_context")
                knowledge_refs = self._knowledge_evidence_refs(
                    knowledge_context if isinstance(knowledge_context, dict) else None
                )
                usage_context = {
                    "episode_id": episode_id,
                    "request_id": request_id,
                    "trace_id": request_id,
                    "robot_id": self.config.robot_id,
                    "skill_name": skill_name,
                    "capability": action.get("capability", f"skill.{skill_name}"),
                    "execution_status": result.get("status", "unknown"),
                    "duration_sec": duration,
                    "knowledge_queried": knowledge_context is not None,
                    "evidence_refs": knowledge_refs,
                }
                knowledge_span.set_input(usage_context)
                try:
                    self._knowledge.record_knowledge_usage(usage_context)
                    reference = f"know://usage/{episode_id}"
                    knowledge_span.set_output({"status": "recorded", "reference": reference})
                    knowledge_span.add_evidence(reference)
                    for evidence_ref in knowledge_refs:
                        knowledge_span.add_evidence(evidence_ref)
                except Exception as exc:  # noqa: BLE001 - persistence is non-fatal
                    knowledge_span.set_output({"status": "error", "error": str(exc)})
                    knowledge_span.set_status("ERROR", str(exc))
                    logger.info("KNOW post-execution recording failed (non-fatal): %s", exc)

        # 11. dashboard.trace.updated
        self.event_bus.publish(
            Event(
                topic="rosclaw.dashboard.trace.updated",
                payload={
                    "episode_id": episode_id,
                    "request_id": request_id,
                    "robot_id": self.config.robot_id,
                    "skill_name": skill_name,
                    "status": result.get("status", "unknown"),
                    "critic_reward": critic_reward,
                    "duration_sec": duration,
                },
                source="dashboard",
                priority=EventPriority.LOW,
            )
        )

        result.setdefault("episode_id", episode_id)
        result.setdefault("request_id", request_id)
        result.setdefault("decision_summary", decision_summary)
        return result

    def _generate_trajectory(self, action: dict[str, Any]) -> list[list[float]]:
        """Generate a joint trajectory from action parameters."""
        target = (
            action.get("target_pose")
            or action.get("target")
            or action.get("parameters", {}).get("target_pose")
        )
        if target and isinstance(target, list):
            steps = 10
            start = [0.0] * len(target)
            trajectory = []
            for i in range(steps + 1):
                t = i / steps
                waypoint = [start[j] + (target[j] - start[j]) * t for j in range(len(target))]
                trajectory.append(waypoint)
            return trajectory
        return [
            [0.0, -1.57, 1.57, 0.0, 0.0, 0.0],
            [0.1, -1.4, 1.4, 0.0, 0.1, 0.0],
            [0.2, -1.2, 1.2, 0.0, 0.2, 0.0],
            [0.3, -1.0, 1.0, 0.0, 0.3, 0.0],
            [0.4, -0.8, 0.8, 0.0, 0.4, 0.0],
        ]

    def get_status(self) -> dict:
        """Get comprehensive runtime status."""
        sense_status: dict[str, Any] = {
            "enabled": self.config.enable_sense,
            "available": self._sense is not None,
        }
        if self._sense is not None:
            try:
                latest = self._sense.get_body_sense()
                if latest is not None:
                    sense_status["overall_status"] = latest.overall_status
                    sense_status["blocked_capabilities"] = latest.blocked_capabilities
                    sense_status["degraded_capabilities"] = latest.degraded_capabilities
            except Exception as exc:  # noqa: BLE001
                sense_status["error"] = str(exc)

        return {
            "robot_id": self.config.robot_id,
            "runtime_state": self.state.name,
            "event_bus": {
                "topics": self.event_bus.topics,
                "history_size": len(self.event_bus._event_history),
            },
            "modules": {
                "firewall": self._firewall is not None,
                "memory": self._memory is not None,
                "practice": self._practice is not None,
                "swarm": self._swarm is not None,
                "skill_manager": self._skill_manager is not None,
                "e_urdf": self._e_urdf is not None,
                "provider_layer": self._provider_registry is not None,
                "auto": self._auto is not None,
                "sense": self._sense is not None,
                "knowledge_v2": self._knowledge_v2 is not None,
            },
            "knowledge": (
                self._knowledge_v2.health()
                if self._knowledge_v2 is not None
                else {
                    "status": "legacy" if self._knowledge is not None else "disabled",
                    "mode": "legacy" if self._knowledge is not None else "disabled",
                    "memory_boundary": (
                        "legacy_shared_store" if self._knowledge is not None else "isolated"
                    ),
                }
            ),
            "body_sense": sense_status,
            "embodied_memory": {
                "attached": self.config.embodied_memory is not None,
                "has_world_objects": (self._memory.has_embodied_memory if self._memory else False),
            },
            "drivers": list(self._mcp_drivers.keys()),
        }


class _HowProxy:
    """Sync wrapper for HeuristicEngine with EventBus transparency.

    All calls are proxied through the EventBus so that other modules
    (Dashboard, Memory, etc.) can observe How activity without direct coupling.
    """

    def __init__(self, engine, run_async, event_bus: Any | None = None):
        self._engine = engine
        self._run_async = run_async
        self._event_bus = event_bus

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._engine, name)
        if not callable(attr):
            return attr

        def _wrapper(*args, **kwargs):
            import asyncio

            # Publish request event for observability / decoupling
            if self._event_bus is not None:
                with contextlib.suppress(Exception):
                    self._event_bus.publish(
                        Event(
                            topic=f"how.{name}.requested",
                            payload={"method": name, "args": str(args), "kwargs": str(kwargs)},
                            source="runtime_proxy",
                        )
                    )

            # Execute the real call (async → sync via _run_async)
            try:
                if asyncio.iscoroutinefunction(attr):
                    result = self._run_async(attr(*args, **kwargs))
                else:
                    result = attr(*args, **kwargs)
            except Exception as exc:
                if self._event_bus is not None:
                    with contextlib.suppress(Exception):
                        self._event_bus.publish(
                            Event(
                                topic=f"how.{name}.failed",
                                payload={"method": name, "error": str(exc)},
                                source="runtime_proxy",
                            )
                        )
                raise

            # Publish completion event
            if self._event_bus is not None:
                with contextlib.suppress(Exception):
                    self._event_bus.publish(
                        Event(
                            topic=f"how.{name}.completed",
                            payload={"method": name, "result_type": type(result).__name__},
                            source="runtime_proxy",
                        )
                    )
            return result

        return _wrapper


class _MemoryProxy:
    """Transparent proxy for MemoryInterface with EventBus publishing.

    Every Memory call is mirrored as an EventBus event so that the
    rest of the system (Dashboard, Practice, etc.) can observe
    Memory activity without direct coupling to Runtime.
    """

    def __init__(self, memory, event_bus: Any | None = None):
        self._memory = memory
        self._event_bus = event_bus

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._memory, name)
        if not callable(attr):
            return attr

        def _wrapper(*args, **kwargs):
            if self._event_bus is not None:
                with contextlib.suppress(Exception):
                    self._event_bus.publish(
                        Event(
                            topic=f"memory.{name}.requested",
                            payload={"method": name, "args": str(args), "kwargs": str(kwargs)},
                            source="runtime_proxy",
                        )
                    )

            try:
                result = attr(*args, **kwargs)
            except Exception as exc:
                if self._event_bus is not None:
                    with contextlib.suppress(Exception):
                        self._event_bus.publish(
                            Event(
                                topic=f"memory.{name}.failed",
                                payload={"method": name, "error": str(exc)},
                                source="runtime_proxy",
                            )
                        )
                raise

            if self._event_bus is not None:
                with contextlib.suppress(Exception):
                    self._event_bus.publish(
                        Event(
                            topic=f"memory.{name}.completed",
                            payload={"method": name, "result_type": type(result).__name__},
                            source="runtime_proxy",
                        )
                    )
            return result

        return _wrapper
