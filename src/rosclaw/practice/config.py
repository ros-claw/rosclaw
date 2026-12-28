"""Configuration and session objects for rosclaw-practice."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rosclaw.firstboot.workspace import get_rosclaw_home

if TYPE_CHECKING:
    from rosclaw.memory.seekdb_client import StructuredStore

PRACTICE_DATA_ROOT_ENV = "ROSCLAW_PRACTICE_DATA_ROOT"


def practice_http_endpoint() -> str | None:
    """A SQL DSN must never enable an HTTP export."""
    dedicated = os.getenv("ROSCLAW_PRACTICE_HTTP_ADAPTER_URL")
    legacy = os.getenv("ROSCLAW_SEEKDB_URL", "")
    return dedicated or (legacy if legacy.lower().startswith(("http://", "https://")) else None)


def practice_http_destination(url: str) -> str:
    """Bind host, port and adapter path without putting request credentials into a queue."""
    from urllib.parse import urlsplit

    from rosclaw.contracts.common import fact_digest

    try:
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.port == 0
            or any(c.isspace() or ord(c) < 32 or c in "?#\\@" for c in url)
        ):
            raise ValueError
        return fact_digest({
            "scheme": parsed.scheme, "host": parsed.hostname,
            "port": parsed.port or (443 if parsed.scheme == "https" else 80),
            "path": parsed.path.rstrip("/"),
        })
    except (ValueError, TypeError, AttributeError):
        raise ValueError("Use an HTTP adapter URL without userinfo, query or fragment") from None


def practice_sql_url(*, url: str | None = None, path: str | None = None) -> str:
    """Pin the fact destination before recording. Index-only stores cannot commit facts."""
    from rosclaw.firstboot.config import load_rosclaw_yaml
    from rosclaw.memory.seekdb_client import SeekDBAddress
    from rosclaw.storage.factory import StoreConfigurationError, resolve_store_config

    home = get_rosclaw_home()
    settings = resolve_store_config(load_rosclaw_yaml(home) or {}, home, url=url, path=path)
    dsn = settings["url"]
    if settings["backend"] not in {"mysql", "seekdb_server"} or not isinstance(dsn, str) or not dsn:
        raise StoreConfigurationError(
            "Practice facts require the workspace SQL DSN or ROSCLAW_SEEKDB_URL"
        )
    try:
        SeekDBAddress.parse(dsn)
    except ValueError as exc:
        raise StoreConfigurationError(
            "Invalid SeekDB SQL DSN. Use seekdb://user@host:2881/database"
        ) from exc
    if os.environ.get("ROSCLAW_SEEKDB_MODE", "").strip().lower() not in ("", "server"):
        raise StoreConfigurationError("Practice SQL requires server mode")
    return dsn


def practice_store(*, url: str | None = None, path: str | None = None) -> StructuredStore:
    from rosclaw.storage.factory import StoreFactory

    return StoreFactory.create_structured_store(
        backend="mysql", url=practice_sql_url(url=url, path=path)
    )


def get_default_data_root() -> Path:
    """Return the writable Practice root for the active ROSClaw workspace."""
    configured = os.environ.get(PRACTICE_DATA_ROOT_ENV)
    if configured:
        return Path(configured).expanduser()
    return get_rosclaw_home() / "data" / "practice"


def resolve_data_root(data_root: str | Path | None = None) -> Path:
    """Resolve an explicit Practice root or the active workspace default."""
    if data_root is None or not str(data_root).strip():
        return get_default_data_root()
    return Path(data_root).expanduser()


# Compatibility exports for callers that imported the original constants.
# Internal defaults use the functions above so ROSCLAW_HOME remains dynamic.
DEFAULT_DATA_ROOT = str(get_default_data_root())
DEFAULT_FALLBACK_DIR = str(get_default_data_root() / "fallback")
DEFAULT_INDEX_DIR = str(get_default_data_root() / "indexes")
DEFAULT_CONFIG_ROOT = get_rosclaw_home() / "practice"


@dataclass
class RecorderConfig:
    """Writer settings for a practice session."""

    jsonl_enabled: bool = True
    jsonl_rotate_mb: float = 512.0

    mcap_enabled: bool = False
    mcap_compression: str = "zstd"
    mcap_chunk_size_bytes: int = 4 * 1024 * 1024

    frames_enabled: bool = False
    # Continuous camera frame recording: emit one frame_event per sampled
    # frame at ``frame_hz`` and save keyframe images at ``keyframe_hz``.
    frame_hz: float = 30.0
    keyframe_hz: float = 1.0

    # Continuous telemetry sampling
    telemetry_enabled: bool = True
    telemetry_hz: float = 5.0
    rgb_format: str = "jpg"
    depth_format: str = "png16"

    # Maximum time session finalize waits for the catalog batch writers to
    # commit every queued event before the manifest is written.  A timeout
    # never aborts finalize (the robot must not be blocked); an unsatisfied
    # barrier is logged CRITICAL and surfaced via ``db reconcile``.
    finalize_flush_timeout_sec: float = 30.0

    # Set False for long captures that prioritize fewer chunks over narrow reads.
    mcap_split_large_events: bool = True


@dataclass
class SeekDBConfig:
    """SeekDB integration settings.

    ``url`` is the SQL DSN for the knowledge store (seekdb:// or mysql://).
    ``http_adapter_url`` is the HTTP endpoint for the optional
    rosclaw_practice SeekDB bridge (ExperienceCommitter).  Keeping them
    separate removes the ambiguity that caused 2881 to be interpreted as
    both SQL and HTTP.
    """

    enabled: bool = False
    # Constructing a local recorder must never opt in to exporting data.
    url: str | None = None
    http_adapter_url: str | None = None
    fallback_dir: str = field(
        default_factory=lambda: os.environ.get(
            "ROSCLAW_SEEKDB_FALLBACK_DIR", str(get_default_data_root() / "fallback")
        )
    )
    table: str = "praxis_events"
    timeout_sec: float = 2.0

    @property
    def integration_enabled(self) -> bool:
        """True if any SeekDB integration (HTTP bridge or SQL ingestion) is configured."""
        return self.enabled or bool(self.url) or bool(self.http_adapter_url)

    @property
    def sql_ingestion_enabled(self) -> bool:
        """True if a SQL DSN is configured for post-session ingestion."""
        return bool(self.url)


@dataclass
class SourceConfig:
    """Which data sources to record."""

    dds: bool = False
    ros2: bool = False
    camera: bool = False
    agent: bool = True
    provider: bool = False
    sandbox: bool = False
    runtime: bool = True
    human: bool = False


@dataclass
class PracticeConfig:
    """Top-level configuration for a PracticeCoordinator."""

    robot_id: str = "default_robot"
    robot_type: str | None = None
    task_id: str | None = None
    task_name: str | None = None
    skill_id: str | None = None
    session_name: str | None = None

    data_root: str = field(default_factory=lambda: str(get_default_data_root()))
    config_root: Path = field(default_factory=lambda: get_rosclaw_home() / "practice")
    sources: SourceConfig = field(default_factory=SourceConfig)
    recorder: RecorderConfig = field(default_factory=RecorderConfig)
    seekdb: SeekDBConfig = field(default_factory=SeekDBConfig)

    # Runtime knobs
    mock: bool = False
    duration_sec: float | None = None
    sample_hz: float = 1.0
    publish_to_event_bus: bool = True

    # Optional pre-built objects (used by Runtime and tests)
    event_bus: Any | None = None
    seekdb_bridge: Any | None = None
    sense_runtime: Any | None = None
    body_id: str | None = None

    @property
    def data_root_path(self) -> Path:
        return resolve_data_root(self.data_root)

    @property
    def sessions_dir(self) -> Path:
        return self.data_root_path / "sessions"

    @property
    def indexes_dir(self) -> Path:
        return self.data_root_path / "indexes"

    @property
    def fallback_dir(self) -> Path:
        return Path(self.seekdb.fallback_dir)


@dataclass
class PracticeSession:
    """Live practice session handle."""

    practice_id: str
    robot_id: str
    task_id: str | None
    task_name: str | None
    skill_id: str | None
    session_dir: Path
    start_time_ns: int
    start_time_utc: str
    robot_type: str | None = None
    session_id: str | None = None
    episode_id: str | None = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PracticeSummary:
    """Result returned when a practice session stops."""

    practice_id: str
    robot_id: str
    outcome: str = "UNKNOWN"
    reward: float | None = None
    duration_ms: float | None = None
    event_count: int = 0
    artifact_dir: Path | None = None
    mcap_path: Path | None = None
    seekdb_committed: bool | None = None
    failure_labels: list[str] = field(default_factory=list)
    # PR-DF-04: session-close fact-pipeline observation
    # (verify passed/errors/warnings); None = verify did not run.
    fact_verify: dict | None = None
    end_time_utc: str | None = None
    recovery_sha256: str | None = None
    seekdb_reconciled: bool | None = None
