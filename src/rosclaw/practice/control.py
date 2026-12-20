"""Own one foreground practice recording per workspace. No robot control."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import stat
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from uuid import uuid4

from rosclaw.firstboot.workspace import get_rosclaw_home
from rosclaw.utils.files import open_directory, private_directory, private_json, publish_bytes

from .config import (
    PracticeConfig,
    SeekDBConfig,
    SourceConfig,
    get_default_data_root,
    resolve_data_root,
)

_ACTIVE = "active.json"


def _check_robot(robot: str) -> None:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,254}", robot):
        raise ValueError(
            "Use a single robot identifier with letters, digits, hyphens or underscores"
        )


def _install_default(path: Path, values: dict) -> None:
    import yaml

    with open_directory(path.parent, create=True) as directory:
        try:
            publish_bytes(directory, path.name, yaml.safe_dump(values).encode(), replace=False)
        except FileExistsError:
            mode = os.stat(path.name, dir_fd=directory, follow_symlinks=False).st_mode
            if not stat.S_ISREG(mode):
                raise ValueError(f"Unsafe configuration path {path}") from None


def cmd_practice_init(args: argparse.Namespace) -> int:
    root = get_rosclaw_home() / "practice"
    data = get_default_data_root()
    try:
        _check_robot(args.robot)
        _install_default(
            root / "config.yaml",
            {
                "data_root": str(data),
                "seekdb": {"enabled": False, "url": "", "fallback_dir": str(data / "fallback")},
            },
        )
        _install_default(
            root / "robots" / args.robot / "robot.yaml",
            {"robot_id": args.robot, "robot_type": "unknown"},
        )
    except (OSError, ValueError) as exc:
        print(f"Practice init failed: {exc}", file=sys.stderr)
        return 1
    print(f"[rosclaw-practice] Initialized for robot '{args.robot}' in {root}")
    return 0


def _parse_duration(value: str | None) -> float | None:
    """Parse a human-readable duration into seconds."""
    if value is None:
        return None
    value = value.strip()
    if value.endswith("ms"):
        seconds = float(value[:-2]) / 1000.0
    elif value.endswith("s"):
        seconds = float(value[:-1])
    elif value.endswith("m"):
        seconds = float(value[:-1]) * 60.0
    elif value.endswith("h"):
        seconds = float(value[:-1]) * 3600.0
    else:
        seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"duration must be positive, got {value}")
    return seconds


def _parse_sources(value: str | None) -> SourceConfig:
    """Parse a comma-separated source list into a SourceConfig.

    An empty or whitespace-only string disables all sources.  When a list is
    provided, only the named sources are enabled; the dataclass defaults are
    intentionally cleared so ``--sources runtime`` means *only* runtime.
    """
    sources = SourceConfig()
    # Start from all-False so callers get exactly what they asked for.
    for name in vars(sources):
        setattr(sources, name, False)

    if not value or not value.strip():
        return sources
    for name in [p.strip() for p in value.split(",") if p.strip()]:
        if name not in vars(sources):
            raise ValueError(f"Unknown source {name!r}")
        setattr(sources, name, True)
    return sources


def _resolve_robot(home: Path, robot: str) -> str:
    from rosclaw.body.resolver import BodyResolver

    def normalized(name: str) -> str:
        return name.strip().lower().replace("-", "_")

    entries = BodyResolver.list_workspace_bodies(home)
    if any(entry.body_id == robot for entry in entries):
        return robot
    matches = [
        entry.body_id for entry in entries if normalized(entry.profile_id) == normalized(robot)
    ]
    if len(matches) > 1:
        raise ValueError("Several bodies use this profile. Specify one instance ID")
    return matches[0] if matches else robot


def _options(args: argparse.Namespace, home: Path) -> PracticeConfig:
    _check_robot(args.robot)
    sample_hz = float(getattr(args, "sample_hz", 1.0))
    if not math.isfinite(sample_hz) or sample_hz <= 0:
        raise ValueError("Sample rate must be positive and finite")
    duration = _parse_duration(args.duration)
    sources = _parse_sources(args.sources)
    if sources.dds and not args.mock:
        raise ValueError(
            "DDS requires a configured SenseRuntime in the SDK. Only --mock supplies synthetic data"
        )
    skill = getattr(args, "skill", None)
    provider = getattr(args, "provider", None)
    capability = getattr(args, "capability", None)
    if sources.camera or sources.provider or skill or provider:
        from .camera import CAMERA_SKILL
        from .camera_fixture import check_options

        if not args.mock:
            raise ValueError(
                "Use practice run --action-id for a camera recording. Use --mock only for synthetic data"
            )
        skill = skill or CAMERA_SKILL
        check_options(skill, provider, capability)
        sources.camera = sources.sandbox = sources.runtime = True
        sources.provider = sources.provider or bool(provider)
        sources.agent = False

    database = SeekDBConfig()
    if args.seekdb:
        from rosclaw.firstboot.config import load_rosclaw_yaml
        from rosclaw.memory.seekdb_client import SeekDBAddress
        from rosclaw.storage.factory import resolve_store_config

        settings = resolve_store_config(load_rosclaw_yaml(home) or {}, home)
        if settings["backend"] not in ("mysql", "seekdb_server") or not settings["url"]:
            raise ValueError("--seekdb requires the workspace SQL DSN or ROSCLAW_SEEKDB_URL")
        SeekDBAddress.parse(settings["url"])
        database = SeekDBConfig(enabled=True, url=settings["url"])
    robot = _resolve_robot(home, args.robot)
    return PracticeConfig(
        robot_id=robot,
        body_id=robot,
        robot_type=args.robot_type,
        task_id=args.task,
        task_name=args.task,
        skill_id=skill,
        data_root=str(resolve_data_root(args.data_root)),
        sources=sources,
        mock=args.mock,
        duration_sec=duration,
        sample_hz=sample_hz,
        seekdb=database,
    )


def _lock(directory: int) -> bool:
    import fcntl

    try:
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _remove(directory: int, name: str) -> None:
    with suppress(FileNotFoundError):
        os.unlink(name, dir_fd=directory)


@contextmanager
def _owner(home: Path) -> Iterator[int]:
    with private_directory(home / "practice/run", create=True) as directory:
        if not _lock(directory):
            raise ValueError("A practice recording already owns this workspace")
        _remove(directory, _ACTIVE)
        yield directory


def cmd_practice_stop(args: argparse.Namespace) -> int:
    """Only request local recording finalization. Never signal another process."""
    try:
        with private_directory(get_rosclaw_home() / "practice/run") as directory:
            if _lock(directory):
                raise FileNotFoundError
            active = private_json(directory, _ACTIVE)
            generation = active.get("generation")
            session = active.get("practice_id")
            if not isinstance(generation, str) or not re.fullmatch("[0-9a-f]{32}", generation):
                raise ValueError("Invalid recording generation")
            if not isinstance(session, str) or not re.fullmatch("prac_[a-zA-Z0-9_]+", session):
                raise ValueError("Invalid practice ID")
            if args.practice_id is not None and args.practice_id != session:
                raise ValueError(f"Requested ID does not match running session {session}")
            # An old request cannot finish a subsequent recording, even if
            # the owner exits between our read and publication.
            publish_bytes(directory, f"stop-{generation}", b"")
    except FileNotFoundError:
        print("[rosclaw-practice] No active recording found.", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(f"Recording stop request failed: {exc}", file=sys.stderr)
        return 1
    print(f"Recording stop requested for {session}. Check the recorder for the final result.")
    return 0


def _requested(directory: int, name: str) -> bool:
    try:
        os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _record(home: Path, directory: int, config: PracticeConfig) -> int:
    from .coordinator import PracticeCoordinator

    interrupted = False

    def interrupt(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    with ExitStack() as cleanup:
        for sig in (signal.SIGTERM, signal.SIGINT):
            cleanup.callback(signal.signal, sig, signal.signal(sig, interrupt))
        coordinator = PracticeCoordinator(config)
        coordinator.initialize()
        cleanup.callback(coordinator.stop)
        coordinator.start()
        if coordinator.session is None:
            raise RuntimeError("Recording session did not start")
        session = coordinator.session.practice_id
        generation = uuid4().hex
        stop = f"stop-{generation}"
        cleanup.callback(_remove, directory, stop)
        cleanup.callback(_remove, directory, _ACTIVE)
        publish_bytes(
            directory,
            _ACTIVE,
            json.dumps({"practice_id": session, "generation": generation}).encode(),
        )
        print(f"[rosclaw-practice] Started session {session}", flush=True)
        next_frame = time.monotonic()
        deadline = next_frame + config.duration_sec if config.duration_sec else None
        iteration = 0
        while not interrupted and not _requested(directory, stop):
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                break
            if config.skill_id and now >= next_frame:
                from .camera_fixture import record

                iteration += 1
                record(coordinator, home, iteration)
                next_frame = time.monotonic() + 1.0 / config.sample_hz
            time.sleep(0.05)

    summary = coordinator.summary
    if not summary:
        raise RuntimeError("Recording ended without a summary")
    print(f"[rosclaw-practice] Stopped {summary.practice_id}")
    print(f"  events:   {summary.event_count}")
    print(f"  duration:  {summary.duration_ms:.1f} ms")
    print(f"  outcome:   {summary.outcome}")
    print(f"  artifacts: {summary.artifact_dir}")
    if config.seekdb.sql_ingestion_enabled:

        def label(value: bool | None) -> str:
            return "unknown" if value is None else str(value).lower()

        print(
            f"  SeekDB committed={label(summary.seekdb_committed)} reconciled={label(summary.seekdb_reconciled)}"
        )
        if not (summary.seekdb_committed and summary.seekdb_reconciled):
            print(
                f"Check the original destination and reconcile with rosclaw practice ingest-seekdb {session} using the same --data-root.",
                file=sys.stderr,
            )
            return 1
    return 0 if summary.outcome == "SUCCESS" else 1


def cmd_practice_start(args: argparse.Namespace) -> int:
    try:
        home = get_rosclaw_home()
        config = _options(args, home)
        with _owner(home) as directory:
            return _record(home, directory, config)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"[rosclaw-practice] {exc}", file=sys.stderr)
        return 1
