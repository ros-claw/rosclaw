"""ROSClaw First Boot workspace utilities."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from packaging.version import Version

from rosclaw import __version__
from rosclaw.utils.files import atomic_write_bytes, open_directory

FEEDBACK_PATHS = (
    "telemetry/events",
    "telemetry/heartbeat",
    "telemetry/uploads",
    "feedback/events",
    "feedback/crashes",
    "feedback/bundles",
    "feedback/redacted",
    "feedback/media/local_only",
    "feedback/consent",
)

DEFAULT_DIRS = [
    "config/profiles",
    "logs",
    "cache/wheels",
    "cache/downloads",
    "cache/doctor",
    "artifacts/episodes",
    "artifacts/replays",
    "artifacts/sandbox",
    "artifacts/reports",
    "data/memory",
    "data/practice",
    "data/seekdb",
    "data/registry",
    "skills/installed",
    "skills/candidates",
    "skills/champions",
    "providers/installed",
    "providers/manifests",
    "robots/installed",
    "robots/packs",
    "robots/instances",
    "robots/evidence",
    "state/locks",
    *FEEDBACK_PATHS,
    "tmp",
]


@dataclass(frozen=True)
class PlatformInfo:
    os: str
    arch: str
    is_wsl: bool
    shell: str


def resolve_home(path: str | None = None) -> Path:
    """Resolve ROSClaw home directory.

    Priority: explicit path > ROSCLAW_HOME env > ~/.rosclaw
    """
    raw = path or os.environ.get("ROSCLAW_HOME") or "~/.rosclaw"
    return Path(raw).expanduser().resolve()


def get_rosclaw_home() -> Path:
    """Return the active ROSClaw workspace root.

    Uses ``ROSCLAW_HOME`` when set, otherwise ``~/.rosclaw``.
    All modules that write persistent ROSClaw state should resolve paths
    relative to this directory instead of hard-coding ``Path.home() / '.rosclaw'``.
    """
    return resolve_home()


def install_channel() -> str:
    default = "prerelease" if Version(__version__).is_prerelease else "stable"
    return os.environ.get("ROSCLAW_CHANNEL") or default


def detect_platform() -> PlatformInfo:
    """Detect current platform."""
    import platform as _platform

    os_name = _platform.system().lower()
    arch = _platform.machine().lower()
    is_wsl = False
    try:
        with open("/proc/version", encoding="utf-8") as f:  # noqa: PTH123
            is_wsl = "microsoft" in f.read().lower()
    except OSError:
        pass

    shell = os.environ.get("SHELL", "/bin/sh").split("/")[-1]
    return PlatformInfo(os=os_name, arch=arch, is_wsl=is_wsl, shell=shell)


_FILES = (
    "state/install_id",
    "state/workspace.json",
    "state/install.json",
    "config/rosclaw.yaml",
    "config/mcp.json",
    "config/telemetry.yaml",
    "config/feedback.yaml",
    "config/installation.json",
    "config/REAL_ROBOT_SAFETY.md",
    "telemetry/local_salt",
    "feedback/consent/consent.json",
    "feedback/consent/audit.jsonl",
)


class SetupError(ValueError):
    """A workspace-relative path and a diagnostic safe to display."""

    def __init__(self, file: str, message: str) -> None:
        self.file = file
        super().__init__(message)


def setup_home(path: str | None = None) -> Path:
    """Keep symlinks visible through setup validation."""
    raw = path or os.environ.get("ROSCLAW_HOME") or "~/.rosclaw"
    return Path(raw).expanduser().absolute()


@contextlib.contextmanager
def setup_lock(home: Path) -> Iterator[None]:
    import fcntl

    with open_directory(home, create=True) as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SetupError(".", "Workspace setup is already in progress.") from exc
        yield


def read_json_mapping(home: Path, name: str) -> dict:
    def unique(pairs: list[tuple[str, object]]) -> dict:
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("Duplicate field")
        return data

    def invalid(_: str) -> None:
        raise ValueError("Non-finite value")

    path = home / name
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_bytes(), object_pairs_hook=unique, parse_constant=invalid)
        if not isinstance(data, dict):
            raise ValueError("Expected a mapping")
    except (OSError, ValueError, RecursionError) as exc:
        raise SetupError(name, "Check the JSON object and remove duplicate fields.") from exc
    return data


def check_workspace_paths(home: Path) -> None:
    """Check every output before creating state or appending audit events."""
    for name in (*DEFAULT_DIRS, "backups", *_FILES):
        target = home / name
        if target.is_symlink() or any(p.is_symlink() for p in target.parents):
            raise SetupError(name, "Review linked workspace path.")
        if target.exists():
            if name in _FILES:
                if not target.is_file() or target.stat().st_nlink != 1:
                    raise SetupError(name, "Expected an unlinked regular file.")
            elif not target.is_dir():
                raise SetupError(name, "Expected a directory.")


def workspace_state(home: Path) -> dict:
    work = home / "state/workspace.json"
    identity = home / "state/install_id"
    previous = read_json_mapping(home, "state/workspace.json")
    installed = read_json_mapping(home, "state/install.json")
    ids = []
    if work.exists():
        ids.append(previous.get("install_id"))
    if "install_id" in installed:
        ids.append(installed["install_id"])
    if identity.exists():
        ids.append(identity.read_text(encoding="utf-8").strip())
    if any(not isinstance(i, str) or not i.strip() or i != ids[0] for i in ids):
        raise SetupError("state", "Review inconsistent workspace and install IDs.")
    return {**previous, "install_id": ids[0] if ids else str(uuid.uuid4())}


def _save_workspace(home: Path, state: dict) -> None:
    identity = home / "state/install_id"
    if not identity.exists():
        atomic_write_bytes(identity, state["install_id"].encode())
    state.setdefault("schema_version", "1.0")
    state["updated_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    atomic_write_bytes(
        home / "state/workspace.json", json.dumps(state, indent=2, ensure_ascii=False).encode()
    )


def init_workspace(home: Path, force: bool = False) -> dict:
    """Create workspace directories. Force skips the prompt and retains identity."""
    check_workspace_paths(home)
    state = workspace_state(home)
    for rel in DEFAULT_DIRS:
        (home / rel).mkdir(parents=True, exist_ok=True)
    _save_workspace(home, state)
    return state


def backup_file(path: Path) -> Path | None:
    """Keep private, non-overwriting snapshots even for rapid repeated runs."""
    if not path.exists():
        return None
    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    target = path.parent.parent / "backups" / f"{path.name}.{ts}.{uuid.uuid4().hex}.bak"
    with open_directory(target.parent.absolute(), create=True) as parent, path.open("rb") as source:
        fd = os.open(target.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
        with os.fdopen(fd, "wb") as output:
            shutil.copyfileobj(source, output)
    return target


def is_workspace_initialized(home: Path) -> bool:
    """Check whether a workspace has been initialized."""
    return (home / "state" / "workspace.json").exists()


def load_install_state(home: Path) -> dict | None:
    """Load install.json if present."""
    path = home / "state" / "install.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (ValueError, OSError):
        return None


def save_install_state(home: Path, state: dict) -> Path:
    """Write install.json and return its path."""
    path = home / "state" / "install.json"
    atomic_write_bytes(path, json.dumps(state, indent=2, ensure_ascii=False).encode())
    return path


def ensure_minimal_workspace(
    home: Path, platform: PlatformInfo | None = None, *, backend: str | None = None
) -> dict:
    """Create the minimal workspace skeleton used by the bootstrapper.

    This creates config/, logs/, cache/, state/, feedback and telemetry directories
    and writes install.json without generating the full runtime config.
    It is used by scripts/get.sh.
    """
    check_workspace_paths(home)
    workspace = workspace_state(home)
    for rel in ("config", "logs", "cache", "state", *FEEDBACK_PATHS):
        (home / rel).mkdir(parents=True, exist_ok=True)
    if not (home / "state/workspace.json").exists():
        workspace["initialized"] = True
        _save_workspace(home, workspace)
    elif not (home / "state/install_id").exists():
        atomic_write_bytes(home / "state/install_id", workspace["install_id"].encode())

    if platform is None:
        platform = detect_platform()

    import sys

    previous = read_json_mapping(home, "state/install.json")
    state = {
        **previous,
        "schema_version": "1.0",
        "install_id": workspace["install_id"],
        "installed_at": previous.get("installed_at")
        or datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "installer_version": __version__,
        "install_backend": backend or previous.get("install_backend", "unknown"),
        "install_channel": install_channel(),
        "platform": {
            "os": platform.os,
            "arch": platform.arch,
            "is_wsl": platform.is_wsl,
            "shell": platform.shell,
        },
        "python": {
            "path": sys.executable,
            "version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        },
        "firstboot_completed": previous.get("firstboot_completed") is True,
        "last_doctor_status": previous.get("last_doctor_status", "pending"),
    }
    save_install_state(home, state)
    return state
