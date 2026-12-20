"""Install Hardware MCP servers from public git repositories or local paths.

This module implements ``rosclaw mcp install --from-git <url>`` and
``rosclaw mcp install --local-path <path>`` without requiring a private
registry.  It clones/copies the source, installs dependencies, records the
source commit, registers the server, and generates a runnable transport
configuration.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from rosclaw.adapter_checkout import checkout_matches
from rosclaw.adapter_registry import check_server_name, install_lock
from rosclaw.firstboot.workspace import read_json_mapping, resolve_home
from rosclaw.mcp.onboarding.installed import InstalledRecord, InstalledRegistry
from rosclaw.mcp.onboarding.rollback import RollbackContext
from rosclaw.mcp.onboarding.runner import launch_digests
from rosclaw.mcp.onboarding.schema import (
    McpManifest,
)
from rosclaw.utils.files import open_directory, publish_private
from rosclaw.utils.yaml import load_unique_yaml


@dataclass
class SourceInstallResult:
    """Outcome of installing an MCP from git or a local path."""

    success: bool
    server_name: str
    manifest_id: str
    version: str
    source_type: str
    source_url: str
    local_path: Path
    commit: str | None
    manifest_path: Path
    runtime_config_path: Path
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "server_name": self.server_name,
            "manifest_id": self.manifest_id,
            "version": self.version,
            "source_type": self.source_type,
            "source_url": self.source_url,
            "local_path": str(self.local_path),
            "commit": self.commit,
            "manifest_path": str(self.manifest_path),
            "runtime_config_path": str(self.runtime_config_path),
            "errors": list(self.errors),
        }


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _default_name(source: str) -> str:
    """Derive a server name from a URL or path."""
    base = source.rstrip("/").split("/")[-1]
    if base.endswith(".git"):
        base = base[:-4]
    return base or "unknown"


def _run(
    cmd: list[str], cwd: Path | None = None, timeout: int = 120
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


def _git_commit(source_dir: Path) -> str | None:
    """Return the current HEAD commit hash for a git repository."""
    proc = _run(["git", "-C", str(source_dir), "rev-parse", "HEAD"], timeout=30)
    if proc.returncode == 0:
        return proc.stdout.strip()
    return None


def _read_manifest(source_dir: Path) -> tuple[dict[str, Any], Path] | None:
    """Read a manifest.yaml or manifest.json from the source directory."""
    for name in ("manifest.yaml", "manifest.yml", "manifest.json"):
        path = source_dir / name
        if path.is_symlink():
            raise ValueError("Linked adapter manifest")
        if path.exists():
            if not path.is_file():
                raise ValueError("Expected a manifest file")
            data = (
                read_json_mapping(source_dir, name)
                if path.suffix == ".json"
                else load_unique_yaml(path.read_bytes(), plain=True)
            )
            if not isinstance(data, dict) or not data:
                raise ValueError("Expected a nonempty adapter manifest")
            return data, path
    return None


def _infer_manifest(source_dir: Path, name: str) -> dict[str, Any]:
    """Build a minimal manifest from repository clues when none is present."""
    description = ""
    readme = source_dir / "README.md"
    if readme.exists():
        try:
            lines = readme.read_text(encoding="utf-8").splitlines()
            description = " ".join(line.strip() for line in lines[:3] if line.strip())
        except OSError:
            pass

    entrypoint = "mcp_server.py"
    for candidate in ("mcp_server.py", "server.py", "bridge.py"):
        if (source_dir / candidate).exists():
            entrypoint = candidate
            break

    return {
        "$schema": "https://schemas.rosclaw.io/mcp/hardware-manifest.schema.json",
        "schemaVersion": "1.0.0",
        "id": name,
        "name": name,
        "displayName": name,
        "version": "0.0.0",
        "description": description or f"MCP server installed from {source_dir.name}",
        "publisher": {"name": "local", "namespace": "local"},
        "artifact": {"type": "local", "package": str(source_dir), "entrypoint": entrypoint},
        "mcp": {
            "serverName": name,
            "transport": {"type": "stdio", "command": "python", "args": [entrypoint]},
            "capabilities": {"tools": True},
        },
        "hardware": {"type": "unknown"},
        "permissions": {
            "required": [
                {"id": "mcp:tools:read", "level": "safe", "description": "List and call MCP tools"}
            ]
        },
        "health": {
            "checks": [
                {"id": "install_integrity", "category": "install", "required": True},
                {"id": "protocol_stdio", "category": "protocol", "required": True},
            ]
        },
    }


def _normalize_simple_manifest(data: dict[str, Any], source_dir: Path) -> dict[str, Any]:
    """Convert a simple manifest (e.g. librealsense-mcp) to the full schema."""
    if "schemaVersion" in data and "mcp" in data:
        return data

    name = data.get("robot_id") or data.get("name") or source_dir.name
    display_name = data.get("robot_name") or data.get("displayName") or name
    version = str(data.get("version", "1.0.0"))
    description = data.get("description", "")
    author = data.get("author", "unknown")
    mcp_server = data.get("mcp_server", {})
    command = mcp_server.get("command", "python")
    args = mcp_server.get("args", ["mcp_server.py"])
    hardware = data.get("hardware", {})
    files = data.get("files", [])

    declared_entrypoint = data.get("entrypoint")
    has_declared_entrypoint = isinstance(declared_entrypoint, str) and bool(
        declared_entrypoint.strip()
    )
    entrypoint = (
        declared_entrypoint.strip()
        if has_declared_entrypoint
        else (args[0] if args else "mcp_server.py")
    )
    if not (source_dir / entrypoint).exists() and files and not has_declared_entrypoint:
        for f in files:
            if "server" in f and (source_dir / f).exists():
                entrypoint = f
                if "bridge" not in entrypoint.lower():
                    break

    return {
        "$schema": "https://schemas.rosclaw.io/mcp/hardware-manifest.schema.json",
        "schemaVersion": "1.0.0",
        "id": name,
        "name": name,
        "displayName": display_name,
        "version": version,
        "description": description,
        "publisher": {"name": author, "namespace": "local"},
        "artifact": {"type": "local", "package": str(source_dir), "entrypoint": entrypoint},
        "mcp": {
            "serverName": name,
            "transport": {"type": "stdio", "command": command, "args": [entrypoint]},
            "capabilities": {"tools": True, "resources": False},
        },
        "hardware": {
            "type": "sensor",
            "vendor": hardware.get("manufacturer"),
            "models": [hardware.get("model")] if hardware.get("model") else [],
            "connection": {"modes": ["usb"], "defaultMode": "usb"},
        },
        "permissions": {
            "required": [
                {"id": "mcp:tools:read", "level": "safe", "description": "List and call MCP tools"}
            ]
        },
        "health": {
            "checks": [
                {"id": "install_integrity", "category": "install", "required": True},
                {"id": "protocol_stdio", "category": "protocol", "required": True},
            ]
        },
    }


def interpreter(value: str | None) -> str:
    """Resolve once at install time, preserving the selected venv's symlink."""
    requested = sys.executable if value is None else os.path.expanduser(value)
    found = shutil.which(requested)
    if not found:
        raise ValueError(f"Python interpreter unavailable: {requested}")
    return os.path.abspath(found)


def _dependencies(source: Path) -> list[str]:
    for filename, flag in (("requirements.txt", "-r"), ("pyproject.toml", "-e")):
        path = source / filename
        if path.is_symlink():
            raise ValueError(f"Dependency declaration must be a regular file: {filename}")
        if path.is_file():
            if flag == "-r":
                return [flag, str(path)]
            text = path.read_text(encoding="utf-8")
            if any(
                section in text for section in ("[project]", "[tool.setuptools]", "[tool.poetry]")
            ):
                return [flag, str(source)]
    return []


def _install_dependencies(
    source_dir: Path,
    python: str,
    deps: list[str],
    errors: list[str],
) -> None:
    if not deps:
        return
    for operation in (["install", *deps], ["check"]):
        proc = _run(
            [
                python,
                "-I",
                "-m",
                "pip",
                "--isolated",
                "--disable-pip-version-check",
                "--no-input",
                *operation,
            ],
            cwd=source_dir,
            timeout=300,
        )
        if proc.returncode:
            errors.append(
                f"Adapter dependency {operation[0]} failed (exit {proc.returncode}). "
                "Check the reviewed dependencies or use a prepared Python with --no-install-deps."
            )
            break


def _write_wrapper(source_dir: Path, installed_dir: Path, python: str, entrypoint: str) -> Path:
    """Write a wrapper script that runs the server with the source dir as cwd."""
    wrapper = installed_dir / "run_server.py"
    script = f"""#!/usr/bin/env python3
# Auto-generated by rosclaw mcp. Do not edit manually.
import os
import sys

SOURCE_DIR = {str(source_dir)!r}
PYTHON = {python!r}
ENTRYPOINT = {entrypoint!r}

env = os.environ.copy()
env["PYTHONPATH"] = SOURCE_DIR
env["PYTHONNOUSERSITE"] = "1"
env.pop("PYTHONHOME", None)
os.chdir(SOURCE_DIR)
source_entrypoint = os.path.join(SOURCE_DIR, ENTRYPOINT)
if os.path.isfile(source_entrypoint):
    command = [PYTHON, source_entrypoint]
elif os.sep not in ENTRYPOINT:
    command = [os.path.join(os.path.dirname(PYTHON), ENTRYPOINT)]
else:
    sys.exit("Missing adapter entrypoint")
os.execvpe(command[0], command + sys.argv[1:], env)
"""
    publish_private(wrapper, script.encode(), mode=0o700)
    return wrapper


def _write_runtime_config(
    manifest: McpManifest,
    home: Path,
    wrapper: Path,
) -> Path:
    """Write the runtime YAML used by the internal stdio client."""
    runtime_dir = home / "mcp" / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    path = runtime_dir / f"{manifest.server_name}.yaml"
    config = {
        "id": manifest.id,
        "name": manifest.name,
        "version": manifest.version,
        "server_name": manifest.server_name,
        "transport": {
            "type": "stdio",
            "command": str(sys.executable),
            "args": [str(wrapper)],
            "env": {"ROSCLAW_HOME": str(home)},
        },
        "capabilities": manifest.mcp.capabilities.to_dict() if manifest.mcp else {"tools": True},
        "startup": manifest.mcp.startup.to_dict() if manifest.mcp else {"timeoutMs": 5000},
    }
    publish_private(path, yaml.safe_dump(config, sort_keys=False, allow_unicode=True).encode())
    return path


def _build_manifest(source_dir: Path, name: str) -> tuple[McpManifest, Path, list[str]]:
    """Load or infer a manifest and return it with its path and warnings."""
    warnings: list[str] = []
    found = _read_manifest(source_dir)
    if found is not None:
        raw, manifest_path = found
        raw = _normalize_simple_manifest(raw, source_dir)
    else:
        manifest_path = source_dir / "manifest.yaml"
        raw = _infer_manifest(source_dir, name)
        warnings.append(
            "No manifest.yaml/manifest.json found; inferring transport from repository contents."
        )

    manifest = McpManifest.from_dict(raw)
    check_server_name(manifest.server_name)
    return manifest, manifest_path, warnings


def _valid_git_revision(value: str) -> bool:
    """Accept ordinary commit/tag/branch syntax while blocking option injection."""

    return bool(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}", value)
        and ".." not in value
        and "@{" not in value
        and "//" not in value
        and not value.endswith(("/", "."))
    )


def _checkout(url: str, stage: Path, revision: str | None) -> str:
    clone = ["git", "clone", "--depth=1"]
    steps = []
    if revision:
        clone.append("--no-checkout")
        prefix = ["git", "-C", str(stage)]
        steps = [
            ("revision fetch", prefix + ["fetch", "--depth=1", "origin", revision]),
            ("revision checkout", prefix + ["checkout", "--detach", "FETCH_HEAD"]),
        ]
    for label, args in [("clone", clone + ["--", url, str(stage)]), *steps]:
        proc = _run(args)
        if proc.returncode != 0:
            raise ValueError(f"git {label} failed (exit {proc.returncode})")
    commit = _git_commit(stage)
    if not commit or (
        revision and re.fullmatch(r"[0-9a-fA-F]{40}", revision) and commit != revision.lower()
    ):
        raise ValueError(
            f"checked out commit {commit!r} does not match requested revision {revision!r}"
        )
    return commit


def _activate(
    registry: InstalledRegistry,
    result: SourceInstallResult,
    checkout: Path,
    installed: Path,
    python: str | None,
    no_install_deps: bool,
    revision: str | None,
) -> None:
    """Called under the install lock. Restore the previous files on a failed publish."""
    root = registry.home / "mcp"
    previous = registry.load()
    source = result.local_path
    managed = result.source_type == "git"
    manifest, manifest_path, warnings = _build_manifest(checkout, result.server_name)
    name = manifest.server_name
    if name != installed.name:
        raise ValueError(f"Server name mismatch. Use rosclaw mcp install {name} with the source")
    entrypoint = (manifest.artifact and manifest.artifact.entrypoint) or "mcp_server.py"
    if not isinstance(entrypoint, str) or not re.fullmatch(
        r"(?:[a-zA-Z0-9_][a-zA-Z0-9_.-]*/)*[a-zA-Z0-9_][a-zA-Z0-9_.-]*", entrypoint
    ):
        raise ValueError("Expected a relative adapter entrypoint")
    target = checkout / entrypoint
    if target.resolve() != target or (
        ("/" in entrypoint or entrypoint.endswith(".py") or target.exists())
        and not target.is_file()
    ):
        raise ValueError("Expected an adapter entrypoint within its source directory")
    result.server_name, result.manifest_id, result.version = name, manifest.id, manifest.version
    result.manifest_path = source / manifest_path.name
    result.runtime_config_path = root / "runtime" / f"{name}.yaml"
    result.errors.extend(warnings)
    if managed and (source.is_symlink() or (source.exists() and not source.is_dir())):
        raise ValueError("Expected an unlinked adapter directory")
    if managed and source.exists():
        prior = previous.get(name)
        if (
            prior is None
            or prior.artifact_type != "git"
            or prior.server_dir != str(source)
            or not checkout_matches(source, prior.extra.get("repo_commit", ""), replacing=True)
        ):
            raise ValueError(
                "Preserve local changes before replacing an unowned or modified adapter checkout"
            )
    for record in previous.values():
        if record.server_name != name and record.server_dir == str(source):
            raise ValueError("Source already registered under a different server name")
    wrapper = installed / "run_server.py"
    for path in (wrapper, result.runtime_config_path, registry.path):
        with open_directory(path.parent, create=True):
            pass
        if path.is_symlink() or (
            path.exists() and (not path.is_file() or path.stat().st_nlink != 1)
        ):
            raise ValueError(f"Expected an unlinked installation file at {path}")
    tx = uuid.uuid4().hex
    backup = installed / f".source-backup-{tx}"
    rollback = RollbackContext(root / ".staging" / tx, install_root=root)
    switched = False
    environment: Path | None = None
    try:
        for path in (wrapper, result.runtime_config_path, registry.path):
            rollback.backup(path)
        if managed:
            if source.exists():
                source.replace(backup)
            checkout.replace(source)
            switched = True
        errors: list[str] = []
        py = interpreter(python)
        deps = [] if no_install_deps else _dependencies(source)
        if deps:
            candidate = installed / f"venv-{tx}"
            candidate.mkdir(mode=0o700)
            environment = candidate
            if _run([py, "-I", "-m", "venv", str(candidate)]).returncode:
                raise ValueError(
                    "Cannot prepare adapter environment. Install venv and ensurepip "
                    "or select a prepared Python with --no-install-deps."
                )
            py = interpreter(str(candidate / "bin/python"))
        try:
            _install_dependencies(source, py, deps, errors)
        except subprocess.TimeoutExpired:
            raise ValueError("Adapter dependency preparation timed out") from None
        if errors:
            raise ValueError(" ".join(errors))
        if managed and not checkout_matches(source, result.commit or ""):
            raise ValueError("Installed adapter files no longer match the selected revision")
        _write_wrapper(source, installed, py, entrypoint)
        _write_runtime_config(manifest, registry.home, wrapper)
        registry.add(
            InstalledRecord(
                server_name=name,
                manifest_id=manifest.id,
                name=manifest.name,
                version=manifest.version,
                installed_at=_now(),
                artifact_type=result.source_type,
                server_dir=str(source),
                runtime_config_path=str(result.runtime_config_path),
                extra={
                    **launch_digests(result.runtime_config_path, wrapper),
                    "adapter_python": py,
                    "managed_environment": str(environment) if environment else None,
                    "source_type": result.source_type,
                    "source_url": result.source_url,
                    "repo_commit": result.commit,
                    "requested_revision": revision,
                    "manifest_path": str(result.manifest_path),
                    "transport_command": f"{sys.executable} {wrapper}",
                },
            )
        )
    except BaseException:
        if environment is not None:
            shutil.rmtree(environment, ignore_errors=True)
        if switched:
            source.replace(checkout)
        if backup.exists():
            backup.replace(source)
        rollback.rollback()
        raise
    rollback.finish()
    result.success = True
    try:
        rollback.commit()
        if backup.exists():
            shutil.rmtree(backup)
    except OSError as exc:
        result.errors.append(f"Committed installation needs staging cleanup: {exc}")


def _install_source(
    source: str,
    kind: str,
    alias: str | None,
    home: Path | str | None,
    python: str | None,
    no_install_deps: bool,
    revision: str | None = None,
) -> SourceInstallResult:
    registry = InstalledRegistry(home)
    root = registry.home / "mcp"
    name = alias or _default_name(source)
    installed = root / "installed" / name
    managed = kind == "git"
    directory = installed / "source" if managed else Path(source)
    result = SourceInstallResult(
        False,
        name,
        name,
        "unknown",
        kind,
        source,
        directory,
        None,
        directory / "manifest.yaml",
        root / "runtime" / f"{name}.yaml",
    )
    stage: Path | None = None
    try:
        check_server_name(name)
        python = interpreter(python)
        if revision is not None and not _valid_git_revision(revision):
            raise ValueError(f"invalid git revision: {revision!r}")
        if not managed and not directory.is_dir():
            raise ValueError(f"Local path does not exist: {directory}")
        with open_directory(installed, create=True):
            pass
        if managed:
            stage = installed / f".source-staging-{uuid.uuid4().hex}"
            result.commit = _checkout(source, stage, revision)
        else:
            result.commit = _git_commit(directory)
        with install_lock(registry.home):
            _activate(
                registry, result, stage or directory, installed, python, no_install_deps, revision
            )
    except Exception as exc:
        result.errors.append(str(exc))
    finally:
        if stage and stage.exists():
            shutil.rmtree(stage)
    return result


def install_from_git(
    url: str,
    server_name: str | None = None,
    home: Path | str | None = None,
    python: str | None = None,
    no_install_deps: bool = False,
    revision: str | None = None,
) -> SourceInstallResult:
    """Stage a checkout before publishing the selected revision."""
    return _install_source(url, "git", server_name, home, python, no_install_deps, revision)


def install_from_local_path(
    path: Path,
    server_name: str | None = None,
    home: Path | str | None = None,
    python: str | None = None,
    no_install_deps: bool = False,
) -> SourceInstallResult:
    """Register a local directory without moving or copying it."""
    return _install_source(
        str(Path(path).resolve()), "local_path", server_name, home, python, no_install_deps
    )


def get_installed_record(
    server_name: str, home: Path | str | None = None
) -> InstalledRecord | None:
    """Fetch a single installed record including source metadata."""
    home_path: Path = resolve_home(str(home) if home else None)
    return InstalledRegistry(home=home_path).get(server_name)
