"""Hardware MCP registry with bundled defaults and Hub-scoped offline metadata."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from packaging.version import InvalidVersion, Version

from rosclaw.firstboot.workspace import resolve_home
from rosclaw.mcp.onboarding.errors import ManifestError, ManifestNotFoundError
from rosclaw.mcp.onboarding.schema import McpManifest
from rosclaw.utils.files import open_directory, parse_json_value, publish_private, read_json_object

# Public ROSClaw Hub endpoints.
DEFAULT_HUB_URL = "https://www.rosclaw.io"
REGISTRY_PATH = "/api/registry"
PACKAGE_LIST_PATH = "/api/mcp-packages"
REMOTE_CANONICAL_PREFIX = "io.rosclaw.hub."


# Minimal built-in registry for offline operation.
_BUILTIN_REGISTRY: dict[str, dict[str, Any]] = {
    "io.rosclaw.hardware.unitree-g1": {
        "$schema": "https://schemas.rosclaw.io/mcp/hardware-manifest.schema.json",
        "schemaVersion": "1.0.0",
        "id": "io.rosclaw.hardware.unitree-g1",
        "name": "unitree-g1",
        "displayName": "Unitree G1 Humanoid",
        "version": "1.0.0",
        "channel": "stable",
        "description": "ROSClaw Hardware MCP for Unitree G1 humanoid robot.",
        "tags": ["humanoid", "unitree", "ros2"],
        "categories": ["hardware"],
        "license": "MIT",
        "publisher": {
            "name": "ROSClaw Project",
            "namespace": "io.rosclaw.hardware",
            "homepage": "https://rosclaw.io",
            "support": "mcp@rosclaw.io",
            "verified": True,
        },
        "artifact": {
            "type": "python",
            "package": "rosclaw-mcp-unitree-g1",
            "version": "1.0.0",
            "entrypoint": "rosclaw_mcp_unitree_g1.server:main",
            "install": "pip install rosclaw-mcp-unitree-g1==1.0.0",
        },
        "mcp": {
            "serverName": "unitree-g1",
            "transport": {
                "type": "stdio",
                "command": "python",
                "args": ["-m", "rosclaw_mcp_unitree_g1.server"],
            },
            "capabilities": {"tools": True, "resources": True},
        },
        "hardware": {
            "type": "robot",
            "vendor": "Unitree",
            "models": ["G1"],
            "connection": {"modes": ["ros2"], "defaultMode": "ros2"},
        },
        "eurdf": {
            "profiles": [
                {"id": "unitree-g1", "version": "1.0.0", "required": True},
            ],
            "defaultProfile": "unitree-g1",
        },
        "bodyBinding": {
            "bodyType": "unitree-g1",
            "bindingKey": "unitree_g1",
            "requiredFields": [
                "robot.model",
                "robot.serial",
                "robot.eurdf_profile",
            ],
            "writePaths": {
                "mcpBinding": "mcp_bindings.unitree_g1",
            },
            "template": {
                "mcp_bindings": {
                    "unitree_g1": {
                        "server": "rosclaw-unitree-g1",
                        "manifest_id": "io.rosclaw.hardware.unitree-g1",
                    }
                }
            },
        },
        "permissions": {
            "required": [
                {"id": "mcp:tools:read", "level": "safe", "description": "List and call MCP tools"},
                {"id": "mcp:resources:read", "level": "safe", "description": "Read resource URIs"},
                {
                    "id": "mcp:prompts:read",
                    "level": "guarded",
                    "description": "Read safety prompts",
                },
            ],
            "optional": [
                {"id": "mcp:logging:write", "level": "safe", "description": "Forward server logs"},
            ],
        },
        "install": {
            "preflight": [
                {"id": "ros_distro", "command": "python3 --version", "required": True},
                {"id": "python_version", "command": "python3 --version", "required": True},
            ],
            "postInstall": [{"id": "relink_body", "action": "rosclaw body relink"}],
        },
        "health": {
            "checks": [
                {"id": "install_integrity", "category": "install", "required": True},
                {"id": "protocol_stdio", "category": "protocol", "required": True},
                {"id": "eurdf_binding", "category": "binding", "required": True},
            ],
        },
        "compatibility": {
            "rosDistros": ["humble", "jazzy"],
            "python": ">=3.10",
            "rosclaw": ">=1.0.0",
        },
        "lifecycle": {"deprecated": False},
    },
    "io.rosclaw.hardware.realsense-d455": {
        "$schema": "https://schemas.rosclaw.io/mcp/hardware-manifest.schema.json",
        "schemaVersion": "1.0.0",
        "id": "io.rosclaw.hardware.realsense-d455",
        "name": "realsense-d455",
        "displayName": "Intel RealSense D455",
        "version": "1.0.0",
        "channel": "stable",
        "description": "ROSClaw Hardware MCP for Intel RealSense D455 depth camera.",
        "tags": ["camera", "realsense", "sensor"],
        "categories": ["hardware", "sensor"],
        "license": "MIT",
        "publisher": {
            "name": "ROSClaw Project",
            "namespace": "io.rosclaw.hardware",
            "homepage": "https://rosclaw.io",
            "support": "mcp@rosclaw.io",
            "verified": True,
        },
        "artifact": {
            "type": "python",
            "package": "rosclaw-mcp-realsense-d455",
            "version": "1.0.0",
            "entrypoint": "rosclaw_mcp_realsense_d455.server:main",
            "install": "pip install rosclaw-mcp-realsense-d455==1.0.0",
        },
        "mcp": {
            "serverName": "realsense-d455",
            "transport": {
                "type": "stdio",
                "command": "python",
                "args": ["-m", "rosclaw_mcp_realsense_d455.server"],
            },
            "capabilities": {"tools": True, "resources": True},
        },
        "hardware": {
            "type": "sensor",
            "vendor": "Intel",
            "models": ["RealSense D455"],
            "connection": {"modes": ["ros2"], "defaultMode": "ros2"},
        },
        "eurdf": {
            "profiles": [
                {"id": "realsense-d455", "version": "1.0.0", "required": False},
            ],
            "defaultProfile": "realsense-d455",
        },
        "bodyBinding": {
            "bodyType": "sensor",
            "bindingKey": "realsense_d455",
            "writePaths": {
                "mcpBinding": "mcp_bindings.realsense_d455",
            },
            "template": {
                "mcp_bindings": {
                    "realsense_d455": {
                        "server": "rosclaw-realsense-d455",
                        "manifest_id": "io.rosclaw.hardware.realsense-d455",
                    }
                }
            },
        },
        "permissions": {
            "required": [
                {"id": "mcp:tools:read", "level": "safe", "description": "List and call MCP tools"},
                {"id": "mcp:resources:read", "level": "safe", "description": "Read resource URIs"},
            ],
            "optional": [
                {"id": "mcp:logging:write", "level": "safe", "description": "Forward server logs"},
            ],
        },
        "install": {
            "preflight": [
                {"id": "ros_distro", "command": "python3 --version", "required": True},
            ],
            "postInstall": [{"id": "relink_body", "action": "rosclaw body relink"}],
        },
        "health": {
            "checks": [
                {"id": "install_integrity", "category": "install", "required": True},
                {"id": "protocol_stdio", "category": "protocol", "required": True},
                {"id": "eurdf_binding", "category": "binding", "required": False},
            ],
        },
        "compatibility": {
            "rosDistros": ["humble", "jazzy"],
            "python": ">=3.10",
            "rosclaw": ">=1.0.0",
        },
        "lifecycle": {"deprecated": False},
    },
    "io.rosclaw.hardware.librealsense-mcp": {
        "$schema": "https://schemas.rosclaw.io/mcp/hardware-manifest.schema.json",
        "schemaVersion": "1.0.0",
        "id": "io.rosclaw.hardware.librealsense-mcp",
        "name": "librealsense-mcp",
        "displayName": "Intel RealSense (pyrealsense2) MCP",
        "version": "1.0.0",
        "channel": "stable",
        "description": "MCP server for Intel RealSense via pyrealsense2 SDK. Install from source with --from-git.",
        "tags": ["camera", "realsense", "sensor", "pyrealsense2"],
        "categories": ["hardware", "sensor"],
        "license": "MIT",
        "publisher": {
            "name": "ROSClaw Project",
            "namespace": "io.rosclaw.hardware",
            "homepage": "https://rosclaw.io",
            "support": "mcp@rosclaw.io",
            "verified": True,
        },
        "artifact": {
            "type": "git",
            "url": "https://github.com/ros-claw/librealsense-mcp",
            "entrypoint": "mcp_server.py",
        },
        "mcp": {
            "serverName": "librealsense-mcp",
            "transport": {
                "type": "stdio",
                "command": "python",
                "args": ["mcp_server.py"],
            },
            "capabilities": {"tools": True},
        },
        "hardware": {
            "type": "sensor",
            "vendor": "Intel",
            "models": ["RealSense D400 Series"],
            "connection": {"modes": ["usb"], "defaultMode": "usb"},
        },
        "permissions": {
            "required": [
                {"id": "mcp:tools:read", "level": "safe", "description": "List and call MCP tools"},
            ],
        },
        "health": {
            "checks": [
                {"id": "install_integrity", "category": "install", "required": True},
                {"id": "protocol_stdio", "category": "protocol", "required": True},
            ],
        },
        "compatibility": {
            "python": ">=3.10",
            "rosclaw": ">=1.0.0",
        },
        "lifecycle": {"deprecated": False},
    },
    "io.rosclaw.hardware.realsense-ros-mcp": {
        "$schema": "https://schemas.rosclaw.io/mcp/hardware-manifest.schema.json",
        "schemaVersion": "1.0.0",
        "id": "io.rosclaw.hardware.realsense-ros-mcp",
        "name": "realsense-ros-mcp",
        "displayName": "Intel RealSense ROS2 MCP",
        "version": "1.0.0",
        "channel": "stable",
        "description": "MCP server for Intel RealSense via ROS2/realsense2_camera. Install from source with --from-git.",
        "tags": ["camera", "realsense", "sensor", "ros2"],
        "categories": ["hardware", "sensor"],
        "license": "MIT",
        "publisher": {
            "name": "ROSClaw Project",
            "namespace": "io.rosclaw.hardware",
            "homepage": "https://rosclaw.io",
            "support": "mcp@rosclaw.io",
            "verified": True,
        },
        "artifact": {
            "type": "git",
            "url": "https://github.com/ros-claw/realsense-ros-mcp",
            "entrypoint": "mcp_server.py",
        },
        "mcp": {
            "serverName": "realsense-ros-mcp",
            "transport": {
                "type": "stdio",
                "command": "python",
                "args": ["mcp_server.py"],
            },
            "capabilities": {"tools": True},
        },
        "hardware": {
            "type": "sensor",
            "vendor": "Intel",
            "models": ["RealSense D400 Series"],
            "connection": {"modes": ["ros2"], "defaultMode": "ros2"},
        },
        "permissions": {
            "required": [
                {"id": "mcp:tools:read", "level": "safe", "description": "List and call MCP tools"},
            ],
        },
        "health": {
            "checks": [
                {"id": "install_integrity", "category": "install", "required": True},
                {"id": "protocol_stdio", "category": "protocol", "required": True},
            ],
        },
        "compatibility": {
            "python": ">=3.10",
            "rosclaw": ">=1.0.0",
        },
        "lifecycle": {"deprecated": False},
    },
}


_PACKAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}/[A-Za-z0-9][A-Za-z0-9_.-]{0,119}")


def _identifier(package: str) -> str:
    return REMOTE_CANONICAL_PREFIX + package.replace("/", ".")


def _package(value: str) -> str | None:
    if value.startswith(REMOTE_CANONICAL_PREFIX) and "/" not in value:
        value = value.removeprefix(REMOTE_CANONICAL_PREFIX).replace(".", "/", 1)
    return value if _PACKAGE.fullmatch(value) else None


def _version(value: Any) -> bool:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+_-]{0,98}", value):
        return False
    try:
        Version(value)
    except InvalidVersion:
        return False
    return True


def _metadata_to_manifest(metadata: dict[str, Any], package: str) -> dict[str, Any]:
    """Hub records can describe an adapter for planning. They cannot install one."""
    if metadata.get("name") != package or not _version(metadata.get("version")):
        raise ManifestError(f"Hub returned an invalid identity for {package}")
    owner, name = package.split("/")
    description = metadata.get("description") or ""
    author = metadata.get("author") or owner
    url = metadata.get("git_url") or ""
    entry = metadata.get("entry_point") or "server.py"
    tags = metadata.get("tags") or []
    if not isinstance(tags, list) or not all(
        isinstance(value, str) for value in (description, author, url, entry, *tags)
    ):
        raise ManifestError(f"Invalid Hub metadata for {package}")
    return {
        "id": _identifier(package),
        "name": name,
        "displayName": description or name,
        "version": metadata["version"],
        "description": description,
        "tags": tags,
        "categories": ["hardware"],
        "publisher": {"name": author, "namespace": owner, "verified": False},
        "artifact": {"type": "remote", "url": url, "package": package, "entrypoint": entry},
        "mcp": {
            "serverName": name,
            "transport": {"type": "stdio", "command": "python", "args": [entry]},
            "capabilities": {"tools": True},
        },
        "hardware": {"type": "unknown"},
        "permissions": {
            "required": [
                {"id": "mcp:tools:read", "level": "safe", "description": "List and call MCP tools"}
            ]
        },
        "health": {
            "checks": [{"id": "install_integrity", "category": "install", "required": True}]
        },
        "install": {"supportedPlatforms": [], "preflight": [], "runtimes": []},
    }


def _children(path: Path) -> list[str]:
    try:
        with open_directory(path) as directory:
            return sorted(os.listdir(directory))
    except OSError:
        return []


class HubClient:
    """Client for discovering and fetching Hardware MCP manifests."""

    DEFAULT_HUB_URL = DEFAULT_HUB_URL

    def __init__(
        self,
        hub_url: str | None = None,
        home: Path | None = None,
        offline: bool = False,
        cache_writes: bool = True,
    ) -> None:
        self.hub_url = (
            hub_url or os.environ.get("ROSCLAW_MCP_HUB") or self.DEFAULT_HUB_URL
        ).rstrip("/")
        self.home = resolve_home(str(home) if home else None)
        self.offline = offline
        self.cache_writes = cache_writes

    @property
    def cache_dir(self) -> Path:
        return self.home / "mcp/cache" / hashlib.sha256(self.hub_url.encode()).hexdigest()

    def _cache_path(self, manifest_id: str, version: str) -> Path:
        if not _version(version) or not (
            manifest_id in _BUILTIN_REGISTRY
            or (manifest_id.startswith(REMOTE_CANONICAL_PREFIX) and _package(manifest_id))
        ):
            raise ManifestError("Invalid cache identity")
        return self.cache_dir / manifest_id / f"{version}.json"

    def _load_cache(self, manifest_id: str, version: str) -> dict[str, Any] | None:
        try:
            record = read_json_object(self._cache_path(manifest_id, version))
            if record["id"] != manifest_id or record["version"] != version:
                return None
            package = _package(manifest_id)
            if package:
                # Rebuild only the descriptive subset. Never accept local installation
                # steps, transport overrides or trust claims from a cached Hub record.
                source = {
                    "name": package,
                    "version": version,
                    "description": record["description"],
                    "author": record["publisher"]["name"],
                    "entry_point": record["artifact"]["entrypoint"],
                    "git_url": record["artifact"]["url"],
                    "tags": record["tags"],
                }
                safe = _metadata_to_manifest(source, package)
                return safe if safe == record else None
            return record
        except (KeyError, ManifestError, OSError, RecursionError, TypeError, ValueError):
            return None

    def _save_cache(self, manifest_id: str, version: str, data: dict[str, Any]) -> None:
        if self.cache_writes:
            try:
                publish_private(self._cache_path(manifest_id, version), json.dumps(data).encode())
            except (OSError, ValueError) as exc:
                raise ManifestError(f"Cannot cache metadata for {manifest_id}") from exc

    def _cached(self, exact: str | None = None) -> Iterator[tuple[str, str, dict[str, Any]]]:
        for mid in [exact] if exact else _children(self.cache_dir):
            if mid not in _BUILTIN_REGISTRY and not _package(mid):
                continue
            for child in _children(self.cache_dir / mid):
                if child.endswith(".json") and _version(version := child[:-5]):
                    record = self._load_cache(mid, version)
                    if record is not None:
                        yield mid, version, record

    def _http_get(self, url: str) -> Any:
        import requests

        with requests.get(
            url, headers={"Accept": "application/json"}, timeout=10, stream=True
        ) as response:
            response.raise_for_status()
            raw = bytearray()
            for chunk in response.iter_content(65536):
                raw.extend(chunk)
                if len(raw) > 8 * 1024 * 1024:
                    raise ManifestError("Hub response too large")
            try:
                return parse_json_value(bytes(raw))
            except (ValueError, RecursionError) as exc:
                raise ManifestError("Invalid Hub response") from exc

    def _remote(self, suffix: str) -> Any:
        if self.offline:
            return None
        try:
            return self._http_get(self.hub_url + suffix)
        except (ImportError, OSError):
            return None

    def list_manifest_ids(self) -> list[str]:
        return sorted(self.fetch_index())

    def fetch_manifest(self, manifest_id: str, version: str | None = None) -> McpManifest:
        """Use bundled identities first, with exact Hub records and offline fallback."""
        missing = ManifestNotFoundError(
            f"Manifest not found: {manifest_id}" + (f"@{version}" if version is not None else "")
        )
        builtin = _BUILTIN_REGISTRY.get(manifest_id)
        if builtin and (version is None or version == builtin["version"]):
            return McpManifest.from_dict(builtin)
        package = _package(manifest_id)
        if not package or (version is not None and not _version(version)):
            raise missing
        mid = _identifier(package)
        if version:
            cached = self._load_cache(mid, version)
            if cached is not None:
                return McpManifest.from_dict(cached)
        remote = self._remote(f"{REGISTRY_PATH}?pkg={package}")
        if isinstance(remote, dict) and remote.get("status") == "success":
            data = _metadata_to_manifest(remote, package)
            if version is not None and version != data["version"]:
                raise missing
            self._save_cache(mid, data["version"], data)
            return McpManifest.from_dict(data)
        if version is None:
            latest = max(self._cached(mid), key=lambda item: Version(item[1]), default=None)
            if latest:
                return McpManifest.from_dict(latest[2])
        raise missing

    def fetch_index(self) -> dict[str, dict[str, Any]]:
        """Resolve aliases against the same records available for exact offline fetches."""
        index: dict[str, dict[str, Any]] = {
            mid: {
                "versions": [
                    {"version": data["version"], "channel": data.get("channel", "stable")}
                ],
                "aliases": [],
            }
            for mid, data in _BUILTIN_REGISTRY.items()
        }

        def add(package: str, version: str) -> None:
            entry = index.setdefault(
                _identifier(package),
                {"versions": [], "aliases": [package.split("/")[1], package], "pkg_name": package},
            )
            item = {"version": version, "channel": "stable"}
            if item not in entry["versions"]:
                entry["versions"].append(item)

        for mid, version, _ in self._cached():
            if package := _package(mid):
                add(package, version)
        remote = self._remote(PACKAGE_LIST_PATH)
        if isinstance(remote, list):
            for row in remote:
                if not isinstance(row, dict) or not _version(row.get("version")):
                    continue
                name = row.get("name")
                if isinstance(name, str) and _PACKAGE.fullmatch(name):
                    add(name, row["version"])
        return index

    def clear_cache(self) -> int:
        """Remove only recognized manifest files inside this Hub's cache."""
        count = 0
        for mid, version, _ in self._cached():
            try:
                with open_directory(self.cache_dir / mid) as directory:
                    os.unlink(f"{version}.json", dir_fd=directory)
                    count += 1
            except FileNotFoundError:
                continue
        return count

    @classmethod
    def get_builtin_manifest_ids(cls) -> list[str]:
        return sorted(_BUILTIN_REGISTRY)
