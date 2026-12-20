"""Structured health diagnosis for ROSClaw First Boot."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

from rosclaw import __version__

from .config import FirstbootConfig, generate_rosclaw_yaml, load_rosclaw_yaml
from .mcp import MCP_COMMAND, generate_mcp_config, harness_registration, read_mcp_config
from .telemetry import generate_telemetry_yaml
from .workspace import DEFAULT_DIRS, ensure_minimal_workspace, get_rosclaw_home, load_install_state


class CheckStatus(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    SKIP = "SKIP"


class DoctorStatus(StrEnum):
    READY = "READY"
    READY_WITH_WARNINGS = "READY_WITH_WARNINGS"
    DEGRADED = "DEGRADED"
    FAILED = "FAILED"


@dataclass
class CheckResult:
    id: str
    name: str
    status: CheckStatus
    required: bool
    message: str
    fix: str | None = None


@dataclass
class DoctorResult:
    status: DoctorStatus
    exit_code: int
    checks: list[CheckResult]


CORE_MODULES = [
    ("rosclaw.core.runtime", "Runtime"),
    ("rosclaw.core.event_bus", "EventBus"),
    ("rosclaw.provider.core.registry", "ProviderRegistry"),
    ("rosclaw.sandbox.runtime_adapter", "SandboxRuntimeAdapter"),
    ("rosclaw.memory.interface", "MemoryInterface"),
    ("rosclaw.practice.episode_recorder", "EpisodeRecorder"),
    ("rosclaw.how.engine", "HeuristicEngine"),
    ("rosclaw.runtime.eurdf_loader", "EURDFLoader"),
]


class FirstbootDoctor:
    """Doctor implementation supporting bootstrap, full, fix and JSON output modes."""

    def __init__(self, home: Path | None = None) -> None:
        self.home = home or get_rosclaw_home()

    def run_core(
        self,
        *,
        json_output: bool,
        realsense: list[tuple[str, str, bool]],
        recommendations: list[str],
    ) -> DoctorResult:
        """Check the installed package independently of any project or simulator."""
        checks = [self._check_python(), *self._check_core_modules(), *self._check_eurdf_zoo()]
        config = self.home / "config" / "rosclaw.yaml"
        if config.exists() or config.is_symlink():
            checks.extend(self._check_config_schema())
        else:
            checks.append(
                CheckResult(
                    "core.config_schema",
                    "Config schema",
                    CheckStatus.SKIP,
                    False,
                    "No workspace yet. Run `rosclaw firstboot` to configure one.",
                )
            )
        for name, message, ok in realsense:
            status = CheckStatus.PASS if ok else CheckStatus.WARN
            if name == "Cosmos endpoint":
                status = CheckStatus.SKIP
            checks.append(
                CheckResult(
                    "optional.realsense." + name.lower().replace(" ", "_"),
                    name,
                    status,
                    False,
                    message,
                )
            )
        if recommendations:
            checks.append(
                CheckResult(
                    "optional.realsense.recommendations",
                    "RealSense recommendations",
                    CheckStatus.WARN,
                    False,
                    " ".join(recommendations),
                )
            )
        return self._compile(checks, json_output=json_output)

    def run_bootstrap(
        self,
        *,
        fix: bool = False,
        json_output: bool = False,
    ) -> DoctorResult:
        """L0 bootstrap checks."""
        checks = self._collect_bootstrap_checks()
        if fix:
            self._auto_fix(checks)
        return self._compile(checks, json_output=json_output)

    def _setup_checks(self) -> list[CheckResult]:
        checks = self._collect_bootstrap_checks()
        checks.extend(self._check_core_modules())
        checks.extend(self._check_config_schema())
        checks.extend(self._check_directories())
        checks.extend(self._check_eurdf_zoo())
        return checks

    def run_setup(self, *, json_output: bool) -> DoctorResult:
        """Validate the installed Core and workspace without optional host probes."""
        return self._compile(self._setup_checks(), json_output=json_output)

    def run_full(
        self,
        *,
        fix: bool = False,
        json_output: bool = False,
        check_gpu: bool = False,
        check_network: bool = False,
    ) -> DoctorResult:
        """L1 core + L2 optional checks."""
        checks = self._setup_checks()
        checks.extend(self._check_provider_registry())
        checks.extend(self._check_sandbox())
        checks.extend(self._check_os_isolation())
        checks.extend(self._check_practice())
        checks.extend(self._check_memory())
        checks.extend(self._check_docker())
        checks.extend(self._check_ros2())
        checks.extend(self._check_mujoco())
        if check_gpu:
            checks.extend(self._check_cuda())
        checks.extend(self._check_git())
        if check_network:
            checks.extend(self._check_network())
        checks.extend(self._check_mcp_server())

        if fix:
            self._auto_fix(checks)
        return self._compile(checks, json_output=json_output)

    def _collect_bootstrap_checks(self) -> list[CheckResult]:
        """Collect L0 bootstrap checks without printing."""
        return [
            self._check_cli(),
            self._check_python(),
            self._check_workspace_writable(),
            self._check_permissions(),
            self._check_install_json(),
            self._check_config_dir(),
            self._check_mcp_config(),
            self._check_telemetry_config(),
        ]

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def _check_cli(self) -> CheckResult:
        rosclaw_path = shutil.which("rosclaw")
        if rosclaw_path:
            return CheckResult(
                "core.cli",
                "ROSClaw CLI",
                CheckStatus.PASS,
                True,
                f"rosclaw {__version__} at {rosclaw_path}",
            )
        return CheckResult(
            "core.cli",
            "ROSClaw CLI",
            CheckStatus.FAIL,
            True,
            "rosclaw not found in PATH",
            "Re-run the bootstrap script or add ~/.rosclaw/bin to PATH",
        )

    def _check_python(self) -> CheckResult:
        version = platform.python_version()
        ok = (3, 11) <= tuple(map(int, version.split(".")[:2])) < (3, 14)
        if ok:
            return CheckResult("core.python", "Python version", CheckStatus.PASS, True, version)
        return CheckResult(
            "core.python",
            "Python version",
            CheckStatus.FAIL,
            True,
            f"{version} outside the supported range",
            "Install Python 3.11–3.13",
        )

    def _check_workspace_writable(self) -> CheckResult:
        try:
            self.home.mkdir(parents=True, exist_ok=True)
            ok = os.access(self.home, os.W_OK)
        except OSError:
            ok = False
        if ok:
            return CheckResult(
                "core.workspace",
                "Workspace writable",
                CheckStatus.PASS,
                True,
                str(self.home),
            )
        return CheckResult(
            "core.workspace",
            "Workspace writable",
            CheckStatus.FAIL,
            True,
            str(self.home),
            "Create the directory or set ROSCLAW_HOME to a writable path",
        )

    def _check_install_json(self) -> CheckResult:
        path = self.home / "state" / "install.json"
        if path.exists() or path.is_symlink():
            if not load_install_state(self.home):
                return CheckResult(
                    "core.install_json",
                    "Install metadata",
                    CheckStatus.WARN,
                    False,
                    "Invalid metadata. Review state/install.json manually.",
                )
            return CheckResult(
                "core.install_json",
                "Install metadata",
                CheckStatus.PASS,
                False,
                "found",
            )
        return CheckResult(
            "core.install_json",
            "Install metadata",
            CheckStatus.WARN,
            False,
            "missing",
            "Run the bootstrap script",
        )

    def _check_config_dir(self) -> CheckResult:
        path = self.home / "config"
        if path.is_dir():
            return CheckResult(
                "core.config_dir",
                "Config directory",
                CheckStatus.PASS,
                True,
                str(path),
            )
        return CheckResult(
            "core.config_dir",
            "Config directory",
            CheckStatus.FAIL,
            True,
            str(path),
            "Run `rosclaw firstboot`",
        )

    def _check_permissions(self) -> CheckResult:
        try:
            mode = self.home.stat().st_mode
            if mode & 0o077:
                return CheckResult(
                    "core.permissions",
                    "Workspace permissions",
                    CheckStatus.WARN,
                    False,
                    oct(mode & 0o777),
                    "Run `rosclaw doctor --fix`",
                )
        except OSError as exc:
            return CheckResult(
                "core.permissions",
                "Workspace permissions",
                CheckStatus.WARN,
                False,
                str(exc),
                "Run `rosclaw doctor --fix`",
            )
        return CheckResult(
            "core.permissions",
            "Workspace permissions",
            CheckStatus.PASS,
            False,
            "OK",
        )

    def _check_mcp_config(self) -> CheckResult:
        cfg = load_rosclaw_yaml(self.home)
        mcp = cfg.get("mcp", {})
        mcp_enabled = isinstance(mcp, dict) and mcp.get("enabled", True)
        path = self.home / "config" / "mcp.json"
        if not mcp_enabled:
            return CheckResult(
                "core.mcp_config",
                "MCP config",
                CheckStatus.SKIP,
                False,
                "MCP disabled",
            )
        if path.exists() or path.is_symlink():
            try:
                entry = read_mcp_config(self.home)["mcpServers"].get("rosclaw")
                current = entry == harness_registration(self.home)
            except (OSError, ValueError, RecursionError):
                current = False
            return CheckResult(
                "core.mcp_config",
                "MCP config",
                CheckStatus.PASS if current else CheckStatus.WARN,
                False,
                str(path) if current else "Missing, custom or invalid ROSClaw registration",
                None if current else "Review config/mcp.json and its workspace settings.",
            )
        return CheckResult(
            "core.mcp_config",
            "MCP config",
            CheckStatus.WARN,
            False,
            "missing",
            "Run `rosclaw doctor --fix`",
        )

    def _check_telemetry_config(self) -> CheckResult:
        path = self.home / "config" / "telemetry.yaml"
        if path.exists():
            return CheckResult(
                "core.telemetry_config",
                "Telemetry config",
                CheckStatus.PASS,
                False,
                str(path),
            )
        return CheckResult(
            "core.telemetry_config",
            "Telemetry config",
            CheckStatus.WARN,
            False,
            "missing",
            "Run `rosclaw doctor --fix`",
        )

    def _check_core_modules(self) -> list[CheckResult]:
        results: list[CheckResult] = []
        for mod_name, cls_name in CORE_MODULES:
            check_id = f"core.module.{mod_name.replace('.', '_')}"
            try:
                mod = importlib.import_module(mod_name)
                getattr(mod, cls_name)
                results.append(
                    CheckResult(
                        check_id,
                        f"Module {mod_name}",
                        CheckStatus.PASS,
                        True,
                        "OK",
                    )
                )
            except Exception as exc:
                results.append(
                    CheckResult(
                        check_id,
                        f"Module {mod_name}",
                        CheckStatus.FAIL,
                        True,
                        str(exc),
                        "pip install -e .",
                    )
                )
        return results

    def _check_config_schema(self) -> list[CheckResult]:
        from .config import validate_config

        valid, errors = validate_config(self.home)
        if valid:
            return [
                CheckResult(
                    "core.config_schema",
                    "Config schema",
                    CheckStatus.PASS,
                    True,
                    "rosclaw.yaml valid",
                )
            ]
        return [
            CheckResult(
                "core.config_schema",
                "Config schema",
                CheckStatus.FAIL,
                True,
                "; ".join(errors),
                "Run `rosclaw firstboot` or `rosclaw doctor --fix`",
            )
        ]

    def _check_directories(self) -> list[CheckResult]:
        results: list[CheckResult] = []
        for rel in DEFAULT_DIRS:
            path = self.home / rel
            if path.is_dir():
                results.append(
                    CheckResult(
                        f"core.dir.{rel.replace('/', '_')}",
                        f"Directory {rel}",
                        CheckStatus.PASS,
                        False,
                        "OK",
                    )
                )
            else:
                results.append(
                    CheckResult(
                        f"core.dir.{rel.replace('/', '_')}",
                        f"Directory {rel}",
                        CheckStatus.WARN,
                        False,
                        "missing",
                        f"Run `rosclaw doctor --fix` to create {rel}",
                    )
                )
        return results

    def _check_eurdf_zoo(self) -> list[CheckResult]:
        # Check the catalog actually used by the loader, even in a different cwd.
        try:
            from rosclaw.runtime.eurdf_loader import _default_zoo_path

            path = _default_zoo_path()
            if any(p.is_file() for p in path.glob("*/robot.eurdf.yaml")):
                return [
                    CheckResult("core.eurdf_zoo", "e-URDF-Zoo", CheckStatus.PASS, True, str(path))
                ]
            detail = f"No installed robot profiles at {path}"
        except Exception as exc:
            detail = str(exc)
        return [
            CheckResult(
                "core.eurdf_zoo",
                "e-URDF-Zoo",
                CheckStatus.FAIL,
                True,
                detail,
                "Reinstall ROSClaw with the packaged robot profiles.",
            )
        ]

    def _check_provider_registry(self) -> list[CheckResult]:
        try:
            from rosclaw.provider.core.registry import ProviderRegistry

            registry = ProviderRegistry()
            providers = (
                list(registry.list_providers()) if hasattr(registry, "list_providers") else []
            )
            return [
                CheckResult(
                    "runtime.provider_registry",
                    "Provider registry",
                    CheckStatus.PASS,
                    True,
                    f"{len(providers)} provider(s)",
                )
            ]
        except Exception as exc:
            return [
                CheckResult(
                    "runtime.provider_registry",
                    "Provider registry",
                    CheckStatus.FAIL,
                    True,
                    str(exc),
                    "pip install -e .",
                )
            ]

    def _check_sandbox(self) -> list[CheckResult]:
        if importlib.util.find_spec("mujoco") is None:
            return [
                CheckResult(
                    "runtime.sandbox",
                    "Sandbox physics",
                    CheckStatus.SKIP,
                    False,
                    "Optional simulation dependencies are absent",
                    "Install the simulation extra with pip install 'rosclaw[sim]'.",
                )
            ]
        sandbox = None
        try:
            from rosclaw.sandbox.sandbox_api import Sandbox

            sandbox = Sandbox.create(
                robot_id="sim_ur5e",
                world_id="tabletop",
                engine="mujoco",
            )
            if not sandbox.has_physics:
                raise RuntimeError(sandbox.load_error or "MuJoCo physics unavailable")

            return [
                CheckResult(
                    "runtime.sandbox",
                    "Sandbox physics",
                    CheckStatus.PASS,
                    False,
                    f"MuJoCo model loaded: {sandbox.model_path}",
                )
            ]
        except Exception as exc:
            return [
                CheckResult(
                    "runtime.sandbox",
                    "Sandbox physics",
                    CheckStatus.FAIL,
                    False,
                    str(exc),
                    "Install the simulation extra and verify the packaged sim_ur5e model.",
                )
            ]
        finally:
            if sandbox is not None:
                sandbox.close()

    def _check_os_isolation(self) -> list[CheckResult]:
        """0902 R1-c（§5.3）：OS 级隔离与图形后端——启动前一次探测
        +真实 smoke，结论落盘 home/agent/os-isolation.json（任务开始
        前消费），而不是执行到一半甩给用户。"""
        from rosclaw.firstboot.os_isolation import probe_and_persist

        probe = probe_and_persist(self.home)
        checks: list[CheckResult] = []
        bwrap = probe["bwrap"]
        if bwrap["path"] and bwrap["smoke_ok"]:
            checks.append(
                CheckResult(
                    "os_isolation.bwrap",
                    "OS isolation (bwrap)",
                    CheckStatus.PASS,
                    False,
                    f"bwrap 可用且 smoke 通过：{bwrap['path']}",
                )
            )
        elif bwrap["path"]:
            checks.append(
                CheckResult(
                    "os_isolation.bwrap",
                    "OS isolation (bwrap)",
                    CheckStatus.WARN,
                    False,
                    f"bwrap 已安装但 smoke 失败（user namespace 受限？）："
                    f"{bwrap['detail']}——shell 将走会话内确认卡降级",
                    "检查内核 user namespace 设置（如 kernel.unprivileged_userns_clone=1 / "
                    "apparmor userns 策略），或重装 bubblewrap",
                )
            )
        else:
            checks.append(
                CheckResult(
                    "os_isolation.bwrap",
                    "OS isolation (bwrap)",
                    CheckStatus.WARN,
                    False,
                    "本机无 bwrap——shell 类操作将在会话内弹确认卡（降级运行）",
                    "sudo apt install bubblewrap（或提供等效 OS 沙箱）",
                )
            )
        container = probe["container"]
        checks.append(
            CheckResult(
                "os_isolation.container",
                "Container backend",
                CheckStatus.PASS if container else CheckStatus.WARN,
                False,
                f"容器后端可用：{container}" if container else "无 docker/podman（可选后端）",
                None if container else "可选：安装 docker 或 podman 作为隔离后端",
            )
        )
        graphics = probe["graphics"]
        checks.append(
            CheckResult(
                "os_isolation.graphics",
                "Graphics backend",
                CheckStatus.PASS if graphics else CheckStatus.WARN,
                False,
                f"渲染图形后端：{graphics}"
                if graphics
                else "无 OSMesa/EGL——headless 仿真渲染不可用",
                None if graphics else "sudo apt install libosmesa6（或配置 EGL）",
            )
        )
        return checks

    def _check_practice(self) -> list[CheckResult]:
        try:
            from rosclaw.practice.episode_recorder import EpisodeRecorder

            recorder = EpisodeRecorder(
                "doctor", event_bus=None, artifact_base_dir=str(self.home / "artifacts")
            )
            episodes = recorder.list_episodes()
            return [
                CheckResult(
                    "runtime.practice",
                    "Practice recorder",
                    CheckStatus.PASS,
                    True,
                    f"OK ({len(episodes)} episodes)",
                )
            ]
        except Exception as exc:
            return [
                CheckResult(
                    "runtime.practice",
                    "Practice recorder",
                    CheckStatus.FAIL,
                    True,
                    str(exc),
                    "pip install -e .",
                )
            ]

    def _check_memory(self) -> list[CheckResult]:
        from rosclaw.config import load_typed_configs
        from rosclaw.storage.factory import StoreConfigurationError, StoreFactory

        try:
            config = load_typed_configs(self.home)[0].structured
            if config.backend != "mysql":
                return [
                    CheckResult(
                        "runtime.memory",
                        "Memory backend",
                        CheckStatus.WARN,
                        False,
                        f"Configured {config.backend} backend. SeekDB SQL was not checked.",
                    )
                ]
            store = StoreFactory.create_structured_store(backend=config.backend, url=config.dsn)
            try:
                store.connect()
                count = store.count("memory_items", {"status": "active"})
            finally:
                store.disconnect()
            return [
                CheckResult(
                    "runtime.memory",
                    "Memory backend",
                    CheckStatus.PASS,
                    False,
                    f"SeekDB SQL accessible ({count} active memory items)",
                )
            ]
        except Exception as exc:
            message = str(exc) if isinstance(exc, StoreConfigurationError) else type(exc).__name__
            return [
                CheckResult(
                    "runtime.memory",
                    "Memory backend",
                    CheckStatus.WARN,
                    False,
                    f"SeekDB history unavailable. {message}",
                    "Check ROSCLAW_SEEKDB_URL and run rosclaw db status --json.",
                )
            ]

    def _check_docker(self) -> list[CheckResult]:
        docker_path = shutil.which("docker")
        if docker_path:
            return [
                CheckResult(
                    "optional.docker",
                    "Docker",
                    CheckStatus.PASS,
                    False,
                    docker_path,
                )
            ]
        return [
            CheckResult(
                "optional.docker",
                "Docker",
                CheckStatus.WARN,
                False,
                "not found",
                "Container demos unavailable. Install Docker to enable them.",
            )
        ]

    def _check_ros2(self) -> list[CheckResult]:
        ros2_path = shutil.which("ros2")
        if not ros2_path:
            return [
                CheckResult(
                    "optional.ros2",
                    "ROS 2",
                    CheckStatus.WARN,
                    False,
                    "not found",
                    "source /opt/ros/humble/setup.bash or install ROS 2",
                )
            ]
        distro = os.environ.get("ROS_DISTRO", "")
        if distro:
            return [
                CheckResult(
                    "optional.ros2",
                    "ROS 2",
                    CheckStatus.PASS,
                    False,
                    f"{distro} @ {ros2_path}",
                )
            ]
        return [
            CheckResult(
                "optional.ros2",
                "ROS 2",
                CheckStatus.WARN,
                False,
                "ros2 found but ROS_DISTRO not set",
                "source /opt/ros/<distro>/setup.bash",
            )
        ]

    def _check_mujoco(self) -> list[CheckResult]:
        if importlib.util.find_spec("mujoco") is None:
            return [
                CheckResult("optional.mujoco", "MuJoCo", CheckStatus.SKIP, False, "not installed")
            ]
        try:
            import mujoco

            return [
                CheckResult(
                    "optional.mujoco",
                    "MuJoCo",
                    CheckStatus.PASS,
                    False,
                    mujoco.__version__,
                )
            ]
        except ImportError as exc:
            return [
                CheckResult(
                    "optional.mujoco",
                    "MuJoCo",
                    CheckStatus.FAIL,
                    False,
                    str(exc),
                    "Reinstall the simulation extra for this Python environment.",
                )
            ]

    def _check_cuda(self) -> list[CheckResult]:
        try:
            import torch

            if torch.cuda.is_available():
                return [
                    CheckResult(
                        "optional.cuda",
                        "CUDA",
                        CheckStatus.PASS,
                        False,
                        f"{torch.cuda.device_count()} device(s)",
                    )
                ]
            return [
                CheckResult(
                    "optional.cuda",
                    "CUDA",
                    CheckStatus.WARN,
                    False,
                    "PyTorch installed but CUDA not available",
                    "Install NVIDIA drivers and CUDA toolkit",
                )
            ]
        except ImportError:
            return [
                CheckResult(
                    "optional.cuda",
                    "CUDA",
                    CheckStatus.WARN,
                    False,
                    "PyTorch not installed",
                    "pip install torch",
                )
            ]

    def _check_git(self) -> list[CheckResult]:
        git_path = shutil.which("git")
        if git_path:
            return [
                CheckResult(
                    "optional.git",
                    "Git",
                    CheckStatus.PASS,
                    False,
                    git_path,
                )
            ]
        return [
            CheckResult(
                "optional.git",
                "Git",
                CheckStatus.WARN,
                False,
                "not found",
                "Install git to enable SDK-to-MCP workflows",
            )
        ]

    def _check_network(self) -> list[CheckResult]:
        try:
            result = subprocess.run(
                ["curl", "-sI", "https://pypi.org"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            ok = result.returncode == 0
        except Exception:
            ok = False

        if ok:
            return [
                CheckResult(
                    "optional.network",
                    "Network",
                    CheckStatus.PASS,
                    False,
                    "PyPI reachable",
                )
            ]
        return [
            CheckResult(
                "optional.network",
                "Network",
                CheckStatus.WARN,
                False,
                "PyPI not reachable",
                "Offline mode available; cloud features require network",
            )
        ]

    def _check_mcp_server(self) -> list[CheckResult]:
        rosclaw_mcp_path = shutil.which(MCP_COMMAND)
        if rosclaw_mcp_path:
            return [
                CheckResult(
                    "optional.mcp_server",
                    "MCP server",
                    CheckStatus.PASS,
                    False,
                    rosclaw_mcp_path,
                )
            ]
        return [
            CheckResult(
                "optional.mcp_server",
                "MCP server",
                CheckStatus.WARN,
                False,
                f"{MCP_COMMAND} not in PATH",
                "Install the rosclaw package with console scripts",
            )
        ]

    # ------------------------------------------------------------------
    # Fix logic
    # ------------------------------------------------------------------

    def _auto_fix(self, checks: list[CheckResult]) -> None:
        """Create missing files only, without replacing user configuration."""
        directories = {f"core.dir.{rel.replace('/', '_')}": rel for rel in DEFAULT_DIRS}
        directories.update({"core.config_dir": "config", "core.workspace": "."})
        files = {
            "core.install_json": "state/install.json",
            "core.config_schema": "config/rosclaw.yaml",
            "core.mcp_config": "config/mcp.json",
            "core.telemetry_config": "config/telemetry.yaml",
        }
        # Check every location the repair helpers may write or chmod before any
        # helper runs. A linked workspace must be reviewed by its owner.
        targets = (
            *directories.values(),
            *files.values(),
            "bin",
            "state/workspace.json",
            "state/install_id",
        )
        paths = {self.home}
        for rel in targets:
            path = self.home / rel
            paths.add(path)
            paths.update(path.parents)
        if any(path.is_symlink() for path in paths):
            checks.append(
                CheckResult(
                    "core.repair_paths",
                    "Repair paths",
                    CheckStatus.FAIL,
                    True,
                    "No repairs applied",
                    "Review linked paths manually",
                )
            )
            return
        for check in checks:
            if check.status not in (CheckStatus.FAIL, CheckStatus.WARN):
                continue
            try:
                if check.id == "core.cli":
                    self._create_path_shim(check)
                    continue
                if check.id == "core.permissions":
                    self._tighten_permissions(check)
                    continue
                if check.id not in files and check.id not in directories:
                    continue
                path = self.home / (files.get(check.id) or directories[check.id])
                message = "created"
                if check.id in directories:
                    path.mkdir(parents=True, exist_ok=True)
                    if check.id == "core.workspace" and not os.access(path, os.W_OK):
                        continue
                elif path.exists():
                    check.fix = f"Review existing {path} manually"
                    continue
                elif check.id == "core.install_json":
                    ensure_minimal_workspace(self.home)
                    message = "regenerated"
                elif check.id == "core.config_schema":
                    config = FirstbootConfig(workspace={"home": str(self.home)})
                    config.apply_profile("offline")
                    generate_rosclaw_yaml(self.home, config)
                    if self._check_config_schema()[0].status != CheckStatus.PASS:
                        continue
                    message = "regenerated"
                elif check.id == "core.mcp_config":
                    generate_mcp_config(self.home)
                elif check.id == "core.telemetry_config":
                    generate_telemetry_yaml(self.home, enabled=False)
                check.status = CheckStatus.PASS
                check.message = message
                check.fix = None
            except (OSError, ValueError) as exc:
                check.message = f"Repair failed: {exc}"

    def _create_path_shim(self, check: CheckResult) -> None:
        """Create a PATH shim so the rosclaw command is reachable."""
        python = sys.executable or shutil.which("python3") or shutil.which("python")
        if not python:
            return
        try:
            subprocess.run(
                [python, "-c", "import rosclaw"],
                capture_output=True,
                text=True,
                check=True,
            )
        except Exception:
            return

        shim_dir = self.home / "bin"
        if shim_dir.is_symlink() or self.home.is_symlink():
            return
        shim_dir.mkdir(parents=True, exist_ok=True)
        shim = shim_dir / "rosclaw"
        with shim.open("x", encoding="utf-8") as stream:
            stream.write(f'#!/bin/sh\nexec {shlex.quote(python)} -m rosclaw.entrypoint "$@"\n')
            os.fchmod(stream.fileno(), 0o755)
        check.status = CheckStatus.WARN
        check.message = f"rosclaw shim created at {shim}; add {shim_dir} to PATH"
        check.fix = f'export PATH="{shim_dir}:$PATH"'

    def _tighten_permissions(self, check: CheckResult) -> None:
        """Restrict access to sensitive workspace directories."""
        try:
            for path in (
                self.home,
                self.home / "config",
                self.home / "state",
                self.home / "logs",
            ):
                if path.is_symlink():
                    return
                if path.is_dir():
                    path.chmod(0o700)
            check.status = CheckStatus.PASS
            check.message = "tightened"
            check.fix = None
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Compilation / output
    # ------------------------------------------------------------------

    def _compile(
        self,
        checks: list[CheckResult],
        json_output: bool,
    ) -> DoctorResult:
        required_fails = [c for c in checks if c.status == CheckStatus.FAIL and c.required]
        required_warns = [c for c in checks if c.status == CheckStatus.WARN and c.required]
        optional_issues = [
            c for c in checks if c.status in (CheckStatus.WARN, CheckStatus.FAIL) and not c.required
        ]

        if required_fails:
            status = DoctorStatus.FAILED
            exit_code = 1
        elif required_warns:
            status = DoctorStatus.DEGRADED
            exit_code = 2
        elif optional_issues:
            status = DoctorStatus.READY_WITH_WARNINGS
            exit_code = 0
        else:
            status = DoctorStatus.READY
            exit_code = 0

        result = DoctorResult(status=status, exit_code=exit_code, checks=checks)

        if json_output:
            self._print_json(result)
        else:
            self._print_human(result)

        return result

    def _print_json(self, result: DoctorResult) -> None:
        data = {
            "status": result.status.value,
            "exit_code": result.exit_code,
            "readiness": self._readiness_summary(result),
            "checks": [asdict(c) for c in result.checks],
        }
        print(json.dumps(data, indent=2, default=str))

    def _print_human(self, result: DoctorResult) -> None:
        print("=" * 60)
        print(f"ROSClaw v{__version__} — Doctor")
        print("=" * 60)

        categories: dict[str, list[CheckResult]] = {"Core": [], "Runtime": [], "Optional": []}
        for c in result.checks:
            if c.id.startswith("core."):
                categories["Core"].append(c)
            elif c.id.startswith("runtime."):
                categories["Runtime"].append(c)
            else:
                categories["Optional"].append(c)

        for category, items in categories.items():
            if not items:
                continue
            print(f"\n{category}:")
            for c in items:
                icon = {
                    CheckStatus.PASS: "✅",
                    CheckStatus.WARN: "⚠️",
                    CheckStatus.SKIP: "⏭",
                    CheckStatus.FAIL: "❌",
                }[c.status]
                print(f"  {icon} {c.name:<30} {c.message}")

        print("\n" + "=" * 60)
        print(f"Result: {result.status.value}")
        readiness = self._readiness_summary(result)
        print("\nExecution readiness:")
        print(f"  Package healthy:       {'YES' if readiness['package_healthy'] else 'NO'}")
        print(f"  Configured:            {'YES' if readiness['configured'] else 'NO'}")
        print(
            f"  Runtime initialized:   "
            f"{'YES' if readiness['runtime_initialized'] else 'NO (not exercised)'}"
        )
        print(
            f"  Southbound connected:  "
            f"{'YES (MuJoCo)' if readiness['southbound_connected'] else 'NO'}"
        )
        print("  Verified action path:  NO (not exercised)")
        print("  Robot connected:       NO (not exercised)")
        print("  Real execution ready:  NO")
        if result.status != DoctorStatus.READY:
            fixes = [c for c in result.checks if c.status != CheckStatus.PASS and c.fix]
            if fixes:
                print("\nRecommended fixes:")
                for c in fixes:
                    print(f"  • {c.name}: {c.fix}")
        print("=" * 60)

    @staticmethod
    def _readiness_summary(result: DoctorResult) -> dict[str, bool]:
        checks = {check.id: check for check in result.checks}

        def passed(check_id: str) -> bool:
            check = checks.get(check_id)
            return check is not None and check.status == CheckStatus.PASS

        module_checks = [
            check
            for check in result.checks
            if check.id.startswith("core.module.") and check.required
        ]
        package_healthy = (
            passed("core.python")
            and ("core.eurdf_zoo" not in checks or passed("core.eurdf_zoo"))
            and all(check.status == CheckStatus.PASS for check in module_checks)
        )
        return {
            "package_healthy": package_healthy,
            "configured": passed("core.config_schema"),
            "runtime_initialized": False,
            "southbound_connected": passed("runtime.sandbox"),
            "verified_action_path": False,
            "robot_connected": False,
            "real_execution_ready": False,
        }
