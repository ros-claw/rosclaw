"""Report the installed Core build and bundled contract digests."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

_STAMP_NAME = "_build_stamp.json"


def _pkg_root() -> Path:
    return Path(__file__).resolve().parent


def _repo_root() -> Path:
    # src/rosclaw → parents[1] = 仓库根（src/ 的父级）。
    return _pkg_root().parents[1]


def _read_stamp(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _git_head(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root,
            capture_output=True, timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.decode().strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ""


def installed_stamp() -> tuple[Path, str]:
    """Return the packaged revision without consulting any surrounding Git repository."""
    path = _pkg_root() / _STAMP_NAME
    stamp = _read_stamp(path)
    value = stamp.get("commit") if isinstance(stamp, dict) else None
    return path, value if isinstance(value, str) else ""


def wheel_commit() -> str:
    """wheel 构建 commit：stamp（CI 写入）→ git HEAD → unknown。"""
    _, commit = installed_stamp()
    if commit:
        return commit
    head = _git_head(_repo_root())
    return head or "unknown"


def _tree_digest(root: Path, *, suffixes: tuple[str, ...] = ()) -> str:
    """目录内容寻址 digest（文件名+内容；不存在 → ""）。"""
    if not root.is_dir():
        return ""
    hasher = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if suffixes and path.suffix not in suffixes:
            continue
        hasher.update(str(path.relative_to(root)).encode())
        hasher.update(path.read_bytes())
    return "sha256:" + hasher.hexdigest()


def kit_digest() -> str:
    """第一方 kits（sim/kits/*.json）内容 digest。"""
    kits_dir = _pkg_root() / "sim" / "kits"
    return _tree_digest(kits_dir, suffixes=(".json",)) or "unavailable"


def migration_revision() -> int:
    """bundled migrations 最大代数（0 = 无）。"""
    mig_dir = _pkg_root() / "storage" / "migrations"
    revision = 0
    for path in mig_dir.glob("*.sql"):
        try:
            revision = max(revision, int(path.name.split("_", 1)[0]))
        except ValueError:
            continue
    return revision


def eurdf_generation() -> str:
    """e-URDF 内容代数：zoo 无显式代数标记——内容寻址即代数。"""
    zoo = _repo_root() / "e-urdf-zoo"
    if not zoo.is_dir():
        # 安装布局：pyproject 映射 e-urdf-zoo → rosclaw/eurdf_zoo_data
        zoo = _pkg_root() / "eurdf_zoo_data"
    return _tree_digest(zoo) or "unknown"


def collect_diagnostics() -> dict[str, Any]:
    from rosclaw import __version__

    return {
        "rosclaw_version": __version__,
        "wheel_commit": wheel_commit(),
        "kit_digest": kit_digest(),
        "migration_revision": migration_revision(),
        "eurdf_generation": eurdf_generation(),
    }


def register_version_command(subparsers: Any) -> None:
    version_parser = subparsers.add_parser(
        "version", help="Show version / installation diagnostics"
    )
    version_parser.add_argument(
        "--diagnostic", "--verbose", dest="diagnostic", action="store_true",
        help="Show installation composition (commits/digests/revisions)",
    )
    version_parser.add_argument("--json", action="store_true", help="JSON output")
    version_parser.set_defaults(handler=_run_version)


def _run_version(args: Any) -> int:
    return cmd_version(diagnostic=args.diagnostic, as_json=args.json)


def cmd_version(*, diagnostic: bool, as_json: bool) -> int:
    """`rosclaw version [--diagnostic [--json]]` 入口。"""
    if not diagnostic:
        from rosclaw import __version__

        print(__version__ if not as_json else json.dumps(
            {"rosclaw_version": __version__}
        ))
        return 0
    diag = collect_diagnostics()
    if as_json:
        print(json.dumps(diag, ensure_ascii=False, indent=1))
    else:
        print(f"rosclaw {diag['rosclaw_version']}")
        print(f"  wheel_commit:      {diag['wheel_commit']}")
        print(f"  kit_digest:        {diag['kit_digest']}")
        print(f"  migration:         r{diag['migration_revision']}")
        print(f"  eurdf_generation:  {diag['eurdf_generation']}")
    return 0


__all__ = [
    "cmd_version",
    "collect_diagnostics",
    "eurdf_generation",
    "kit_digest",
    "migration_revision",
    "wheel_commit",
]
