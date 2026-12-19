"""Inspect and export recorded artifacts from the historical task ledger."""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

from rosclaw.firstboot.workspace import resolve_home
from rosclaw.native_archive import LegacyMissionError, open_legacy_missions


def _artifact_rows(args: argparse.Namespace, artifact_id: str = "") -> list[dict]:
    home = resolve_home(getattr(args, "home", None))
    task_id = str(getattr(args, "task", "") or "")
    try:
        with open_legacy_missions(home) as connection:
            return _read_artifacts(connection, task_id, artifact_id)
    except FileNotFoundError:
        return []
    except (OSError, sqlite3.Error) as exc:
        raise LegacyMissionError("cannot read mission archive") from exc


def _read_artifacts(connection: sqlite3.Connection, task_id: str, artifact_id: str) -> list[dict]:
    connection.row_factory = sqlite3.Row
    connection.execute("BEGIN")
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(artifacts)")}
    if not columns:
        return []
    if not {"artifact_id", "task_id", "path", "media_type", "sha256", "size_bytes"} <= columns:
        raise LegacyMissionError("unrecognized historical artifact table")
    query = "SELECT * FROM artifacts"
    if artifact_id:
        rows = connection.execute(query + " WHERE artifact_id = ?", (artifact_id,))
    elif task_id:
        rows = connection.execute(
            query + " WHERE task_id = ? ORDER BY created_at DESC LIMIT 100", (task_id,)
        )
    else:
        rows = connection.execute(query + " ORDER BY created_at DESC LIMIT 100")
    result = [dict(row) for row in rows]
    if any(type(r["size_bytes"]) is not int or r["size_bytes"] < 0 for r in result):
        raise LegacyMissionError("invalid artifact size")
    return result


def _artifact_view(row: dict) -> dict:
    from rosclaw.task_kernel.artifact_payload import (
        artifact_metadata,
        artifact_provenance,
        artifact_source_path,
    )

    row = {"revision": 1, "producer": "", **row}
    raw_digest = str(row["sha256"])
    lineage = artifact_metadata(row).get("lineage")
    kind = str(lineage.get("kind", "")) if isinstance(lineage, dict) else ""
    return {
        "artifact_id": str(row["artifact_id"]),
        "task_id": str(row["task_id"]),
        "kind": kind or "data",
        "media_type": str(row["media_type"]),
        "path": str(row["path"]),
        "source_path": artifact_source_path(row),
        **artifact_provenance(row),
        "size_bytes": int(row["size_bytes"]),
        "digest": (raw_digest if raw_digest.startswith("sha256:") else f"sha256:{raw_digest}"),
        "open_command": f"rosclaw artifact open {row['artifact_id']}",
    }


def cmd_artifact_list(args: argparse.Namespace) -> int:
    rows = _artifact_rows(args)
    views = [_artifact_view(r) for r in rows]
    if getattr(args, "json", False):
        print(json.dumps(views, ensure_ascii=False, indent=2))
        return 0
    if not views:
        print("还没有登记的交付物。")
        return 0
    for v in views:
        print(
            f"  {v['artifact_id']:<28} {v['kind']:<12} {v['media_type']:<16}"
            f" {v['size_bytes']:>9}B  {v['path']}"
        )
    print("\n打开：rosclaw artifact open <id> · 导出：rosclaw artifact export <id> <path>")
    return 0


def cmd_artifact_open(args: argparse.Namespace) -> int:
    from rosclaw.task_kernel.artifact_payload import verify_artifact_payload

    rows = _artifact_rows(args, str(args.artifact_id))
    if not rows:
        print(f"未知交付物 {args.artifact_id!r}（rosclaw artifact list 可查）")
        return 2
    row = rows[0]
    view = _artifact_view(row)
    path = Path(view["path"])
    if not path.exists():
        print(f"交付物文件缺失：{path}（账本登记于 {view['task_id']}）")
        return 3
    try:
        verify_artifact_payload(path, str(row["sha256"]), view["size_bytes"])
    except ValueError as exc:
        print(str(exc))
        return 3
    import shutil

    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    opener = shutil.which("xdg-open")
    if has_display and opener:
        import subprocess

        subprocess.Popen(  # noqa: S603 - 系统 opener，参数无拼接
            [opener, str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"已用系统默认程序打开：{path}")
        return 0
    # SSH/纯终端：给可复制路径 + 导出提示（OSC 8 链接是有显示时
    # 的增强，不是依赖）。
    print(f"{path}")
    if view["source_path"] != view["path"]:
        print(f"来源（仅用于溯源）：{view['source_path']}")
    print(f"（无显示环境——导出查看：rosclaw artifact export {view['artifact_id']} <path>）")
    return 0


def cmd_artifact_show(args: argparse.Namespace) -> int:
    """0901 P0-1：类型/大小/摘要/任务/血缘详情。"""
    from rosclaw.task_kernel.artifact_payload import artifact_metadata

    rows = _artifact_rows(args, str(args.artifact_id))
    if not rows:
        print(f"未知交付物 {args.artifact_id!r}（rosclaw artifact list 可查）")
        return 2
    view = _artifact_view(rows[0])
    lineage = artifact_metadata(rows[0]).get("lineage") or {}
    if getattr(args, "json", False):
        print(json.dumps({**view, "lineage": lineage}, ensure_ascii=False, indent=2))
        return 0
    print(f"artifact:  {view['artifact_id']}")
    print(f"kind:      {view['kind']}")
    print(f"media:     {view['media_type']}")
    print(f"size:      {view['size_bytes']}B")
    print(f"digest:    {view['digest']}")
    print(f"task:      {view['task_id']}")
    print(f"revision:  {view['revision']}")
    if view["producer"]:
        print(f"producer:  {view['producer']}")
    if view["role"]:
        print(f"role:      {view['role']}")
    print(f"path:      {view['path']}")
    if view["source_path"] != view["path"]:
        print(f"source     {view['source_path']} (provenance)")
    if lineage:
        print(f"lineage:   {json.dumps(lineage, ensure_ascii=False)[:200]}")
    return 0


def cmd_artifact_path(args: argparse.Namespace) -> int:
    """0901 P0-1：只输出绝对路径（SSH/脚本一等）。"""
    from rosclaw.task_kernel.artifact_payload import verify_artifact_payload

    rows = _artifact_rows(args, str(args.artifact_id))
    if not rows:
        print(f"未知交付物 {args.artifact_id!r}", file=sys.stderr)
        return 2
    row = rows[0]
    path = Path(row["path"])
    try:
        verify_artifact_payload(path, str(row["sha256"]), int(row["size_bytes"]))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    print(path)
    return 0


def cmd_artifact_export(args: argparse.Namespace) -> int:
    from rosclaw.task_kernel.artifact_payload import (
        OWNED_SNAPSHOT,
        publish_copy,
        read_artifact_payload,
    )

    schema = getattr(args, "schema", None)
    schema_digest = getattr(args, "schema_sha256", None)
    task_id = getattr(args, "expect_task", None)
    revision = getattr(args, "expect_revision", None)
    role = getattr(args, "expect_role", None)
    typed = any(option is not None for option in (schema, schema_digest, task_id, revision, role))
    if typed:
        if (
            not schema
            or not schema_digest
            or not task_id
            or not role
            or not revision
            or revision < 1
        ):
            print("ARTIFACT_SCHEMA_SCOPE_REQUIRED", file=sys.stderr)
            return 2
        schema_digest = schema_digest.removeprefix("sha256:")
        if not re.fullmatch(r"[0-9a-f]{64}", schema_digest):
            print("ARTIFACT_SCHEMA_DIGEST_INVALID", file=sys.stderr)
            return 2
    rows = _artifact_rows(args, str(args.artifact_id))
    if not rows:
        print(f"未知交付物 {args.artifact_id!r}（rosclaw artifact list 可查）")
        return 2
    row = rows[0]
    if typed and ("revision" not in row or "producer" not in row):
        print("ARTIFACT_SCHEMA_SCOPE_MISMATCH", file=sys.stderr)
        return 3
    view = _artifact_view(row)
    source = Path(view["path"])
    try:
        if typed:
            from rosclaw.task_kernel.artifact_schema import (
                MAX_ARTIFACT_BYTES,
                validate_export_schema,
            )

            if (view["task_id"], view["revision"], view["role"]) != (task_id, revision, role):
                raise ValueError("ARTIFACT_SCHEMA_SCOPE_MISMATCH")
            if view["payload_storage"] != OWNED_SNAPSHOT:
                raise ValueError("ARTIFACT_SCHEMA_SNAPSHOT_REQUIRED")
            if view["size_bytes"] > MAX_ARTIFACT_BYTES:
                raise ValueError("ARTIFACT_SCHEMA_PAYLOAD_TOO_LARGE")
        content = read_artifact_payload(source, str(row["sha256"]), view["size_bytes"])
        if typed:
            validate_export_schema(Path(schema).absolute(), schema_digest, content)
    except ValueError as exc:
        print(str(exc), file=sys.stderr if typed else sys.stdout)
        return 3
    dest = Path(os.path.abspath(str(args.dest)))
    if dest.is_symlink():
        print("EXPORT_TARGET_UNSAFE")
        return 4
    if dest.is_dir():
        dest = dest / source.name
    try:
        publish_copy(dest, content, create_parents=True)
    except FileExistsError:
        print(f"导出目标已存在：{dest}（不静默覆盖——换个路径或先删除）")
        return 4
    except (OSError, ValueError) as exc:
        print(f"EXPORT_TARGET_REJECTED: {exc}")
        return 4
    if typed:
        print(
            json.dumps(
                {
                    "artifact_id": view["artifact_id"],
                    "task_id": task_id,
                    "revision": revision,
                    "role": role,
                    "producer": view["producer"],
                    "artifact_digest": view["digest"],
                    "schema_digest": f"sha256:{schema_digest}",
                    "path": str(dest),
                }
            )
        )
    else:
        print(f"已导出：{dest}（{view['size_bytes']}B，{view['digest'][:19]}…）")
    return 0


def add_artifact_export_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("artifact_id")
    parser.add_argument("dest")
    parser.add_argument("--schema", help="Local JSON schema for this export")
    parser.add_argument("--schema-sha256", help="Expected SHA-256 of the exact schema file")
    parser.add_argument("--expect-task", help="Task ID recorded on the artifact")
    parser.add_argument("--expect-revision", type=int, help="Revision recorded on the artifact")
    parser.add_argument("--expect-role", help="Role recorded on the artifact")
    parser.set_defaults(func=cmd_artifact_export)


def dispatch_artifact_argv(argv: list[str]) -> int | None:
    """Dispatch the artifact CLI against the historical read-only ledger."""
    if not argv or argv[0] != "artifact":
        return None
    parser = argparse.ArgumentParser(
        prog="rosclaw artifact",
        description="交付物查看/打开/导出",
    )
    sub = parser.add_subparsers(dest="artifact_command", required=True)
    p_list = sub.add_parser("list", help="列出登记的交付物")
    p_list.add_argument("--task", default="", help="按 task_id 过滤")
    p_list.add_argument("--json", action="store_true", help="机器可读输出")
    p_list.set_defaults(func=cmd_artifact_list)
    p_show = sub.add_parser("show", help="交付物详情（类型/大小/任务/来源）")
    p_show.add_argument("artifact_id")
    p_show.add_argument("--json", action="store_true", help="机器可读输出")
    p_show.set_defaults(func=cmd_artifact_show)
    p_path = sub.add_parser("path", help="校验交付物并输出绝对路径")
    p_path.add_argument("artifact_id")
    p_path.set_defaults(func=cmd_artifact_path)
    p_open = sub.add_parser("open", help="打开交付物（无显示环境给路径）")
    p_open.add_argument("artifact_id")
    p_open.set_defaults(func=cmd_artifact_open)
    p_export = sub.add_parser("export", help="导出交付物到指定路径")
    add_artifact_export_arguments(p_export)
    args = parser.parse_args(argv[1:])
    try:
        return args.func(args)
    except LegacyMissionError:
        print("ARTIFACT_LEDGER_UNAVAILABLE", file=sys.stderr)
        return 3
