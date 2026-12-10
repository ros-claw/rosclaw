"""Read-only migration of legacy Native conversation transcripts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from rosclaw.continual.services.persistence import fsync_directory


def dispatch_migration_argv(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="rosclaw migrate")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export-native-sessions", help="Archive legacy Native transcripts")
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv[1:])
    home = Path(os.environ.get("ROSCLAW_HOME", str(Path.home() / ".rosclaw"))).expanduser()
    try:
        result = export_native_sessions(home=home, output=args.output)
    except (OSError, ValueError) as exc:
        print(f"Native session export failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


def export_native_sessions(*, home: Path, output: Path) -> dict[str, Any]:
    sessions = home / "agent" / "sessions"
    if sessions.is_symlink() or sessions.parent.is_symlink() or not sessions.is_dir():
        raise FileNotFoundError("legacy Native session directory is missing or linked")
    sessions = sessions.resolve()
    output = output.expanduser()
    if output.exists() or output.is_symlink():
        raise FileExistsError("archive output already exists")
    output = output.parent.resolve(strict=True) / output.name
    if output == sessions or sessions in output.parents:
        raise ValueError("archive output must be outside the session directory")

    descriptor, name = tempfile.mkstemp(dir=output.parent, prefix=".rosclaw-session-export-")
    temporary = Path(name)
    files: list[dict[str, Any]] = []
    try:
        with os.fdopen(descriptor, "w+b") as stream:
            with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
                for folder, directories, names, directory_fd in os.fwalk(sessions):
                    directories.sort()
                    for filename in sorted(names):
                        if not filename.endswith(".jsonl"):
                            continue
                        relative = (Path(folder) / filename).relative_to(sessions)
                        member = f"sessions/{relative.as_posix()}"
                        entry = _copy_transcript(archive, member, directory_fd, filename)
                        if entry is not None:
                            files.append(entry)
                if not files:
                    raise ValueError("no legacy Native transcripts found")
                archive.writestr("manifest.json", json.dumps({
                    "schema_version": "rosclaw.native_sessions_archive.v1",
                    "files": files,
                }, ensure_ascii=False, indent=2))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, output)
        fsync_directory(output.parent)
    finally:
        temporary.unlink(missing_ok=True)
    return {"archive": str(output), "transcripts": len(files)}


def _copy_transcript(
    archive: ZipFile, member: str, directory_fd: int, filename: str
) -> dict[str, Any] | None:
    observed = os.stat(filename, dir_fd=directory_fd, follow_symlinks=False)
    if not stat.S_ISREG(observed.st_mode):
        return None
    descriptor = os.open(
        filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd
    )
    digest = hashlib.sha256()
    with os.fdopen(descriptor, "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode) or (before.st_dev, before.st_ino) != (
            observed.st_dev, observed.st_ino
        ):
            raise OSError(f"session changed before export: {member}")
        with archive.open(member, "w", force_zip64=True) as destination:
            remaining = before.st_size
            while remaining:
                chunk = source.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise OSError(f"session changed during export: {member}")
                digest.update(chunk)
                destination.write(chunk)
                remaining -= len(chunk)
        after = os.fstat(source.fileno())
        if (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (
            before.st_size, before.st_mtime_ns, before.st_ctime_ns
        ):
            raise OSError(f"session changed during export: {member}")
    return {"path": member, "bytes": before.st_size, "sha256": digest.hexdigest()}
