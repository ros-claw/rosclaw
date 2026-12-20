"""Verify a managed Git adapter against the files a worker actually opens."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import subprocess
from pathlib import Path

from rosclaw.utils.files import open_directory


def _generated(path: Path) -> bool:
    parent = path.parent.name
    if parent == "__pycache__":
        return path.suffix == ".pyc"
    if parent.endswith(".egg-info"):
        return path.name in {
            "PKG-INFO",
            "SOURCES.txt",
            "entry_points.txt",
            "requires.txt",
            "top_level.txt",
            "dependency_links.txt",
            "namespace_packages.txt",
            "not-zip-safe",
            "zip-safe",
        }
    if parent == ".pytest_cache":
        return path.name in {".gitignore", "CACHEDIR.TAG", "README.md"}
    return path.parts[-4:-1] == (".pytest_cache", "v", "cache") and path.name in {
        "nodeids",
        "lastfailed",
        "stepwise",
    }


def _blob(path: Path) -> str:
    """Compute Git's blob identifier directly, independently of index flags and filters."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Expected a regular adapter file")
        digest = hashlib.sha1(f"blob {info.st_size}\0".encode(), usedforsecurity=False)
        return hashlib.file_digest(stream, lambda: digest).hexdigest()


def checkout_matches(source: Path, revision: str, *, replacing: bool = False) -> bool:
    """Match the pinned commit, tracked bytes and modes, including ignored extras."""
    if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
        return False

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", "--no-replace-objects", "-C", str(source), *args],
            env={key: value for key, value in os.environ.items() if not key.startswith("GIT_")},
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return result.stdout

    def fail(exc: OSError) -> None:
        raise exc

    try:
        with open_directory(source / ".git"):
            if git("rev-parse", "--verify", "HEAD").strip() != revision:
                return False
            if replacing:
                git("diff", "--cached", "--quiet", "--no-ext-diff", revision, "--")
            files = {}
            for item in git("ls-tree", "-rz", revision).split("\0"):
                if not item:
                    continue
                attrs, name = item.split("\t", 1)
                mode, kind, oid = attrs.split()
                if kind != "blob" or mode not in {"100644", "100755"}:
                    return False
                files[name] = (mode == "100755", oid)
            if not files:
                return False
            for directory, dirs, names in os.walk(source, onerror=fail):
                base = Path(directory)
                if base == source:
                    dirs.remove(".git")
                if any((base / d).is_symlink() for d in dirs):
                    return False
                for name in names:
                    path = base / name
                    info = path.lstat()
                    if not stat.S_ISREG(info.st_mode):
                        return False
                    relative = path.relative_to(source)
                    expected = files.pop(relative.as_posix(), None)
                    if expected is None:
                        if not _generated(relative):
                            return False
                    elif expected != (bool(info.st_mode & stat.S_IXUSR), _blob(path)):
                        return False
            return not files
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
