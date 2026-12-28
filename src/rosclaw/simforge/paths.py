"""Paths for SimForge commands in a wheel or a checked-out source tree."""

import hashlib
import os
import tempfile
from pathlib import Path


def source_checkout() -> Path:
    """Resolve relative to the executing package. Never discover workers from cwd."""
    package = Path(__file__).resolve().parents[1]
    if package.parent.name == "src" and (package.parent.parent / "pyproject.toml").is_file():
        return package.parent.parent
    return package


def external_output(path: str | Path) -> Path:
    """Keep private inputs, keys and raw results out of versioned worktrees."""
    resolved = Path(path).expanduser().resolve()
    # A wheel may be invoked inside a different ROSClaw source archive.
    # A git archive or sdist has no .git marker. Never import from it.
    if resolved.is_relative_to(source_checkout()) or any(
        os.path.lexists(parent / ".git")
        or (
            (parent / "pyproject.toml").is_file()
            and (parent / "src/rosclaw/__init__.py").is_file()
        )
        for parent in (resolved, *resolved.parents)
    ):
        raise SystemExit("SimForge output must be outside the source checkout and Git worktrees")
    return resolved


def write_new(path: Path, payload: bytes, *, public: bool = False) -> str:
    """Publish a complete private input or public verification key without replacement."""
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".simforge-")
    try:
        with os.fdopen(fd, "wb") as stream:
            view = memoryview(payload)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("short write while creating a SimForge file")
                view = view[written:]
            if public:
                os.fchmod(stream.fileno(), 0o644)
            os.fsync(fd)
        os.link(name, path)
    finally:
        os.unlink(name)
    return "sha256:" + hashlib.sha256(payload).hexdigest()
