"""Paths for SimForge commands in a wheel or a checked-out source tree."""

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
    root = source_checkout()
    if resolved.is_relative_to(root) or any(
        (item / ".git").exists() for item in (resolved, *resolved.parents)
    ):
        raise SystemExit("SimForge output must be outside the source checkout and Git worktrees")
    return resolved
