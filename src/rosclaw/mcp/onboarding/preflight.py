"""Check supported adapter prerequisites without executing manifest commands."""

from __future__ import annotations

import platform
from dataclasses import dataclass
from typing import Any

from rosclaw.mcp.onboarding.errors import PreflightError
from rosclaw.mcp.onboarding.schema import InstallDecl, McpManifest


@dataclass
class PreflightResult:
    """Result of a single preflight check."""

    id: str
    command: str
    passed: bool
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None
    required: bool = True
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "command": self.command,
            "passed": self.passed,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "returncode": self.returncode,
            "required": self.required,
            "message": self.message,
        }


class PreflightRunner:
    """Only perform checks with a deterministic local implementation."""

    def run(self, manifest: McpManifest, dry_run: bool = False) -> list[PreflightResult]:
        results = []
        for check in (manifest.install or InstallDecl()).preflight:
            supported = check.id == "python_version" and check.command == "python3 --version"
            value = f"Python {platform.python_version()}" if supported else ""
            result = PreflightResult(
                id=check.id,
                command=check.command,
                passed=supported,
                stdout=value,
                required=check.required,
                message="" if supported else "unsupported preflight",
                returncode=0 if supported else None,
            )
            if check.required and not supported:
                raise PreflightError(f"Unsupported preflight check {check.id!r}")
            results.append(result)
        return results
