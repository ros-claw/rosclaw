"""Strict, capability-only App manifest contract."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from rosclaw.app.expressions import parse_rule, resolve
from rosclaw.kernel import ExecutionMode
from rosclaw.utils.files import check_json_fields, read_regular_file
from rosclaw.utils.yaml import load_unique_yaml

MAX_APP_BYTES = 1024 * 1024
APP_API_VERSION = "rosclaw.io/v1"
APP_KIND = "App"
_CAPABILITY_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+$")
_FORBIDDEN_KEYS = {
    "adapter",
    "device",
    "device_path",
    "driver",
    "mcp_server",
    "port",
    "register",
    "ros_topic",
    "server_name",
    "topic",
}
_FORBIDDEN_VALUE_FRAGMENTS = (
    "/dev/",
    "/proc/",
    "/sys/",
    "/cmd_vel",
    "ttyacm",
    "ttyusb",
    "modbus register",
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, strict=True)


class AppMetadata(_StrictModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{1,63}$")
    version: str = "0.1.0"
    title: str | None = None
    summary: str | None = None

    @field_validator("version")
    @classmethod
    def _valid_version(cls, value: str) -> str:
        if len(value) > 128 or value.strip() != value or not value.isprintable():
            raise ValueError("App version must be at most 128 printable characters")
        try:
            Version(value)
        except InvalidVersion as exc:
            raise ValueError("App version must be PEP 440 compatible") from exc
        return value


class AppRequirements(_StrictModel):
    capabilities: list[str] = Field(min_length=1)
    modes: list[str] | None = Field(default=None, min_length=1)

    @field_validator("modes")
    @classmethod
    def _limited_modes(cls, modes: list[str] | None) -> list[str] | None:
        if modes is not None and (
            len(set(modes)) != len(modes) or not set(modes).issubset(ExecutionMode)
        ):
            raise ValueError("Expected unique App execution modes")
        return modes

    @field_validator("capabilities")
    @classmethod
    def _capabilities_are_abstract(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("App capability requirements must be unique")
        for value in values:
            if _CAPABILITY_RE.fullmatch(value) is None:
                raise ValueError(f"App capability is not a canonical capability id: {value!r}")
        return values


class WorkflowStep(_StrictModel):
    call: str
    save_as: str | None = None
    input: dict[str, Any] = Field(default_factory=dict)
    timeout_sec: float = Field(default=30.0, gt=0.0, le=3600.0)

    @field_validator("call")
    @classmethod
    def _call_is_capability(cls, value: str) -> str:
        if _CAPABILITY_RE.fullmatch(value) is None:
            raise ValueError(f"App call is not a canonical capability id: {value!r}")
        return value

    @field_validator("save_as")
    @classmethod
    def _save_name_is_safe(cls, value: str | None) -> str | None:
        if value == "input":
            raise ValueError("The input context is reserved for App parameters")
        if value is not None and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", value) is None:
            raise ValueError("save_as must be a lowercase context identifier")
        return value

    @field_validator("input")
    @classmethod
    def _input_has_no_southbound_binding(cls, value: dict[str, Any]) -> dict[str, Any]:
        check_json_fields(value)
        _reject_southbound_details(value)
        return value


class AppVerification(_StrictModel):
    require: list[str] = Field(default_factory=list)


class AppManifest(_StrictModel):
    api_version: Literal["rosclaw.io/v1"] = Field(alias="apiVersion")
    kind: Literal["App"]
    metadata: AppMetadata
    requires: AppRequirements
    workflow: list[WorkflowStep] = Field(min_length=1)
    verification: AppVerification = Field(default_factory=AppVerification)

    @model_validator(mode="after")
    def _workflow_uses_declared_capabilities(self) -> AppManifest:
        required = set(self.requires.capabilities)
        undeclared = sorted({step.call for step in self.workflow} - required)
        if undeclared:
            raise ValueError("App workflow calls undeclared capabilities: " + ", ".join(undeclared))
        names = [step.save_as for step in self.workflow if step.save_as is not None]
        if len(names) != len(set(names)):
            raise ValueError("App workflow save_as identifiers must be unique")
        if any(
            parse_rule(rule)[0].partition(".")[0] not in names for rule in self.verification.require
        ):
            raise ValueError("App verification requires a saved receipt")
        self.check_inputs()
        return self

    def check_inputs(self, inputs: dict[str, Any] | None = None) -> None:
        context = {} if inputs is None else {"input": inputs}
        known = {"input"}
        for step in self.workflow:
            bound = resolve(step.input, context, available=known)
            if inputs is not None:
                check_json_fields(bound)
                _reject_southbound_details(bound)
            if step.save_as:
                known.add(step.save_as)

    @classmethod
    def from_path(cls, path: str | Path) -> AppManifest:
        return cls.from_bytes(read_manifest(Path(path)))

    @classmethod
    def from_bytes(cls, content: bytes) -> AppManifest:
        if len(content) > MAX_APP_BYTES:
            raise ValueError("App manifest exceeds 1 MiB")
        try:
            raw = load_unique_yaml(content.decode("utf-8"), plain=True)
            check_json_fields(raw)
        except (ValueError, yaml.YAMLError, TypeError, OverflowError, RecursionError) as exc:
            raise ValueError("App manifest must use unambiguous JSON-compatible YAML") from exc
        if not isinstance(raw, dict):
            raise ValueError("App manifest must be a mapping")
        return cls.model_validate(raw)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(by_alias=True, mode="json", exclude_none=True)


def read_manifest(path: Path) -> bytes:
    candidate = path / "app.yaml" if path.is_dir() else path
    return read_regular_file(candidate.absolute(), max_bytes=MAX_APP_BYTES)


def _reject_southbound_details(value: Any, *, path: str = "input") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).casefold()
            if normalized in _FORBIDDEN_KEYS or normalized.endswith("_register"):
                raise ValueError(f"App {path}.{key} binds a forbidden southbound detail")
            _reject_southbound_details(child, path=f"{path}.{key}")
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            _reject_southbound_details(child, path=f"{path}[{index}]")
        return
    if isinstance(value, str):
        normalized = value.casefold()
        if any(fragment in normalized for fragment in _FORBIDDEN_VALUE_FRAGMENTS):
            raise ValueError(f"App {path} contains a forbidden southbound detail")


__all__ = [
    "APP_API_VERSION",
    "APP_KIND",
    "AppManifest",
    "AppMetadata",
    "AppRequirements",
    "AppVerification",
    "WorkflowStep",
]
