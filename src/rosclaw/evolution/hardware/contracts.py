"""Evo-RPS experiment contract (真机自进化v2 §12, §4).

Loads ``configs/acceptance/evo_rps_v1.yaml`` into typed dataclasses and
VALIDATES it — the harness refuses to run on an internally inconsistent
contract:

* candidate space values must stay inside the documented bounds (§4.1);
* forbidden parameters must never appear in the candidate space (§4.2);
* cooldown-class parameters are non-stackable: a candidate may set at most
  one of ``inter_round_cooldown_sec`` / ``cooldown_every_n_rounds`` (§五A:
  冷却类参数不得同时叠加多个，避免不可解释的组合);
* formal acceptance forbids mock camera and fixture execution (§2.2);
* safety limits must be present and positive.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rosclaw.utils.files import read_regular_file
from rosclaw.utils.yaml import load_unique_yaml

SCHEMA_VERSION = "rosclaw.acceptance.evo_rps.v1"
BLOCKED_PHYSICAL_PERCEPTION_UNAVAILABLE = "BLOCKED: PHYSICAL_PERCEPTION_UNAVAILABLE"

# §4.1 documented bounds — the config may narrow them, never widen them.
COOLDOWN_SEC_MIN = 0.0
COOLDOWN_SEC_MAX = 8.0
COOLDOWN_EVERY_N_CHOICES = {0, 5, 10, 15}
TELEMETRY_HZ_CHOICES = {1, 2, 5, 10}
CAMERA_BACKOFF_CHOICES = {0.5, 1.0, 2.0, 3.0}

# Cooldown-class parameters are mutually exclusive inside one candidate.
COOLDOWN_CLASS = ("inter_round_cooldown_sec", "cooldown_every_n_rounds")


def finite_number(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _allowed_value(name: str, value: Any) -> bool:
    if name == "inter_round_cooldown_sec":
        return finite_number(value) and COOLDOWN_SEC_MIN <= value <= COOLDOWN_SEC_MAX
    if name == "cooldown_every_n_rounds":
        return type(value) is int and value in COOLDOWN_EVERY_N_CHOICES
    if name == "telemetry_hz":
        return type(value) is int and value in TELEMETRY_HZ_CHOICES
    return name in ("neutral_pose_between_blocks", "rehome_between_blocks") and type(value) is bool


class ValidationError(ValueError):
    """The acceptance contract is internally inconsistent."""


@dataclass(frozen=True)
class CandidateSpace:
    inter_round_cooldown_sec: tuple[float, ...] = (0.0,)
    cooldown_every_n_rounds: tuple[int, ...] = (0,)
    neutral_pose_between_blocks: tuple[bool, ...] = (False,)
    rehome_between_blocks: tuple[bool, ...] = (False,)
    telemetry_hz: tuple[int, ...] = (5,)

    def validate_against_bounds(self) -> list[str]:
        return [
            f"{name} outside allowed values"
            for name, values in vars(self).items()
            if not values or not all(_allowed_value(name, v) for v in values)
        ]

    def validate_candidate(self, candidate: dict[str, Any]) -> list[str]:
        errors: list[str] = []
        if not isinstance(candidate, dict):
            return ["candidate changes must be a mapping"]
        for name, value in candidate.items():
            if name not in vars(self):
                errors.append(f"unknown candidate parameter {name!r}")
            elif not _allowed_value(name, value) or value not in vars(self)[name]:
                errors.append(f"{name}={value!r} outside the candidate space")
        active_cooldowns = [
            name
            for name in COOLDOWN_CLASS
            if name in candidate and candidate[name] not in (0, 0.0, False, None)
        ]
        if len(active_cooldowns) > 1:
            errors.append(f"cooldown-class parameters are non-stackable: {active_cooldowns} (§五A)")
        return errors


@dataclass(frozen=True)
class EvoRpsConfig:
    path: Path
    raw: dict[str, Any]
    experiment_id: str
    seed: int
    require_clean_namespace: bool
    allow_mock_camera: bool
    allow_fixture_execution: bool
    player_body: str
    referee_body: str
    camera_body: str
    rounds_per_session: int
    gestures: tuple[str, ...]
    external_visual_critic: bool
    telemetry_consensus: bool
    temperature_abort_c: float
    operator_present: bool
    unattended_real_execution: bool
    candidate_space: CandidateSpace
    forbidden_parameters: tuple[str, ...]
    gates: dict[str, bool]
    promotion: dict[str, Any]
    namespace: dict[str, Any]
    task_driver: dict[str, Any]
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def config_hash(self) -> str:
        blob = json.dumps(self.raw, sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def seekdb_dsn(self) -> str:
        ns = self.namespace
        return (
            f"seekdb://{ns['seekdb_user']}@{ns['seekdb_host']}:{ns['seekdb_port']}/{ns['database']}"
        )

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.raw.get("schema_version") != SCHEMA_VERSION:
            errors.append(
                f"schema_version must be {SCHEMA_VERSION}, got {self.raw.get('schema_version')!r}"
            )
        if not self.experiment_id:
            errors.append("experiment.id must not be empty")
        if self.rounds_per_session <= 0:
            errors.append("task.rounds_per_session must be positive")
        if not math.isfinite(self.temperature_abort_c) or self.temperature_abort_c <= 0:
            errors.append("safety.experiment_temperature_abort_c must be positive")
        if self.unattended_real_execution:
            errors.append("safety.unattended_real_execution must stay false for acceptance")
        errors.extend(self.candidate_space.validate_against_bounds())
        overlap = set(self.forbidden_parameters) & {
            "inter_round_cooldown_sec",
            "cooldown_every_n_rounds",
            "neutral_pose_between_blocks",
            "rehome_between_blocks",
            "telemetry_hz",
        }
        if overlap:
            errors.append(f"forbidden_parameters overlaps the candidate space: {sorted(overlap)}")
        database = str(self.namespace.get("database") or "")
        if self.require_clean_namespace and database in ("rosclaw", ""):
            errors.append(
                "namespace.database must be an isolated database, not the shared 'rosclaw' (§2.7)"
            )
        for key in ("practice_root", "trace_root", "evidence_root"):
            if not self.namespace.get(key):
                errors.append(f"namespace.{key} is required")
        driver_kind = self.task_driver.get("kind")
        if driver_kind != "rh56_rps_workspace":
            errors.append(f"unknown task_driver.kind {driver_kind!r}")
        for key in ("workspace_root", "runner", "rh56_src"):
            if not self.task_driver.get(key):
                errors.append(f"task_driver.{key} is required")
        return errors


def load_config(path: str | Path) -> EvoRpsConfig:
    path = Path(path)
    raw = load_unique_yaml(read_regular_file(path.absolute(), max_bytes=1024 * 1024), plain=True)
    if not isinstance(raw, dict) or not all(
        isinstance(raw.get(k), dict)
        for k in (
            "experiment",
            "hardware",
            "task",
            "safety",
            "candidate_space",
            "task_driver",
            "namespace",
        )
    ):
        raise ValidationError("Incomplete experiment contract")
    experiment = raw.get("experiment") or {}
    hardware = raw.get("hardware") or {}
    task = raw.get("task") or {}
    safety = raw.get("safety") or {}
    space = raw.get("candidate_space") or {}
    if (
        any(
            safety.get(k) is not True
            for k in (
                "operator_present",
                "physical_estop_required",
                "force_hard_limit_from_calibration",
            )
        )
        or safety.get("unattended_real_execution") is not False
    ):
        raise ValidationError("Incomplete safety requirements")
    if (
        task.get("external_visual_critic") is not True
        or task.get("telemetry_consensus") is not True
    ):
        raise ValidationError("Task requires external visual critic and telemetry")
    if type(task.get("rounds_per_session")) is not int or type(
        safety.get("experiment_temperature_abort_c")
    ) not in (int, float):
        raise ValidationError("Invalid round count or temperature limit")
    if experiment.get("require_clean_namespace") is not True or any(
        type(experiment.get(k)) is not bool
        for k in ("allow_mock_camera", "allow_fixture_execution")
    ):
        raise ValidationError("Invalid experiment mode")
    for name, choices in space.items():
        if (
            not isinstance(choices, list)
            or not choices
            or not all(_allowed_value(name, v) for v in choices)
        ):
            raise ValidationError(f"{name} outside allowed values")
    config = EvoRpsConfig(
        path=path,
        raw=raw,
        experiment_id=str(experiment.get("id") or ""),
        seed=int(experiment.get("seed") or 0),
        require_clean_namespace=bool(experiment.get("require_clean_namespace", True)),
        allow_mock_camera=bool(experiment.get("allow_mock_camera", False)),
        allow_fixture_execution=bool(experiment.get("allow_fixture_execution", False)),
        player_body=str(hardware.get("player_body") or ""),
        referee_body=str(hardware.get("referee_body") or ""),
        camera_body=str(hardware.get("camera_body") or ""),
        rounds_per_session=int(task.get("rounds_per_session") or 0),
        gestures=tuple(str(g) for g in (task.get("gestures") or ())),
        external_visual_critic=bool(task.get("external_visual_critic", True)),
        telemetry_consensus=bool(task.get("telemetry_consensus", True)),
        temperature_abort_c=float(safety.get("experiment_temperature_abort_c") or 0.0),
        operator_present=bool(safety.get("operator_present", True)),
        unattended_real_execution=bool(safety.get("unattended_real_execution", False)),
        candidate_space=CandidateSpace(**{k: tuple(v) for k, v in space.items()}),
        forbidden_parameters=tuple(str(p) for p in (raw.get("forbidden_parameters") or ())),
        gates=dict(raw.get("gates") or {}),
        promotion=dict(raw.get("promotion") or {}),
        namespace=dict(raw.get("namespace") or {}),
        task_driver=dict(raw.get("task_driver") or {}),
    )
    errors = config.validate()
    if errors:
        raise ValidationError("; ".join(errors))
    return config
