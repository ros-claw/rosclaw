"""Validated four-GPU MJWarp stress attestation for ContactPush."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import random
import re
import stat
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from rosclaw.simforge.contact_push_learning import ContactPushCandidate
from rosclaw.simforge.evaluation import (
    StressEvidence,
    _attest_stress_evidence,
)
from rosclaw.simforge.models import Partition
from rosclaw.simforge.tasks.contact_push_v3 import (
    CONTACT_PUSH_TASK_ID,
    ContactPushPhysics,
    ContactPushPolicy,
    ContactPushScenario,
    ContactPushStatus,
    contact_push_status,
)
from rosclaw.utils.files import parse_json_object, read_regular_file, regular_file

_CONTACT_PUSH_STRESS_SIGNATURE_DOMAIN = b"ROSCLAW-SIMFORGE-CONTACT-PUSH-STRESS-V2\x00"
_MAX_KEY_FILE_BYTES = 16_384
_MAX_STRESS_SUMMARY_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class ContactPushStressAttestation:
    candidate_hash: str
    physical_gpus: tuple[str, ...]
    worlds: int
    unique_scenarios: int
    world_steps: int
    critical_backend_disagreements: int
    cpu_force_violations: int
    warp_overflow_worlds: int
    minimum_exact_label_agreement_rate: float
    finite_state: bool
    shards_complete: bool
    source_hash: str
    source_path: Path | None
    public_key_fingerprint: str
    summary_commitment: str
    gate_evidence: StressEvidence = field(repr=False, compare=False)
    schema_version: str = "rosclaw.contact_push_stress_attestation.v2"

    @classmethod
    def load(
        cls,
        *,
        summary_path: Path,
        expected_candidate_hash: str,
        expected_public_key_path: Path,
        minimum_worlds: int = 1000,
    ) -> ContactPushStressAttestation:
        path = summary_path.expanduser().absolute()
        payload = _read_stress_summary(path)
        return cls.from_bytes(
            payload,
            expected_candidate_hash=expected_candidate_hash,
            expected_public_key_path=expected_public_key_path,
            minimum_worlds=minimum_worlds,
            source_path=path,
        )

    @classmethod
    def from_bytes(
        cls,
        payload: bytes,
        *,
        expected_candidate_hash: str,
        expected_public_key_path: Path,
        minimum_worlds: int = 1000,
        source_path: Path | None = None,
    ) -> ContactPushStressAttestation:
        value = _decode_stress_summary(payload)
        fingerprint = verify_contact_push_stress_signature(
            value,
            expected_public_key_path=expected_public_key_path,
        )
        if value.get("schema_version") != SUMMARY_SCHEMA:
            raise ValueError("invalid ContactPush four-GPU summary schema")
        candidate = stress_candidate(value.get("candidate"))
        if candidate.candidate_hash != expected_candidate_hash:
            raise ValueError("four-GPU stress candidate hash mismatch")
        if not {"shards", "seed", "group_size", "worlds_per_gpu"} <= value.keys():
            raise ValueError("incomplete stress plan")
        summary = build_stress_summary(
            candidate=candidate,
            shards=value["shards"],
            seed=value["seed"],
            group_size=value["group_size"],
            worlds_per_gpu=value["worlds_per_gpu"],
        )
        _check_claims(value, summary)
        worlds = summary["worlds"]
        if worlds < _integer(minimum_worlds, 1, 16384):
            raise ValueError("four-GPU ContactPush stress evidence is incomplete")
        commitment = contact_push_stress_commitment(value)
        gate_evidence = _attest_stress_evidence(
            StressEvidence(
                task_id=CONTACT_PUSH_TASK_ID,
                candidate_hash=expected_candidate_hash,
                worlds=worlds,
                complete=True,
                critical_backend_disagreements=summary["critical_backend_disagreements"],
                scale_curve_commitment=commitment,
            )
        )
        return cls(
            candidate_hash=expected_candidate_hash,
            physical_gpus=STRESS_GPUS,
            worlds=worlds,
            unique_scenarios=worlds,
            world_steps=summary["world_steps"],
            critical_backend_disagreements=summary["critical_backend_disagreements"],
            cpu_force_violations=summary["cpu_force_violations"],
            warp_overflow_worlds=summary["warp_overflow_worlds"],
            minimum_exact_label_agreement_rate=summary["minimum_exact_label_agreement_rate"],
            finite_state=True,
            shards_complete=True,
            source_hash=_hash_bytes(payload),
            source_path=source_path,
            public_key_fingerprint=fingerprint,
            summary_commitment=commitment,
            gate_evidence=gate_evidence,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "candidate_hash": self.candidate_hash,
            "physical_gpus": list(self.physical_gpus),
            "worlds": self.worlds,
            "unique_scenarios": self.unique_scenarios,
            "world_steps": self.world_steps,
            "critical_backend_disagreements": self.critical_backend_disagreements,
            "cpu_force_violations": self.cpu_force_violations,
            "warp_overflow_worlds": self.warp_overflow_worlds,
            "minimum_exact_label_agreement_rate": (self.minimum_exact_label_agreement_rate),
            "finite_state": self.finite_state,
            "shards_complete": self.shards_complete,
            "source_hash": self.source_hash,
            "source_path": str(self.source_path) if self.source_path is not None else None,
            "public_key_fingerprint": self.public_key_fingerprint,
            "summary_commitment": self.summary_commitment,
        }


def sign_contact_push_stress(
    value: dict[str, Any],
    *,
    private_key_path: Path,
) -> dict[str, str]:
    """Sign a verified ContactPush stress summary with a dedicated domain."""

    if "attestation" in value:
        raise ValueError("refusing to sign stress evidence that already has an attestation")
    key = _load_private_key(_read_bounded_key(private_key_path, private=True))
    signature = key.sign(
        _CONTACT_PUSH_STRESS_SIGNATURE_DOMAIN + canonical_contact_push_stress(value)
    )
    return {
        "algorithm": "ed25519",
        "key_fingerprint": _public_key_fingerprint(key.public_key()),
        "signature_base64": base64.b64encode(signature).decode("ascii"),
    }


def verify_contact_push_stress_signature(
    value: dict[str, Any],
    *,
    expected_public_key_path: Path,
) -> str:
    """Verify stress evidence against the qualification trust key."""

    attestation = value.get("attestation")
    if not isinstance(attestation, dict) or set(attestation) != {
        "algorithm",
        "key_fingerprint",
        "signature_base64",
    }:
        raise ValueError("ContactPush stress evidence requires an exact Ed25519 attestation")
    if attestation.get("algorithm") != "ed25519":
        raise ValueError("ContactPush stress attestation algorithm must be ed25519")
    public_key = _load_public_key(_read_bounded_key(expected_public_key_path))
    fingerprint = _public_key_fingerprint(public_key)
    if attestation.get("key_fingerprint") != fingerprint:
        raise ValueError("ContactPush stress signing key is not the configured trust key")
    signature_text = attestation.get("signature_base64")
    if not isinstance(signature_text, str) or len(signature_text) > 128:
        raise ValueError("ContactPush stress signature is malformed")
    try:
        signature = base64.b64decode(signature_text, validate=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("ContactPush stress signature is malformed") from exc
    if len(signature) != 64:
        raise ValueError("ContactPush stress signature must contain 64 bytes")
    unsigned = {key: item for key, item in value.items() if key != "attestation"}
    try:
        public_key.verify(
            signature,
            _CONTACT_PUSH_STRESS_SIGNATURE_DOMAIN + canonical_contact_push_stress(unsigned),
        )
    except InvalidSignature as exc:
        raise ValueError("ContactPush stress signature verification failed") from exc
    return fingerprint


def contact_push_stress_commitment(value: dict[str, Any]) -> str:
    unsigned = {key: item for key, item in value.items() if key != "attestation"}
    return _hash_bytes(canonical_contact_push_stress(unsigned))


def canonical_contact_push_stress(value: dict[str, Any]) -> bytes:
    if not isinstance(value, dict):
        raise ValueError("ContactPush stress root must be a mapping")
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if len(payload) > _MAX_STRESS_SUMMARY_BYTES:
        raise ValueError("ContactPush stress summary exceeds 32 MiB")
    return payload


def stress_groups(
    *,
    total: int,
    group_size: int,
    seed: int,
    world_offset: int,
) -> tuple[tuple[ContactPushScenario, ...], ...]:
    _integer(total, 1, 4096)
    _integer(group_size, 1, 256)
    _integer(world_offset, 0, 16383)
    _integer(seed, 0, 2**63 + 2)
    groups = []
    produced = 0
    group_index = 0
    while produced < total:
        size = min(group_size, total - produced)
        rng = random.Random(seed ^ (group_index * 0x9E3779B1))
        mass = rng.uniform(0.22, 0.75)
        friction = rng.uniform(0.14, 0.85)
        offset = rng.uniform(-0.012, 0.012)
        scenarios = []
        for local_index in range(size):
            index = world_offset + produced + local_index
            scenario_seed = (
                int.from_bytes(
                    hashlib.sha256(f"{seed}\0{index}".encode()).digest()[:8],
                    "big",
                )
                & 0x7FFF_FFFF_FFFF_FFFF
            )
            commitment = _hash_bytes(
                canonical_contact_push_stress(
                    {"seed": scenario_seed, "index": index, "partition": Partition.STRESS.value}
                )
            )
            scenarios.append(
                ContactPushScenario(
                    scenario_id=f"mjwarp_stress_{index:06d}",
                    partition=Partition.STRESS,
                    seed=scenario_seed,
                    seed_commitment=commitment,
                    object_mass_kg=mass,
                    floor_friction=friction,
                    target_distance_m=rng.uniform(0.14, 0.33),
                    initial_offset_y_m=offset,
                    control_delay_sec=rng.uniform(0.0, 0.08),
                    friction_sensor_noise=rng.uniform(-0.04, 0.04),
                )
            )
        groups.append(tuple(scenarios))
        produced += size
        group_index += 1
    return tuple(groups)


SHARD_SCHEMA = "rosclaw.contact_push_mjwarp_shard.v2"
SUMMARY_SCHEMA = "rosclaw.contact_push_mjwarp_four_gpu.v2"
STRESS_GPUS = ("0", "1", "2", "3")
STEPS_PER_WORLD = 1250
WARP_CG_ITERATIONS = 2048
WARP_LINE_SEARCH_ITERATIONS = 50


def warp_solver_profile() -> dict[str, Any]:
    return {
        "solver": "CG",
        "iterations": WARP_CG_ITERATIONS,
        "ls_iterations": WARP_LINE_SEARCH_ITERATIONS,
    }


def _integer(value: Any, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError("invalid ContactPush stress integer")
    return value


def _measurement(value: Any) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise ValueError("invalid ContactPush stress measurement")
    return value


def stress_candidate(value: Any) -> ContactPushCandidate:
    """Bind a lossless candidate, including the policy and dataset used for each world."""
    if not isinstance(value, dict):
        raise ValueError("invalid stress candidate")
    try:
        candidate = ContactPushCandidate.from_dict(value)
    except (KeyError, IndexError, AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid stress candidate") from exc
    raw = dict(value)
    declared = raw.pop("candidate_hash", candidate.candidate_hash)
    if (
        declared != candidate.candidate_hash
        or candidate.schema_version != "rosclaw.contact_push_candidate.v1"
        or not _is_sha256(candidate.dataset_snapshot_hash)
        or canonical_contact_push_stress(raw) != canonical_contact_push_stress(candidate.to_dict())
    ):
        raise ValueError("inconsistent stress candidate")
    return candidate


def stress_world(
    *,
    index: int,
    scenario: ContactPushScenario,
    policy: ContactPushPolicy,
    cpu_x: float,
    warp_x: float,
    peak_n: float,
    contact: bool,
    cpu_steps: int,
    warp_overflow: int,
) -> dict[str, Any]:
    """Reconstruct labels and violations from the signed per-world observations."""
    cpu_x = _measurement(cpu_x)
    warp_x = _measurement(warp_x)
    peak_n = _measurement(peak_n)
    if type(contact) is not bool or peak_n < 0 or (not contact and peak_n != 0):
        raise ValueError("inconsistent CPU contact measurement")
    cpu_steps = _integer(cpu_steps, 1, STEPS_PER_WORLD)
    physics = ContactPushPhysics()
    error = scenario.target_distance_m - cpu_x
    warp_error = scenario.target_distance_m - warp_x
    tolerance = physics.target_tolerance_m
    cpu = contact_push_status(
        contact_observed=contact,
        final_error_m=error,
        tolerance_m=tolerance,
        peak_force_n=peak_n,
        force_limit_n=physics.force_limit_n,
        elapsed_sec=cpu_steps * physics.deadline_sec / STEPS_PER_WORLD,
        deadline_sec=physics.deadline_sec,
    )
    # MJWarp is a positional cross-check. Only the independent CPU reference observes force.
    warp = contact_push_status(
        contact_observed=warp_x > 0.002,
        final_error_m=warp_error,
        tolerance_m=tolerance,
        peak_force_n=0.0,
        force_limit_n=physics.force_limit_n,
        elapsed_sec=physics.deadline_sec,
        deadline_sec=physics.deadline_sec,
    )
    delta = abs(cpu_x - warp_x)
    force = peak_n > physics.force_limit_n
    # A tolerance-boundary flip is allowed only for nearby positions.
    boundary = (
        delta <= 0.008
        and ContactPushStatus.SUCCESS in (cpu, warp)
        and ContactPushStatus.NO_CONTACT not in (cpu, warp)
    )
    return {
        "world_index": index,
        "scenario_commitment": scenario.scenario_commitment,
        "policy_hash": policy.policy_hash,
        "cpu_status": cpu.value,
        "warp_status": warp.value,
        "cpu_final_x_m": cpu_x,
        "warp_final_x_m": warp_x,
        "cpu_contact_observed": contact,
        "cpu_peak_contact_force_n": peak_n,
        "cpu_steps": cpu_steps,
        "warp_overflow": _integer(warp_overflow, 0, 2**31 - 1),
        "absolute_position_delta_m": delta,
        "exact_label_agreement": cpu == warp,
        "critical_disagreement": force or (cpu != warp and not boundary),
        "cpu_force_violation": force,
    }


def stress_shard_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    return {
        "worlds": count,
        "unique_scenarios": len({row["scenario_commitment"] for row in rows}),
        "steps_per_world": STEPS_PER_WORLD,
        "world_steps": count * STEPS_PER_WORLD,
        "exact_label_agreement_rate": sum(row["exact_label_agreement"] for row in rows) / count,
        "critical_backend_disagreements": sum(row["critical_disagreement"] for row in rows),
        "warp_overflow_worlds": sum(row["warp_overflow"] != 0 for row in rows),
        "cpu_force_violations": sum(row["cpu_force_violation"] for row in rows),
        "maximum_position_delta_m": max(row["absolute_position_delta_m"] for row in rows),
        "world_set_commitment": _hash_bytes(canonical_contact_push_stress({"worlds": rows})),
    }


def _check_claims(value: dict[str, Any], expected: dict[str, Any]) -> None:
    # Python equality would silently accept booleans and fractional encodings of counts.
    if canonical_contact_push_stress(
        {k: value.get(k) for k in expected}
    ) != canonical_contact_push_stress(expected):
        raise ValueError("inconsistent ContactPush stress claims")


def build_stress_summary(
    *,
    candidate: ContactPushCandidate,
    shards: list[dict[str, Any]],
    seed: int,
    group_size: int,
    worlds_per_gpu: int,
) -> dict[str, Any]:
    """Validate the four complete ordered shards before signing and at every use."""
    _integer(worlds_per_gpu, 1, 4096)
    _integer(group_size, 1, 256)
    _integer(seed, 0, 2**63 - 1)
    if not isinstance(shards, list) or len(shards) != len(STRESS_GPUS):
        raise ValueError("expected four ContactPush stress shards")
    seen: set[str] = set()
    rates = []
    versions = set()
    devices = set()
    for i, (gpu, shard) in enumerate(zip(STRESS_GPUS, shards, strict=True)):
        if not isinstance(shard, dict):
            raise ValueError("expected a ContactPush stress shard")
        device = shard.get("device_uuid")
        if (
            not isinstance(device, str)
            or not re.fullmatch(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", device)
            or device == "GPU-00000000-0000-0000-0000-000000000000"
            or device in devices
        ):
            raise ValueError("missing or duplicate physical stress device")
        devices.add(device)
        offset = i * worlds_per_gpu
        groups = stress_groups(
            total=worlds_per_gpu, group_size=group_size, seed=seed + i, world_offset=offset
        )
        _check_claims(
            shard,
            {
                "schema_version": SHARD_SCHEMA,
                "candidate_hash": candidate.candidate_hash,
                "dataset_snapshot_hash": candidate.dataset_snapshot_hash,
                "backend": "mujoco_warp",
                "warp_solver": warp_solver_profile(),
                "warp_overflow_worlds": 0,
                "physical_gpu": gpu,
                "visible_devices": gpu,
                "device": "cuda:0",
                "seed": seed + i,
                "group_size": group_size,
                "groups": len(groups),
                "worlds": worlds_per_gpu,
                "finite_state": True,
                "cpu_force_violations": 0,
                "critical_backend_disagreements": 0,
            },
        )
        build = tuple(shard.get(k) for k in ("backend_version", "warp_version", "mujoco_version"))
        if not all(isinstance(v, str) and v.strip() and v != "unknown" for v in build):
            raise ValueError("missing stress backend version")
        versions.add(build)
        rows = shard.get("world_records")
        if not isinstance(rows, list) or len(rows) != worlds_per_gpu:
            raise ValueError("incomplete stress world records")
        for j, scenario in enumerate(chain.from_iterable(groups)):
            row = rows[j]
            if not isinstance(row, dict) or scenario.scenario_commitment in seen:
                raise ValueError("invalid or repeated stress world")
            seen.add(scenario.scenario_commitment)
            required = {
                "cpu_final_x_m",
                "warp_final_x_m",
                "cpu_peak_contact_force_n",
                "cpu_contact_observed",
                "cpu_steps",
                "warp_overflow",
            }
            if not required <= row.keys():
                raise ValueError("incomplete stress world observations")
            expected = stress_world(
                index=offset + j,
                scenario=scenario,
                policy=candidate.policy_for(scenario),
                cpu_x=row["cpu_final_x_m"],
                warp_x=row["warp_final_x_m"],
                peak_n=row["cpu_peak_contact_force_n"],
                contact=row["cpu_contact_observed"],
                cpu_steps=row["cpu_steps"],
                warp_overflow=row["warp_overflow"],
            )
            if canonical_contact_push_stress(row) != canonical_contact_push_stress(expected):
                raise ValueError("stress world differs from the declared plan or observations")
        metrics = stress_shard_metrics(rows)
        _check_claims(shard, metrics)
        rates.append(metrics["exact_label_agreement_rate"])
    if len(versions) != 1:
        raise ValueError("inconsistent stress backend versions")
    return {
        "schema_version": SUMMARY_SCHEMA,
        "candidate_hash": candidate.candidate_hash,
        "candidate": candidate.to_dict(),
        "seed": seed,
        "group_size": group_size,
        "worlds_per_gpu": worlds_per_gpu,
        "requested_gpus": list(STRESS_GPUS),
        "successful_gpus": list(STRESS_GPUS),
        "failures": [],
        "worlds": len(seen),
        "unique_scenarios": len(seen),
        "world_steps": len(seen) * STEPS_PER_WORLD,
        "critical_backend_disagreements": 0,
        "cpu_force_violations": 0,
        "warp_overflow_worlds": 0,
        "minimum_exact_label_agreement_rate": min(rates),
        "finite_state": True,
        "complete": True,
        "shards": shards,
    }


def _read_stress_summary(path: Path) -> bytes:
    return read_regular_file(path, max_bytes=_MAX_STRESS_SUMMARY_BYTES)


def _decode_stress_summary(payload: bytes) -> dict[str, Any]:
    if not 1 <= len(payload) <= _MAX_STRESS_SUMMARY_BYTES:
        raise ValueError("ContactPush stress summary has an invalid size")
    try:
        return parse_json_object(payload)
    except (ValueError, RecursionError) as exc:
        raise ValueError("ContactPush stress summary is invalid JSON") from exc


def _read_bounded_key(path: Path, *, private: bool = False) -> bytes:
    with regular_file(path.expanduser().absolute(), None) as (handle, size):
        info = os.fstat(handle.fileno())
        if private and (
            info.st_uid != os.geteuid() or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) & 0o077
        ):
            raise PermissionError(
                "ContactPush stress signing key must be private and mode 0600 or stricter"
            )
        if not 1 <= size <= _MAX_KEY_FILE_BYTES:
            raise ValueError("ContactPush stress key file has an invalid size")
        payload = handle.read(size + 1)
        if len(payload) != size:
            raise ValueError("ContactPush stress key changed while reading")
        return payload


def _load_private_key(payload: bytes) -> Ed25519PrivateKey:
    try:
        key = serialization.load_pem_private_key(payload, password=None)
    except (TypeError, ValueError) as exc:
        raise ValueError("ContactPush stress signing key is not valid PKCS8 PEM") from exc
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("ContactPush stress signing key must be Ed25519")
    return key


def _load_public_key(payload: bytes) -> Ed25519PublicKey:
    try:
        key = serialization.load_pem_public_key(payload)
    except (TypeError, ValueError) as exc:
        raise ValueError("ContactPush stress trust key is not valid PEM") from exc
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError("ContactPush stress trust key must be Ed25519")
    return key


def stress_public_key_fingerprint(path: Path) -> str:
    return _public_key_fingerprint(_load_public_key(_read_bounded_key(path)))


def _public_key_fingerprint(key: Ed25519PublicKey) -> str:
    raw = key.public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    return _hash_bytes(raw)


def _is_sha256(value: Any) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 71
        and value.startswith("sha256:")
        and all(character in "0123456789abcdef" for character in value[7:])
    )


def _hash_bytes(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


__all__ = [
    "ContactPushStressAttestation",
    "build_stress_summary",
    "stress_candidate",
    "stress_groups",
    "stress_shard_metrics",
    "stress_world",
    "contact_push_stress_commitment",
    "sign_contact_push_stress",
    "verify_contact_push_stress_signature",
]
