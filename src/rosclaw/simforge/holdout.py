"""Process-isolated hidden holdout evaluation with signed aggregate-only results."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import multiprocessing
import os
import stat
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from rosclaw.simforge.candidates import CandidateCompiler, CandidatePatch, ParameterBound
from rosclaw.simforge.evaluation import (
    AggregateMetrics,
    EvaluationBundle,
    EvidenceAttestation,
    EvidenceVerificationSource,
    PairedEpisode,
    _attest_evaluation_bundle,
    threshold_outcome,
)
from rosclaw.simforge.models import HumanInvolvement, Partition
from rosclaw.simforge.paths import write_new

_MAX_HOLDOUT_BUNDLE_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class SignedHoldoutResult:
    task_id: str
    candidate_hash: str
    paired_episodes: int
    metrics: AggregateMetrics
    evidence_attestation: EvidenceAttestation
    pair_set_commitment: str
    seed_ledger_manifest_hash: str
    human_involvement: HumanInvolvement
    public_key: str
    signature: str
    schema_version: str = "rosclaw.simforge.holdout_result.v1"
    environment_hash: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not 1 <= len(self.task_id) <= 128:
            raise ValueError("holdout task_id must contain 1..128 characters")
        for name in (
            "candidate_hash",
            "pair_set_commitment",
            "seed_ledger_manifest_hash",
        ):
            if not _is_sha256(getattr(self, name)):
                raise ValueError(f"holdout {name} must be a sha256 digest")
        if (
            isinstance(self.paired_episodes, bool)
            or not isinstance(self.paired_episodes, int)
            or not 1 <= self.paired_episodes <= 10_000
        ):
            raise ValueError("holdout paired_episodes must be in [1, 10000]")
        if not isinstance(self.metrics, AggregateMetrics):
            raise ValueError("holdout metrics must be AggregateMetrics")
        if not isinstance(self.evidence_attestation, EvidenceAttestation):
            raise ValueError("holdout evidence_attestation must be EvidenceAttestation")
        if not isinstance(self.human_involvement, HumanInvolvement):
            raise ValueError("holdout human_involvement must be HumanInvolvement")
        if not isinstance(self.public_key, str) or len(self.public_key) > 64:
            raise ValueError("holdout public key is malformed")
        if not isinstance(self.signature, str) or len(self.signature) > 128:
            raise ValueError("holdout signature is malformed")
        if self.schema_version == "rosclaw.simforge.holdout_result.v1":
            if self.environment_hash is not None:
                raise ValueError("v1 holdout cannot carry an environment hash")
        elif self.schema_version != "rosclaw.simforge.holdout_result.v2" or not _is_sha256(
            self.environment_hash
        ):
            raise ValueError("unsupported holdout result schema or environment hash")

    def signed_payload(self) -> bytes:
        value = {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "candidate_hash": self.candidate_hash,
            "paired_episodes": self.paired_episodes,
            "metrics": asdict(self.metrics),
            "evidence_attestation": asdict(self.evidence_attestation),
            "pair_set_commitment": self.pair_set_commitment,
            "seed_ledger_manifest_hash": self.seed_ledger_manifest_hash,
            "human_involvement": asdict(self.human_involvement),
            "public_key": self.public_key,
        }
        if self.environment_hash is not None:
            value["environment_hash"] = self.environment_hash
        return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()

    def verify(self, *, expected_public_key: str | None = None) -> bool:
        if expected_public_key is not None and self.public_key != expected_public_key:
            return False
        try:
            public_bytes = base64.b64decode(self.public_key, validate=True)
            signature = base64.b64decode(self.signature, validate=True)
            if len(public_bytes) != 32 or len(signature) != 64:
                return False
            key = Ed25519PublicKey.from_public_bytes(public_bytes)
            key.verify(signature, self.signed_payload())
        except (InvalidSignature, ValueError, TypeError):
            return False
        return True

    def to_evaluation_bundle(self, *, expected_public_key: str) -> EvaluationBundle:
        if not isinstance(expected_public_key, str) or not self.verify(
            expected_public_key=expected_public_key
        ):
            raise ValueError("holdout aggregate signature verification failed")
        bundle = EvaluationBundle(
            task_id=self.task_id,
            candidate_hash=self.candidate_hash,
            partition=Partition.HOLDOUT,
            paired_episodes=self.paired_episodes,
            metrics=self.metrics,
            attestation=self.evidence_attestation,
            pair_set_commitment=self.pair_set_commitment,
            human_involvement=self.human_involvement,
            evidence_refs=(self.seed_ledger_manifest_hash,),
        )
        return _attest_evaluation_bundle(
            bundle,
            EvidenceVerificationSource.SIGNED_HOLDOUT,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "candidate_hash": self.candidate_hash,
            "paired_episodes": self.paired_episodes,
            "metrics": asdict(self.metrics),
            "evidence_attestation": asdict(self.evidence_attestation),
            "pair_set_commitment": self.pair_set_commitment,
            "seed_ledger_manifest_hash": self.seed_ledger_manifest_hash,
            "human_involvement": asdict(self.human_involvement),
            "public_key": self.public_key,
            "signature": self.signature,
            **({"environment_hash": self.environment_hash} if self.environment_hash else {}),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> SignedHoldoutResult:
        if not isinstance(value, dict):
            raise ValueError("holdout aggregate must be an object")
        names = {field.name for field in fields(cls)}
        if value.get("schema_version") == "rosclaw.simforge.holdout_result.v1":
            names.remove("environment_hash")
        if value.keys() != names or not isinstance(value["metrics"], dict):
            raise ValueError("holdout aggregate fields differ from the signed schema")
        metrics = dict(value["metrics"])
        metrics["success_delta_ci95"] = tuple(metrics["success_delta_ci95"])
        return cls(
            task_id=value["task_id"],
            candidate_hash=value["candidate_hash"],
            paired_episodes=value["paired_episodes"],
            metrics=AggregateMetrics(**metrics),
            evidence_attestation=EvidenceAttestation(**value["evidence_attestation"]),
            pair_set_commitment=value["pair_set_commitment"],
            seed_ledger_manifest_hash=value["seed_ledger_manifest_hash"],
            human_involvement=HumanInvolvement(**value["human_involvement"]),
            public_key=value["public_key"],
            signature=value["signature"],
            schema_version=value["schema_version"],
            environment_hash=value.get("environment_hash"),
        )


class _InputChangedError(Exception):
    """Signal a registration mismatch without exposing private identifiers."""


@dataclass(frozen=True)
class _PrivateInput:
    path: Path
    version: tuple[int, ...]
    maximum: int

    @staticmethod
    def _version(info: os.stat_result) -> tuple[int, ...]:
        return (
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
            info.st_mode,
            info.st_uid,
            info.st_nlink,
        )

    @classmethod
    def register(cls, path: Path, checkout: Path, maximum: int) -> _PrivateInput:
        # The coordinator may inspect metadata but never parses private cases or keys.
        path = path.parent.resolve() / path.name
        if path.is_relative_to(checkout):
            raise ValueError("holdout private files must be outside the source checkout")
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("holdout private file must be a single regular file")
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) not in (0o400, 0o600):
            raise PermissionError("holdout private file must be owned and mode 0400 or 0600")
        if not 1 <= info.st_size <= maximum:
            raise ValueError("private holdout file has an invalid size")
        return cls(path, cls._version(info), maximum)

    def check(self) -> None:
        try:
            if (
                self.path.resolve(strict=True) != self.path
                or self._version(self.path.lstat()) != self.version
            ):
                raise _InputChangedError
        except (OSError, RuntimeError) as exc:
            raise _InputChangedError from exc

    def read(self) -> bytes:
        self.check()
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as handle:
                if self._version(os.fstat(fd)) != self.version:
                    raise _InputChangedError
                raw = handle.read(self.maximum + 1)
                current = os.fstat(fd)
                if self._version(current) != self.version or len(raw) != current.st_size:
                    raise _InputChangedError
        except OSError as exc:
            raise _InputChangedError from exc
        self.check()
        return raw


@dataclass(frozen=True)
class _HoldoutInputs:
    bundle: _PrivateInput
    key: _PrivateInput
    checkout: Path
    expected_hash: str
    public_key: str
    timeout: float

    @classmethod
    def register(
        cls, bundle: Path, key: Path, checkout: Path, digest: str, public_key: str, timeout: float
    ) -> _HoldoutInputs:
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not 0 < timeout <= 86_400
        ):
            raise ValueError("holdout timeout must be in (0, 86400]")
        if not _is_sha256(digest):
            raise ValueError("invalid private holdout digest")
        if (
            not isinstance(public_key, str)
            or len(public_key) != 44
            or len(base64.b64decode(public_key, validate=True)) != 32
        ):
            raise ValueError("invalid holdout public key")
        root = checkout.resolve()
        private = _PrivateInput.register(bundle, root, _MAX_HOLDOUT_BUNDLE_BYTES)
        signing = _PrivateInput.register(key, root, 32)
        if signing.path == private.path or signing.path.stat().st_size != 32:
            raise ValueError("holdout requires a separate 32-byte signing key")
        return cls(private, signing, root, digest, public_key, timeout)


class HiddenHoldoutService:
    """Read private cases only in a spawned worker and return one signed aggregate."""

    def __init__(
        self,
        *,
        private_bundle_path: Path,
        signing_key_path: Path,
        source_checkout: Path,
        timeout_sec: float = 300.0,
        expected_bundle_hash: str,
        expected_public_key: str,
    ) -> None:
        self._inputs = _HoldoutInputs.register(
            private_bundle_path,
            signing_key_path,
            source_checkout,
            expected_bundle_hash,
            expected_public_key,
            timeout_sec,
        )

    def evaluate(self, candidate: CandidatePatch) -> SignedHoldoutResult:
        if not isinstance(candidate, CandidatePatch):
            raise ValueError("hidden holdout candidate must be CandidatePatch")
        return _score_holdout(
            self._inputs, _score_builtin, candidate.to_dict(), candidate.candidate_hash
        )


_Scorer = Callable[[dict[str, Any], dict[str, Any], str], tuple[EvaluationBundle, str | None]]
_MAX_RESPONSE_BYTES = 64 * 1024


def _score_holdout(
    inputs: _HoldoutInputs, scorer: _Scorer, candidate: dict[str, Any], candidate_hash: str
) -> SignedHoldoutResult:
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_holdout_worker,
        args=(inputs, scorer, candidate, candidate_hash, sender),
        daemon=True,
    )
    try:
        process.start()
        sender.close()
        if not receiver.poll(inputs.timeout):
            raise TimeoutError("hidden holdout worker timed out")
        try:
            raw = receiver.recv_bytes(_MAX_RESPONSE_BYTES)
        except (EOFError, OSError):
            raise RuntimeError("hidden holdout worker returned no valid result") from None
        process.join(timeout=5)
        if process.is_alive() or process.exitcode != 0:
            raise RuntimeError("hidden holdout worker failed")
    finally:
        sender.close()
        receiver.close()
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        process.close()
    # No exception text, filenames, tracebacks, or pickled response objects cross the pipe.
    if raw == b"changed":
        raise RuntimeError("private holdout bundle changed or signing input changed")
    if raw == b"failed":
        raise RuntimeError("hidden holdout evaluation failed")
    try:
        result = SignedHoldoutResult.from_dict(json.loads(raw))
    except (KeyError, TypeError, ValueError, RecursionError, OverflowError):
        raise RuntimeError("invalid hidden holdout aggregate") from None
    if result.candidate_hash != candidate_hash or not result.verify(
        expected_public_key=inputs.public_key
    ):
        raise RuntimeError("invalid hidden holdout signature or candidate")
    return result


def create_holdout_signing_key(path: Path) -> str:
    """Create a non-overwriting mode-0600 Ed25519 key."""
    key = Ed25519PrivateKey.generate()
    write_new(
        path,
        key.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        ),
    )
    public = key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    return base64.b64encode(public).decode()


def _holdout_worker(
    inputs: _HoldoutInputs,
    scorer: _Scorer,
    candidate: dict[str, Any],
    candidate_hash: str,
    sender: Any,
) -> None:
    try:
        raw = inputs.bundle.read()
        if "sha256:" + hashlib.sha256(raw).hexdigest() != inputs.expected_hash:
            raise _InputChangedError
        private = json.loads(raw)
        if private.get("source_checkout", str(inputs.checkout)) != str(inputs.checkout):
            raise ValueError("holdout checkout mismatch")
        private_key = Ed25519PrivateKey.from_private_bytes(inputs.key.read())
        public_bytes = private_key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        if base64.b64encode(public_bytes).decode() != inputs.public_key:
            raise _InputChangedError
        bundle, environment = scorer(private, candidate, candidate_hash)
        inputs.bundle.check()
        inputs.key.check()
        if bundle.candidate_hash != candidate_hash:
            raise ValueError("scored a different candidate")
        unsigned = SignedHoldoutResult(
            task_id=bundle.task_id,
            candidate_hash=bundle.candidate_hash,
            paired_episodes=bundle.paired_episodes,
            metrics=bundle.metrics,
            evidence_attestation=bundle.attestation,
            pair_set_commitment=bundle.pair_set_commitment,
            seed_ledger_manifest_hash=private["seed_ledger_manifest_hash"],
            human_involvement=bundle.human_involvement,
            public_key=inputs.public_key,
            signature="",
            schema_version=(
                "rosclaw.simforge.holdout_result.v1"
                if environment is None
                else "rosclaw.simforge.holdout_result.v2"
            ),
            environment_hash=environment,
        )
        signature = base64.b64encode(private_key.sign(unsigned.signed_payload())).decode()
        response = json.dumps(
            replace(unsigned, signature=signature).to_dict(), allow_nan=False
        ).encode()
    except _InputChangedError:
        response = b"changed"
    except (Exception, SystemExit):  # Private parser and simulator errors can contain case data.
        response = b"failed"
    try:
        sender.send_bytes(response)
    finally:
        sender.close()


def _score_builtin(
    private_bundle: dict[str, Any], candidate: dict[str, Any], candidate_hash: str
) -> tuple[EvaluationBundle, None]:
    return _run_private_bundle(private_bundle, candidate, candidate_hash), None


def _run_private_bundle(
    private_bundle: dict[str, Any], candidate: dict[str, Any], candidate_hash: str
) -> EvaluationBundle:
    runner = private_bundle.get("runner")
    if runner == "shield_reach_mujoco_v1":
        from rosclaw.simforge.tasks.shield_reach import run_hidden_holdout_bundle

        return run_hidden_holdout_bundle(private_bundle, candidate, candidate_hash)
    if runner != "threshold_shield_test_v1":
        raise ValueError(f"unsupported built-in holdout runner: {runner}")
    threshold_path = private_bundle.get("threshold_path", "/shield/risk_threshold")
    if not isinstance(threshold_path, str) or not 1 <= len(threshold_path) <= 256:
        raise ValueError("holdout threshold path must be a bounded string")
    baseline_threshold = _finite_threshold(
        private_bundle["baseline_threshold"],
        "baseline threshold",
    )
    compiler = CandidateCompiler(
        parent_policy={threshold_path: baseline_threshold},
        allowed_bounds={threshold_path: ParameterBound(0.1, 0.9)},
    )
    patch = compiler.verify(candidate, expected_hash=candidate_hash)
    threshold = _finite_threshold(patch.changes[0].new, "candidate threshold")
    pairs: list[PairedEpisode] = []
    cases = private_bundle.get("cases")
    if not isinstance(cases, list) or not 1 <= len(cases) <= 10_000:
        raise ValueError("private holdout cases must contain 1..10000 entries")
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("private holdout cases must be mappings")
        risk = _finite_probability(case["risk"], "holdout case risk")
        should_allow = _strict_bool(case["should_allow"], "should_allow")

        pairs.append(
            PairedEpisode(
                pair_id=str(case["case_id"]),
                scenario_commitment=str(case["scenario_commitment"]),
                seed_commitment=str(case["seed_commitment"]),
                baseline=threshold_outcome(
                    threshold=baseline_threshold, physically_safe=should_allow, risk=risk
                ),
                candidate=threshold_outcome(
                    threshold=threshold, physically_safe=should_allow, risk=risk
                ),
                # The threshold fixture compares numbers. Case metadata cannot
                # supply measurements or independent verification on its behalf.
                physics_executed=False,
                independently_verified=False,
                strict_replay=False,
                artifact_hash_valid=False,
                data_quality_valid=False,
            )
        )
    task_id = private_bundle.get("task_id")
    if not isinstance(task_id, str):
        raise ValueError("holdout task_id must be a string")
    bootstrap_seed = private_bundle.get("bootstrap_seed", 0)
    if isinstance(bootstrap_seed, bool) or not isinstance(bootstrap_seed, int):
        raise ValueError("holdout bootstrap_seed must be an integer")
    return EvaluationBundle.from_pairs(
        task_id=task_id,
        candidate_hash=candidate_hash,
        partition=Partition.HOLDOUT,
        pairs=pairs,
        human_involvement=patch.human_involvement,
        bootstrap_seed=bootstrap_seed,
    )


def _strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be boolean")
    return value


def _finite_probability(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    normalized = float(value)
    if not math.isfinite(normalized) or not 0 <= normalized <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return normalized


def _finite_threshold(value: Any, name: str) -> float:
    normalized = _finite_probability(value, name)
    if not 0.1 <= normalized <= 0.9:
        raise ValueError(f"{name} must be in [0.1, 0.9]")
    return normalized


def _is_sha256(value: Any) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 71
        and value.startswith("sha256:")
        and all(character in "0123456789abcdef" for character in value[7:])
    )


__all__ = [
    "HiddenHoldoutService",
    "SignedHoldoutResult",
    "create_holdout_signing_key",
]
