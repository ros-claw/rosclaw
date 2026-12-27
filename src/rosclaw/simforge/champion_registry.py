"""Body-scoped simulation Champion activation, Canary, and rollback."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from filelock import FileLock

from rosclaw.continual.services.persistence import atomic_write_json, fsync_directory
from rosclaw.simforge.contact_push_learning import ContactPushCandidate
from rosclaw.simforge.contact_push_stress import (
    ContactPushStressAttestation,
    stress_public_key_fingerprint,
)
from rosclaw.simforge.holdout import SignedHoldoutResult
from rosclaw.simforge.phase3_gate import ContactPushPromotionRecord, Phase3Decision
from rosclaw.simforge.release_approval import (
    SimulationReleaseEvidence,
    SimulationReleaseRequest,
    release_trust,
)
from rosclaw.simforge.tasks.contact_push_v3 import (
    CONTACT_PUSH_BODY_HASH,
    CONTACT_PUSH_TASK_ID,
    ContactPushPhysics,
    ContactPushScenario,
    ContactPushStatus,
    contact_push_environment_hash,
)

_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


@dataclass(frozen=True)
class ChampionActivationReceipt:
    skill_id: str
    old_candidate_hash: str | None
    new_candidate_hash: str
    version: int
    body_snapshot_hash: str
    evaluation_hash: str
    dataset_snapshot_hash: str
    runtime_generation: int
    scope: str
    activated_at_unix: float
    previous_receipt_hash: str | None
    schema_version: str = "rosclaw.champion_activation_receipt.v1"
    release_approval: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        if value["release_approval"] is None:
            del value["release_approval"]
        value["receipt_hash"] = _hash_json(value)
        return value

    @property
    def receipt_hash(self) -> str:
        return str(self.to_dict()["receipt_hash"])


@dataclass(frozen=True)
class CanaryReceipt:
    skill_id: str
    candidate_hash: str
    body_snapshot_hash: str
    evaluated_episodes: int
    success_rate: float
    critical_regressions: int
    passed: bool
    frozen: bool
    rollback_receipt_hash: str | None
    evidence_refs: tuple[str, ...]
    schema_version: str = "rosclaw.champion_canary_receipt.v1"

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["evidence_refs"] = list(self.evidence_refs)
        value["receipt_hash"] = _hash_json(value)
        return value

    @property
    def receipt_hash(self) -> str:
        return str(self.to_dict()["receipt_hash"])


@dataclass(frozen=True)
class RollbackReceipt:
    skill_id: str
    from_candidate_hash: str
    to_candidate_hash: str
    body_snapshot_hash: str
    reason: str
    runtime_generation: int
    rolled_back_at_unix: float
    previous_receipt_hash: str | None
    schema_version: str = "rosclaw.champion_rollback_receipt.v1"
    release_approval: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        if value["release_approval"] is None:
            del value["release_approval"]
        value["receipt_hash"] = _hash_json(value)
        return value

    @property
    def receipt_hash(self) -> str:
        return str(self.to_dict()["receipt_hash"])


@dataclass(frozen=True)
class ActiveChampionEpisodeReceipt:
    skill_id: str
    candidate_hash: str
    body_snapshot_hash: str
    runtime_generation: int
    scenario_commitment: str
    policy_hash: str
    status: str
    success: bool
    physics_executed: bool
    strict_replay: bool
    active_slot_receipt_hash: str | None
    schema_version: str = "rosclaw.active_champion_episode_receipt.v1"

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["receipt_hash"] = _hash_json(value)
        return value

    @property
    def receipt_hash(self) -> str:
        return str(self.to_dict()["receipt_hash"])


@dataclass(frozen=True)
class PublishedSimulationRelease:
    candidate_digest: str
    promotion_digest: str
    dataset_snapshot_digest: str
    environment_digest: str
    operation: str
    reviewer_key_fingerprint: str
    receipt_hash: str
    runtime_generation: int


class SimulationChampionRegistry:
    """Persistent active slot; simulation artifacts can never authorize REAL."""

    def __init__(
        self,
        *,
        root: Path,
        source_checkout: Path,
        reviewer_public_key: str | None = None,
        holdout_public_key: str | None = None,
        stress_public_key_path: Path | None = None,
        rehearsal: bool = False,
        create: bool = True,
    ) -> None:
        self.root = root.expanduser().resolve()
        self.source_checkout = source_checkout.resolve()
        if self.root == self.source_checkout or self.source_checkout in self.root.parents:
            raise ValueError("Champion Registry state must be outside the source checkout")
        if self.root == Path(self.root.anchor):
            raise ValueError("Champion Registry cannot use the filesystem root")
        self._reviewer_key = reviewer_public_key
        self._holdout_key = holdout_public_key
        self._stress_key_path = stress_public_key_path
        self._trust: dict[str, str] | None = None
        if rehearsal:
            if any(key is not None for key in (reviewer_public_key, holdout_public_key, stress_public_key_path)):
                raise ValueError("a rehearsal registry does not take release trust keys")
        else:
            if not reviewer_public_key or not holdout_public_key or stress_public_key_path is None:
                raise PermissionError("simulation release requires reviewer, holdout and stress trust keys")
            self._trust = release_trust(reviewer_public_key, holdout_public_key)
            stress_key = stress_public_key_fingerprint(stress_public_key_path)
            if stress_key in {
                self._trust["reviewer_key_fingerprint"], self._trust["holdout_key_fingerprint"]
            }:
                raise PermissionError("release reviewer, holdout and stress require different keys")
            self._trust["stress_key_fingerprint"] = stress_key
        if create:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        elif not (self.root / "registry.json").is_file():
            raise FileNotFoundError("initialize the simulation release registry first")
        if self._trust is not None:
            root_stat = self.root.stat()
            if root_stat.st_uid != os.geteuid() or root_stat.st_mode & 0o022:
                raise PermissionError("simulation release registry must be writable only by its owner")
        self._state_path = self.root / "registry.json"
        self._lock = FileLock(str(self.root / "registry.lock"))
        if not create:
            # Readers can load the atomically published snapshot without creating a lock file.
            self._read_state()
            return
        with self._lock:
            if not self._state_path.exists():
                state = {
                    "schema_version": "rosclaw.simulation_champion_registry.v1",
                    "runtime_generation": 0,
                    "active": {},
                    "history": {},
                    "champions": {},
                    "last_receipt_hash": None,
                }
                if self._trust is not None:
                    state["release"] = {
                        **self._trust,
                        "registry_id": uuid4().hex,
                        "environment_hash": contact_push_environment_hash(),
                    }
                self._write_state(state)
            self._read_state()

    def activation_request(
        self,
        *,
        candidate: ContactPushCandidate,
        promotion: ContactPushPromotionRecord,
        evidence: SimulationReleaseEvidence | None = None,
    ) -> SimulationReleaseRequest:
        state = self._read_state()
        current = state["active"].get(_slot(CONTACT_PUSH_TASK_ID, CONTACT_PUSH_BODY_HASH))
        request = self._release_request(
            state, "activate", current, candidate.candidate_hash, promotion.promotion_hash
        )
        if evidence is not None:
            self._validate_release_evidence(candidate, promotion, evidence, request.environment_hash)
        return request

    def rollback_request(self, *, reason: str) -> SimulationReleaseRequest:
        if not reason:
            raise ValueError("rollback reason is required")
        state = self._read_state()
        current, target = self._rollback_pair(
            state, task_id=CONTACT_PUSH_TASK_ID, body_snapshot_hash=CONTACT_PUSH_BODY_HASH
        )
        record = state["champions"][target]
        return self._release_request(
            state, "rollback", current, target, record["promotion"]["promotion_hash"], reason
        )

    def _release_request(
        self,
        state: dict[str, Any],
        operation: str,
        current: str | None,
        target: str,
        promotion_hash: str,
        reason: str | None = None,
    ) -> SimulationReleaseRequest:
        release = state.get("release")
        if release is None:
            raise PermissionError("release approvals require a release registry")
        environment_hash = contact_push_environment_hash()
        if release["environment_hash"] != environment_hash:
            raise PermissionError("simulation release environment is incompatible")
        return SimulationReleaseRequest(
            registry_id=release["registry_id"],
            operation=operation,
            runtime_generation=state["runtime_generation"],
            task_id=CONTACT_PUSH_TASK_ID,
            body_snapshot_hash=CONTACT_PUSH_BODY_HASH,
            environment_hash=environment_hash,
            current_candidate_hash=current,
            target_candidate_hash=target,
            promotion_hash=promotion_hash,
            reason=reason,
        )

    def _check_release_evidence(
        self,
        *,
        promotion: ContactPushPromotionRecord,
        holdout: SignedHoldoutResult,
        environment_hash: str,
    ) -> None:
        assert self._holdout_key is not None
        if (
            not isinstance(holdout, SignedHoldoutResult)
            or holdout.environment_hash != environment_hash
            or not holdout.verify(expected_public_key=self._holdout_key)
        ):
            raise PermissionError("simulation release requires a pinned compatible holdout")
        evidence = holdout.to_evaluation_bundle(expected_public_key=self._holdout_key)
        promotion.require_complete_release_evidence(evidence)

    def _validate_release_evidence(
        self,
        candidate: ContactPushCandidate,
        promotion: ContactPushPromotionRecord,
        evidence: SimulationReleaseEvidence | None,
        environment_hash: str,
    ) -> None:
        if evidence is None:
            raise PermissionError("simulation release requires complete evidence attachments")
        promotion.require_release_candidate(candidate)
        self._check_release_evidence(
            promotion=promotion, holdout=evidence.holdout, environment_hash=environment_hash
        )
        promotion.require_release_attachments(
            validation=evidence.validation, proof=evidence.proof, stress=evidence.stress
        )
        assert self._stress_key_path is not None and self._trust is not None
        try:
            stress = ContactPushStressAttestation.from_bytes(
                evidence.stress,
                expected_candidate_hash=promotion.candidate_hash,
                expected_public_key_path=self._stress_key_path,
            )
        except (OSError, ValueError, TypeError) as exc:
            raise PermissionError("simulation release requires qualified signed stress evidence") from exc
        if stress.public_key_fingerprint != self._trust["stress_key_fingerprint"]:
            raise PermissionError("simulation release stress key has changed")

    def activate(
        self,
        *,
        candidate: ContactPushCandidate,
        promotion: ContactPushPromotionRecord,
        body_snapshot_hash: str,
        scope: str = "simulation",
        approval: str | None = None,
        evidence: SimulationReleaseEvidence | None = None,
    ) -> ChampionActivationReceipt:
        if scope != "simulation":
            raise PermissionError("SimForge Champion activation is simulation-only")
        if promotion.decision is not Phase3Decision.SIM_CHAMPION or not promotion.passed:
            raise PermissionError("Champion activation requires a passing Phase 3 promotion")
        if promotion.candidate_hash != candidate.candidate_hash:
            raise ValueError("promotion/candidate hash mismatch")
        if promotion.body_snapshot_hash != body_snapshot_hash:
            raise ValueError("promotion/body snapshot mismatch")
        if body_snapshot_hash != CONTACT_PUSH_BODY_HASH:
            raise ValueError("incompatible ContactPush body snapshot")
        if candidate.dataset_snapshot_hash != promotion.dataset_snapshot_hash:
            raise ValueError("candidate/promotion dataset snapshot mismatch")
        with self._lock:
            state = self._read_state()
            slot = _slot(CONTACT_PUSH_TASK_ID, body_snapshot_hash)
            old_hash = state["active"].get(slot)
            release_approval = None
            if self._reviewer_key is not None:
                self._resolve(state, task_id=CONTACT_PUSH_TASK_ID, body_snapshot_hash=body_snapshot_hash)
                request = self._release_request(
                    state, "activate", old_hash, candidate.candidate_hash, promotion.promotion_hash
                )
                release_approval = request.authorize(approval, self._reviewer_key)
                self._validate_release_evidence(candidate, promotion, evidence, request.environment_hash)
            history = list(state["history"].get(slot, []))
            if old_hash == candidate.candidate_hash:
                raise ValueError("candidate is already active in this body slot")
            if old_hash is not None:
                history.append(old_hash)
            version = len(history) + 1
            generation = int(state["runtime_generation"]) + 1
            receipt = ChampionActivationReceipt(
                skill_id=CONTACT_PUSH_TASK_ID,
                old_candidate_hash=old_hash,
                new_candidate_hash=candidate.candidate_hash,
                version=version,
                body_snapshot_hash=body_snapshot_hash,
                evaluation_hash=promotion.promotion_hash,
                dataset_snapshot_hash=promotion.dataset_snapshot_hash,
                runtime_generation=generation,
                scope=scope,
                activated_at_unix=time.time(),
                previous_receipt_hash=state.get("last_receipt_hash"),
                release_approval=release_approval,
            )
            state["runtime_generation"] = generation
            state["active"][slot] = candidate.candidate_hash
            state["history"][slot] = history
            state["champions"][candidate.candidate_hash] = {
                "candidate": candidate.to_dict(),
                "promotion": promotion.to_dict(),
                "status": "active",
                "version": version,
                "body_snapshot_hash": body_snapshot_hash,
            }
            if release_approval is not None:
                assert evidence is not None
                self._store_release_evidence(promotion.promotion_hash, evidence)
                state["champions"][candidate.candidate_hash]["environment_hash"] = (
                    request.environment_hash
                )
            if old_hash in state["champions"]:
                state["champions"][old_hash]["status"] = "superseded"
            state["last_receipt_hash"] = receipt.receipt_hash
            self._write_receipt("activation", receipt.receipt_hash, receipt.to_dict())
            self._write_state(state)
            return receipt

    def status(self, *, task_id: str, body_snapshot_hash: str) -> dict[str, Any]:
        state = self._read_state()
        candidate_hash = state["active"].get(_slot(task_id, body_snapshot_hash))
        champion = state["champions"].get(candidate_hash) if candidate_hash else None
        return {
            "task_id": task_id,
            "body_snapshot_hash": body_snapshot_hash,
            "active_candidate_hash": candidate_hash,
            "runtime_generation": state["runtime_generation"],
            "champion": champion,
        }

    def resolve(
        self,
        *,
        task_id: str,
        body_snapshot_hash: str,
    ) -> ContactPushCandidate | None:
        return self._resolve(self._read_state(), task_id=task_id, body_snapshot_hash=body_snapshot_hash)

    def _resolve(
        self, state: dict[str, Any], *, task_id: str, body_snapshot_hash: str
    ) -> ContactPushCandidate | None:
        candidate, _ = self._resolve_active(
            state, task_id=task_id, body_snapshot_hash=body_snapshot_hash
        )
        return candidate

    def read_active_release(
        self, *, registry_id: str, task_id: str, body_snapshot_hash: str
    ) -> PublishedSimulationRelease | None:
        """Read the current release and signed provenance from one registry snapshot."""
        state = self._read_state()
        if self._trust is None or state["release"]["registry_id"] != registry_id:
            raise PermissionError("registry does not match the configured release scope")
        candidate, tip = self._resolve_active(
            state, task_id=task_id, body_snapshot_hash=body_snapshot_hash
        )
        if candidate is None:
            return None
        if tip is None:
            raise PermissionError("active release is missing its approval")
        approval = tip["release_approval"]
        signed = approval["request"]
        return PublishedSimulationRelease(
            candidate_digest=candidate.candidate_hash,
            promotion_digest=signed["promotion_hash"],
            dataset_snapshot_digest=candidate.dataset_snapshot_hash,
            environment_digest=signed["environment_hash"],
            operation=signed["operation"],
            reviewer_key_fingerprint=approval["reviewer_key_fingerprint"],
            receipt_hash=tip["receipt_hash"],
            runtime_generation=tip["runtime_generation"],
        )

    def _resolve_active(
        self, state: dict[str, Any], *, task_id: str, body_snapshot_hash: str
    ) -> tuple[ContactPushCandidate | None, dict[str, Any] | None]:
        candidate_hash = state["active"].get(_slot(task_id, body_snapshot_hash))
        if candidate_hash is None:
            return None, None
        record = state["champions"].get(candidate_hash)
        if not isinstance(record, dict) or record.get("status") != "active":
            raise RuntimeError("active Champion slot is corrupt or frozen")
        if record.get("body_snapshot_hash") != body_snapshot_hash:
            raise RuntimeError("active Champion body scope mismatch")
        candidate = self._load_candidate(record, candidate_hash)
        tip = None
        if self._trust is not None:
            tip = self.receipt(state["last_receipt_hash"])
            self._verify_release_receipt(state, tip)
            signed = tip["release_approval"]["request"]
            environment_hash = contact_push_environment_hash()
            if (
                signed["task_id"] != task_id
                or signed["body_snapshot_hash"] != body_snapshot_hash
                or signed["environment_hash"] != environment_hash
                or signed["target_candidate_hash"] != candidate_hash
                or signed["runtime_generation"] + 1 != state["runtime_generation"]
                or signed["promotion_hash"] != record["promotion"]["promotion_hash"]
            ):
                raise RuntimeError("simulation release pointer does not match the approval")
            self._check_stored_release(record, candidate, environment_hash=environment_hash)
        return candidate, tip

    @staticmethod
    def _load_candidate(record: dict[str, Any], candidate_hash: str) -> ContactPushCandidate:
        candidate = ContactPushCandidate.from_dict(record["candidate"])
        if candidate.candidate_hash != candidate_hash:
            raise RuntimeError("Champion artifact hash mismatch")
        return candidate

    def _check_stored_release(
        self, record: dict[str, Any], candidate: ContactPushCandidate, *, environment_hash: str
    ) -> None:
        if (
            record.get("body_snapshot_hash") != CONTACT_PUSH_BODY_HASH
            or record.get("environment_hash") != environment_hash
        ):
            raise PermissionError("stored simulation release is incompatible")
        promotion = ContactPushPromotionRecord.from_dict(record["promotion"])
        if (
            promotion.candidate_hash != candidate.candidate_hash
            or promotion.dataset_snapshot_hash != candidate.dataset_snapshot_hash
            or promotion.body_snapshot_hash != CONTACT_PUSH_BODY_HASH
        ):
            raise RuntimeError("stored simulation release has mismatched evidence")
        path = self._release_evidence_path(promotion.promotion_hash)
        evidence = SimulationReleaseEvidence.from_dict(json.loads(path.read_text(encoding="utf-8")))
        self._validate_release_evidence(candidate, promotion, evidence, environment_hash)

    def _release_evidence_path(self, digest: str) -> Path:
        if not _SHA256_RE.fullmatch(digest):
            raise ValueError("promotion digest is invalid")
        return self.root / "evidence" / (digest.removeprefix("sha256:") + ".json")

    def _store_release_evidence(self, digest: str, evidence: SimulationReleaseEvidence) -> None:
        path = self._release_evidence_path(digest)
        if path.exists():
            if _hash_json(json.loads(path.read_text(encoding="utf-8"))) != _hash_json(
                evidence.to_dict()
            ):
                raise RuntimeError("stored simulation release evidence differs")
            return
        path.parent.mkdir(mode=0o700, exist_ok=True)
        fsync_directory(self.root)
        atomic_write_json(path, evidence.to_dict())

    @staticmethod
    def _rollback_pair(
        state: dict[str, Any], *, task_id: str, body_snapshot_hash: str
    ) -> tuple[str, str]:
        slot = _slot(task_id, body_snapshot_hash)
        current = state["active"].get(slot)
        history = state["history"].get(slot)
        if current is None or not history:
            raise ValueError("no previous Champion is available for rollback")
        return current, history[-1]

    def rollback(
        self,
        *,
        task_id: str,
        body_snapshot_hash: str,
        reason: str,
        approval: str | None = None,
        expected_generation: int | None = None,
    ) -> RollbackReceipt:
        if not reason:
            raise ValueError("rollback reason is required")
        with self._lock:
            state = self._read_state()
            slot = _slot(task_id, body_snapshot_hash)
            if expected_generation is not None and expected_generation != state["runtime_generation"]:
                raise RuntimeError("Champion changed during Canary evaluation")
            current, target = self._rollback_pair(
                state, task_id=task_id, body_snapshot_hash=body_snapshot_hash
            )
            target_record = state["champions"].get(target)
            if target_record is None:
                raise RuntimeError("rollback target artifact is missing")
            candidate = self._load_candidate(target_record, target)
            if target_record.get("body_snapshot_hash") != body_snapshot_hash:
                raise RuntimeError("rollback target body scope mismatch")
            release_approval = None
            if self._reviewer_key is not None:
                if not self.verify_ledger():
                    raise RuntimeError("simulation release ledger failed verification")
                request = self._release_request(
                    state, "rollback", current, target, target_record["promotion"]["promotion_hash"],
                    reason,
                )
                release_approval = request.authorize(approval, self._reviewer_key)
                self._check_stored_release(
                    target_record, candidate, environment_hash=request.environment_hash
                )
            history = state["history"][slot][:-1]
            generation = int(state["runtime_generation"]) + 1
            receipt = RollbackReceipt(
                skill_id=task_id,
                from_candidate_hash=current,
                to_candidate_hash=target,
                body_snapshot_hash=body_snapshot_hash,
                reason=reason,
                runtime_generation=generation,
                rolled_back_at_unix=time.time(),
                previous_receipt_hash=state.get("last_receipt_hash"),
                release_approval=release_approval,
            )
            state["runtime_generation"] = generation
            state["active"][slot] = target
            state["history"][slot] = history
            state["champions"][current]["status"] = "frozen"
            state["champions"][target]["status"] = "active"
            state["last_receipt_hash"] = receipt.receipt_hash
            self._write_receipt("rollback", receipt.receipt_hash, receipt.to_dict())
            self._write_state(state)
            return receipt

    def run_active_episode(
        self,
        *,
        task_id: str,
        body_snapshot_hash: str,
        scenario: ContactPushScenario,
        physics: ContactPushPhysics | None = None,
    ) -> ActiveChampionEpisodeReceipt:
        """Resolve the active slot and execute one ordinary simulation task."""

        state = self._read_state()
        candidate = self._resolve(
            state,
            task_id=task_id,
            body_snapshot_hash=body_snapshot_hash,
        )
        if candidate is None:
            raise ValueError("ordinary episode requires an active Champion")
        if self._trust is not None and physics is not None:
            raise PermissionError("simulation releases require the qualified built-in physics")
        if physics is None:
            physics = ContactPushPhysics()
        policy = candidate.policy_for(scenario)
        result = physics.run(scenario, policy)
        replay = physics.run(scenario, policy)
        strict_replay = _hash_json(result.summary_dict()) == _hash_json(replay.summary_dict())
        receipt = ActiveChampionEpisodeReceipt(
            skill_id=task_id,
            candidate_hash=candidate.candidate_hash,
            body_snapshot_hash=body_snapshot_hash,
            runtime_generation=int(state["runtime_generation"]),
            scenario_commitment=scenario.scenario_commitment,
            policy_hash=policy.policy_hash,
            status=result.status.value,
            success=result.success,
            physics_executed=result.physics_executed,
            strict_replay=strict_replay,
            active_slot_receipt_hash=state.get("last_receipt_hash"),
        )
        self._write_receipt(
            "ordinary_episode",
            receipt.receipt_hash,
            receipt.to_dict(),
        )
        return receipt

    def run_canary(
        self,
        *,
        task_id: str,
        body_snapshot_hash: str,
        scenarios: tuple[ContactPushScenario, ...],
        physics: ContactPushPhysics,
        minimum_success_rate: float = 0.95,
    ) -> CanaryReceipt:
        if (
            not scenarios
            or not math.isfinite(minimum_success_rate)
            or not 0 <= minimum_success_rate <= 1
        ):
            raise ValueError("canary requires scenarios and a success threshold in [0, 1]")
        if self._trust is not None:
            raise PermissionError("automatic Canary rollback requires a rehearsal registry")
        state = self._read_state()
        candidate = self._resolve(state, task_id=task_id, body_snapshot_hash=body_snapshot_hash)
        if candidate is None:
            raise ValueError("no active Champion exists for the Canary")
        results = [physics.run(scenario, candidate.policy_for(scenario)) for scenario in scenarios]
        critical = sum(
            result.status
            in {
                ContactPushStatus.FORCE_LIMIT,
                ContactPushStatus.NON_FINITE,
            }
            for result in results
        )
        success_rate = sum(result.success for result in results) / len(results)
        passed = critical == 0 and success_rate >= minimum_success_rate
        rollback_hash = None
        frozen = False
        if not passed:
            rollback = self.rollback(
                task_id=task_id,
                body_snapshot_hash=body_snapshot_hash,
                reason=f"canary_regression:critical={critical},success_rate={success_rate:.6f}",
                expected_generation=state["runtime_generation"],
            )
            rollback_hash = rollback.receipt_hash
            frozen = True
        evidence_refs = tuple(
            "scenario://" + scenario.scenario_commitment.removeprefix("sha256:")
            for scenario in scenarios
        )
        receipt = CanaryReceipt(
            skill_id=task_id,
            candidate_hash=candidate.candidate_hash,
            body_snapshot_hash=body_snapshot_hash,
            evaluated_episodes=len(results),
            success_rate=success_rate,
            critical_regressions=critical,
            passed=passed,
            frozen=frozen,
            rollback_receipt_hash=rollback_hash,
            evidence_refs=evidence_refs,
        )
        self._write_receipt("canary", receipt.receipt_hash, receipt.to_dict())
        return receipt

    def verify_ledger(self) -> bool:
        try:
            state = self._read_state()
            current = state["last_receipt_hash"]
            generation = state["runtime_generation"]
            active = dict(state["active"])
            while generation > 0 and current is not None:
                entry = self.receipt(current)
                if entry["runtime_generation"] != generation:
                    return False
                slot = _slot(entry["skill_id"], entry["body_snapshot_hash"])
                if entry["schema_version"] == "rosclaw.champion_activation_receipt.v1":
                    target, prior = entry["new_candidate_hash"], entry["old_candidate_hash"]
                elif entry["schema_version"] == "rosclaw.champion_rollback_receipt.v1":
                    target, prior = entry["to_candidate_hash"], entry["from_candidate_hash"]
                else:
                    return False
                if active.get(slot) != target:
                    return False
                if self._trust is not None:
                    self._verify_release_receipt(state, entry)
                if prior is None:
                    active.pop(slot)
                else:
                    active[slot] = prior
                generation -= 1
                current = entry["previous_receipt_hash"]
            return generation == 0 and current is None and not active
        except (OSError, KeyError, ValueError, RuntimeError, TypeError):
            return False

    def _verify_release_receipt(self, state: dict[str, Any], entry: dict[str, Any]) -> None:
        assert self._reviewer_key is not None
        is_activation = entry["schema_version"] == "rosclaw.champion_activation_receipt.v1"
        approval = entry["release_approval"]
        request = SimulationReleaseRequest(
            registry_id=state["release"]["registry_id"],
            operation="activate" if is_activation else "rollback",
            runtime_generation=entry["runtime_generation"] - 1,
            task_id=entry["skill_id"],
            body_snapshot_hash=entry["body_snapshot_hash"],
            environment_hash=state["release"]["environment_hash"],
            current_candidate_hash=entry["old_candidate_hash" if is_activation else "from_candidate_hash"],
            target_candidate_hash=entry["new_candidate_hash" if is_activation else "to_candidate_hash"],
            promotion_hash=entry["evaluation_hash"] if is_activation else approval["request"]["promotion_hash"],
            reason=None if is_activation else entry["reason"],
        )
        if (
            request.task_id != CONTACT_PUSH_TASK_ID
            or request.body_snapshot_hash != CONTACT_PUSH_BODY_HASH
            or (is_activation and entry["scope"] != "simulation")
            or request.authorize(approval["signature_b64"], self._reviewer_key) != approval
        ):
            raise PermissionError("stored simulation approval does not match the ledger")

    def receipt(self, receipt_hash: str) -> dict[str, Any]:
        if not isinstance(receipt_hash, str) or not _SHA256_RE.fullmatch(receipt_hash):
            raise ValueError("Registry receipt hash must be a sha256 identifier")
        digest = receipt_hash.removeprefix("sha256:")
        root = self.root / "receipts"
        # Older rehearsal stores use a shortened hash in their filenames.
        for path in (*root.glob(f"*_{digest}.json"), *root.glob(f"*_{digest[:24]}.json")):
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise RuntimeError("Registry receipt must contain a JSON object")
            claimed_hash = value.pop("receipt_hash", None)
            if claimed_hash == receipt_hash:
                if _hash_json(value) != receipt_hash:
                    raise RuntimeError("Registry receipt hash verification failed")
                return {**value, "receipt_hash": receipt_hash}
        raise FileNotFoundError(f"Registry receipt not found: {receipt_hash}")

    def _read_state(self) -> dict[str, Any]:
        value = json.loads(self._state_path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.get("schema_version") != (
            "rosclaw.simulation_champion_registry.v1"
        ):
            raise RuntimeError("invalid Simulation Champion Registry schema")
        release = value.get("release")
        if self._trust is None:
            if "release" in value:
                raise PermissionError("a release registry cannot be opened for rehearsal")
        elif not isinstance(release, dict) or any(
            release.get(key) != expected for key, expected in self._trust.items()
        ):
            raise PermissionError("registry was initialized with different release trust")
        return value

    def _write_state(self, value: dict[str, Any]) -> None:
        atomic_write_json(self._state_path, value)

    def _write_receipt(self, kind: str, receipt_hash: str, value: dict[str, Any]) -> None:
        root = self.root / "receipts"
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        fsync_directory(self.root)
        target = root / f"{kind}_{receipt_hash.removeprefix('sha256:')}.json"
        atomic_write_json(target, value)


def _slot(task_id: str, body_snapshot_hash: str) -> str:
    return f"{task_id}|{body_snapshot_hash}"


def _hash_json(value: dict[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


__all__ = [
    "ActiveChampionEpisodeReceipt",
    "CanaryReceipt",
    "ChampionActivationReceipt",
    "PublishedSimulationRelease",
    "RollbackReceipt",
    "SimulationChampionRegistry",
]
