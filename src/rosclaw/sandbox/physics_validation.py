"""Contract and acceptance checks for the release UR5e MuJoCo fixture."""

from __future__ import annotations

import math
import re
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints

from rosclaw import __version__
from rosclaw.sandbox.backends.base import RolloutRequest, ScenarioSpec
from rosclaw.sandbox.backends.fingerprints import canonical_hash

if TYPE_CHECKING:
    from rosclaw.sandbox.validation import _WorkerResponse

BACKEND_VERSION = "3.13.0"
PROPERTY = "ur5e.trajectory.collision_free_tracking"
MAX_SCENARIO_BYTES = 16 * 1024
APPLICABILITY = "Headless simulation of the locked UR5e fixture and supplied trajectory."
_MODEL_DIGEST = "ffd0a7b336d3c2d27c35a15cc0d4aaa95196769aca190ac8d6522d3318c345a0"
_MESH_DIGEST = "defa0be728412857c566ba40f3853d63483b6aee7d3fd979daa2ff6279a2ac53"
_WORLD_DIGESTS = {
    "empty": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
    "tabletop": "dc7406467a88cdd40eca139b2d8179ba619396ca741feabe2183170b8f955219",
}
_ARTIFACT_NAMES = {"trajectory_request.json", "trajectory_states.json"}
_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Waypoint = Annotated[list[FiniteFloat], Field(min_length=6, max_length=6)]


class PhysicsScenario(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal["rosclaw.mujoco-trajectory.v1"]
    robot_id: Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")]
    world_id: Literal["empty", "tabletop"]
    model_digest: Digest
    mesh_digest: Digest
    world_digest: Digest
    body_snapshot_digest: Digest
    seed: int = Field(ge=0, lt=2**63)
    trajectory: list[Waypoint] = Field(min_length=1, max_length=64)

    def check_assumptions(self, assumption_digest: str) -> str | None:
        assumptions = self.model_dump(exclude={"seed", "trajectory"})
        if canonical_hash(assumptions).removeprefix("sha256:") != assumption_digest:
            return "ASSUMPTION_DIGEST_MISMATCH"
        if self.robot_id != "ur5e":
            return "MODEL_UNAVAILABLE"
        if self.model_digest != _MODEL_DIGEST:
            return "MODEL_DIGEST_MISMATCH"
        if self.mesh_digest != _MESH_DIGEST:
            return "MESH_DIGEST_MISMATCH"
        if self.world_digest != _WORLD_DIGESTS[self.world_id]:
            return "WORLD_DIGEST_MISMATCH"
        return None

    def rollout_request(self) -> RolloutRequest:
        return RolloutRequest(
            ScenarioSpec(
                scenario_id=f"{self.robot_id}-{self.world_id}-validation-v1",
                robot_id=self.robot_id,
                world_id=self.world_id,
                body_snapshot_hash=f"sha256:{self.body_snapshot_digest}",
                model_hash=f"sha256:{self.model_digest}",
                seed=self.seed,
                metadata={"initial_qpos_jitter_rad": 0.002},
            ),
            self.trajectory,
            max_steps=1200,
        )


def toolchain_digest(fingerprint: str, mesh_digest: str) -> str:
    versions = {
        package: version(package) for package in ("rosclaw-sandbox-mujoco", "mujoco", "numpy")
    }
    if versions["rosclaw-sandbox-mujoco"] != __version__ or versions["mujoco"] != BACKEND_VERSION:
        raise ValueError("Incompatible physics toolchain")
    return canonical_hash(
        {"versions": versions, "fingerprint": fingerprint, "mesh_digest": mesh_digest}
    ).removeprefix("sha256:")


def valid_physics_pass(scenario: PhysicsScenario, result: _WorkerResponse) -> bool:
    expected = scenario.rollout_request()
    model_hash = expected.scenario.model_hash
    world_hash = f"sha256:{scenario.world_digest}"
    model_options = {"integrator": 3, "timestep_sec": 0.002, "solver_iterations": 100}
    fingerprint = canonical_hash(
        {
            "name": "mujoco_cpu",
            "version": BACKEND_VERSION,
            "model_hash": model_hash,
            "world_asset_hash": world_hash,
            "nq": 6,
            "nv": 6,
            "nu": 6,
            **model_options,
        }
    )
    request = asdict(expected)
    del request["artifact_dir"]
    try:
        rollout = result.details["rollout"]
        if not isinstance(rollout, dict):
            return False
        metrics = rollout["metrics"]
        replay = rollout["replay_report"]
        randomization = rollout["randomization"]
        artifact_hashes = rollout["artifact_hashes"]
        final_qpos = rollout["final_qpos"]
        reported_qpos_error = replay["final_qpos_max_abs_error"]
        tracking_error = max(
            abs(position - target)
            for position, target in zip(final_qpos, scenario.trajectory[-1], strict=True)
        )
        return (
            result.reason == rollout["reason"] == "physics_trajectory_safe"
            and result.applicability == APPLICABILITY
            and result.toolchain_digest == toolchain_digest(fingerprint, scenario.mesh_digest)
            and result.details["mesh_digest"] == scenario.mesh_digest
            and rollout["schema_version"] == "rosclaw.simulation_receipt.v1"
            and rollout["evidence_domain"] == "SIMULATION"
            and rollout["valid_for_promotion"] is False
            and rollout["scenario_id"] == expected.scenario.scenario_id
            and rollout["body_snapshot_hash"] == expected.scenario.body_snapshot_hash
            and rollout["model_hash"] == model_hash
            and rollout["world_asset_hash"] == world_hash
            and rollout["action_hash"] == canonical_hash(request)
            and rollout["scenario_hash"] == canonical_hash(request["scenario"])
            and canonical_hash(rollout["request"]) == rollout["action_hash"]
            and rollout["backend"]
            == {
                "name": "mujoco_cpu",
                "version": BACKEND_VERSION,
                "fingerprint": fingerprint,
                **model_options,
            }
            and type(rollout["seed"]) is int
            and rollout["seed"] == scenario.seed
            and rollout["physics_executed"] is True
            and rollout["is_safe"] is True
            and rollout["violations"] == rollout["collision_pairs"] == []
            and type(metrics["steps"]) is int
            and 0 < metrics["steps"] <= expected.max_steps
            and math.isclose(
                metrics["final_time"], metrics["steps"] * model_options["timestep_sec"]
            )
            and metrics["collision_count"] == metrics["unstable_steps"] == 0
            and metrics["step_budget_exhausted"] is metrics["nan_detected"] is False
            and 0 <= metrics["maximum_joint_velocity"] <= expected.max_joint_velocity_radps + 1e-9
            and tracking_error <= expected.max_final_tracking_error_rad
            and math.isclose(metrics["final_tracking_error"], tracking_error, abs_tol=1e-9)
            and isinstance(final_qpos, list)
            and all(type(pos) in (int, float) and math.isfinite(pos) for pos in final_qpos)
            and randomization["seed"] == scenario.seed
            and randomization["seed_applied"] is True
            and _digest_with_prefix(randomization["initial_state_hash"])
            and isinstance(artifact_hashes, dict)
            and artifact_hashes.keys() == _ARTIFACT_NAMES
            and all(
                isinstance(digest, str) and _HEX_DIGEST.fullmatch(digest)
                for digest in artifact_hashes.values()
            )
            and rollout["artifacts"] == []
            and replay["verified"] is replay["hashes_verified"] is True
            and replay["deterministic_label"] is replay["environment_match"] is True
            and replay["reason"] == "strict_replay_verified"
            and replay["mismatches"] == []
            and type(reported_qpos_error) in (int, float)
            and 0 <= reported_qpos_error <= 1e-9
        )
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError, PackageNotFoundError):
        return False


def _digest_with_prefix(digest: object) -> bool:
    return (
        isinstance(digest, str)
        and digest.startswith("sha256:")
        and _HEX_DIGEST.fullmatch(digest.removeprefix("sha256:")) is not None
    )
