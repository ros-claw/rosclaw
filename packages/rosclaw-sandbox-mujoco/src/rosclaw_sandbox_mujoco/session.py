"""Minimal, truthful MuJoCo sandbox for ROSClaw v1.0."""

from __future__ import annotations

import logging
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from rosclaw.sandbox.sandbox_api import SUPPORTED_MUJOCO_WORLDS, Sandbox

logger = logging.getLogger("rosclaw.sandbox.sandbox_api")
_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def model_zoo_path() -> Path:
    bundled = Path(__file__).with_name("e-urdf-zoo")
    if bundled.is_dir():
        return bundled
    from rosclaw.runtime.eurdf_loader import _default_zoo_path

    return _default_zoo_path()


class MujocoSession(Sandbox):
    """Load an MJCF scene and own its MuJoCo model and state."""

    def _load_model(self) -> None:
        """Attempt to load a MuJoCo XML for the robot."""
        if not isinstance(self._robot_id, str) or not _SAFE_IDENTIFIER_RE.fullmatch(self._robot_id):
            self._load_error = "Invalid robot identifier."
            logger.warning("%s", self._load_error)
            return
        try:
            import mujoco
        except ImportError:
            self._load_error = "MuJoCo is not installed."
            logger.warning("%s", self._load_error)
            return

        if self._world_id not in SUPPORTED_MUJOCO_WORLDS:
            self._load_error = f"Unsupported MuJoCo world '{self._world_id}'."
            logger.warning("%s", self._load_error)
            return

        # Resolve both editable-source and wheel-installed robot data.
        zoo_path = model_zoo_path().resolve()

        # Canonical robot directory lookup
        robot_dir = (zoo_path / self._robot_id).resolve()
        if not robot_dir.exists():
            aliases = {
                "ur5e": "ur5e",
                "sim_ur5e": "ur5e",
                "universal_robots_ur5e": "ur5e",
                "g1": "g1",
                "unitree_g1": "g1",
                "go2": "unitree_go2",
                "unitree_go2": "unitree_go2",
            }
            robot_dir = (zoo_path / aliases.get(self._robot_id, self._robot_id)).resolve()

        if not robot_dir.is_relative_to(zoo_path) or not robot_dir.exists():
            self._load_error = f"No robot model directory for '{self._robot_id}'."
            logger.warning("%s", self._load_error)
            return

        # Candidate MuJoCo XML files
        candidates = [
            robot_dir / "scene.xml",
            robot_dir / "robot.mjcf.xml",
            robot_dir / f"{self._robot_id}.xml",
        ]
        # Also try directory-name-based xml
        if robot_dir.name != self._robot_id:
            candidates.append(robot_dir / f"{robot_dir.name}.xml")

        for candidate in candidates:
            if candidate.exists():
                try:
                    if self._world_id == "tabletop":
                        self._model = self._load_tabletop_model(candidate)
                    else:
                        self._model = mujoco.MjModel.from_xml_path(str(candidate))
                    self._data = mujoco.MjData(self._model)
                    self._model_path = candidate.resolve()
                    self._load_error = None
                    logger.info(
                        "MuJoCo model loaded: %s world=%s (njoints=%s, nq=%s, nv=%s)",
                        candidate.name,
                        self._world_id,
                        self._model.njnt,
                        self._model.nq,
                        self._model.nv,
                    )
                    return
                except Exception as e:
                    self._load_error = f"Failed to load '{candidate}': {e}"
                    logger.warning("Failed to load %s: %s", candidate, e)

        if self._load_error is None:
            self._load_error = f"No MuJoCo XML found for '{self._robot_id}'."
        logger.warning("%s", self._load_error)

    def _load_tabletop_model(self, model_path: Path) -> Any:
        """Compose a deterministic tabletop world into a robot MJCF model."""
        import mujoco

        tree = ET.parse(model_path)
        root = tree.getroot()
        compiler = root.find("compiler")
        if compiler is None:
            compiler = ET.SubElement(root, "compiler")
        mesh_dir = model_path.parent / compiler.get("meshdir", "")
        compiler.set("meshdir", str(mesh_dir.resolve()))

        worldbody = root.find("worldbody")
        if worldbody is None:
            raise ValueError(f"MJCF model '{model_path}' has no worldbody")

        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "world_floor",
                "type": "plane",
                "size": "2 2 0.05",
                "pos": "0 0 -0.01",
                "rgba": "0.82 0.84 0.86 1",
                "friction": "1 0.005 0.0001",
            },
        )
        table_center = [-0.3, 0.5, 0.18]
        table_half_size = [0.5, 0.35, 0.02]
        table = ET.SubElement(
            worldbody,
            "body",
            {
                "name": "tabletop_table",
                "pos": " ".join(str(value) for value in table_center),
            },
        )
        ET.SubElement(
            table,
            "geom",
            {
                "name": "tabletop_surface",
                "type": "box",
                "size": " ".join(str(value) for value in table_half_size),
                "rgba": "0.36 0.39 0.42 1",
                "friction": "1 0.005 0.0001",
            },
        )
        ET.SubElement(
            worldbody,
            "site",
            {
                "name": "default_reach_target",
                "type": "sphere",
                "size": "0.018",
                "pos": "-0.24 0.51 0.47",
                "rgba": "0.1 0.8 0.2 0.7",
                "group": "4",
            },
        )
        self._world_metadata = {
            "world_id": "tabletop",
            "table": {
                "center": table_center,
                "half_size": table_half_size,
                "top_z": table_center[2] + table_half_size[2],
                "geom": "tabletop_surface",
            },
            "default_target": [-0.24, 0.51, 0.47],
        }
        return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

    def reset(self, keyframe: str | None = "home") -> None:
        """Reset physics state, preferring the robot's named home keyframe."""
        if self._data is not None and self._model is not None:
            import mujoco

            keyframe_id = -1
            if keyframe:
                keyframe_id = mujoco.mj_name2id(
                    self._model,
                    mujoco.mjtObj.mjOBJ_KEY,
                    keyframe,
                )
            if keyframe_id >= 0:
                mujoco.mj_resetDataKeyframe(self._model, self._data, keyframe_id)
            else:
                mujoco.mj_resetData(self._model, self._data)
            mujoco.mj_forward(self._model, self._data)

    def close(self) -> None:
        """Cleanup (no-op for in-memory MuJoCo)."""
        self._model = None
        self._data = None

    def _reach_model(self):
        """Keep IK and measurement off the shared rollout state."""
        import mujoco

        from .rollout import _model_layout_error

        model = self._model
        if (
            self._robot_id not in ("ur5e", "sim_ur5e", "universal_robots_ur5e")
            or model is None or _model_layout_error(model) or model.nu != 6
        ):
            raise ValueError("UNSUPPORTED_REACH_MODEL")
        site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        if site < 0:
            raise ValueError("END_EFFECTOR_SITE_MISSING")
        return model, mujoco.MjData(model), site

    def plan_reach(
        self, name: str, target: Any, orientation: Any, *, solve: bool,
    ) -> tuple[dict[str, Any], list[list[float]]]:
        from rosclaw.sandbox.episode import _static_policy
        from rosclaw.sandbox.preview import _vector
        from rosclaw.sim.trajectory import (
            _ik_waypoints_6d,
            _tool_down_orientation,
            _workspace_check,
        )

        if name == "target_pose" and isinstance(target, list) and len(target) == 6:
            if orientation is not None:
                raise ValueError("AMBIGUOUS_REACH_ORIENTATION")
            x, y, z, roll, pitch, yaw = _vector(target, 6)
            # Extrinsic roll, pitch, yaw in radians, with xyzw quaternion order.
            cr, cp, cy = (math.cos(v / 2) for v in (roll, pitch, yaw))
            sr, sp, sy = (math.sin(v / 2) for v in (roll, pitch, yaw))
            orientation = [
                sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy,
            ]
            target = [x, y, z]
        position = _vector(target, 3)
        quat = _tool_down_orientation([0, 0, 1]) if orientation is None else _vector(orientation, 4)
        if not math.isclose(math.hypot(*quat), 1.0, abs_tol=1e-6):
            raise ValueError("INVALID_ORIENTATION")
        decision = _static_policy(position, self.world_metadata)
        if not decision["allowed"]:
            raise ValueError(decision["reason"])
        _workspace_check(dict(zip("xyz", position, strict=True)))
        model, data, site = self._reach_model()
        goal = {"position_m": position, "orientation_xyzw": quat, "tool_frame": "attachment_site"}
        return goal, _ik_waypoints_6d(model, data, [goal], site) if solve else []

    def observe_reach(self, goal: dict[str, Any], qpos: list[float]) -> dict[str, Any]:
        import mujoco

        from rosclaw.sim.trajectory import _mat_to_quat_xyzw

        model, data, site = self._reach_model()
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        position = data.site_xpos[site].tolist()
        quat = _mat_to_quat_xyzw(data.site_xmat[site].reshape(3, 3).tolist())
        dot = abs(sum(a * b for a, b in zip(quat, goal["orientation_xyzw"], strict=True)))
        if not math.isfinite(dot):
            raise ValueError("INVALID_MEASURED_ORIENTATION")
        angle = 2 * math.acos(min(1.0, dot))
        distance = math.dist(position, goal["position_m"])
        return {
            "requested": goal, "position_m": position, "orientation_xyzw": quat,
            "position_error_m": distance, "orientation_error_rad": angle,
            "position_tolerance_m": 0.008, "orientation_tolerance_rad": 0.02,
            "reached": distance <= 0.008 and angle <= 0.02,
        }

    def step(self, joint_positions: list[float]) -> dict[str, Any] | None:
        """Step physics with given joint positions (position control).

        Returns state dict with qpos, qvel, time or None if no model.
        """
        if self._data is None or self._model is None:
            return None

        import mujoco

        # Position control: set ctrl to target positions
        nact = min(len(joint_positions), self._model.nu)
        self._data.ctrl[:nact] = joint_positions[:nact]

        # Keep get_observation() body poses and contacts aligned with qpos.
        mujoco.mj_step(self._model, self._data)
        mujoco.mj_fwdPosition(self._model, self._data)

        return {
            "qpos": self._data.qpos.copy().tolist(),
            "qvel": self._data.qvel.copy().tolist(),
            "time": float(self._data.time),
        }

    def get_state(self) -> dict[str, Any] | None:
        """Get current physics state without stepping."""
        if self._data is None or self._model is None:
            return None
        return {
            "qpos": self._data.qpos.copy().tolist(),
            "qvel": self._data.qvel.copy().tolist(),
            "time": float(self._data.time),
        }

    def get_observation(self, normalize: bool = True) -> dict[str, Any] | None:
        """Get rich normalized observation from MuJoCo scene state.

        Returns a dict with:
        - joint_positions: raw qpos
        - joint_positions_normalized: scalar bounded joints scaled by jnt_range
        - joint_position_normalization_mask: true at scaled qpos coordinates
        - joint_velocities: raw qvel
        - body_positions: named body positions in world frame
        - contacts: active contact pairs with distance
        - time: simulation time

        Args:
            normalize: If True, joint positions are normalized to [-1, 1]
                       using MuJoCo jnt_range. Velocities are clipped to
                       [-1, 1] via tanh for stability.
        """
        if self._data is None or self._model is None:
            return None

        import mujoco
        import numpy as np

        qpos = self._data.qpos.copy()
        qvel = self._data.qvel.copy()

        # A free joint occupies seven qpos coordinates and a ball joint four.
        # Their quaternion components do not have scalar joint ranges.
        scaled = np.zeros(len(qpos), dtype=bool)
        if normalize:
            qpos_norm = np.zeros_like(qpos)
            for i, address in enumerate(self._model.jnt_qposadr):
                if not self._model.jnt_limited[i] or int(self._model.jnt_type[i]) not in (
                    int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)
                ):
                    continue
                lo, hi = self._model.jnt_range[i]
                if hi > lo:
                    qpos_norm[address] = 2.0 * (qpos[address] - lo) / (hi - lo) - 1.0
                    scaled[address] = True
            # Velocity: tanh clipping for stability
            qvel_norm = np.tanh(qvel)
        else:
            qpos_norm = qpos.copy()
            qvel_norm = qvel.copy()

        # Body positions (scene objects)
        body_positions: dict[str, list[float]] = {}
        for i in range(self._model.nbody):
            name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, i)
            if name:
                body_positions[name] = self._data.xpos[i].copy().tolist()

        # Active contacts
        contacts: list[dict[str, Any]] = []
        for i in range(self._data.ncon):
            c = self._data.contact[i]
            if c.dist < 0.01:  # near contact
                g1 = (
                    mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
                    or f"geom{c.geom1}"
                )
                g2 = (
                    mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
                    or f"geom{c.geom2}"
                )
                contacts.append(
                    {
                        "geom1": g1,
                        "geom2": g2,
                        "distance": float(c.dist),
                    }
                )

        return {
            "joint_positions": qpos.tolist(),
            "joint_positions_normalized": qpos_norm.tolist(),
            "joint_position_normalization_mask": scaled.tolist(),
            "joint_velocities": qvel.tolist(),
            "joint_velocities_normalized": qvel_norm.tolist(),
            "body_positions": body_positions,
            "contacts": contacts,
            "time": float(self._data.time),
        }

    def resource_manifest(self) -> dict:
        """PR-N4/N4.1：执行资源证明——resource ID + model path +
        内容 digest + manifest digest + mesh digests + 解析代次 +
        质量/权威标记（verifier 可证明实际加载的是哪个资产）。"""
        import hashlib

        path = self._model_path
        model_digest = (
            "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
            if path and path.exists()
            else ""
        )
        mesh_digests: dict[str, str] = {}
        quality = ""
        canonical: bool | None = None
        manifest_digest = ""
        resolver_generation = ""
        robot_id = self._robot_id
        # 别名归一（sim_ur5e → ur5e）后查权威 manifest。
        robot_id = {"sim_ur5e": "ur5e"}.get(robot_id, robot_id)
        if path and path.exists():
            assets_dir = path.parent / "assets"
            if assets_dir.is_dir():
                h = hashlib.sha256()
                for f in sorted(assets_dir.rglob("*")):
                    if f.is_file():
                        h.update(str(f.relative_to(assets_dir)).encode())
                        h.update(hashlib.sha256(f.read_bytes()).digest())
                mesh_digests = {"assets": "sha256:" + h.hexdigest()}
            try:
                from rosclaw.runtime.eurdf_loader import _default_zoo_path

                profile = _default_zoo_path() / path.parent.name / "robot.eurdf.yaml"
                manifest_digest = "sha256:" + hashlib.sha256(profile.read_bytes()).hexdigest()
                resolver_generation = manifest_digest
                quality, canonical = "PRODUCTION", True
            except OSError:
                pass
        return {
            "resource_id": f"robot:{robot_id}",
            "manifest_digest": manifest_digest,
            "model_path": str(path) if path else "",
            "model_digest": model_digest,
            "mesh_digests": mesh_digests,
            "resolver_generation": resolver_generation,
            "quality": quality,
            "canonical": canonical,
            "world_id": self._world_id,
            "loaded": self._model is not None,
        }
