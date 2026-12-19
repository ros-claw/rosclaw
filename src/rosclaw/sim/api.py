"""最小通用编程接口（W02，规格 §6.4）——Pi 写脚本组合能力的
可导入入口。六类入口复用同一执行器/引用系统，不各自维护
PlanStore。

```text
load_model(asset_ref | task_local_mjcf) -> model_ref + body_description
observe(model_ref, channels, at_time) -> observation_ref
submit_simulation(model_ref, initial_state_ref, controller_or_trajectory,
                  duration, recording_spec) -> operation_ref
read_trace(trace_ref, fields, interval) -> bounded_data | data_file
render(trace_ref, render_spec) -> operation_ref
export(artifact_ref, destination) -> exported_file
```

边界：
- task_local_mjcf 在 task_root 内解析/复制——模型导入不直接执行
  任意外部插件（native plugin 是另一权限类别）；
- 控制序列仿真记录**完整状态**（qpos nq / qvel nv / ctrl nu——
  W03 的状态契约在此先行落地）；
- 输出标 agent-generated experiment——模型编写脚本的输出不假装
  来自独立受信验证。
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from rosclaw.sim.backends.mujoco import rollout
from rosclaw.sim.backends.mujoco.backend import MujocoBackend
from rosclaw.sim.refs import classify
from rosclaw.sim.store import SimStore


def load_model(
    asset_ref: str | Path,
    *,
    task_root: Path | str,
) -> tuple[str, dict[str, Any]]:
    """Load once into the same immutable store used by the simulation backend."""
    ref = MujocoBackend(task_root).load_model(str(asset_ref))
    return ref.model_ref, ref.body_description


def _restore_model(model_ref: str, task_root: Path) -> tuple[Any, str]:
    """Read historical single-file records, or restore a captured bundle."""
    if model_ref.startswith("simmdl_"):
        return MujocoBackend(task_root).restore_model(model_ref)
    if classify(model_ref) != "legacy" or not model_ref.startswith("model_"):
        raise ValueError("REF_INVALID: expected a model reference")
    from rosclaw.sim.backends.mujoco.assets import capture_model, spec_from_assets
    from rosclaw.sim.resolve import resolve_mjcf_source

    record = _load_state_record(model_ref, task_root)
    path = resolve_mjcf_source(record["path"], task_root=task_root)
    xml, assets = capture_model(path)
    digest = "sha256:" + hashlib.sha256(xml.encode()).hexdigest()
    if assets or digest != record["model_digest"] or model_ref != "model_" + digest[7:23]:
        raise ValueError("STORE_DIGEST_MISMATCH: import the model with all its dependencies")
    return spec_from_assets(xml, assets).compile(), digest


def _start(model_ref: str, task_root: Path, state_ref: str | None) -> tuple[Any, Any, str]:
    import mujoco

    if state_ref and state_ref.startswith("simsta_"):
        backend = MujocoBackend(task_root)
        snapshot = backend.store.get(state_ref)
        if not isinstance(snapshot, dict):
            raise ValueError("STATE_INCOMPLETE: expected a simulation snapshot")
        model, data = backend.restore_state_v2(model_ref, state_ref)
        return model, data, snapshot["model_digest"]
    model, digest = _restore_model(model_ref, task_root)
    data = mujoco.MjData(model)
    if state_ref:
        from rosclaw.sim.backends.mujoco import state

        values = _load_state_record(state_ref, task_root)
        if not all(k in values for k in ("model_digest", "time", *state.STATE_ARRAY_KEYS)):
            raise ValueError("STATE_INCOMPLETE: restore a full simulation snapshot")
        if values["model_digest"] != digest or values.get("model_ref", model_ref) != model_ref:
            raise ValueError("CROSS_MODEL_REF: state belongs to a different model")
        state.apply_state(model, data, values)
    return model, data, digest


def _records(root: Path) -> Path:
    path = root / "models"
    if path.is_symlink():
        raise ValueError("STORE_PATH_ESCAPE: invalid record directory")
    path.mkdir(parents=True, exist_ok=True)
    return path


def observe(
    model_ref: str,
    channels: list[str],
    *,
    at_time: float | None = None,
    task_root: Path | str,
    initial_state_ref: str | None = None,
) -> str:
    """只读观测（返回 observation_ref——内容随记录持久化）。

    channels：joint_positions / joint_velocities / eef_pose:<site>。
    at_time=None = 初始状态（或 initial_state_ref 指定状态）。
    """
    import mujoco

    task_root = Path(task_root)
    model, data, digest = _start(model_ref, task_root, initial_state_ref)
    mujoco.mj_forward(model, data)

    out: dict[str, Any] = {"model_ref": model_ref, "model_digest": digest, "time": float(data.time)}
    if "joint_positions" in channels:
        out["joint_positions"] = [round(float(v), 8) for v in data.qpos]
    if "joint_velocities" in channels:
        out["joint_velocities"] = [round(float(v), 8) for v in data.qvel]
    for ch in channels:
        if ch.startswith("eef_pose:"):
            site_name = ch.split(":", 1)[1]
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            if site_id < 0:
                raise ValueError(f"SITE_NOT_FOUND: {site_name!r}")
            # site_xquat 在部分 mujoco 版本不存在——由 site_xmat
            # 旋转矩阵转显式命名的 xyzw 四元数（§6.2 命名契约）。
            from rosclaw.sim.trajectory import _mat_to_quat_xyzw

            mat = [
                [float(data.site_xmat[site_id][i]) for i in range(0, 3)],
                [float(data.site_xmat[site_id][i]) for i in range(3, 6)],
                [float(data.site_xmat[site_id][i]) for i in range(6, 9)],
            ]
            out[ch] = {
                "position": [round(float(v), 8) for v in data.site_xpos[site_id]],
                "quaternion_xyzw": _mat_to_quat_xyzw(mat),
            }
    obs_id = "obs_" + hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()[:16]
    _write_record(obs_id, task_root, out)
    return obs_id


def _load_state_record(state_ref: str, task_root: Path) -> dict[str, Any]:
    if classify(state_ref) != "legacy":
        raise ValueError("REF_INVALID: expected a local record")
    path = _records(task_root) / f"{state_ref}.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"REF_NOT_FOUND: state {state_ref!r}")
    return json.loads(path.read_bytes())


def _write_record(ref: str, task_root: Path, record: dict[str, Any]) -> None:
    path = _records(task_root) / f"{ref}.json"
    encoded = json.dumps(record, ensure_ascii=False, allow_nan=False).encode()
    SimStore._publish(path, encoded)


def submit_simulation(
    model_ref: str,
    initial_state_ref: str | None,
    controller_or_trajectory: dict[str, Any],
    duration: float,
    recording_spec: dict[str, Any] | None = None,
    *,
    task_root: Path | str,
) -> str:
    """控制序列仿真——记录完整状态（qpos/qvel/ctrl，W03 契约）。

    controller_or_trajectory：{"ctrl_series": [[...], ...]}（每步
    nu 维）或 {"hold": true}（零控制保持）。模型编写的控制器
    不得写权威 metrics——输出标 agent-generated experiment。
    返回 operation_ref（trace 记录可经 read_trace/render 消费）。
    """
    task_root = Path(task_root)
    model, data, digest = _start(model_ref, task_root, initial_state_ref)
    command = controller_or_trajectory
    if not isinstance(command, dict) or set(command) not in ({"ctrl_series"}, {"hold"}):
        raise ValueError("CONTROLLER_INVALID: expected exactly one series or hold")
    plan = rollout.validate_controller(command, model.nu)
    steps = rollout.resolve_steps(
        command, steps=None, duration_s=duration, timestep=model.opt.timestep
    )
    # The small experiment API historically records every post-step state.
    # Keep the full resolution, refusing oversized runs before allocation.
    max_bytes = rollout.DEFAULT_BUDGETS["max_trace_bytes"]
    if steps * (96 + 28 * (model.nq + model.nv + model.nu)) > max_bytes:
        raise ValueError("SIM_BUDGET_EXCEEDED: use a sampled backend rollout")
    states, _ = rollout.run_rollout(
        model,
        data,
        plan=plan,
        steps=steps,
        budgets={"max_record_points": steps},
    )
    del states[0]
    payload = {
        "kind": "agent_generated_experiment",
        "model_ref": model_ref,
        "model_digest": digest,
        "duration_s": float(duration),
        "timestep_s": float(model.opt.timestep),
        "steps": steps,
        "states_digest": rollout.states_digest(states),
        "states": states,
    }
    op_id = _operation_id(payload)
    _write_record(op_id, task_root, {"operation_id": op_id, **payload})
    return op_id


def _operation_id(payload: dict[str, Any]) -> str:
    identity = {k: v for k, v in payload.items() if k not in {"operation_id", "states"}}
    return "op_" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]


def _read_operation(ref: str, root: Path) -> dict[str, Any]:
    record = _load_state_record(ref, root)
    states = record.get("states")
    if not isinstance(states, list) or record.get("operation_id") != ref:
        raise ValueError("REF_INVALID: expected a simulation trace")
    if str(record.get("model_ref")).startswith("model_"):
        # Historical traces used only the (legacy JSON) states digest.
        sha = hashlib.sha256(json.dumps(states, sort_keys=True).encode()).hexdigest()
        digest, expected = "sha256:" + sha, "op_" + sha[:16]
    else:
        digest, expected = rollout.states_digest(states), _operation_id(record)
    if record.get("states_digest") != digest or expected != ref:
        raise ValueError("STORE_DIGEST_MISMATCH: simulation trace or model identity changed")
    return record


def read_trace(
    trace_ref: str,
    fields: list[str] | None = None,
    interval: float | None = None,
    *,
    task_root: Path | str,
    max_points: int = 480,
) -> dict[str, Any]:
    """读取仿真记录（有界——默认 decimate 到 max_points）。"""
    task_root = Path(task_root)
    payload = _read_operation(trace_ref, task_root)
    states = payload.get("states") or []
    if type(max_points) is not int or max_points < 1:
        raise ValueError("max_points must be a positive integer")
    if interval:
        states = [
            s
            for s in states
            if s["t"] % max(float(interval), 1e-9) < float(payload.get("timestep_s", 0.002))
        ]
    if len(states) > max_points:
        step = len(states) / max_points
        states = [states[round(i * step)] for i in range(max_points)]
    if fields:
        states = [{k: v for k, v in s.items() if k == "t" or k in fields} for s in states]
    return {
        "operation_id": payload.get("operation_id", trace_ref),
        "model_ref": payload.get("model_ref", ""),
        "model_digest": payload.get("model_digest", ""),
        "kind": payload.get("kind", ""),
        "states": states,
    }


def render(
    trace_ref: str,
    render_spec: dict[str, Any],
    *,
    task_root: Path | str,
) -> str:
    """渲染仿真记录（operation 目录独立——同 trace 不同视角/格式
    互不覆盖）。返回 render operation_ref。"""
    task_root = Path(task_root)
    payload = _read_operation(trace_ref, task_root)
    states = payload.get("states") or []
    if not states:
        raise ValueError(f"RENDER_INPUT_MISSING: {trace_ref} 无 states")
    from rosclaw.sim.render import render_operation

    return render_operation(
        task_root,
        trace_ref,
        states,
        model_digest=str(payload.get("model_digest", "")),
        camera=str(render_spec.get("camera", "follow")),
        outputs=list(render_spec.get("outputs") or ["gif"]),
        fps=float(render_spec.get("fps", 12.0)),
        duration_s=float(payload.get("duration_s", 0.0)),
    )


def export(
    artifact_ref: str,
    destination: Path | str,
    *,
    task_root: Path | str,
) -> Path:
    """导出产物到指定路径（目标存在不静默覆盖）。"""
    task_root = Path(task_root)
    destination = Path(destination)
    if Path(artifact_ref).name != artifact_ref or artifact_ref in ("", ".", ".."):
        raise ValueError("REF_INVALID: expected an artifact reference")
    if classify(artifact_ref) == "sim":
        source = SimStore(task_root).resolve(artifact_ref)
    else:
        source = task_root / "renders" / artifact_ref
    if not source.exists():
        source = task_root / "models" / f"{artifact_ref}.json"
    if not source.exists():
        raise ValueError(f"ARTIFACT_NOT_FOUND: {artifact_ref!r}")
    if destination.exists():
        raise ValueError(f"EXPORT_TARGET_EXISTS: {destination}（不静默覆盖）")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_symlink() or not source.resolve().is_relative_to(task_root.resolve()):
        raise ValueError("STORE_PATH_ESCAPE: invalid artifact")
    shutil.copy2(source, destination)
    return destination


__all__ = [
    "load_model",
    "observe",
    "submit_simulation",
    "read_trace",
    "render",
    "export",
]
