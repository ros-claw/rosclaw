"""Cinematic, evidence-downstream video for the GoalForge Hat Trick."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from rosclaw.simforge.g1_video import (
    _append_visual_sphere as _append_sphere,
)
from rosclaw.simforge.g1_video import (
    _encode_frames,
    _mujoco_gl,
    _render_scene,
    _video_command,
)
from rosclaw.simforge.g1_video import (
    _load_trajectory as _load_trajectory,
)
from rosclaw.simforge.reproducibility import file_sha256


@dataclass(frozen=True)
class HatTrickVideoClip:
    name: str
    title: str
    source_trajectory_hash: str
    playback_start_sec: float
    playback_duration_sec: float
    frame_count: int
    success: bool
    target_error_m: float
    ball_speed_mps: float
    tail_wobble_reduction: float
    pelvis_path_reduction: float
    pelvis_displacement_reduction: float
    joint_jerk_reduction: float
    arm_jerk_reduction: float
    tail_joint_jerk_reduction: float
    backward_reversal_reduction: float
    lateral_peak_return_reduction: float


@dataclass(frozen=True)
class HatTrickVideoResult:
    output_path: str
    manifest_path: str
    video_hash: str
    evidence_report_hash: str
    width: int
    height: int
    fps: int
    frame_count: int
    duration_sec: float
    clips: tuple[HatTrickVideoClip, ...]
    visualization_only: bool = True
    schema_version: str = "rosclaw.g1_goalforge.hat_trick_video.v4"

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "clips": [asdict(clip) for clip in self.clips],
            "label_source": "verified_hat_trick_evidence",
            "generates_task_evidence": False,
        }


@dataclass(frozen=True)
class _Source:
    name: str
    title: str
    result: dict[str, Any]
    scenario: dict[str, Any]
    trajectory_hash: str
    trajectory: dict[str, np.ndarray]
    comparison: dict[str, np.ndarray] | None
    recovery_metrics: dict[str, Any]
    recovery_comparison: dict[str, Any]
    momentum_comparison: dict[str, Any]
    naturalness_comparison: dict[str, Any]
    comparison_kind: str | None


def render_goalforge_hat_trick_video(
    *,
    evidence_path: Path,
    asset_root: Path,
    output_path: Path,
    source_checkout: Path,
    fps: int = 30,
) -> HatTrickVideoResult:
    """Render three verified clips; labels never flow back into evaluation."""

    evidence_file = evidence_path.expanduser().resolve()
    output = output_path.expanduser().resolve()
    checkout = source_checkout.expanduser().resolve()
    if output == checkout or checkout in output.parents:
        raise ValueError("Hat Trick video output must be outside the source checkout")
    if output.suffix.lower() != ".mp4":
        raise ValueError("Hat Trick video output must use .mp4")
    if not 10 <= fps <= 60:
        raise ValueError("Hat Trick video fps must be in [10, 60]")
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError("Hat Trick video or manifest already exists")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for Hat Trick video export")
    report = json.loads(evidence_file.read_text(encoding="utf-8"))
    if report.get("passed") is not True:
        raise ValueError("Hat Trick video requires a passing evidence report")
    sources = _load_sources(report, checkout)
    output.parent.mkdir(parents=True, exist_ok=True)
    timelines = tuple(_timeline(source, fps=fps) for source in sources)
    durations = tuple(len(timeline) / fps for timeline in timelines)
    with _mujoco_gl() as mujoco:
        from rosclaw.simforge.backends.unitree_mujoco_backend import qualify_g1_assets

        qualification = qualify_g1_assets(asset_root)
        qualification.require_eligible()
        if qualification.body_hash != report["body_hash"]:
            raise ValueError("Hat Trick video Body hash does not match evidence")
        with (
            _render_scene(mujoco, asset_root) as (model, renderer),
            tempfile.TemporaryDirectory(prefix="rosclaw-hat-trick-drawtext-") as text_root,
        ):
            metric_files = _write_metric_text_files(Path(text_root), sources)
            with _encode_frames(
                _ffmpeg_command(
                    ffmpeg=ffmpeg,
                    output=output,
                    fps=fps,
                    sources=sources,
                    durations=durations,
                    metric_files=metric_files,
                ),
            ) as stream:
                _write_frames(
                    mujoco=mujoco,
                    model=model,
                    data=mujoco.MjData(model),
                    comparison_data=mujoco.MjData(model),
                    renderer=renderer,
                    sources=sources,
                    timelines=timelines,
                    stream=stream,
                )
    clips = []
    offset = 0.0
    for source, timeline, duration in zip(sources, timelines, durations, strict=True):
        clips.append(
            HatTrickVideoClip(
                name=source.name,
                title=source.title,
                source_trajectory_hash=source.trajectory_hash,
                playback_start_sec=offset,
                playback_duration_sec=duration,
                frame_count=len(timeline),
                success=bool(source.result["success"]),
                target_error_m=float(source.result["target_error_m"]),
                ball_speed_mps=float(source.result["ball_speed_mps"]),
                tail_wobble_reduction=float(
                    source.naturalness_comparison.get(
                        "tail_wobble_reduction",
                        source.momentum_comparison.get(
                            "tail_wobble_reduction",
                            source.recovery_comparison.get("tail_wobble_reduction", 0.0),
                        ),
                    )
                ),
                pelvis_path_reduction=float(
                    -source.naturalness_comparison["pelvis_path_regression"]
                    if source.naturalness_comparison
                    else source.momentum_comparison.get("pelvis_path_reduction", 0.0)
                ),
                pelvis_displacement_reduction=float(
                    -source.naturalness_comparison["pelvis_displacement_regression"]
                    if source.naturalness_comparison
                    else source.momentum_comparison.get("pelvis_displacement_reduction", 0.0)
                ),
                joint_jerk_reduction=float(
                    source.naturalness_comparison.get("joint_jerk_reduction", 0.0)
                ),
                arm_jerk_reduction=float(
                    source.naturalness_comparison.get("arm_joint_jerk_reduction", 0.0)
                ),
                tail_joint_jerk_reduction=float(
                    source.naturalness_comparison.get("tail_joint_jerk_reduction", 0.0)
                ),
                backward_reversal_reduction=float(
                    source.naturalness_comparison.get("backward_reversal_reduction", 0.0)
                ),
                lateral_peak_return_reduction=float(
                    source.naturalness_comparison.get("lateral_peak_return_reduction", 0.0)
                ),
            )
        )
        offset += duration
    manifest = output.with_suffix(".json")
    result = HatTrickVideoResult(
        output_path=str(output),
        manifest_path=str(manifest),
        video_hash=file_sha256(output),
        evidence_report_hash=file_sha256(evidence_file),
        width=1280,
        height=720,
        fps=fps,
        frame_count=sum(len(item) for item in timelines),
        duration_sec=offset,
        clips=tuple(clips),
    )
    manifest.write_text(
        json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def _load_sources(report: dict[str, Any], checkout: Path) -> tuple[_Source, ...]:
    shots = report.get("shots")
    if not isinstance(shots, list) or len(shots) != 3:
        raise ValueError("Hat Trick evidence must contain exactly three shots")
    result = []
    for shot in shots:
        path = Path(str(shot["trajectory_path"])).expanduser().resolve()
        if checkout == path or checkout in path.parents:
            raise ValueError("Hat Trick source trajectory must be outside the checkout")
        if file_sha256(path) != shot["trajectory_hash"]:
            raise ValueError("Hat Trick trajectory hash mismatch")
        trajectory = _load_trajectory(path)
        comparison = None
        comparison_kind = None
        comparison_path = shot.get("naturalness_parent_trajectory_path")
        comparison_hash = shot.get("naturalness_parent_trajectory_hash")
        if comparison_path:
            comparison_kind = "naturalness_parent"
        else:
            comparison_path = shot.get("comparison_trajectory_path")
            comparison_hash = shot.get("comparison_trajectory_hash")
            if comparison_path:
                comparison_kind = "feedback_off"
        if comparison_path:
            resolved = Path(str(comparison_path)).expanduser().resolve()
            if checkout == resolved or checkout in resolved.parents:
                raise ValueError("Hat Trick comparison trajectory must be outside the checkout")
            if file_sha256(resolved) != comparison_hash:
                raise ValueError("Hat Trick comparison trajectory hash mismatch")
            comparison = _load_trajectory(resolved)
        result.append(
            _Source(
                name=str(shot["name"]),
                title=str(shot["title"]),
                result=dict(shot["result"]),
                scenario=dict(shot["scenario"]),
                trajectory_hash=str(shot["trajectory_hash"]),
                trajectory=trajectory,
                comparison=comparison,
                recovery_metrics=dict(shot.get("recovery_metrics") or {}),
                recovery_comparison=dict(shot.get("recovery_comparison") or {}),
                momentum_comparison=dict(shot.get("momentum_comparison") or {}),
                naturalness_comparison=dict(shot.get("naturalness_comparison") or {}),
                comparison_kind=comparison_kind,
            )
        )
    return tuple(result)


def _timeline(source: _Source, *, fps: int) -> tuple[float, ...]:
    contact = float(source.result["ball_contact_time_sec"])
    start = max(float(source.trajectory["time"][0]), contact - 2.7)
    end = min(float(source.trajectory["time"][-1]), contact + 7.5)
    segments = (
        (start, contact - 0.45, 1.35),
        (contact - 0.45, contact + 0.75, 0.45),
        (contact + 0.75, min(end, contact + 3.2), 1.45),
        (min(end, contact + 3.2), end, 2.10),
    )
    values: list[float] = []
    for segment_start, segment_end, speed in segments:
        if segment_end <= segment_start:
            continue
        count = max(1, int(np.ceil((segment_end - segment_start) / speed * fps)))
        values.extend(
            min(segment_end, segment_start + frame / fps * speed) for frame in range(count)
        )
    return tuple(values)


def _write_frames(
    *,
    mujoco: Any,
    model: Any,
    data: Any,
    comparison_data: Any,
    renderer: Any,
    sources: tuple[_Source, ...],
    timelines: tuple[tuple[float, ...], ...],
    stream: BinaryIO,
) -> None:
    ball_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    ball_qpos = int(model.jnt_qposadr[ball_joint])
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (1.4, 0.0, 0.72)
    camera.distance = 3.6
    camera.azimuth = 92.0
    camera.elevation = -8.0
    for source, timeline in zip(sources, timelines, strict=True):
        for simulation_time in timeline:
            if source.comparison is None:
                frame = _render_pose(
                    mujoco=mujoco,
                    model=model,
                    data=data,
                    renderer=renderer,
                    camera=camera,
                    trajectory=source.trajectory,
                    simulation_time=simulation_time,
                    ball_qpos=ball_qpos,
                    scenario=source.scenario,
                    contact_time=float(source.result["ball_contact_time_sec"]),
                    show_grid=source.name == "nine_grid_power",
                    show_push=source.name == "disturbance_feedback_rescue",
                )
                canvas = np.repeat(np.repeat(frame, 2, axis=0), 2, axis=1)
            else:
                off = _render_pose(
                    mujoco=mujoco,
                    model=model,
                    data=comparison_data,
                    renderer=renderer,
                    camera=camera,
                    trajectory=source.comparison,
                    simulation_time=simulation_time,
                    ball_qpos=ball_qpos,
                    scenario=source.scenario,
                    contact_time=float(source.result["ball_contact_time_sec"]),
                    show_grid=False,
                    show_push=True,
                )
                on = _render_pose(
                    mujoco=mujoco,
                    model=model,
                    data=data,
                    renderer=renderer,
                    camera=camera,
                    trajectory=source.trajectory,
                    simulation_time=simulation_time,
                    ball_qpos=ball_qpos,
                    scenario=source.scenario,
                    contact_time=float(source.result["ball_contact_time_sec"]),
                    show_grid=False,
                    show_push=True,
                )
                canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
                canvas[180:540, :640] = off
                canvas[180:540, 640:] = on
            stream.write(np.ascontiguousarray(canvas).tobytes())


def _render_pose(
    *,
    mujoco: Any,
    model: Any,
    data: Any,
    renderer: Any,
    camera: Any,
    trajectory: dict[str, np.ndarray],
    simulation_time: float,
    ball_qpos: int,
    scenario: dict[str, Any],
    contact_time: float,
    show_grid: bool,
    show_push: bool,
) -> np.ndarray:
    index, pelvis_pose, joint_position, ball_pose = _sample_trajectory(
        trajectory,
        simulation_time,
    )
    data.qpos[:] = model.qpos0
    data.qpos[:7] = pelvis_pose
    data.qpos[7:36] = joint_position
    data.qpos[ball_qpos : ball_qpos + 7] = ball_pose
    mujoco.mj_forward(model, data)
    if contact_time + 0.12 <= simulation_time < contact_time + 2.2:
        camera.lookat[:] = (3.0, 0.0, 0.65)
        camera.distance = 6.1
        camera.azimuth = 90.0
        camera.elevation = -7.0
    elif simulation_time >= contact_time + 2.2:
        camera.lookat[:] = pelvis_pose[:3]
        camera.lookat[2] = 0.72
        camera.distance = 3.2
        camera.azimuth = 92.0
        camera.elevation = -8.0
    else:
        camera.lookat[:] = (1.4, 0.0, 0.72)
        camera.distance = 3.6
        camera.azimuth = 92.0
        camera.elevation = -8.0
    renderer.update_scene(data, camera=camera)
    _add_targets_and_trail(
        mujoco=mujoco,
        scene=renderer.scene,
        scenario=scenario,
        trajectory=trajectory,
        index=index,
        show_grid=show_grid,
    )
    if show_push and 4.35 <= simulation_time <= 5.05:
        pelvis = pelvis_pose[:3]
        for offset in np.linspace(-0.6, -0.15, 6):
            _append_sphere(
                mujoco,
                renderer.scene,
                pelvis + np.asarray((0.0, offset, 0.10)),
                0.025 + 0.02 * (offset + 0.6),
                (1.0, 0.15, 0.12, 0.85),
            )
    return renderer.render().copy()


def _sample_trajectory(
    trajectory: dict[str, np.ndarray],
    simulation_time: float,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate physical poses without changing their evidence source.

    Slow-motion playback advances by less than one 50 Hz trace step.  Nearest
    sampling therefore repeated frames and made a continuous movement look
    like a twitch.  Positions use linear interpolation and free-joint
    quaternions use shortest-arc SLERP.
    """

    times = np.asarray(trajectory["time"], dtype=np.float64)
    upper = int(np.searchsorted(times, simulation_time, side="right"))
    if upper <= 0:
        index = 0
        ratio = 0.0
        upper = 0
    elif upper >= len(times):
        index = len(times) - 1
        ratio = 0.0
        upper = index
    else:
        index = upper - 1
        ratio = float((simulation_time - times[index]) / (times[upper] - times[index]))
    pelvis = _interpolate_pose(
        trajectory["pelvis_pose"][index],
        trajectory["pelvis_pose"][upper],
        ratio,
    )
    joints = _lerp(
        trajectory["joint_position"][index],
        trajectory["joint_position"][upper],
        ratio,
    )
    ball = _interpolate_pose(
        trajectory["ball_pose"][index],
        trajectory["ball_pose"][upper],
        ratio,
    )
    trail_index = upper if ratio >= 0.5 else index
    return trail_index, pelvis, joints, ball


def _interpolate_pose(left: np.ndarray, right: np.ndarray, ratio: float) -> np.ndarray:
    result: np.ndarray = np.empty(7, dtype=np.float64)
    result[:3] = _lerp(left[:3], right[:3], ratio)
    result[3:] = _slerp_wxyz(left[3:], right[3:], ratio)
    return result


def _lerp(left: np.ndarray, right: np.ndarray, ratio: float) -> np.ndarray:
    return np.asarray(left, dtype=np.float64) + ratio * (
        np.asarray(right, dtype=np.float64) - np.asarray(left, dtype=np.float64)
    )


def _slerp_wxyz(left: np.ndarray, right: np.ndarray, ratio: float) -> np.ndarray:
    start = np.asarray(left, dtype=np.float64)
    end = np.asarray(right, dtype=np.float64)
    start = start / np.linalg.norm(start)
    end = end / np.linalg.norm(end)
    dot = float(np.dot(start, end))
    if dot < 0.0:
        end = -end
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        value = start + ratio * (end - start)
        return value / np.linalg.norm(value)
    angle = float(np.arccos(dot))
    scale = float(np.sin(angle))
    return np.sin((1.0 - ratio) * angle) / scale * start + np.sin(ratio * angle) / scale * end


def _add_targets_and_trail(
    *,
    mujoco: Any,
    scene: Any,
    scenario: dict[str, Any],
    trajectory: dict[str, np.ndarray],
    index: int,
    show_grid: bool,
) -> None:
    target_y = float(scenario["target_y_m"])
    target_z = float(scenario["target_z_m"])
    targets = (
        [(y, z) for y in (-0.75, 0.0, 0.75) for z in (0.20, 0.55, 0.90)]
        if show_grid
        else [(target_y, target_z)]
    )
    for y, z in targets:
        active = abs(y - target_y) < 1e-6 and abs(z - target_z) < 1e-6
        _append_sphere(
            mujoco,
            scene,
            np.asarray((5.02, y, z)),
            0.17 if active else 0.08,
            (0.15, 1.0, 0.35, 0.92) if active else (0.15, 0.45, 0.65, 0.25),
        )
    start = max(0, index - 70)
    indices = np.linspace(start, index, min(14, index - start + 1), dtype=int)
    for trail_index, alpha in zip(indices, np.linspace(0.05, 0.55, len(indices)), strict=True):
        _append_sphere(
            mujoco,
            scene,
            np.asarray(trajectory["ball_pose"][trail_index, :3]),
            0.032,
            (0.25, 0.78, 1.0, float(alpha)),
        )


def _ffmpeg_command(
    *,
    ffmpeg: str,
    output: Path,
    fps: int,
    sources: tuple[_Source, ...],
    durations: tuple[float, ...],
    metric_files: tuple[Path, ...],
) -> list[str]:
    if len(metric_files) != len(sources):
        raise ValueError("Hat Trick drawtext files must align with video sources")
    font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    font_option = f"fontfile={_escape_filtergraph_option(str(font))}:" if font.is_file() else ""
    filters = [
        "drawbox=x=0:y=0:w=iw:h=112:color=0x050A12@0.78:t=fill",
        "drawbox=x=0:y=h-70:w=iw:h=70:color=0x050A12@0.78:t=fill",
        f"drawtext={font_option}text={_escape_filtergraph_option('ROSClaw GoalForge Hat Trick')}:"
        "expansion=none:x=34:y=18:fontsize=36:fontcolor=white",
        f"drawtext={font_option}text={_escape_filtergraph_option('SIM EVIDENCE REPLAY · VISUALIZATION ONLY')}:"
        "expansion=none:x=34:y=h-46:fontsize=22:fontcolor=0x8DD8FF",
    ]
    offset = 0.0
    for source, duration, metric_file in zip(sources, durations, metric_files, strict=True):
        end = offset + duration
        filters.append(
            f"drawtext={font_option}textfile={_escape_filtergraph_option(str(metric_file))}:"
            "expansion=none:x=34:y=68:fontsize=22:"
            f"fontcolor=0x65F59A:enable='between(t,{offset:.6f},{end:.6f})'"
        )
        if source.comparison is not None:
            left_label = (
                "V6 PARENT · LATE RECOVERY"
                if source.comparison_kind == "naturalness_parent"
                else "PARENT · LONG DRIFT / UNSAFE"
            )
            right_label = (
                "V7 · UNLOAD + UPRIGHT SETTLE"
                if source.comparison_kind == "naturalness_parent"
                else "EVOLVED UNLOAD · SHORT STEP + SETTLED"
            )
            filters.extend(
                (
                    f"drawtext={font_option}text={_escape_filtergraph_option(left_label)}:"
                    f"expansion=none:x=105:y=145:fontsize=20:fontcolor=0xFFB45F:enable='between(t,{offset:.6f},{end:.6f})'",
                    f"drawtext={font_option}text={_escape_filtergraph_option(right_label)}:"
                    f"expansion=none:x=735:y=145:fontsize=20:fontcolor=0x65F59A:enable='between(t,{offset:.6f},{end:.6f})'",
                )
            )
        offset = end
    return _video_command(ffmpeg, output, fps, filters)


def _write_metric_text_files(root: Path, sources: tuple[_Source, ...]) -> tuple[Path, ...]:
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, source in enumerate(sources):
        path = root / f"metrics-{index}.txt"
        path.write_text(_metric_text(source), encoding="utf-8")
        paths.append(path)
    return tuple(paths)


def _metric_text(source: _Source) -> str:
    result = source.result
    if source.naturalness_comparison:
        backward_reduction = 100.0 * float(
            source.naturalness_comparison["backward_reversal_reduction"]
        )
        lateral_reduction = 100.0 * float(
            source.naturalness_comparison["lateral_peak_return_reduction"]
        )
        wobble_reduction = 100.0 * float(source.naturalness_comparison["tail_wobble_reduction"])
        return (
            f"SHOT 3 · TWO-STAGE BODY RECOVERY  ·  BACKSTEP -{backward_reduction:.0f}pct  ·  "
            f"SIDE SWAY -{lateral_reduction:.0f}pct  ·  WOBBLE -{wobble_reduction:.0f}pct"
        )
    if float(source.scenario["target_z_m"]) >= 0.55:
        return (
            f"{source.title}  ·  HIGH TARGET {float(source.scenario['target_z_m']):.2f} m  ·  "
            f"{float(result['ball_speed_mps']):.2f} m/s  ·  "
            f"error {float(result['target_error_m']):.3f} m"
        )
    wobble_reduction = 100.0 * float(source.recovery_comparison.get("tail_wobble_reduction", 0.0))
    return (
        f"{source.title}  ·  {float(result['ball_speed_mps']):.2f} m/s  ·  "
        f"error {float(result['target_error_m']):.3f} m  ·  "
        f"RECOVERY WOBBLE -{wobble_reduction:.0f} pct"
    )


def _escape_filtergraph_option(value: str) -> str:
    """Apply FFmpeg's option-value and filtergraph escaping layers.

    The command is passed as an argv sequence, so shell escaping is neither
    necessary nor desirable here.
    """

    def escape_level(text: str, special: str) -> str:
        return "".join(("\\" + char) if char in special else char for char in text)

    return escape_level(escape_level(value, "\\':"), "\\'[],;")


__all__ = [
    "HatTrickVideoClip",
    "HatTrickVideoResult",
    "render_goalforge_hat_trick_video",
]
