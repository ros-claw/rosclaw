"""Offline camera demo with generated images and an optional local image classifier."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from .camera import CAMERA_SKILL

if TYPE_CHECKING:
    from .coordinator import PracticeCoordinator


def check_options(skill: str, provider: str | None, capability: str | None) -> None:
    if (
        skill != CAMERA_SKILL
        or provider not in (None, "mock_vlm")
        or capability not in (None, "vlm.scene_understanding")
    ):
        raise ValueError(
            "Camera fixtures support only realsense_capture_rgbd and optional mock_vlm"
        )


def run(args: argparse.Namespace) -> dict[str, Any]:
    from rosclaw.firstboot.workspace import resolve_home

    from .config import PracticeConfig, SourceConfig, resolve_data_root
    from .coordinator import PracticeCoordinator

    if getattr(args, "action_id", None) is not None or getattr(args, "socket", None) is not None:
        raise ValueError("Omit --action-id and --socket when generating a fixture")
    check_options(args.skill, args.provider, args.capability)
    config = PracticeConfig(
        robot_id=args.robot,
        body_id=args.robot,
        robot_type=args.robot_type,
        task_id=args.task,
        task_name=args.task,
        skill_id=CAMERA_SKILL,
        data_root=str(resolve_data_root(args.output_root or args.data_root)),
        sources=SourceConfig(
            camera=True, provider=bool(args.provider), sandbox=True, runtime=True, agent=False
        ),
        mock=True,
        publish_to_event_bus=False,
    )
    coordinator = PracticeCoordinator(config)
    coordinator.initialize()
    coordinator.start()
    try:
        record(coordinator, resolve_home(args.workspace), 1)
    finally:
        coordinator.stop()
    summary = coordinator.summary
    if not summary or summary.outcome != "SUCCESS":
        raise RuntimeError("Camera fixture failed. Inspect the recorded episode")
    return {
        "ok": True,
        "practice_id": summary.practice_id,
        "robot_id": summary.robot_id,
        "outcome": summary.outcome,
        "event_count": summary.event_count,
        "artifact_dir": str(summary.artifact_dir),
        "evidence_domain": "FIXTURE",
        "usable_for_real_execution": False,
    }


def _write_images(directory: Path, index: int) -> dict[str, str]:
    from PIL import Image

    frames = directory / "artifacts/frames"
    skill = directory / "artifacts/skill"
    for folder in (frames, skill):
        folder.mkdir(exist_ok=True, parents=True)
    refs = {}
    for name, mode, pixel in (("color", "RGB", "white"), ("depth", "I;16", 1024)):
        path = frames / f"{name}_{index:06d}.png"
        Image.new(mode, (64, 48), pixel).save(path)
        (skill / f"{name}.png").write_bytes(path.read_bytes())
        refs[name] = str(path.relative_to(directory))
    return refs


def record(coordinator: PracticeCoordinator, home: Path, index: int) -> None:
    from rosclaw.body.resolver import BodyResolver
    from rosclaw.practice.schemas import (
        PracticeEventEnvelope,
        ProviderOutputPayload,
        RGBDFramePayload,
        SandboxDecisionPayload,
    )
    from rosclaw.runtime.profile_check import check_profile

    session = coordinator.session
    if not coordinator.config.mock or session is None:
        raise ValueError("An active fixture session is required")
    folder, pid, robot = session.session_dir, session.practice_id, session.robot_id
    provider = coordinator.config.sources.provider
    action = {"type": "provider_reasoning" if provider else "capture_rgbd"}

    def emit(
        source: Literal["runtime", "camera", "provider", "sandbox"],
        kind: str,
        data: dict[str, Any],
        parent: str | None = None,
    ) -> str:
        event = PracticeEventEnvelope(
            practice_id=pid,
            robot_id=robot,
            source=source,
            event_type=kind,
            skill_id=CAMERA_SKILL,
            payload=data,
            parent_event_id=parent,
            tags=["fixture", CAMERA_SKILL],
        )
        coordinator.emit_event(event)
        return event.event_id

    try:
        resolver = BodyResolver(workspace=home, body_id=robot)
        policy = check_profile(resolver.get_current_eurdf_profile().profile_id, action)
        if policy["decision"] != "ALLOW":
            raise ValueError("Profile does not support this camera demonstration")
        start = emit("runtime", "skill.start", {"skill": CAMERA_SKILL})
        refs = _write_images(folder, index)
        result = emit(
            "runtime",
            "skill.result",
            {
                "skill": CAMERA_SKILL,
                "status": "success",
                "artifacts": refs,
            },
            start,
        )
        frame = RGBDFramePayload(
            camera_id=robot,
            width=64,
            height=48,
            rgb_encoding="png",
            depth_encoding="png16",
            rgb_ref=refs["color"],
            depth_ref=refs["depth"],
        )
        last = emit("camera", "rgbd_frame", frame.model_dump(), result)
        if provider:
            from rosclaw.provider.builtins.vlm import MockVLMProvider
            from rosclaw.provider.core.manifest import ProviderManifest
            from rosclaw.provider.core.request import ProviderRequest

            capability = "vlm.scene_understanding"
            manifest = ProviderManifest(
                name="mock_vlm", version="1", type="vlm", capabilities=[capability]
            )
            req_id = emit(
                "provider",
                "provider.request",
                {
                    "provider": manifest.name,
                    "capability": capability,
                    "input_artifact": refs["color"],
                },
                last,
            )
            response = asyncio.run(
                MockVLMProvider(manifest).infer(
                    ProviderRequest(req_id, capability, {"image": str(folder / refs["color"])})
                )
            )
            data = ProviderOutputPayload(
                provider_id=manifest.name,
                provider_type="vlm",
                input_summary={"image": refs["color"]},
                output_summary=response.result,
                latency_ms=response.latency_ms or 0,
                status="success" if response.is_ok else "failed",
            )
            last = emit("provider", "provider.result", data.model_dump(), req_id)
            output = folder / f"provider/provider_result_{index - 1:06d}.json"
            output.parent.mkdir(exist_ok=True)
            output.write_text(
                json.dumps({**data.model_dump(), "normalized": response.result}), encoding="utf-8"
            )
            if not response.is_ok:
                raise RuntimeError("Offline provider failed")
        decision = SandboxDecisionPayload(
            decision_id=f"{pid}_sandbox_{index}",
            action_id=CAMERA_SKILL,
            requested_action=action,
            decision=policy["decision"],
            risk_score=0,
            rules_triggered=[],
            reason=policy["reason"],
            policy_version="perception_only_v1",
            latency_ms=0,
        )
        emit("sandbox", "decision", decision.model_dump(), last)
    except Exception as exc:
        coordinator.record_failure(["skill_failure"])
        raise RuntimeError(
            "Could not record the camera fixture. Check the linked profile and output directory"
        ) from exc
