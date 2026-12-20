"""Shared gesture definitions without loading any hardware or UI plugins."""

from pathlib import Path

import yaml

from .gesture_schema import GestureConfig


def load_configs(
    config_dir: Path,
) -> tuple[dict[str, GestureConfig], dict[str, GestureConfig], dict]:
    gestures_path = config_dir / "rh56_gestures.yaml"
    referee_path = config_dir / "lh56_referee_gestures.yaml"
    demo_path = config_dir / "rps_demo.yaml"
    with open(gestures_path, encoding="utf-8") as f:
        gestures_raw = yaml.safe_load(f)
    with open(referee_path, encoding="utf-8") as f:
        referee_raw = yaml.safe_load(f)
    with open(demo_path, encoding="utf-8") as f:
        demo_raw = yaml.safe_load(f)

    gestures = {
        name: GestureConfig.from_dict(name, data) for name, data in gestures_raw["gestures"].items()
    }
    referee_gestures = {
        name: GestureConfig.from_dict(name, data) for name, data in referee_raw["gestures"].items()
    }
    return gestures, referee_gestures, demo_raw


def _referee_enabled(demo_config: dict) -> bool:
    ref = demo_config.get("referee") or {}
    return bool(ref.get("enabled", False))
