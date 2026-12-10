"""Package the pinned MJCF and mesh assets from the same source release."""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class SimulationAssetsHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        if version == "editable":
            return
        root = Path(self.root)
        zoo = root / "e-urdf-zoo"
        if not zoo.is_dir():
            zoo = root.parents[1] / "e-urdf-zoo"
        if not (zoo / "ur5e" / "robot.mjcf.xml").is_file():
            raise RuntimeError("MuJoCo build requires the release's e-URDF Zoo assets")

        for asset in zoo.rglob("*"):
            if not asset.is_file() or asset.suffix in {".yaml", ".urdf"}:
                continue
            relative = asset.relative_to(zoo).as_posix()
            target = f"e-urdf-zoo/{relative}"
            if self.target_name == "wheel":
                target = f"rosclaw_sandbox_mujoco/{target}"
            build_data["force_include"][str(asset)] = target
