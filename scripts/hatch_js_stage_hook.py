"""Include staged Node output only when building a legacy Native bundle."""

from __future__ import annotations

import os
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

_PACKAGES = ("rosclaw-agent", "rosclaw-tui")
# patches/：postinstall 补丁器是运行时依赖（G-1a——wheel 首跑
# bootstrap 的 npm ci 会执行 postinstall，缺 patches/ 即死）。
_ITEMS = ("dist", "package.json", "package-lock.json", "patches")


class JsStageHook(BuildHookInterface):
    """Reuse the same staging inputs for explicit Native builds."""

    def initialize(self, version: str, build_data: dict) -> None:
        if self.target_name == "wheel" and version != "editable":
            zoo = Path(self.root) / "e-urdf-zoo"
            for asset in zoo.rglob("*"):
                if asset.is_file() and asset.suffix in {".yaml", ".urdf"}:
                    relative = asset.relative_to(zoo).as_posix()
                    build_data["force_include"][f"e-urdf-zoo/{relative}"] = (
                        f"rosclaw/eurdf_zoo_data/{relative}"
                    )
        if os.environ.get("ROSCLAW_REQUIRE_JS_STAGE") != "1" or version == "editable":
            return
        stage = Path(self.root) / "dist" / "js-stage"
        present = all(
            (stage / pkg / "dist" / "src" / "main.js").exists()
            for pkg in _PACKAGES
        )
        if not present:
            raise RuntimeError(
                "Native build requires a complete JS stage. "
                "Run scripts/release/build_js_staging.sh."
            )
        if self.target_name == "sdist":
            build_data["force_include"]["dist/js-stage"] = "dist/js-stage"
            return
        if self.target_name != "wheel":
            return
        for pkg in _PACKAGES:
            for item in _ITEMS:
                # patches/ 等可选件按存在性注入（rosclaw-tui 无补丁器）。
                if not (stage / pkg / item).exists():
                    continue
                build_data["force_include"][
                    f"dist/js-stage/{pkg}/{item}"
                ] = f"rosclaw/js_stage/{pkg}/{item}"

