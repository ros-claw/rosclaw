"""Simulation render checks for installation-time dependencies."""

from __future__ import annotations

from pathlib import Path

import pytest


class TestSimRenderRuntime:
    def test_render_trace_pil_missing_honest_no_install(self, tmp_path: Path,
                                                        monkeypatch) -> None:
        """P0-F（0824 总纲 §15.1）：PIL 缺失 → RENDER_DEPS_MISSING
        诚实失败——任务期间绝不安装（不查 runtime manager、不发起
        pip install；Pillow 是主包依赖，安装阶段闭包）。"""
        import sys as _sys

        from rosclaw.sim import trajectory as sim_trajectory

        monkeypatch.setitem(_sys.modules, "PIL", None)
        service = sim_trajectory.SimTrajectoryService(tmp_path)
        with pytest.raises(ValueError, match="RENDER_DEPS_MISSING"):
            service._import_pil()

    def test_render_trace_real_gif_with_installed_dependencies(self, tmp_path: Path) -> None:
        """The trajectory service uses the packages installed for this interpreter."""
        pytest.importorskip("PIL")
        from rosclaw.sim.trajectory import SimTrajectoryService

        service = SimTrajectoryService(tmp_path / "sim")
        plan = service.generate_planar_path(
            shape="star5", center_m=[0.35, 0.25, 0.30], scale_m=0.08
        )
        result = service.simulate_cartesian_trajectory(plan["plan_id"])
        render = service.render_trace(result["trace_id"], format="gif")
        artifact = Path(render["artifact"]["path"])
        assert artifact.exists() and artifact.stat().st_size > 1000
        assert render["artifact"]["frames"] >= 30


