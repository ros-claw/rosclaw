"""MuJoCo simulation and replay for the optional ROSClaw Sandbox."""

from rosclaw.sandbox.backends.registry import SandboxPlugin

from .reach import run_physics_reach
from .rollout import MujocoCpuBackend
from .session import MujocoSession, model_zoo_path

PLUGIN = SandboxPlugin(
    session=MujocoSession,
    model_zoo=model_zoo_path,
    trajectory_backend=MujocoCpuBackend,
    run_reach=run_physics_reach,
)
