"""Franka Emika Panda — Robot Profile Definition.

Collaborative 7-DOF torque-controlled manipulator.
"""

from rosclaw.runtime.eurdf_loader import EURDFLoader

FRANKA_PANDA_PROFILE = EURDFLoader().load("franka_panda")
EMBODIMENT = FRANKA_PANDA_PROFILE.embodiment
SAFETY = FRANKA_PANDA_PROFILE.safety
CAPABILITY = FRANKA_PANDA_PROFILE.capability
SIMULATION = FRANKA_PANDA_PROFILE.simulation
SEMANTIC = FRANKA_PANDA_PROFILE.semantic
BENCHMARK = FRANKA_PANDA_PROFILE.benchmark
