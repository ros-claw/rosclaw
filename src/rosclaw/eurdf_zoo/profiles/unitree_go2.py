"""Unitree Go2 Quadruped — Robot Profile Definition.

Agile 12-DOF quadruped robot with LIDAR and depth cameras.
"""

from rosclaw.runtime.eurdf_loader import EURDFLoader

UNITREE_GO2_PROFILE = EURDFLoader().load("unitree_go2")
EMBODIMENT = UNITREE_GO2_PROFILE.embodiment
SAFETY = UNITREE_GO2_PROFILE.safety
CAPABILITY = UNITREE_GO2_PROFILE.capability
SIMULATION = UNITREE_GO2_PROFILE.simulation
SEMANTIC = UNITREE_GO2_PROFILE.semantic
BENCHMARK = UNITREE_GO2_PROFILE.benchmark
