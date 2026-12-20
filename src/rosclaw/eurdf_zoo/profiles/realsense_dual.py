"""Dual RealSense sensor robot profile.

Example composite body with a head-mounted D405 and a wrist-mounted D435i.
This is a perception-only configuration with no actuators.
"""

from rosclaw.runtime.eurdf_loader import EURDFLoader

REALSENSE_DUAL_PROFILE = EURDFLoader().load("realsense_dual")
EMBODIMENT = REALSENSE_DUAL_PROFILE.embodiment
SAFETY = REALSENSE_DUAL_PROFILE.safety
CAPABILITY = REALSENSE_DUAL_PROFILE.capability
SIMULATION = REALSENSE_DUAL_PROFILE.simulation
SEMANTIC = REALSENSE_DUAL_PROFILE.semantic
BENCHMARK = REALSENSE_DUAL_PROFILE.benchmark
