"""Intel RealSense D405 — sensor robot profile.

Short-range RGB-D camera imported from realsense-ros.
"""

from rosclaw.runtime.eurdf_loader import EURDFLoader

REALSENSE_D405_PROFILE = EURDFLoader().load("realsense_d405")
EMBODIMENT = REALSENSE_D405_PROFILE.embodiment
SAFETY = REALSENSE_D405_PROFILE.safety
CAPABILITY = REALSENSE_D405_PROFILE.capability
SIMULATION = REALSENSE_D405_PROFILE.simulation
SEMANTIC = REALSENSE_D405_PROFILE.semantic
BENCHMARK = REALSENSE_D405_PROFILE.benchmark
