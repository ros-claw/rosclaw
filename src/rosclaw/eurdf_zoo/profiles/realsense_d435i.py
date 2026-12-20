"""Intel RealSense D435i — sensor robot profile.

RGB-D camera with integrated IMU imported from realsense-ros.
"""

from rosclaw.runtime.eurdf_loader import EURDFLoader

REALSENSE_D435I_PROFILE = EURDFLoader().load("realsense_d435i")
EMBODIMENT = REALSENSE_D435I_PROFILE.embodiment
SAFETY = REALSENSE_D435I_PROFILE.safety
CAPABILITY = REALSENSE_D435I_PROFILE.capability
SIMULATION = REALSENSE_D435I_PROFILE.simulation
SEMANTIC = REALSENSE_D435I_PROFILE.semantic
BENCHMARK = REALSENSE_D435I_PROFILE.benchmark
