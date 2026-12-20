"""Fetch Mobile Manipulator — Robot Profile Definition.

Mobile base + 7-DOF arm with RGB-D camera and laser scanner.
"""

from rosclaw.runtime.eurdf_loader import EURDFLoader

FETCH_ROBOT_PROFILE = EURDFLoader().load("fetch_robot")
EMBODIMENT = FETCH_ROBOT_PROFILE.embodiment
SAFETY = FETCH_ROBOT_PROFILE.safety
CAPABILITY = FETCH_ROBOT_PROFILE.capability
SIMULATION = FETCH_ROBOT_PROFILE.simulation
SEMANTIC = FETCH_ROBOT_PROFILE.semantic
BENCHMARK = FETCH_ROBOT_PROFILE.benchmark
