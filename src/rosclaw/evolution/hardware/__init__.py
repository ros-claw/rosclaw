"""Offline hardware evidence analysis and candidate evaluation."""

from .contracts import (
    BLOCKED_PHYSICAL_PERCEPTION_UNAVAILABLE,
    CandidateSpace,
    EvoRpsConfig,
    ValidationError,
    load_config,
)
from .evidence import EvidenceManifest
from .namespace import ExperimentNamespace
from .preflight import PreflightReport, run_preflight

__all__ = [
    "BLOCKED_PHYSICAL_PERCEPTION_UNAVAILABLE",
    "CandidateSpace",
    "EvidenceManifest",
    "EvoRpsConfig",
    "ExperimentNamespace",
    "PreflightReport",
    "ValidationError",
    "load_config",
    "run_preflight",
]
