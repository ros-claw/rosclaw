"""Structural contracts for optional embodied memory adapters."""

from typing import Protocol, runtime_checkable


@runtime_checkable
class WorldObjectLike(Protocol):
    obj_id: str


@runtime_checkable
class PoseLike(Protocol):
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]


@runtime_checkable
class Vec3Like(Protocol):
    x: float
    y: float
    z: float


@runtime_checkable
class TemporalIntervalLike(Protocol):
    start: float
    end: float


@runtime_checkable
class PermanenceReportLike(Protocol):
    report_id: str


@runtime_checkable
class MemoryAtomLike(Protocol):
    atom_id: str
