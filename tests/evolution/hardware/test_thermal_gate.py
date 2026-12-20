"""Thermal window gate tests (§Phase 6 matched start temperature)."""

from __future__ import annotations

import pytest

from rosclaw.evolution.hardware.thermal import wait_for_thermal_window


@pytest.mark.parametrize(
    "sample",
    [
        {"right": 42.0},
        {"left": 42.0},
        {"right": None, "left": 42.0},
        {"right": True, "left": 42},
        {"right": 42, "left": float("nan")},
        {"right": 42, "left": float("-inf")},
        {"right": 42, "left": 42, "error": "disconnected"},
        {"right": 42, "left": "43"},
    ],
)
def test_both_hands_need_valid_evidence(sample):
    result = wait_for_thermal_window(probe=lambda: sample, max_wait_s=0)
    assert result.ok is False


def test_default_probe_never_uses_a_workspace_controller(monkeypatch):
    import subprocess

    def unexpected(*args, **kwargs):
        pytest.fail("legacy serial probe launched")

    monkeypatch.setattr(subprocess, "run", unexpected)
    result = wait_for_thermal_window(max_wait_s=0)
    assert not result.ok
    assert "daemon" in result.reason


def test_in_window_passes_immediately() -> None:
    result = wait_for_thermal_window(
        probe=lambda: {"right": 42.0, "left": 43.0},
        start_max_temp_c=46.0,
        max_wait_s=10.0,
        poll_s=0.01,
    )
    assert result.ok
    assert result.waited_s < 1.0


def test_hot_hands_wait_then_pass() -> None:
    readings = iter(
        [
            {"right": 50.0, "left": 49.0},
            {"right": 47.0, "left": 46.5},
            {"right": 44.0, "left": 43.0},
        ]
    )
    result = wait_for_thermal_window(
        probe=lambda: next(readings),
        start_max_temp_c=46.0,
        max_wait_s=10.0,
        poll_s=0.01,
    )
    assert result.ok
    assert result.temps["right"] == 44.0


def test_timeout_blocks_honestly() -> None:
    result = wait_for_thermal_window(
        probe=lambda: {"right": 52.0, "left": 51.0},
        start_max_temp_c=46.0,
        max_wait_s=0.05,
        poll_s=0.01,
    )
    assert not result.ok
    assert "not reached" in result.reason
    assert result.temps["right"] == 52.0


def test_missing_reading_never_counts_as_cold() -> None:
    result = wait_for_thermal_window(
        probe=lambda: {"right": None, "left": None, "error": "probe failed"},
        start_max_temp_c=46.0,
        max_wait_s=0.05,
        poll_s=0.01,
    )
    assert not result.ok


def test_slow_sample_cannot_reopen_expired_thermal_window(monkeypatch):
    from rosclaw.evolution.hardware import thermal

    readings = iter([2.0, 5.0])
    monkeypatch.setattr(thermal.time, "monotonic", lambda: next(readings))
    result = wait_for_thermal_window(probe=lambda: {"right": 40.0, "left": 41.0}, max_wait_s=1)
    assert not result.ok
