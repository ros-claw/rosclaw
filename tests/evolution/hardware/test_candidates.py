"""AUTO bounded candidate generation tests (PR-EVO-HW-3, §7.12/§Phase 4)."""

from __future__ import annotations

import pytest

from rosclaw.evolution.hardware.candidates import (
    CANDIDATE_TEMPLATE,
    MAX_CANDIDATES,
    CandidateError,
    generate_candidates,
)
from rosclaw.evolution.hardware.contracts import load_config

CONFIG_PATH = "configs/acceptance/evo_rps_v1.yaml"


def _config():
    return load_config(CONFIG_PATH)


def test_template_candidates_all_in_space() -> None:
    config = _config()
    candidates = generate_candidates(
        config,
        source_failure="右手 剪刀 joint_not_reached 失败 恢复",
        current_regime="THERMAL_DRIFT",
    )
    assert len(candidates) <= MAX_CANDIDATES
    assert len(candidates) >= len(CANDIDATE_TEMPLATE)
    for candidate in candidates:
        assert config.candidate_space.validate_candidate(candidate.changes) == []
        assert candidate.constraints["no_servo_speed_change"] is True
        assert candidate.constraints["no_trajectory_change"] is True
        assert candidate.constraints["max_round_duration_ms"] == 20000
        assert candidate.source_failure
        assert candidate.current_regime == "THERMAL_DRIFT"
        assert candidate.candidate_id.startswith("cand_evo_rps_2026_01_")


def test_c0_is_the_empty_baseline_identity() -> None:
    candidates = generate_candidates(_config(), source_failure="f", current_regime="r")
    assert candidates[0].changes == {}


def test_cooldown_class_never_stacks() -> None:
    candidates = generate_candidates(_config(), source_failure="f", current_regime="r")
    for candidate in candidates:
        active = [
            name
            for name in ("inter_round_cooldown_sec", "cooldown_every_n_rounds")
            if candidate.changes.get(name)
        ]
        assert len(active) <= 1, f"cooldown stacking in {candidate.changes}"


def test_max_candidates_cap_enforced() -> None:
    with pytest.raises(CandidateError, match="explainable"):
        generate_candidates(_config(), source_failure="f", current_regime="r", max_candidates=99)


def test_candidate_ids_are_deterministic() -> None:
    config = _config()
    a = generate_candidates(config, source_failure="f", current_regime="r")
    b = generate_candidates(config, source_failure="f", current_regime="r")
    assert [c.candidate_id for c in a] == [c.candidate_id for c in b]


def test_template_is_restricted_to_configured_options_and_forbidden_fields():
    from dataclasses import replace

    from rosclaw.evolution.hardware.contracts import CandidateSpace

    cfg = replace(_config(), candidate_space=CandidateSpace(inter_round_cooldown_sec=(0, 6)))
    candidates = generate_candidates(cfg, source_failure="f", current_regime="UNKNOWN")
    assert [x.changes for x in candidates] == [{}, {"inter_round_cooldown_sec": 6}]


def test_numeric_alternatives_do_not_duplicate_template():
    from dataclasses import replace

    cfg = _config()
    choices = replace(
        cfg.candidate_space,
        neutral_pose_between_blocks=(False,),
        rehome_between_blocks=(False,),
        cooldown_every_n_rounds=(0,),
        telemetry_hz=(5,),
    )
    candidates = generate_candidates(
        replace(cfg, candidate_space=choices), source_failure="f", current_regime="r"
    )
    assert len(candidates) == 4
    assert {c.changes.get("inter_round_cooldown_sec", 0) for c in candidates} == {0, 2, 4, 6}
