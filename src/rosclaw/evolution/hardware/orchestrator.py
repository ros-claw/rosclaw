"""Read historic RH56 sessions. Offline proposals cannot change a device or release."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .candidates import generate_candidates
from .contracts import EvoRpsConfig, load_config
from .evidence import EvidenceManifest

DEFAULT_CONFIG = Path("configs/acceptance/evo_rps_v1.yaml")


def generation_arm_aborts(
    aborted: list[dict[str, Any]], generation_start: float, arm: str
) -> list[dict[str, Any]]:
    """Aborts in one arm within the CURRENT canary generation only.

    The promotion gate's zero-tolerance protection check must see the
    candidate's own arm AND only the current generation — an abort from
    a previous candidate's generation is not this candidate's protection
    event (found 2026-07-29: cand_004's abort inflated cand_005's
    protection_event to 2; sessions were generation-scoped but the abort
    list was not).
    """
    return [
        entry
        for entry in aborted
        if entry.get("arm") == arm and float(entry.get("recorded_at") or 0.0) >= generation_start
    ]


def _valid(session: dict[str, Any], config: EvoRpsConfig) -> bool:
    def number(key: str, low: float, high: float) -> bool:
        value = session.get(key)
        return type(value) in (float, int) and low <= value <= high

    verify = session.get("verify")
    practice = session.get("practice_id")
    return (
        isinstance(practice, str)
        and bool(practice.strip())
        and type(session.get("rounds")) is int
        and session["rounds"] == config.rounds_per_session
        and type(session.get("invalid")) is int
        and 0 <= session["invalid"] <= session["rounds"]
        and number("invalid_rate", 0, 1)
        and math.isclose(
            session["invalid_rate"], session["invalid"] / session["rounds"], abs_tol=0.0001
        )
        and number("verified_rate", 0, 1)
        and number("peak_temperature", 0, config.temperature_abort_c)
        and session["peak_temperature"] < config.temperature_abort_c
        and isinstance(verify, dict)
        and all(
            type(rc) is int and rc == 0 for rc in (verify.get("rc"), session.get("reconcile_rc"))
        )
    )


class EvoRpsOrchestrator:
    """Legacy archive reader. Resolves only the manifest under the configured root."""

    def __init__(self, config: EvoRpsConfig) -> None:
        self.config = config

    def report(self, *, include_sessions: bool = False) -> dict[str, Any]:
        cfg = self.config
        manifest = EvidenceManifest.read(
            Path(cfg.namespace["evidence_root"]).expanduser(), cfg.experiment_id, cfg.config_hash
        )
        baseline = manifest.by_kind("baseline_session")
        blocked = [
            e["kind"]
            for e in manifest.entries
            if e["kind"] in ("baseline_blocked", "prepare_blocked")
        ]
        if (
            cfg.allow_fixture_execution
            or cfg.allow_mock_camera
            or any(
                e.get(key, False) is not False
                for e in manifest.entries
                for key in ("dev_mode", "mock_used", "fixture")
            )
        ):
            blocked.append("NON_PHYSICAL_SOURCE")
        if not baseline:
            blocked.append("MISSING_BASELINE")
        elif not all(_valid(row, cfg) for row in baseline):
            blocked.append("INVALID_BASELINE")
        elif len({row["practice_id"] for row in baseline}) != len(baseline):
            blocked.append("DUPLICATE_SESSION")
        return {
            "experiment_id": cfg.experiment_id,
            "config_hash": cfg.config_hash,
            "manifest": manifest.summary(),
            "source": "ARCHIVE",
            "hardware_qualified": False,
            "baseline_sessions": len(baseline),
            "baseline_ok": not blocked,
            "ok": not blocked,
            "invalid_rates": [s.get("invalid_rate") for s in baseline],
            "peak_temperatures": [s.get("peak_temperature") for s in baseline],
            "blocked": blocked,
            **({"sessions": baseline} if include_sessions else {}),
        }

    def propose(self, *, max_candidates: int) -> dict[str, Any]:
        report = self.report(include_sessions=True)
        sessions = report.pop("sessions")
        if not report["ok"]:
            return report
        latest = sessions[-1]
        if not latest["invalid"]:
            return {**report, "ok": False, "blocked": ["NO_RECORDED_FAILURE"]}
        candidates = generate_candidates(
            self.config,
            max_candidates=max_candidates,
            source_failure=f"{latest['invalid']}/{latest['rounds']} invalid rounds",
            current_regime="UNKNOWN",
        )
        return {
            **report,
            "baseline_practice_id": latest["practice_id"],
            "candidates": [c.to_record() for c in candidates],
        }


def orchestrator_for(config_path: str | Path | None = None) -> EvoRpsOrchestrator:
    return EvoRpsOrchestrator(load_config(config_path or DEFAULT_CONFIG))
