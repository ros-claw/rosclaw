"""Archive inspection must never start a session or grade hardware."""

import json
from pathlib import Path

import pytest
import yaml

from rosclaw.evolution.hardware.contracts import load_config
from rosclaw.evolution.hardware.evidence import EvidenceManifest, file_sha256
from rosclaw.evolution.hardware.orchestrator import orchestrator_for

CONFIG = Path("configs/acceptance/evo_rps_v1.yaml")
BASELINE = {
    "practice_id": "prac_day_1",
    "rounds": 40,
    "invalid": 2,
    "invalid_rate": 0.05,
    "verified_rate": 0.95,
    "peak_temperature": 45,
    "verify": {"rc": 0},
    "reconcile_rc": 0,
}


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "experiment.yaml"
    cfg = yaml.safe_load(CONFIG.read_bytes())
    for key in ["evidence_root", "practice_root", "trace_root"]:
        cfg["namespace"][key] = str(tmp_path / key)
    path.write_text(yaml.safe_dump(cfg))
    return path


def _manifest(path):
    cfg = load_config(path)
    return EvidenceManifest.open(
        Path(cfg.namespace["evidence_root"]), cfg.experiment_id, cfg.config_hash
    )


def test_report_missing_is_read_only(config):
    with pytest.raises(FileNotFoundError):
        orchestrator_for(config).report()
    assert not (config.parent / "evidence_root").exists()


def test_complete_report_is_only_historical(config):
    manifest = _manifest(config)
    manifest.record("baseline_session", **BASELINE)
    before = manifest.path.read_bytes()
    report = orchestrator_for(config).report()
    assert report["baseline_ok"] is True
    assert report["hardware_qualified"] is False
    assert report["source"] == "ARCHIVE"
    assert report["invalid_rates"] == [0.05]
    assert report["baseline_sessions"] == 1
    assert manifest.path.read_bytes() == before


@pytest.mark.parametrize(
    "changes",
    [
        {"verify": {"rc": False}},
        {"reconcile_rc": False},
        {"reconcile_rc": 1},
        {"rounds": 39},
        {"rounds": True},
        {"practice_id": ""},
        {"practice_id": None},
        {"peak_temperature": 52},
        {"invalid_rate": 3},
        {"verified_rate": "1"},
        {"invalid": -1},
        {"invalid": 45},
        {"invalid_rate": 0},
        {"verify": None},
    ],
)
def test_incomplete_record_never_passes(config, changes):
    manifest = _manifest(config)
    manifest.record("baseline_session", **(BASELINE | changes))
    assert orchestrator_for(config).report()["baseline_ok"] is False


@pytest.mark.parametrize("kind", ["empty", "duplicate", "blocked", "fixture", "missing_prepare"])
def test_non_acceptance(config, kind):
    manifest = _manifest(config)
    if kind == "duplicate":
        manifest.record("baseline_session", **BASELINE)
    if kind == "blocked":
        manifest.record("baseline_blocked", blocked=["camera"])
    if kind == "fixture":
        manifest.record("prepare", dev_mode=True)
    if kind == "missing_prepare":
        manifest.record("prepare_blocked")
    if kind != "empty":
        manifest.record("baseline_session", **BASELINE)
    assert orchestrator_for(config).report()["baseline_ok"] is False


def test_full_file_identity(tmp_path):
    payload = tmp_path / "archive"
    payload.write_bytes(b"0" * (1 << 20) + b"A")
    first = file_sha256(payload)
    payload.write_bytes(b"0" * (1 << 20) + b"B")
    assert first != file_sha256(payload)


@pytest.mark.parametrize(
    "malformed",
    [
        '"schema": "foreign",',
        '"entries": [],',
        '"extra": NaN,',
        '"extra": 1e999,',
        '"experiment_id": "injected",',
    ],
)
def test_duplicate_schema_and_nonfinite(config, malformed):
    manifest = _manifest(config)
    text = manifest.path.read_text()
    manifest.path.write_text("{" + malformed + text[1:])
    with pytest.raises(ValueError):
        orchestrator_for(config).report()


def test_only_legacy_proposals_from_recorded_failures(config, capsys, monkeypatch):
    from rosclaw.evolution.hardware.namespace import ExperimentNamespace

    monkeypatch.setattr(
        ExperimentNamespace,
        "knowledge_store",
        lambda self: pytest.fail("Archive read attempted a write"),
    )
    from argparse import Namespace

    from rosclaw.evolution.hardware.cli import cmd_acceptance_evo_rps_propose

    manifest = _manifest(config)
    manifest.record("baseline_session", **BASELINE)
    args = Namespace(config=config, max_candidates=2)
    assert cmd_acceptance_evo_rps_propose(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["hardware_qualified"] is False
    assert len(result["candidates"]) == 2
    for candidate in result["candidates"]:
        assert candidate["source_failure"] == "2/40 invalid rounds"
        assert candidate["current_regime"] == "UNKNOWN"
    assert not (config.parent / "practice_root").exists()
    assert manifest.path.read_text().count("baseline_session") == 1


@pytest.mark.parametrize(
    "phase", ["prepare", "baseline", "canary", "validate", "distill", "promote", "recurrence"]
)
def test_unbrokered_phases_are_unavailable(phase, tmp_path, capsys):
    from rosclaw.evolution.hardware import cli

    assert (
        cli.dispatch_acceptance_argv(
            ["acceptance", "evo-rps", phase, "--config", str(tmp_path / "does_not_exist")]
        )
        != 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False and result["blocked"] == "DIRECT_HARDWARE_RUNNER_RETIRED"
    assert "rosclawd" in result["message"]
    assert not list(tmp_path.iterdir())


def test_two_recorders_do_not_drop_each_others_entries(tmp_path):
    first, second = [EvidenceManifest.open(tmp_path, "exp", "hash") for _ in range(2)]
    first.record("a", ok=False)
    second.record("b")
    assert [v["kind"] for v in EvidenceManifest.open(tmp_path, "exp", "hash").entries] == ["a", "b"]


@pytest.mark.parametrize(
    "setting",
    [
        {"safety": {"operator_present": False}},
        {"safety": {"operator_present": "false"}},
        {"safety": {"physical_estop_required": False}},
        {"safety": {"experiment_temperature_abort_c": float("nan")}},
        {"safety": {"experiment_temperature_abort_c": True}},
        {"task": {"rounds_per_session": 1.1}},
        {"task": {"rounds_per_session": True}},
        {"task": {"external_visual_critic": False}},
    ],
)
def test_unsafe_archive_contract_cannot_support_a_positive_baseline(config, setting):
    obj = yaml.safe_load(config.read_bytes())
    for k, v in setting.items():
        obj[k].update(v)
    config.write_text(yaml.safe_dump(obj))
    with pytest.raises(ValueError):
        load_config(config)
