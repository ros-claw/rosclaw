"""Offline worker regressions. Do not require torch or LeRobot in core."""

import json
import sys
from types import SimpleNamespace

import pytest

from rosclaw.integrations.lerobot import dataset_report as reports
from rosclaw.integrations.lerobot import dataset_worker_main as worker
from rosclaw.integrations.lerobot.dataset_worker_runner import LeRobotDatasetWorkerRunner
from rosclaw.integrations.lerobot.dataset_worker_schema import (
    DatasetValidationConfig,
    DatasetWorkerRequest,
)


@pytest.fixture
def dataset(monkeypatch):
    records = [{"action": 1}]
    monkeypatch.setitem(
        sys.modules,
        "lerobot.datasets.lerobot_dataset",
        SimpleNamespace(LeRobotDataset=lambda *a, **kw: records),
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return records


@pytest.mark.parametrize("op", ["validate_dataset", "smoke_dataloader"])
def test_failed_batch_reaches_worker_exit_and_validation(monkeypatch, tmp_path, dataset, op):
    monkeypatch.setattr(worker, "_runtime_info", lambda: {})
    monkeypatch.setattr(worker, "_run_dataloader_smoke", lambda *a: {"dataloader_ok": False})
    req, out = tmp_path / "request.json", tmp_path / "result.json"
    req.write_text(
        json.dumps(
            {
                "op": op,
                "output_dir": str(tmp_path),
                "repo_id": "local/test",
                "validation": {"dataloader": True},
            }
        )
    )
    assert worker.main(["--request-json", str(req), "--output-json", str(out)]) == 1
    result = json.loads(out.read_text())
    assert result["op"] == op and result["status"] == "error"
    assert result["error"] == result["validation"]["error"]
    assert result["error"]["code"] == "dataloader_smoke_failed"


@pytest.mark.parametrize("indices", [[1], [-1], [0, 3], [False]])
def test_invalid_samples_do_not_validate(tmp_path, dataset, indices):
    result = worker._validate_dataset(tmp_path, "local/test", {"sample_indices": indices}, 1, 1)
    assert result["load_ok"] and not result["index_ok"]
    assert result["error"]["code"] == "dataset_index_failed"


def test_truncated_export_is_rejected(tmp_path, dataset):
    result = worker._validate_dataset(tmp_path, "local/test", {}, 2, 1)
    assert result["error"]["code"] == "dataset_count_mismatch"


def test_skipped_reload_does_not_claim_evidence(tmp_path):
    result = worker._validate_dataset(tmp_path, "local/test", {"load_after_write": False}, 1, 1)
    assert not result["load_ok"] and not result["index_ok"]


@pytest.mark.parametrize(
    "validation",
    [
        {},
        {"load_ok": "false", "index_ok": True},
        {"load_ok": True, "index_ok": False},
        {"load_ok": True, "index_ok": True, "dataloader_ok": False},
    ],
)
def test_old_success_without_valid_readback_is_not_validated(monkeypatch, validation):
    report = reports.DatasetExportReport(status="ok", validation=validation)
    monkeypatch.setattr(reports, "read_latest_dataset_export_report", lambda: report)
    assert reports.get_dataset_export_validation_status()["state"] != "validated"


def test_missing_requested_batch_cannot_publish_sidecars(
    monkeypatch, tmp_path, fake_dataset_worker_script
):
    runner = LeRobotDatasetWorkerRunner()
    monkeypatch.setattr(runner, "worker_script", fake_dataset_worker_script)
    monkeypatch.setattr(runner, "_resolve_runtime", lambda: (sys.executable, None))
    request = DatasetWorkerRequest(
        op="export_dataset",
        output_dir=str(tmp_path),
        repo_id="local/test",
        validation=DatasetValidationConfig(dataloader=True),
    )
    response = runner.run(request)
    assert not response.ok
    assert response.error_code() == "dataloader_smoke_failed"
    assert not response.sidecar_files


def test_failed_cache_read_propagates_through_export_response(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise OSError("Read-only cache")

    monkeypatch.setattr(worker, "_runtime_info", lambda: {})
    monkeypatch.setitem(
        sys.modules, "lerobot.datasets.lerobot_dataset", SimpleNamespace(LeRobotDataset=fail)
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    validation = worker._validate_dataset(tmp_path, "local/test", {}, 1, 1)
    response = worker._dataset_response(
        "export_dataset", str(tmp_path), "local/test", validation=validation
    )
    assert response["status"] == "error"
    assert response["error"]["code"] == "dataset_load_failed"
    assert "Read-only cache" in response["error"]["message"]
    assert response["validation"]["load_ok"] is False


def test_worker_cache_is_local_by_default_and_respects_explicit_path(monkeypatch, tmp_path):
    runner = LeRobotDatasetWorkerRunner()
    runner._temp_dir = tmp_path
    request = DatasetWorkerRequest(op="validate_dataset")
    monkeypatch.delenv("HF_DATASETS_CACHE", raising=False)
    assert runner._build_env(request, None)["HF_DATASETS_CACHE"] == str(tmp_path / "datasets")
    monkeypatch.setenv("HF_DATASETS_CACHE", "/configured")
    assert runner._build_env(request, None)["HF_DATASETS_CACHE"] == "/configured"


@pytest.mark.parametrize("source", ["policy", "Policy", "CORRECTED", "5", "unknown", "87"])
def test_action_source_uses_the_same_codes_in_worker_and_sidecar(source):
    from rosclaw.integrations.lerobot.dataset_vocab import build_rosclaw_vocab, encode

    sidecar = build_rosclaw_vocab(["safety", "failure", "intervention", "action"])
    assert sidecar.vocabularies == worker.DEFAULT_VOCAB
    action = sidecar.vocabularies["rosclaw.action.source"]
    assert worker._encode_label(source, action) == encode(source, action)
    assert encode("CORRECTED", action) != 0
    assert encode("NONE", sidecar.vocabularies["rosclaw.intervention.source"]) != 0


def test_worker_preserves_every_camera_at_its_own_resolution(tmp_path):
    from PIL import Image

    for camera, size in [("front", (4, 2)), ("side", (3, 5))]:
        Image.new("RGB", size).save(tmp_path / f"{camera}.png")
    frame = {"observation": {"images": {"front": "front.png", "side": "side.png"}}}
    episode = {"frames": [frame]}
    features = worker._infer_features(episode, tmp_path, [])
    assert features["observation.images.front"]["shape"] == [2, 4, 3]
    assert features["observation.images.side"]["shape"] == [5, 3, 3]
    episode["frames"].append({"observation": {"images": {"front": "front.png"}}})
    with pytest.raises(worker._WorkerError, match="side"):
        worker._infer_features(episode, tmp_path, [])


@pytest.mark.parametrize("value", [True, -1, 2, "false", None])
def test_contact_channels_cannot_be_inferred_from_truthiness(tmp_path, value):
    from rosclaw.integrations.lerobot.practice_normalizer import NormalizationError, NormalizedFrame

    entry = {"observation": {"contact": [value]}}
    features = {"observation.contact": {"shape": [1]}}
    if value is True:
        assert NormalizedFrame.from_dict(entry).contact == [True]
    else:
        with pytest.raises(NormalizationError, match="contact"):
            NormalizedFrame.from_dict(entry)
        with pytest.raises(worker._WorkerError, match="contact"):
            worker._build_lerobot_frame(entry, tmp_path, features, "task", False, [], {})
    frame = worker._build_lerobot_frame({}, tmp_path, features, "task", False, [], {})
    assert frame["observation.contact"].tolist() == [-1]


@pytest.mark.parametrize("values", [None, [], [1], [1, 2, 3]])
def test_worker_rejects_missing_or_changed_telemetry_before_writing(tmp_path, values, monkeypatch):
    monkeypatch.setattr(worker, "_runtime_info", lambda: {})
    episode = tmp_path / "episode.json"
    data = {"frames": [{"observation": {"motor_current": v}} for v in (values, [1, 2])]}
    episode.write_text(json.dumps(data))
    out = tmp_path / "dataset"
    result = worker._op_export_dataset({
        "normalized_episode_path": str(episode), "output_dir": str(out),
        "repo_id": "local/test", "profile": "physical", "features": {"missing_policy": "error"},
    })
    assert result["status"] == "error" and not out.exists()
    assert result["error"]["code"] == ("motor_current_dim_mismatch" if values else "telemetry_missing")
    assert "motor_current" in result["error"]["message"]


def test_physical_profile_requires_at_least_one_telemetry_stream(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "_runtime_info", lambda: {})
    episode = tmp_path / "episode.json"
    episode.write_text(json.dumps({"frames": [{"observation": {"state": [1]}, "action": [1]}]}))
    output = tmp_path / "out"
    result = worker._op_export_dataset({
        "normalized_episode_path": str(episode), "output_dir": str(output),
        "repo_id": "local/test", "profile": "physical",
    })
    assert result["status"] == "error" and not output.exists()
    assert result["error"]["code"] == "telemetry_missing"
