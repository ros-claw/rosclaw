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
