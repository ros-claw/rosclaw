"""The dataset writer cannot take ownership of existing files."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rosclaw.integrations.lerobot.dataset_worker_main import _op_export_dataset
from rosclaw.integrations.lerobot.dataset_worker_runner import LeRobotDatasetWorkerRunner


@pytest.mark.parametrize("case", ["exists", "link", "bool", "fractional", "zero", "infinite"])
def test_worker_rechecks_output_and_rate(tmp_path, monkeypatch, case):
    source = tmp_path / "normalized.json"
    source.write_text(json.dumps({"frames": [{"observation": {"state": [1]}, "action": [1]}]}))
    output = tmp_path / "output"
    if case == "exists":
        output.mkdir()
        (output / "important.txt").write_text("original")
    if case == "link":
        output.symlink_to(tmp_path / "elsewhere")
    rates = {"bool": True, "fractional": 1.25, "zero": 0, "infinite": float("inf")}
    called = []
    monkeypatch.setitem(
        sys.modules, "lerobot.datasets.lerobot_dataset",
        SimpleNamespace(LeRobotDataset=SimpleNamespace(create=lambda **kw: called.append(kw))),
    )
    response = _op_export_dataset({
        "normalized_episode_path": str(source), "output_dir": str(output),
        "repo_id": "local/fixture", "fps": rates.get(case, 10),
    })
    if case == "exists":
        assert (output / "important.txt").read_text() == "original"
    assert not called
    assert response["status"] == "error"
    assert response["error"]["code"] == ("dataset_fps_invalid" if case in rates else "dataset_output_exists")


@pytest.mark.parametrize("reference", ["../photo.png", "normalized_episode.json", "absolute", "alias"])
def test_staged_photos_do_not_control_worker_filenames(tmp_path, reference):
    original = tmp_path / "recording" / "session"
    original.mkdir(parents=True)
    stage = tmp_path / "stage"
    stage.mkdir()
    image = original.parent / "photo.png"
    image.write_bytes(b"photo")
    if reference == "absolute":
        reference = str(image)
    elif reference == "alias":
        (original / "alias").symlink_to(image)
    elif reference == "normalized_episode.json":
        (original / reference).write_bytes(b"photo")
    other = tmp_path / "photo.png"
    other.write_bytes(b"keep")
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps({
        "metadata": {"source_dir": str(original)},
        "frames": [{"observation": {"images": {"front": reference, "again": reference}}}],
    }))
    runner = LeRobotDatasetWorkerRunner()
    runner._temp_dir = stage
    if reference == "alias":
        with pytest.raises((OSError, ValueError)):
            runner._copy_normalized_bundle(str(manifest))
        return
    staged = runner._copy_normalized_bundle(str(manifest))
    assert other.read_bytes() == b"keep"
    data = json.loads(staged.read_bytes())
    photos = data["frames"][0]["observation"]["images"]
    assert photos["front"] == photos["again"]
    assert not Path(photos["front"]).is_absolute()
    assert (stage / photos["front"]).resolve().is_relative_to(stage)
    assert (stage / photos["front"]).read_bytes() == b"photo"
    assert data["metadata"]["source_dir"] == str(stage)


@pytest.mark.parametrize("case", ["same_second", "competing_report", "linked_report", "outside_pointer"])
def test_export_report_publish_does_not_rewrite_history(tmp_path, monkeypatch, case):
    from datetime import datetime

    from rosclaw.integrations.lerobot import dataset_report as reports

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "home"))
    instant = datetime.fromisoformat("2026-03-01T10:00:00+00:00")
    monkeypatch.setattr(reports, "datetime", SimpleNamespace(now=lambda zone: instant))
    report = reports.DatasetExportReport(status="ok", target={"repo_id": "local/trial"})
    archive = reports.get_dataset_export_dir()
    output = tmp_path / "first"
    other = tmp_path / "unrelated"
    if case == "outside_pointer":
        archive.mkdir(parents=True)
        other.write_text(json.dumps(report.to_dict()))
        (archive / "latest.json").symlink_to(other)
        assert reports.read_latest_dataset_export_report() is None
        return
    if case == "linked_report":
        output.mkdir()
        other.write_bytes(b"keep")
        (output / "rosclaw_export_report.json").symlink_to(other)
        with pytest.raises(FileExistsError):
            reports.write_dataset_export_report(report, output)
        assert other.read_bytes() == b"keep"
        return
    written = reports.write_dataset_export_report(report, output)
    report.status = "error"
    if case == "competing_report":
        with pytest.raises(FileExistsError):
            reports.write_dataset_export_report(report, output)
        assert json.loads(written.read_bytes())["status"] == "ok"
        return
    reports.write_dataset_export_report(report, tmp_path / "second")
    assert reports.read_latest_dataset_export_report().status == "error"
    assert sorted(
        json.loads(p.read_bytes())["status"] for p in archive.glob("*.json") if p.name != "latest.json"
    ) == ["error", "ok"]
