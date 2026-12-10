"""Source-stream export regressions through the Practice normalization and CLI."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from rosclaw.cli import main
from rosclaw.integrations.lerobot.dataset_worker_main import _build_lerobot_frame
from rosclaw.integrations.lerobot.practice_normalizer import (
    NormalizationError,
    normalize_practice_episode,
)

EXAMPLE = Path(__file__).parents[2] / "examples/practice/async_physical_episode"


@pytest.fixture
def episode_dir(tmp_path):
    return shutil.copytree(EXAMPLE, tmp_path / "episode")


def _records(episode_dir, name):
    path = episode_dir / "streams" / f"{name}.jsonl"
    return path, [json.loads(line) for line in path.read_text().splitlines()]


def _write_records(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def test_normalizes_async_episode_without_fabricating_labels():
    episode = normalize_practice_episode(EXAMPLE)
    assert episode.episode_id == "async_physical_episode_000001"
    assert episode.fps == 10
    assert len(episode.frames) == 11
    frame = episode.frames[4]
    assert frame.frame_index == 4
    assert frame.timestamp == pytest.approx(0.4)
    assert frame.observation_state == pytest.approx([0.4, 0.8, 1.2])
    assert frame.action == [4]
    assert frame.observation_images == {"front": "frames/front/000012.png"}
    assert frame.source_timestamp_ns is None
    assert frame.success is None
    assert frame.contact is None
    assert episode.frames[5].contact == [True]


def test_dry_run_reports_measured_and_unknown_timing(capsys, monkeypatch, tmp_path):
    output = tmp_path / "no-dataset"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rosclaw",
            "practice",
            "export",
            "--format",
            "lerobot",
            "--writer",
            "real",
            "--episode",
            str(EXAMPLE),
            "--output",
            str(output),
            "--profile",
            "physical",
            "--dry-run",
            "--json",
        ],
    )
    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["num_frames"] == 11
    assert report["features"]["observation.images.front"]["dtype"] == "image"
    assert report["synchronization"]["input_mode"] == "source_streams"
    assert report["synchronization"]["level"] == "assumed_shared_clock"
    assert report["synchronization"]["clock_mappings_valid"] is False
    assert report["synchronization"]["written_frames"] == 11
    assert report["missingness"]["missing_frames_by_feature"] == {"observation.contact": 8}
    assert not output.exists()


def test_rejects_unknown_clock_even_when_it_is_the_only_domain(episode_dir):
    for path in (episode_dir / "streams").glob("*.jsonl"):
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for record in records:
            record["clock_domain"] = "unknown"
        _write_records(path, records)
    with pytest.raises(NormalizationError) as rejected:
        normalize_practice_episode(episode_dir)
    assert rejected.value.code == "source_clock_unknown"


def test_rejects_mixed_target_and_unmapped_source_clock(episode_dir):
    path, records = _records(episode_dir, "action")
    for record in records:
        record["clock_domain"] = "episode_time"
    _write_records(path, records)
    with pytest.raises(NormalizationError) as rejected:
        normalize_practice_episode(episode_dir)
    assert rejected.value.code == "clock_mapping_missing"


def test_uses_explicit_mixed_clock_offset_and_reports_fit(episode_dir):
    path, records = _records(episode_dir, "action")
    for record in records:
        record["clock_domain"] = "episode_time"
    _write_records(path, records)
    path, records = _records(episode_dir, "camera_front")
    for record in records:
        record["source_timestamp_ns"] += 250_000_000
    _write_records(path, records)
    path = episode_dir / "clock_sync.json"
    path.write_text(
        json.dumps(
            {
                "target_clock": "episode_time",
                "mappings": [
                    {
                        "source_clock": "monotonic",
                        "target_clock": "episode_time",
                        "model": "offset",
                        "offset_ns": -250_000_000,
                        "fit_rmse_ns": 2_000,
                    }
                ],
            }
        )
    )
    episode = normalize_practice_episode(episode_dir)
    assert episode.frames[0].observation_images["front"] == "frames/front/000000.png"
    assert episode.frames[0].observation_state == pytest.approx([0.25, 0.5, 0.75])
    assert (
        episode.source_alignment["clock_mappings"]["mappings"]["monotonic"]["fit_rmse_ns"] == 2_000
    )


def test_required_action_gap_cannot_be_filled_with_unobserved_action(episode_dir):
    path, records = _records(episode_dir, "action")
    records[5]["valid"] = False
    _write_records(path, records)
    with pytest.raises(NormalizationError) as rejected:
        normalize_practice_episode(episode_dir, missing_policy="fill-last")
    assert rejected.value.code == "sync_required_feature_missing"


def test_drop_cannot_compress_an_interior_time_gap(episode_dir):
    (episode_dir / "streams" / "contact.jsonl").unlink()
    path, records = _records(episode_dir, "action")
    records[5]["valid"] = False
    _write_records(path, records)
    with pytest.raises(NormalizationError) as rejected:
        normalize_practice_episode(episode_dir, missing_policy="drop-frame")
    assert rejected.value.code == "sync_noncontiguous_frames"


def test_async_contact_encoding_distinguishes_unknown_from_false():
    features = {"observation.contact": {"shape": [1]}}
    for observation, expected in [
        ({}, [-1]),
        ({"contact": [False]}, [0]),
        ({"contact": [True]}, [1]),
    ]:
        frame = _build_lerobot_frame(
            {"observation": observation},
            EXAMPLE,
            features,
            "test",
            False,
            [],
            {},
            source_aligned=True,
        )
        assert frame["observation.contact"].tolist() == expected


def test_rejects_source_image_outside_episode(episode_dir):
    path, records = _records(episode_dir, "camera_front")
    records[0]["path"] = "../chapter.png"
    _write_records(path, records)
    with pytest.raises(NormalizationError) as rejected:
        normalize_practice_episode(episode_dir)
    assert rejected.value.code == "source_asset_outside_episode"


def test_rejects_invalid_timestamp_type_with_machine_readable_error(episode_dir):
    path, records = _records(episode_dir, "action")
    records[0]["source_timestamp_ns"] = True
    _write_records(path, records)
    with pytest.raises(NormalizationError) as rejected:
        normalize_practice_episode(episode_dir)
    assert rejected.value.code == "source_timestamp_invalid"


def test_rejects_excessive_canonical_frame_count(episode_dir):
    with pytest.raises(NormalizationError) as rejected:
        normalize_practice_episode(episode_dir, fps=1_000_000)
    assert rejected.value.code == "timeline_frame_limit"


def test_evidence_records_written_image_path_and_digest(episode_dir):
    episode = normalize_practice_episode(episode_dir)
    alignment = episode.source_alignment
    assert alignment["written_image_assets"]["front"][4] == "frames/front/000012.png"
    size = (episode_dir / "frames/front/000012.png").stat().st_size
    assert size > 0
    assert len(alignment["source_sha256"]["frames/front/000012.png"]) == 64


def test_source_export_does_not_replace_existing_output(capsys, monkeypatch, episode_dir, tmp_path):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rosclaw",
            "lerobot",
            "export-dataset",
            "--episode",
            str(episode_dir),
            "--output",
            str(episode_dir),
            "--repo-id",
            "local/rosclaw_test",
            "--json",
        ],
    )
    assert main() == 1
    report = json.loads(capsys.readouterr().out)
    assert report["error"]["code"] == "source_export_output_exists"
    assert (episode_dir / "episode.json").is_file()


def test_report_distinguishes_trimmed_frames_from_missing_data(episode_dir):
    (episode_dir / "streams" / "contact.jsonl").unlink()
    path, records = _records(episode_dir, "camera_front")
    records[0]["valid"] = False
    _write_records(path, records)
    episode = normalize_practice_episode(episode_dir, missing_policy="drop-frame")
    assert len(episode.frames) == 10
    assert episode.frames[0].timestamp == 0.0
    assert episode.frames[0].episode_time_sec == pytest.approx(0.1)
    assert episode.source_alignment["written_canonical_indices"] == list(range(1, 11))
    assert episode.source_alignment["dropped_canonical_indices"] == [0]
    assert episode.source_alignment["missingness"]["missing_frames_by_feature"] == {
        "observation.images.front": 1
    }


def test_source_bundle_rejects_linked_stream(episode_dir, tmp_path):
    path = episode_dir / "streams/action.jsonl"
    external = tmp_path / "other.jsonl"
    path.rename(external)
    path.symlink_to(external)
    with pytest.raises(NormalizationError) as rejected:
        normalize_practice_episode(episode_dir)
    assert rejected.value.code == "source_asset_outside_episode"


def test_source_export_failure_does_not_write_into_a_competing_output(
    capsys,
    monkeypatch,
    tmp_path,
):
    from rosclaw.integrations.lerobot.dataset_worker_schema import (
        DatasetWorkerError,
        DatasetWorkerResponse,
    )

    output_path = tmp_path / "race-output"

    def competing_export(**_kwargs):
        output_path.mkdir()
        (output_path / "existing.txt").write_text("claimed by a different export")
        return DatasetWorkerResponse(
            op="export_dataset",
            status="error",
            output_dir=str(output_path),
            repo_id="local/rosclaw_test",
            error=DatasetWorkerError(
                code="source_export_output_exists",
                message="Output already exists",
            ),
        )

    monkeypatch.setattr("rosclaw.integrations.lerobot.cli.run_dataset_export", competing_export)
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rosclaw",
            "lerobot",
            "export-dataset",
            "--episode",
            str(EXAMPLE),
            "--output",
            str(output_path),
            "--repo-id",
            "local/rosclaw_test",
            "--json",
        ],
    )
    assert main() == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "source_export_output_exists"
    assert [path.name for path in output_path.iterdir()] == ["existing.txt"]
