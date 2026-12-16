"""CI must check cached archives and stage every model used by the release gate."""

import runpy
from pathlib import Path

import pytest

mm = pytest.importorskip("mujoco_menagerie")
ROOT = Path(__file__).resolve().parents[2]
PREPARE = ROOT / ".github/actions/menagerie/prepare.py"


def test_regression_assets_match_qualification_matrix():
    release = runpy.run_path(str(ROOT / "tests/sim/test_release_qualification.py"))
    small = runpy.run_path(str(ROOT / "tests/sim/test_menagerie.py"))
    expected = {small["SMALL_MODEL"], *release["REPRESENTATIVE"].values()}
    assert set(runpy.run_path(str(PREPARE))["MODELS"]) == expected


def test_invalid_archive_cannot_reach_extraction(tmp_path, monkeypatch):
    import subprocess

    prepare = runpy.run_path(str(PREPARE))
    name = prepare["MODELS"][0]
    archive = tmp_path / mm.get(name).asset
    archive.write_bytes(b"broken cache")

    def corrupt_download(args, *, check):
        assert check
        Path(args[args.index("--output") + 1]).write_bytes(b"incomplete download")

    monkeypatch.setattr(subprocess, "run", corrupt_download)
    monkeypatch.setattr(mm, "prefetch", lambda *a, **k: pytest.fail("unexpected extraction"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        prepare["prepare"](tmp_path)
    assert archive.read_bytes() == b"broken cache"
