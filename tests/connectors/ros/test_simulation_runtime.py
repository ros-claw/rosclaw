"""Exercise the acceptance daemon's storage and provenance boundaries without ROS."""

import hashlib
import json
from pathlib import Path

import pytest

from integrations.ros_probe.acceptance import daemon
from rosclaw import version_diag
from rosclaw.core.runtime import Runtime


@pytest.mark.parametrize("kind", ["navigation_only", "governed_navigation", "passive_observation"])
def test_sim_navigation_has_no_database_or_unrelated_body(tmp_path, kind, monkeypatch):
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://operator@localhost/live")
    monkeypatch.setenv("ROSCLAW_SIM_SEEKDB_URL", "seekdb://operator@localhost/archive")
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "home"))

    def unexpected(*args):
        pytest.fail("navigation initialized a data plane or another simulator")

    monkeypatch.setattr(Runtime, "_create_data_plane", unexpected)
    monkeypatch.setattr(Runtime, "_setup_sandbox", unexpected)
    config = daemon.simulation_config(tmp_path, {"body_id": "mobile", "executor_kind": kind})
    assert config.default_eurdf_robot is None
    assert config.storage.structured.dsn is None
    assert config.enable_memory is False
    runtime = Runtime(config)
    runtime.initialize()
    runtime.start()
    try:
        assert runtime.memory is None
        assert not list(tmp_path.rglob("memory.sqlite"))
    finally:
        runtime.stop()


def test_sim_coverage_requires_an_explicit_isolated_seekdb(tmp_path, monkeypatch):
    monkeypatch.setenv("ROSCLAW_SEEKDB_URL", "seekdb://operator@localhost/live")
    monkeypatch.delenv("ROSCLAW_SIM_SEEKDB_URL", raising=False)
    cfg = {"body_id": "mobile", "mission_id": "journey", "record_verified_mission": True}
    for value in (
        None,
        "sqlite:///memory",
        "seekdb://user:fake_secret@localhost/",
        "mysql://other:fake_secret@127.0.0.1:2881/live",
        "seekdb://sim@outside/disposable",
    ):
        if value:
            monkeypatch.setenv("ROSCLAW_SIM_SEEKDB_URL", value)
        with pytest.raises(ValueError, match="ROSCLAW_SIM_SEEKDB_URL") as exc:
            daemon.simulation_config(tmp_path, cfg)
        assert "fake_secret" not in str(exc.value)
    url = "seekdb://fixture@localhost:2881/disposable"
    monkeypatch.setenv("ROSCLAW_SIM_SEEKDB_URL", url)
    config = daemon.simulation_config(tmp_path, cfg)
    assert config.storage.structured.dsn == url
    assert config.storage.structured.backend == "mysql"
    assert config.enable_memory and config.enable_data_plane
    assert not config.enable_sandbox
    assert not daemon.simulation_config(tmp_path, {"body_id": "fault"}).enable_data_plane
    with pytest.raises(ValueError):
        daemon.simulation_config(tmp_path, {**cfg, "executor_kind": "navigation_only"})
    with pytest.raises(ValueError):
        daemon.simulation_config(tmp_path, {**cfg, "mission_id": ""})


def test_installed_sim_hashes_loaded_executor_without_claiming_clean_git(tmp_path, monkeypatch):
    from rosclaw.connectors.ros.mission import executor

    loaded = Path(executor.__file__).resolve()
    # Installed acceptance scripts and Core need not share a checkout.
    script = tmp_path / "pack/integrations/ros_probe/acceptance/daemon.py"
    script.parent.mkdir(parents=True)
    script.write_bytes(Path(daemon.__file__).read_bytes())
    monkeypatch.setattr(daemon, "__file__", str(script))
    monkeypatch.setattr(version_diag, "_pkg_root", lambda: tmp_path / "installed")
    stamp = tmp_path / "installed/_build_stamp.json"
    stamp.parent.mkdir()
    for invalid in ("unknown", "z" * 40, "01234567"):
        stamp.write_text(json.dumps({"commit": invalid}))
        with pytest.raises(ValueError, match="stamp"):
            daemon.freeze_audit_source(tmp_path, {})
        assert not (tmp_path / "source-freeze.json").exists()
    stamp.write_text(json.dumps({"commit": "1" * 40}))
    result = daemon.freeze_audit_source(tmp_path, {})
    assert result["git_sha"] == "1" * 40
    assert result["working_tree_dirty"] is None
    assert result["source_kind"] == "installed_core"
    manifest = json.loads((tmp_path / "source-freeze.json").read_text())
    assert manifest["source_hashes"][str(loaded)] == hashlib.sha256(loaded.read_bytes()).hexdigest()
    assert str(stamp) in manifest["source_hashes"]
