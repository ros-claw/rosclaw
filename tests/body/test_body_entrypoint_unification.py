"""Tests that rosclaw body init / create / link-eurdf share a unified service."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from rosclaw.body.registry import BodyRegistryError, BodyRegistryManager
from rosclaw.body.service import BodyInstanceService
from rosclaw.cli import main as rosclaw_main


@pytest.fixture
def tmp_workspace(tmp_path: Path) -> Path:
    return tmp_path / "rosclaw_workspace"


@pytest.mark.parametrize(
    ("name", "version"),
    [
        ("unitree-g1", "1.0.0"),
        ("ur5e", "5.12.0"),
        ("franka_panda", "4.0.0"),
        ("unitree_go2", "1.1.0"),
        ("crazyflie_2", "2.1.0"),
    ],
)
def test_persist_the_version_actually_loaded(tmp_workspace, name, version):
    from rosclaw.body.resolver import BodyResolver

    service = BodyInstanceService(tmp_workspace)
    result = service.create_or_init(name, name="pinned", mode="registry", update_registry=True)
    resolver = BodyResolver(tmp_workspace, "pinned")
    assert result.profile_version == version
    assert resolver.get_current_eurdf_profile().profile_version == version
    assert resolver.get_current_body_yaml().model_ref["profile_version"] == version
    assert resolver.get_calibration().model_ref == f"rosclaw://eurdf/{name}@{version}"
    assert yaml.safe_load(resolver.eurdf_lock_path.read_text())["profile_version"] == version
    assert service.registry_manager.list_bodies()[0].profile_version == version


def test_cannot_relabel_a_resolved_model_or_overwrite_existing_instance(tmp_workspace):
    service = BodyInstanceService(tmp_workspace)
    result = service.create_or_init("ur5e", name="pinned", version="5.12")
    files = {path: path.read_bytes() for path in result.body_dir.rglob("*") if path.is_file()}
    with pytest.raises(BodyRegistryError, match="version"):
        service.create_or_init("ur5e", name="pinned", force=True, version="1.0.0")
    assert {path: path.read_bytes() for path in files} == files


def test_service_create_or_init_generates_core_files(tmp_workspace: Path):
    service = BodyInstanceService(workspace=tmp_workspace)
    result = service.create_or_init(
        robot="unitree-g1",
        name="test-g1",
        mode="single",
        update_registry=False,
        switch_active=False,
    )

    assert result.body_id == "test-g1"
    assert result.effective_body_hash is not None
    assert (result.body_dir / "body.yaml").exists()
    assert (result.body_dir / "calibration.yaml").exists()
    assert (result.body_dir / "maintenance.log").exists()
    assert (result.body_dir / "refs" / "eurdf.lock").exists()
    assert (result.body_dir / "refs" / "effective_body.json").exists()
    assert (result.body_dir / "EMBODIMENT.md").exists()
    assert (result.body_dir / "BODY.md").exists()


def test_service_registry_mode_creates_under_bodies_dir(tmp_workspace: Path):
    service = BodyInstanceService(workspace=tmp_workspace)
    result = service.create_or_init(
        robot="unitree-g1",
        name="g1-sim",
        mode="registry",
        update_registry=True,
        switch_active=True,
    )

    assert result.body_dir == tmp_workspace / "bodies" / "g1-sim"
    assert (tmp_workspace / "body_registry.yaml").exists()
    manager = BodyRegistryManager(tmp_workspace)
    registry = manager.load()
    assert registry.current_body_id == "g1-sim"


def test_service_refuses_overwrite_without_force(tmp_workspace: Path):
    service = BodyInstanceService(workspace=tmp_workspace)
    service.create_or_init(robot="unitree-g1", name="existing", mode="single")

    with pytest.raises((ValueError, RuntimeError)):
        service.create_or_init(robot="unitree-g1", name="existing", mode="single", force=False)

    result = service.create_or_init(robot="unitree-g1", name="existing", mode="single", force=True)
    assert result.body_id == "existing"


def test_init_and_create_generate_same_core_files(tmp_workspace: Path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_workspace.parent))

    # init single mode
    with monkeypatch.context() as m:
        m.setattr(
            "sys.argv",
            [
                "rosclaw",
                "body",
                "init",
                "--robot",
                "unitree-g1",
                "--name",
                "init-g1",
                "--workspace",
                str(tmp_workspace),
            ],
        )
        assert rosclaw_main() == 0

    init_body_dir = tmp_workspace / "body"
    assert (init_body_dir / "body.yaml").exists()
    assert (init_body_dir / "EMBODIMENT.md").exists()

    # create registry mode
    with monkeypatch.context() as m:
        m.setattr(
            "sys.argv",
            [
                "rosclaw",
                "body",
                "create",
                "--robot",
                "unitree-g1",
                "--name",
                "create-g1",
                "--workspace",
                str(tmp_workspace),
            ],
        )
        assert rosclaw_main() == 0

    create_body_dir = tmp_workspace / "bodies" / "create-g1"
    assert (create_body_dir / "body.yaml").exists()
    assert (create_body_dir / "EMBODIMENT.md").exists()
    assert (create_body_dir / "calibration.yaml").exists()
    assert (create_body_dir / "refs" / "effective_body.json").exists()


def test_link_eurdf_uses_service_and_generates_files(tmp_workspace: Path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_workspace.parent))

    with monkeypatch.context() as m:
        m.setattr(
            "sys.argv",
            ["rosclaw", "body", "link-eurdf", "unitree-g1", "--workspace", str(tmp_workspace)],
        )
        assert rosclaw_main() == 0

    body_dir = tmp_workspace / "body"
    assert (body_dir / "body.yaml").exists()
    assert (body_dir / "EMBODIMENT.md").exists()
    assert (body_dir / "refs" / "effective_body.json").exists()


def test_legacy_body_path_resolves_to_active_body(tmp_workspace: Path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_workspace.parent))

    with monkeypatch.context() as m:
        m.setattr(
            "sys.argv",
            [
                "rosclaw",
                "body",
                "init",
                "--robot",
                "unitree-g1",
                "--name",
                "legacy-g1",
                "--workspace",
                str(tmp_workspace),
            ],
        )
        assert rosclaw_main() == 0

    # In single mode the legacy ~/.rosclaw/body/ layout is used.
    assert (tmp_workspace / "body" / "body.yaml").exists()


def test_force_required_for_existing_body_overwrite(tmp_workspace: Path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_workspace.parent))

    with monkeypatch.context() as m:
        m.setattr(
            "sys.argv",
            [
                "rosclaw",
                "body",
                "init",
                "--robot",
                "unitree-g1",
                "--name",
                "dup",
                "--workspace",
                str(tmp_workspace),
            ],
        )
        assert rosclaw_main() == 0

    # Without force the same init should fail.
    with monkeypatch.context() as m:
        m.setattr(
            "sys.argv",
            [
                "rosclaw",
                "body",
                "init",
                "--robot",
                "unitree-g1",
                "--name",
                "dup",
                "--workspace",
                str(tmp_workspace),
            ],
        )
        assert rosclaw_main() == 1

    # With force it should succeed.
    with monkeypatch.context() as m:
        m.setattr(
            "sys.argv",
            [
                "rosclaw",
                "body",
                "init",
                "--robot",
                "unitree-g1",
                "--name",
                "dup",
                "--workspace",
                str(tmp_workspace),
                "--force",
            ],
        )
        assert rosclaw_main() == 0


def test_registry_creation_writes_one_init_and_keeps_explicit_selection(tmp_workspace):
    from rosclaw.body.resolver import BodyResolver

    service = BodyInstanceService(tmp_workspace)
    for name in ("first", "second"):
        service.create_or_init("unitree-g1", name=name, mode="registry", update_registry=True)
        resolver = BodyResolver(tmp_workspace, name)
        events = [e for e in resolver.get_maintenance_events() if "init" in e.tags]
        assert len(events) == 1
        assert events[0].body_instance_id == name
    assert service.registry_manager.get_current_body_id() == "first"


def test_direct_registration_preserves_policy_alias_tags_and_one_model_ref(tmp_workspace):
    from rosclaw.body.resolver import BodyResolver

    manager = BodyRegistryManager(tmp_workspace)
    entry = manager.create_body("G1", "unitree-g1", tags=["lab"], source="fixture")
    resolver = BodyResolver(tmp_workspace, entry.body_id)
    body = resolver.get_current_body_yaml()
    assert body.agent_policy["human_approval_required_for_high_risk"] is True
    assert resolver.get_calibration().model_ref == body.model_ref["eurdf_uri"]
    assert entry.source == "fixture" and entry.tags == ["lab"]
    assert manager.create_body("sensor", "d405").body_id == "sensor"
    assert manager.get_current_body_id() == "sensor"


def test_failed_setup_never_changes_active_body_or_discards_calibration(tmp_workspace, monkeypatch):
    from rosclaw.body.notes import MaintenanceLog

    service = BodyInstanceService(tmp_workspace)
    m = service.registry_manager
    m.create_body("first", "unitree-g1")
    saved = tmp_workspace / "bodies/first/calibration.yaml"
    saved.write_text("operator calibration\n")
    before = m.registry_path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("journal offline")

    monkeypatch.setattr(MaintenanceLog, "write_init_event", fail)
    for name in ("first", "new"):
        with pytest.raises(OSError, match="journal offline"):
            service.create_or_init(
                "unitree-g1",
                name=name,
                mode="registry",
                force=True,
                switch_active=True,
                update_registry=True,
            )
        assert m.registry_path.read_bytes() == before
        assert saved.read_text() == "operator calibration\n"
        assert not (tmp_workspace / "bodies/new").exists()
        assert m.get_current_body_id() == "first"


def test_unsupported_source_checked_before_registering(tmp_workspace):
    service = BodyInstanceService(tmp_workspace)
    with pytest.raises(NotImplementedError):
        service.create_or_init(
            "unitree-g1",
            name="invalid",
            mode="registry",
            update_registry=True,
            from_eurdf=tmp_workspace / "not-supported",
        )
    assert not service.registry_manager.registry_path.exists()
    assert not (tmp_workspace / "bodies/invalid").exists()


def test_summary_compatibility_writer_retains_skill_results(tmp_workspace):
    import json

    from rosclaw.body.resolver import BodyResolver

    BodyInstanceService(tmp_workspace).create_or_init("unitree-g1", name="demo")
    resolver = BodyResolver(tmp_workspace)
    path = resolver.generated_dir / "embodiment.agent.json"
    expected = json.loads(path.read_text())["compatibility_summary"]
    resolver.write_generated_summaries(
        resolver.get_effective_body(),
        resolver.get_current_body_yaml(),
        resolver.get_calibration(),
        resolver.get_skill_compatibility(),
        resolver.get_maintenance_events(),
    )
    assert json.loads(path.read_text())["compatibility_summary"] == expected


def test_registry_commit_failure_restores_directory_and_cached_entry(tmp_workspace, monkeypatch):
    service = BodyInstanceService(tmp_workspace)
    manager = service.registry_manager
    original = manager.create_body("arm", "unitree-g1", tags=["existing"])
    marker = tmp_workspace / original.path / "marker"
    marker.write_text("retained")

    def fail(*args):
        raise OSError("cannot publish registry")

    monkeypatch.setattr(manager, "save", fail)
    with pytest.raises(OSError, match="cannot publish registry"):
        manager.create_body("arm", "ur5e", force=True)
    assert marker.read_text() == "retained"
    assert manager.get_body("arm") == original


def test_force_preserves_previous_instance_and_refuses_unregistered_replacement(tmp_workspace):
    from rosclaw.body.registry import BodyRegistryError

    service = BodyInstanceService(tmp_workspace)
    m = service.registry_manager
    original = m.create_body("arm", "unitree-g1")
    marker = tmp_workspace / original.path / "operator-note"
    marker.write_text("retained")
    with pytest.raises(BodyRegistryError):
        service.create_or_init("ur5e", name="arm", mode="registry", force=True)
    m.create_body("arm", "ur5e", force=True)
    assert not marker.exists()
    (archived,) = m.archive_root.glob("arm-*/operator-note")
    assert archived.read_text() == "retained"


def test_parallel_registry_creations_preserve_both_entries(tmp_workspace, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from rosclaw.body.notes import MaintenanceLog

    ready = Barrier(2)
    write = MaintenanceLog.write_init_event

    def synchronize(self, *args, **kwargs):
        ready.wait(timeout=5)
        return write(self, *args, **kwargs)

    monkeypatch.setattr(MaintenanceLog, "write_init_event", synchronize)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(BodyRegistryManager(tmp_workspace).create_body, name, "unitree-g1")
            for name in ("left", "right")
        ]
        for future in futures:
            future.result()
    assert set(BodyRegistryManager(tmp_workspace).load().bodies) == {"left", "right"}


def test_create_returns_its_own_entry_if_replaced_before_reply(tmp_workspace, monkeypatch):
    creator = BodyRegistryManager(tmp_workspace)
    replacement = BodyRegistryManager(tmp_workspace)
    publish = creator.publish_instance

    def replace_after_commit(*args, **kwargs):
        path = publish(*args, **kwargs)
        replacement.create_body("arm", "ur5e", force=True)
        return path

    monkeypatch.setattr(creator, "publish_instance", replace_after_commit)
    first = creator.create_body("arm", "unitree-g1", tags=["first"])
    assert first.profile_id == "unitree-g1"
    assert first.tags == ["first"]
    assert creator.get_body("arm").profile_id == "ur5e"


def test_registry_replacement_with_equal_mtime_is_visible(tmp_workspace):
    import os

    reader = BodyRegistryManager(tmp_workspace)
    reader.create_body("arm", "unitree-g1")
    assert reader.get_current_body_id() == "arm"
    stamp = reader.registry_path.stat().st_mtime_ns
    BodyRegistryManager(tmp_workspace).create_body("gripper", "ur5e")
    os.utime(reader.registry_path, ns=(stamp, stamp))
    assert reader.get_current_body_id() == "gripper"


def test_current_body_uses_one_registry_snapshot(tmp_workspace, monkeypatch):
    from rosclaw.body.resolver import BodyResolver

    writer = BodyRegistryManager(tmp_workspace)
    writer.create_body("arm", "unitree-g1")
    load = BodyRegistryManager.load
    reads = []

    def change_after_read(manager):
        snapshot = load(manager)
        if manager is not writer:
            reads.append(snapshot.current_body_id)
            if len(reads) == 1:
                writer.create_body("gripper", "ur5e")
        return snapshot

    monkeypatch.setattr(BodyRegistryManager, "load", change_after_read)
    assert BodyResolver(tmp_workspace).body_id == "arm"
    assert reads == ["arm"]
    assert BodyResolver(tmp_workspace).body_id == "gripper"


def test_reading_current_body_does_not_write_compiled_artifacts(tmp_workspace):
    from rosclaw.body.resolver import BodyResolver

    BodyInstanceService(workspace=tmp_workspace).create_or_init(
        robot="unitree-g1",
        name="test-g1",
        mode="single",
        update_registry=False,
        switch_active=False,
    )
    resolver = BodyResolver(workspace=tmp_workspace)
    path = resolver.effective_body_path
    path.unlink()
    current = resolver.get_effective_body_hash()
    assert current
    assert not path.exists()
    assert resolver.recompile_effective_body().effective_body_hash == current
    assert path.is_file()
