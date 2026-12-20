"""Creating a skill must preserve existing work and only index valid drafts."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import yaml

from rosclaw.skill import cli
from rosclaw.skill.models import SkillPackage
from rosclaw.skill.registry import SkillLocalRegistry


@pytest.fixture()
def home(tmp_path, monkeypatch):
    root = tmp_path / "home"
    monkeypatch.setenv("ROSCLAW_HOME", str(root))
    return root


def init(dest, name="example", force=False, **options):
    args = argparse.Namespace(
        name=name,
        robot=None,
        category=None,
        namespace=None,
        output=str(dest),
        force=force,
        template=None,
    )
    vars(args).update(options)
    return cli.cmd_skill_init(args)


def test_missing_required_template_file_keeps_existing_files_and_index(
    home, tmp_path, monkeypatch, capsys
):
    dest = tmp_path / "skill"
    assert init(dest) == 0
    source = dest / "notes"
    source.write_text("keep this")
    registry = home / "registry/skills.yaml"
    before = registry.read_bytes()
    original = cli._copy_template

    def broken(template, target, context):
        original(template, target, context)
        (target / ".rosclaw/lock.yaml").unlink()

    capsys.readouterr()
    monkeypatch.setattr(cli, "_copy_template", broken)
    assert init(dest, force=True) == 1
    message = capsys.readouterr().out
    assert "lock.yaml" in message and "Created skill" not in message
    assert source.read_text() == "keep this"
    assert registry.read_bytes() == before


@pytest.mark.parametrize(
    "options", [{"name": "Invalid"}, {"namespace": "Invalid"}, {"template": ".."}]
)
def test_invalid_initialization_has_no_index_entry_or_directory(home, tmp_path, options):
    dest = tmp_path / "out"
    assert init(dest, **options) == 1
    assert not dest.exists()
    assert not (home / "registry/skills.yaml").exists()


@pytest.mark.parametrize("target", ["unrelated", "other_skill", "linked", "installed"])
def test_force_does_not_replace_unrelated_data(home, tmp_path, target):
    dest = tmp_path / "chosen"
    if target == "unrelated":
        dest.mkdir()
    else:
        assert init(dest, name="different" if target == "other_skill" else "example") == 0
    notes = dest / "notes"
    notes.write_text("valuable")
    if target == "linked":
        link = tmp_path / "link"
        link.symlink_to(dest, target_is_directory=True)
        dest = link
    if target == "installed":
        (dest / "0.2.0").mkdir()
        (dest / "0.2.0/skill.yaml").write_text("installed")
    assert init(dest, force=True) == 1
    assert notes.read_text() == "valuable"


def test_force_preserves_previous_draft_and_indexes_new_location(home, tmp_path):
    dest = tmp_path / "skill"
    assert init(dest) == 0
    (dest / "notes").write_text("valuable")
    assert init(dest, force=True) == 0
    assert not (dest / "notes").exists()
    (saved,) = tmp_path.rglob("notes")
    assert saved.read_text() == "valuable"
    (entry,) = SkillLocalRegistry().list_skills()
    assert entry["local_path"] == str(dest)


def test_corrupt_registry_cannot_be_overwritten(home, tmp_path):
    path = home / "registry/skills.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("skills: [")
    dest = tmp_path / "new"
    assert init(dest) == 1
    assert not dest.exists()
    assert path.read_text() == "skills: ["


def test_failed_index_commit_restores_previous_draft(home, tmp_path, monkeypatch):
    dest = tmp_path / "out"
    assert init(dest) == 0
    (dest / "notes").write_text("original")
    data = (home / "registry/skills.yaml").read_bytes()

    def fail(*args):
        raise OSError("index write failed")

    monkeypatch.setattr(SkillLocalRegistry, "add", fail)
    assert init(dest, force=True) == 1
    assert (dest / "notes").read_text() == "original"
    assert (home / "registry/skills.yaml").read_bytes() == data


def test_writer_reloads_index_after_other_process_commits(home, tmp_path):
    older = SkillLocalRegistry()
    assert init(tmp_path / "first", name="first") == 0
    other = tmp_path / "other"
    cli._copy_template(
        Path(cli.__file__).parent / "templates" / "default",
        other,
        cli._init_context("other", "unitree_g1", "manipulation", "ros-claw"),
    )
    older.add(SkillPackage.load(other))
    data = yaml.safe_load((home / "registry/skills.yaml").read_text())
    assert set(data["skills"]) == {"ros-claw/first", "ros-claw/other"}


def test_index_cannot_be_a_link(home, tmp_path):
    other = tmp_path / "unrelated"
    other.write_text("skills: {}")
    path = home / "registry/skills.yaml"
    path.parent.mkdir(parents=True)
    path.symlink_to(other)
    dest = tmp_path / "out"
    assert init(dest) == 1
    assert not dest.exists()
    assert other.read_text() == "skills: {}"


def test_never_replace_active_skill(home, tmp_path):
    dest = tmp_path / "out"
    assert init(dest) == 0
    metadata = dest / "skill.yaml"
    content = yaml.safe_load(metadata.read_bytes())
    content["metadata"]["stage"] = "active"
    metadata.write_text(yaml.safe_dump(content))
    before = metadata.read_bytes()
    assert init(dest, force=True) == 1
    assert before == metadata.read_bytes()


def test_previous_draft_not_discovered_by_workspace_scan(home, tmp_path):
    from rosclaw.skill.sources import WorkspaceCatalogSource

    workspace = tmp_path / "skills"
    dest = workspace / "output"
    assert init(dest) == 0
    assert init(dest, force=True) == 0
    hit, = WorkspaceCatalogSource(workspace).entries()
    assert hit.raw["path"] == str(dest)


def test_existing_registration_cannot_be_shadowed_at_another_path(home, tmp_path):
    first = tmp_path / "first"
    assert init(first) == 0
    before = (home / "registry/skills.yaml").read_bytes()
    other = tmp_path / "other"
    assert init(other, force=True) == 1
    assert not other.exists()
    assert (home / "registry/skills.yaml").read_bytes() == before
