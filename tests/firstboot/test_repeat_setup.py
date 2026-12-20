"""Reconfiguring an existing installation must preserve unrelated work."""

from __future__ import annotations

import argparse
import json
from unittest.mock import Mock

import pytest
import yaml

from rosclaw.firstboot import wizard, workspace
from rosclaw.firstboot.doctor import CheckStatus, FirstbootDoctor
from rosclaw.firstboot.mcp import generate_mcp_config


@pytest.fixture
def work(tmp_path, monkeypatch):
    home = tmp_path / "work"
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
    monkeypatch.setattr(
        FirstbootDoctor, "run_setup", lambda *a, **k: Mock(exit_code=0, status=Mock(value="READY"))
    )
    return home


def run(home, **options):
    args = argparse.Namespace(
        **(
            {"workspace": str(home), "yes": True, "dev": False, "json": True, "force": False}
            | options
        )
    )
    return wizard.run_firstboot(args)


@pytest.mark.parametrize("force", [False, True])
def test_reinitialization_preserves_workspace_identity_and_metadata(work, force):
    assert run(work) == 0
    raw = (work / "state/install_id").read_text()
    owner = work / "state/workspace.json"
    before = json.loads(owner.read_text())
    owner.write_text(json.dumps(dict(before, owner="team")))
    assert run(work, force=force) == 0
    assert raw == (work / "state/install_id").read_text()
    assert json.loads(owner.read_text())["owner"] == "team"
    assert json.loads((work / "state/install.json").read_text())["install_id"] == raw


@pytest.mark.parametrize(
    "file",
    [
        "state/workspace.json",
        "state/install.json",
        "state/install_id",
        "config/rosclaw.yaml",
        "config/mcp.json",
    ],
)
@pytest.mark.parametrize("broken", [False, True])
def test_invalid_state_rejected_before_overwriting_any_file(work, file, broken):
    assert run(work) == 0
    path = work / file
    if broken:
        path.write_text("[broken" if file != "state/install_id" else "")
    elif file.startswith("state/"):
        path.write_text("foreign" if file.endswith("install_id") else '{"install_id":"foreign"}')
    elif file.endswith(".yaml"):
        path.write_text("sandbox: disabled\n")
    else:
        path.write_text('{"mcpServers":[]}')
    before = {p: p.read_bytes() for p in work.rglob("*") if p.is_file()}
    assert run(work, force=True) == 1
    assert before == {p: p.read_bytes() for p in work.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "link",
    [
        "config",
        "backups",
        "state",
        "feedback/consent",
        "telemetry/events",
        "config/rosclaw.yaml",
        "config/mcp.json",
        "config/telemetry.yaml",
        "state/install_id",
    ],
)
def test_no_firstboot_writes_through_links(work, tmp_path, link):
    path = work / link
    target = tmp_path / "external"
    target.mkdir()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix or link == "state/install_id":
        path.symlink_to(target / path.name)
    else:
        path.symlink_to(target, target_is_directory=True)
    if link == "backups":
        (work / "config").mkdir()
        (work / "config" / "rosclaw.yaml").write_text("custom: keep\n")
    assert run(work) == 1
    assert list(target.iterdir()) == []
    assert not (work / "state/install.json").exists()


@pytest.mark.parametrize("owned", [True, False])
def test_add_only_missing_mcp_registration(work, owned):
    path = work / "config/mcp.json"
    path.parent.mkdir(parents=True)
    other = {"command": "local", "args": ["--project", "one"]}
    servers = {"custom": other}
    if owned:
        servers["rosclaw"] = {"command": "managed-elsewhere"}
    path.write_text(json.dumps({"mcpServers": servers, "host": {"keep": True}}))
    original = path.read_bytes()
    assert run(work) == 0
    merged = json.loads(path.read_text())
    assert merged["mcpServers"]["custom"] == other
    assert merged["host"] == {"keep": True}
    if owned:
        assert path.read_bytes() == original
        assert FirstbootDoctor(work)._check_mcp_config().status == CheckStatus.WARN
    else:
        assert merged["mcpServers"]["rosclaw"]["command"] == "rosclaw"
        assert FirstbootDoctor(work)._check_mcp_config().status == CheckStatus.PASS
    previous = path.read_bytes()
    history = list(work.glob("backups/mcp.json.*.bak"))
    assert run(work) == 0
    assert path.read_bytes() == previous
    assert history == list(work.glob("backups/mcp.json.*.bak"))


def test_disabling_and_reenabling_flags_on_existing_workspace(work):
    assert run(work) == 0
    path = work / "config/rosclaw.yaml"
    data = yaml.safe_load(path.read_text())
    data["runtime"]["robot_id"] = "chosen"
    data["mcp"]["other"] = 17
    data["sandbox"]["backend"] = "custom"
    data["sandbox"]["require_sim_before_real"] = True
    path.write_text(yaml.safe_dump(data))
    for flags, expected in [
        (
            {
                "enable_mcp": True,
                "disable_mcp": True,
                "enable_sandbox": True,
                "disable_sandbox": True,
            },
            False,
        ),
        ({}, False),
        ({"enable_mcp": True, "enable_sandbox": True}, True),
    ]:
        assert run(work, **flags) == 0
        data = yaml.safe_load(path.read_text())
        assert data["mcp"]["enabled"] is data["sandbox"]["enabled"] is expected
        assert data["mcp"]["other"] == 17
        assert data["runtime"]["robot_id"] == "chosen"
        assert data["sandbox"]["backend"] == "custom" and data["sandbox"]["require_sim_before_real"]
        assert FirstbootDoctor(work)._check_mcp_config().status == (
            CheckStatus.PASS if expected else CheckStatus.SKIP
        )


def test_firstboot_does_not_reenable_mcp_when_rerun_without_flags(work):
    assert run(work, disable_mcp=True) == 0
    assert run(work) == 0
    assert not (work / "config/mcp.json").exists()


def test_backups_are_private_unique_and_complete(work):
    path = work / "config/example"
    path.parent.mkdir(parents=True)
    seen = set()
    for i in range(5):
        path.write_text(str(i))
        path.chmod(0o644)
        result = workspace.backup_file(path)
        assert result not in seen
        assert result.stat().st_mode & 0o077 == 0
        seen.add(result)
    assert {p.read_text() for p in seen} == {str(i) for i in range(5)}


@pytest.mark.parametrize("field", ["args", "command", "env", "mcpServers", "json"])
def test_mcp_doctor_checks_registration_and_workspace(work, field):
    assert run(work) == 0
    path = generate_mcp_config(work)
    data = json.loads(path.read_text())
    entry = data["mcpServers"]["rosclaw"]
    if field == "mcpServers":
        data["mcpServers"] = {}
    elif field == "env":
        entry["env"]["ROSCLAW_HOME"] = "/elsewhere"
    elif field == "command":
        entry["command"] = "custom"
    else:
        entry["args"] = ["--legacy"]
    path.write_text("invalid" if field == "json" else json.dumps(data))
    assert FirstbootDoctor(work)._check_mcp_config().status == CheckStatus.WARN


def test_interactive_honors_explicit_toggles_before_saving(work, monkeypatch):
    monkeypatch.setattr(wizard, "_interactive_workspace", lambda _: work)
    monkeypatch.setattr(wizard, "_interactive_profile", lambda _: "offline")
    monkeypatch.setattr(
        wizard,
        "_interactive_use_cases",
        lambda current: {"mcp": True, "sandbox": True, "real_robot": True},
    )
    monkeypatch.setattr(wizard, "ask_yes_no", lambda prompt, default: True)
    args = argparse.Namespace(
        workspace=str(work),
        force=True,
        json=True,
        dev=False,
        robot="simulation",
        safety="strict",
        disable_mcp=True,
        disable_sandbox=True,
        no_rich_feedback=True,
        no_telemetry=True,
        no_diagnostics=True,
    )
    assert wizard.run_firstboot_interactive(args) == 0
    config = yaml.safe_load((work / "config/rosclaw.yaml").read_text())
    assert config["sandbox"]["enabled"] is config["mcp"]["enabled"] is False
    assert not (work / "config/mcp.json").exists()
    assert (work / "config/REAL_ROBOT_SAFETY.md").exists()


@pytest.mark.parametrize(
    "file,content",
    [
        ("config/telemetry.yaml", "bad: [secret-value"),
        ("config/telemetry.yaml", "upload: false"),
        ("config/feedback.yaml", "upload: [bad"),
        ("config/installation.json", "not valid"),
        ("config/rosclaw.yaml", "runtime:\n  robot_id: first\n  robot_id: second"),
        ("config/rosclaw.yaml", "storage: enabled"),
        ("config/rosclaw.yaml", "memory: {backend: sqlite}"),
        ("config/rosclaw.yaml", "runtime: {seekdb_backend: sqlite}"),
        ("config/rosclaw.yaml", "storage: {structured: {backend: sqlite}}"),
        ("config/mcp.json", '{"mcpServers":{"one":{}},"mcpServers":{}}'),
    ],
)
def test_unmergeable_settings_are_preserved(work, file, content, capsys):
    assert run(work) == 0
    path = work / file
    path.write_text(content)
    snapshot = {p: p.read_bytes() for p in work.rglob("*") if p.is_file()}
    capsys.readouterr()
    assert run(work) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "FAILED" and data["file"] == file
    assert "secret-value" not in str(data)
    if "sqlite" in content:
        assert "migrate" in data["message"].lower()
    assert {p: p.read_bytes() for p in work.rglob("*") if p.is_file()} == snapshot


def test_rerun_reports_effective_values_and_applies_explicit_enable(work, capsys):
    assert run(work, robot="chosen", safety="strict", profile="hybrid") == 0
    assert run(work, enable_practice=True, enable_memory=True, enable_ros2=True) == 0
    data = yaml.safe_load((work / "config/rosclaw.yaml").read_text())
    state = json.loads((work / "state/install.json").read_text())
    assert state["firstboot_robot"] == data["runtime"]["robot_id"] == "chosen"
    assert state["firstboot_profile"] == data["workspace"]["profile"] == "hybrid"
    assert (
        data["practice"]["enabled"]
        and data["memory"]["enabled"]
        and data["runtime"]["ros2_enabled"]
    )
    capsys.readouterr()
    assert run(work, dry_run=True) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["robot"] == "chosen" and preview["profile"] == "hybrid"
    assert preview["practice"] and preview["memory"] and preview["ros2"]


def test_firstboot_failure_does_not_claim_completion(work, monkeypatch):
    monkeypatch.setattr(
        FirstbootDoctor, "run_setup", lambda *a, **k: Mock(exit_code=1, status=Mock(value="FAILED"))
    )
    assert run(work) == 1
    assert not json.loads((work / "state/install.json").read_text())["firstboot_completed"]


def test_interactive_cannot_write_during_another_setup(work, monkeypatch):
    import fcntl

    from rosclaw.utils.files import open_directory

    monkeypatch.setattr(wizard, "_is_tty", lambda: True)
    monkeypatch.setattr(wizard, "_interactive_workspace", lambda _: work)
    monkeypatch.setattr(wizard, "_interactive_profile", lambda _: "offline")
    monkeypatch.setattr(wizard, "_interactive_use_cases", lambda current: {})
    monkeypatch.setattr(wizard, "ask_yes_no", lambda prompt, default: default)
    with open_directory(work, create=True) as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        assert run(work, yes=False, robot="chosen", safety="strict") == 1
    assert not list(work.iterdir())


@pytest.mark.parametrize(
    "section",
    [
        "memory: {backend: local}",
        "runtime: {seekdb_url: 'sqlite:///old.db'}",
        "storage: {structured: {dsn: 'SQLite:///old.db'}}",
        "storage: {structured: []}",
        "runtime: {robot_id: []}",
        "runtime: {ros2_enabled: never}",
        "runtime: {robot_id: ''}",
        "workspace: {profile: invalid}",
        "memory: {enabled: never}",
    ],
)
def test_invalid_settings_stop_even_in_preview(work, section, capsys):
    path = work / "config/rosclaw.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(section)
    assert run(work, dry_run=True) == 1
    assert json.loads(capsys.readouterr().out)["file"] == "config/rosclaw.yaml"
    assert path.read_text() == section
    assert not (work / "state").exists()


def test_preserve_extensions_and_report_defaults(work, capsys):
    path = work / "config/telemetry.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("custom: {option: keep}")
    assert run(work, dry_run=True) == 0
    defaults = json.loads(capsys.readouterr().out)
    assert run(work) == 0
    settings = yaml.safe_load((work / "config/rosclaw.yaml").read_text())
    for k in ("practice", "memory", "sandbox", "mcp", "auto"):
        assert settings[k]["enabled"] is defaults[k]
    assert yaml.safe_load(path.read_text())["custom"] == {"option": "keep"}


def test_repeated_setup_keeps_disabled_features_until_explicit(work):
    path = work / "config/rosclaw.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("practice: {enabled: false}\nmemory: {enabled: false}\n")
    assert run(work) == 0
    assert not yaml.safe_load(path.read_text())["practice"]["enabled"]
    assert run(work, enable_practice=True, enable_memory=True, enable_auto=True) == 0
    settings = yaml.safe_load(path.read_text())
    assert all(
        settings[k]["enabled"] for k in ("auto", "darwin", "evolution", "practice", "memory")
    )


@pytest.mark.parametrize("section", ["evolution", "auto", "darwin"])
def test_do_not_activate_related_features_as_side_effect_of_merge(work, section):
    path = work / "config/rosclaw.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(f"{section}: {{enabled: true}}")
    assert run(work) == 0
    data = yaml.safe_load(path.read_text())
    assert [key for key in ("auto", "evolution", "darwin") if data[key]["enabled"]] == [section]


def test_reinstall_keeps_completed_setup(work):
    assert run(work) == 0
    state = workspace.load_install_state(work)
    state["extra"] = "managed"
    workspace.save_install_state(work, state)
    reinstalled = workspace.ensure_minimal_workspace(work)
    assert reinstalled["firstboot_completed"] is True
    assert reinstalled["firstboot_at"] == state["firstboot_at"]
    assert reinstalled["installed_at"] == state["installed_at"]
    assert reinstalled["extra"] == "managed"
    assert workspace.ensure_minimal_workspace(work)["installed_at"] == reinstalled["installed_at"]


def test_refuse_linked_workspace_root(work, tmp_path, capsys):
    target = tmp_path / "managed"
    target.mkdir()
    work.symlink_to(target, target_is_directory=True)
    assert run(work) == 1
    assert list(target.iterdir()) == []


@pytest.mark.parametrize(
    "file,content",
    [
        ("config/telemetry.yaml", "upload: [secret"),
        ("config/mcp.json", '{"mcpServers":{}, "mcpServers":{}}'),
        ("state/install.json", '{"install_id": "different"}'),
    ],
)
def test_preview_fails_on_same_files_as_install(work, file, content):
    assert run(work) == 0
    (work / file).write_text(content)
    assert run(work, dry_run=True) == 1


def test_real_auto_toggle_has_no_extra_effects(work):
    assert run(work, enable_auto=True) == 0
    assert run(work) == 0
    cfg = yaml.safe_load((work / "config/rosclaw.yaml").read_text())
    assert all(cfg[k]["enabled"] for k in ("auto", "darwin", "evolution"))
    assert cfg["evolution"]["require_human_approval"] is True


def test_interactive_accepting_defaults_preserves_saved_choices(work, monkeypatch):
    assert (
        run(work, disable_mcp=True, disable_sandbox=True, enable_practice=True, enable_ros2=True)
        == 0
    )
    path = work / "config/rosclaw.yaml"
    before = yaml.safe_load(path.read_text())
    before["darwin"]["enabled"] = True
    path.write_text(yaml.safe_dump(before))
    monkeypatch.setattr(wizard, "_is_tty", lambda: True)
    monkeypatch.setattr(wizard, "_interactive_workspace", lambda _: work)
    monkeypatch.setattr(wizard, "ask_yes_no", lambda prompt, default: default)
    assert run(work, yes=False) == 0
    after = yaml.safe_load(path.read_text())
    for key in ("mcp", "sandbox", "practice", "memory", "runtime", "auto", "evolution", "darwin"):
        assert after[key] == before[key]


def test_firstboot_does_not_probe_optional_processes_or_simulators(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Extended probe during core setup")

    for name in ("_check_docker", "_check_os_isolation", "_check_mujoco", "_check_ros2"):
        monkeypatch.setattr(FirstbootDoctor, name, fail)
    assert run(tmp_path / "work") == 0


@pytest.mark.parametrize(
    "code,status,ready",
    [
        (0, "READY", True),
        (0, "READY_WITH_WARNINGS", True),
        (1, "FAILED", False),
        (2, "DEGRADED", False),
    ],
)
def test_firstboot_dashboard_reports_same_checks(work, monkeypatch, code, status, ready):
    from rosclaw.dashboard.firstboot import get_firstboot_state

    monkeypatch.setattr(
        FirstbootDoctor,
        "run_setup",
        lambda *a, **kw: Mock(exit_code=code, status=Mock(value=status)),
    )
    assert run(work) == code
    state = get_firstboot_state(work)
    assert state["steps"]["doctor"] is state["steps"]["firstboot"] is ready
    assert state["install_state"]["last_doctor_status"] == status
