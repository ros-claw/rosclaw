"""Telemetry must reflect current user consent on every product path."""

import argparse
import json
import sys

import pytest
import yaml

from rosclaw import cli
from rosclaw.feedback import telemetry_client as tc
from rosclaw.feedback.cli import cmd_feedback_telemetry
from rosclaw.feedback.consent import ConsentManager
from rosclaw.feedback.installation import InstallationManager
from rosclaw.firstboot.telemetry import generate_telemetry_yaml, is_product_telemetry_enabled


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "workspace"
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
    seen = []
    monkeypatch.setattr(tc, "_device_info", lambda home: seen.append("device") or {})
    monkeypatch.setattr(tc.TelemetryClient, "_upload_async", lambda *a: seen.append("upload"))
    monkeypatch.setattr(tc.TelemetryClient, "_upload_sync", lambda *a: seen.append("sync"))
    return home, seen


@pytest.mark.parametrize("flags", [[], ["--no-telemetry"], ["--telemetry", "--no-telemetry"]])
def test_offline_firstboot_requires_opt_in(env, flags, monkeypatch, capsys):
    home, seen = env
    monkeypatch.setattr(
        sys, "argv", ["rosclaw", "firstboot", "--yes", "--profile", "offline", *flags]
    )
    assert cli.main() in (0, 2)
    assert not seen
    assert not is_product_telemetry_enabled(home)
    assert not ConsentManager(home).show().product_telemetry
    config = yaml.safe_load((home / "config/rosclaw.yaml").read_text())
    assert not config["telemetry"]["enabled"]
    assert not config["telemetry"]["anonymous_install_ping"]
    assert not list((home / "telemetry/events").glob("*.jsonl"))
    monkeypatch.setattr(sys, "argv", ["rosclaw", "doctor", "--json"])
    assert cli.main() == 0
    assert not seen


@pytest.mark.parametrize(
    "state",
    [
        "missing",
        "config_only",
        "revoked",
        "partial",
        "invalid",
        "string",
        "false",
        "disabled",
        "malformed_identity",
        "invalid_flag",
    ],
)
def test_automatic_telemetry_requires_consistent_valid_opt_in(env, state, capsys):
    home, seen = env
    if state not in ("missing", "config_only"):
        InstallationManager(home).ensure_installation(telemetry_enabled=state != "revoked")
    if state != "missing":
        (home / "config").mkdir(parents=True, exist_ok=True)
        file = generate_telemetry_yaml(home, enabled=True)
        cfg = yaml.safe_load(file.read_text())
        if state == "invalid":
            file.write_text("[broken")
        elif state == "string":
            file.write_text("mode: abc")
        elif state == "partial":
            file.write_text("mode: {enabled: true}")
        elif state == "false":
            cfg["mode"]["product_telemetry"] = "false"
            file.write_text(yaml.safe_dump(cfg))
        elif state == "disabled":
            cfg["product_telemetry"]["enabled"] = False
            file.write_text(yaml.safe_dump(cfg))
        elif state in ("malformed_identity", "invalid_flag"):
            path = home / "config" / "installation.json"
            record = json.loads(path.read_text())
            record["telemetry_enabled"] = "false"
            path.write_text(json.dumps(record if state == "invalid_flag" else [record]))
    client = tc.TelemetryClient(home)
    assert client.record_event("command_completed") is None
    assert client.heartbeat_if_due() is None
    assert not seen
    assert not is_product_telemetry_enabled(home)
    assert not ConsentManager(home).show().product_telemetry
    assert cmd_feedback_telemetry(argparse.Namespace(telemetry_command="status")) == 0
    assert "disabled" in capsys.readouterr().out
    if state == "missing":
        assert not home.exists()


def test_enable_and_revoke_are_effective_without_restarting(env):
    home, seen = env
    assert cmd_feedback_telemetry(argparse.Namespace(telemetry_command="on")) == 0
    client = tc.TelemetryClient(home)
    assert client.record_event("command_completed")
    assert "upload" in seen
    seen.clear()
    assert cmd_feedback_telemetry(argparse.Namespace(telemetry_command="off")) == 0
    assert not client.record_event("command_completed")
    assert not client.heartbeat_if_due()
    assert not seen


def test_doctor_and_repair_do_not_start_gpu_probes(env, monkeypatch):
    home, seen = env
    InstallationManager(home).ensure_installation(telemetry_enabled=True)
    generate_telemetry_yaml(home, enabled=True)
    monkeypatch.setattr(sys, "argv", ["rosclaw", "doctor", "--json"])
    assert cli.main() == 0
    assert "device" not in seen
    seen.clear()
    monkeypatch.setattr(sys, "argv", ["rosclaw", "doctor", "--fix", "--json"])
    cli.main()
    assert not seen


def test_legacy_default_on_does_not_count_as_current_consent(env):
    home, seen = env
    InstallationManager(home).ensure_installation(telemetry_enabled=True)
    path = generate_telemetry_yaml(home, enabled=True)
    cfg = yaml.safe_load(path.read_text())
    cfg["product_telemetry"].pop("opt_in", None)
    cfg["product_telemetry"]["opt_out"] = True
    path.write_text(yaml.safe_dump(cfg))
    assert not tc.TelemetryClient(home).record_event("doctor_started")
    assert not seen


def test_opt_out_from_open_session_blocks_all_event_paths(env):
    home, seen = env
    cmd_feedback_telemetry(argparse.Namespace(telemetry_command="on"))
    client = tc.TelemetryClient(home)
    ConsentManager(home).revoke_all()
    assert not ConsentManager(home).show().product_telemetry
    assert not client.record_event("telemetry_ping")
    assert not client.record_event("heartbeat")
    assert not client.ping()["ok"]
    assert not seen


@pytest.mark.parametrize(
    ("flag", "event"),
    [
        ("heartbeat", "heartbeat"),
        ("send_command_usage", "command_completed"),
        ("send_on_firstboot", "firstboot_completed"),
        ("send_on_install", "install_completed"),
    ],
)
def test_product_flags_are_enforced_before_collecting_device_information(env, flag, event):
    home, seen = env
    cmd_feedback_telemetry(argparse.Namespace(telemetry_command="on"))
    client = tc.TelemetryClient(home)
    cfg = tc.TelemetryConfig.load(home)
    cfg.product_telemetry[flag] = False
    cfg.save(home)
    assert not client.record_event(event)
    if event == "heartbeat":
        assert client.heartbeat_if_due() is None
    assert not seen


def test_merging_firstboot_overwrites_only_the_consent_switches(env, monkeypatch):
    home, seen = env
    path = home / "config/rosclaw.yaml"
    for flags, allowed in (
        (["--telemetry"], True),
        (["--no-telemetry"], False),
        (["--telemetry"], True),
    ):
        seen.clear()
        previous = path.exists()
        if previous:
            cfg = yaml.safe_load(path.read_text())
            cfg["telemetry"]["local_note"] = "keep"
            path.write_text(yaml.safe_dump(cfg))
        monkeypatch.setattr(
            sys, "argv", ["rosclaw", "firstboot", "--yes", "--profile", "offline", *flags]
        )
        assert cli.main() in (0, 2)
        prefs = yaml.safe_load(path.read_text())["telemetry"]
        assert prefs["enabled"] is prefs["anonymous_install_ping"] is allowed
        if previous:
            assert prefs["local_note"] == "keep"
        assert is_product_telemetry_enabled(home) is allowed
        assert bool(seen) is allowed


@pytest.mark.parametrize(
    "args", [(), ("--telemetry",), ("--no-telemetry",), ("--telemetry", "--no-telemetry")]
)
def test_interactive_refuses_by_default(env, monkeypatch, args):
    from rosclaw.firstboot import wizard

    home, _ = env
    monkeypatch.setattr(wizard, "_is_tty", lambda: True)
    monkeypatch.setattr(wizard, "_interactive_workspace", lambda h: h)
    monkeypatch.setattr(wizard, "_interactive_use_cases", lambda current: {})
    monkeypatch.setattr(wizard, "ask_choice", lambda prompt, answers, default: default)
    monkeypatch.setattr(wizard, "ask_yes_no", lambda prompt, default: default)
    monkeypatch.setattr(sys, "argv", ["rosclaw", "firstboot", *args])
    assert cli.main() in (0, 2)
    assert is_product_telemetry_enabled(home) is (args == ("--telemetry",))


@pytest.mark.parametrize(
    "state",
    ["empty_salt", "missing_salt", "bad_uuid", "non_string_uuid", "no_enable", "old_opt_out"],
)
def test_incomplete_installation_or_permission_cannot_enable_automatic_telemetry(env, state):
    home, seen = env
    cmd_feedback_telemetry(argparse.Namespace(telemetry_command="on"))
    mgr = InstallationManager(home)
    if state == "empty_salt":
        mgr.salt_path.write_text("")
    elif state == "missing_salt":
        mgr.salt_path.unlink()
    elif state in ("bad_uuid", "non_string_uuid"):
        record = json.loads(mgr.path.read_text())
        record["installation_id"] = "unusable" if state == "bad_uuid" else 12
        mgr.path.write_text(json.dumps(record))
    else:
        path = home / "config/telemetry.yaml"
        cfg = yaml.safe_load(path.read_text())
        if state == "old_opt_out":
            cfg["product_telemetry"]["opt_out"] = True
        else:
            del cfg["mode"]["enabled"]
        path.write_text(yaml.safe_dump(cfg))
    assert not tc.TelemetryClient(home).record_event("command_completed")
    assert not is_product_telemetry_enabled(home)
    assert not seen


@pytest.mark.parametrize("revocation", ["off", "reset-id", "revoke-all", "endpoint"])
def test_queued_upload_rechecks_consent_before_opening_connection(
    tmp_path, monkeypatch, revocation
):
    home = tmp_path / "workspace"
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
    cmd_feedback_telemetry(argparse.Namespace(telemetry_command="on"))
    client = tc.TelemetryClient(home)
    requests = []
    monkeypatch.setattr(tc, "_device_info", lambda home: {})
    monkeypatch.setattr(tc.urllib.request, "urlopen", lambda *a, **k: pytest.fail("stale upload"))
    monkeypatch.setattr(
        tc.TelemetryClient, "_upload_async", lambda self, e, endpoint: requests.append(e)
    )
    client.record_event("command_completed")
    (event,) = requests
    endpoint = tc.TelemetryConfig.load(home).upload["endpoint"]
    if revocation == "revoke-all":
        ConsentManager(home).revoke_all()
    elif revocation == "endpoint":
        cfg = tc.TelemetryConfig.load(home)
        cfg.upload["endpoint"] = "https://example.invalid/changed"
        cfg.save(home)
    else:
        cmd_feedback_telemetry(argparse.Namespace(telemetry_command=revocation))
    assert client._upload_sync(endpoint, event) is None


def test_feedback_subparser_does_not_drop_workspace_or_trigger_upload(env, tmp_path, monkeypatch):
    home, seen = env
    other = tmp_path / "other"
    cmd_feedback_telemetry(argparse.Namespace(telemetry_command="on", workspace=str(other)))
    monkeypatch.setattr(
        sys, "argv", ["rosclaw", "feedback", "telemetry", "--workspace", str(other), "off"]
    )
    assert cli.main() == 0
    assert not is_product_telemetry_enabled(other)
    assert not home.exists()
    assert not seen


def test_event_payload_does_not_contain_local_ids_or_arbitrary_values(tmp_path, monkeypatch):
    home = tmp_path / "workspace"
    cmd_feedback_telemetry(argparse.Namespace(telemetry_command="on", workspace=str(home)))
    monkeypatch.setattr(tc.TelemetryClient, "_upload_async", lambda *args: None)
    monkeypatch.setenv("ROS_DISTRO", "personal_dist")
    (home / "config/rosclaw.yaml").write_text("runtime: {robot_id: personal_robot}")
    (home / "body").mkdir()
    (home / "body/body.yaml").write_text(
        "installed_components: {sensors: {personal_camera_SN: {}}}"
    )
    cfg = tc.TelemetryConfig.load(home)
    cfg.product_telemetry["send_error_summary"] = False
    cfg.product_telemetry["send_duration_bucket"] = False
    cfg.save(home)
    event = tc.TelemetryClient(home).record_event(
        "command_completed",
        command_name="status",
        command_status="failure",
        payload={"robot": "personal_robot", "notes": {"label": "personal_note"}, "duration_ms": 50},
        error=ValueError("personal_error"),
    )
    assert event
    assert "personal_" not in json.dumps(event)
    assert "error_class_bucket" not in event and "duration_bucket" not in event
    assert "gpu_info" not in event.get("payload", {})


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("interactive", [False, True])
def test_dry_run_does_not_apply_or_revoke_any_consent(
    env, existing, interactive, monkeypatch, capsys
):
    home, seen = env
    from rosclaw.firstboot import wizard

    if existing:
        cmd_feedback_telemetry(argparse.Namespace(telemetry_command="on"))
    before = {f: f.read_bytes() for f in home.rglob("*") if f.is_file()}
    monkeypatch.setattr(wizard, "_is_tty", lambda: interactive)
    monkeypatch.setattr(wizard, "ask_yes_no", lambda *args: pytest.fail("dry run prompted"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rosclaw",
            "firstboot",
            "--dry-run",
            "--json",
            "--no-telemetry" if existing else "--telemetry",
            "--disable-mcp",
            "--disable-sandbox",
        ],
    )
    capsys.readouterr()
    assert cli.main() == 0
    assert {f: f.read_bytes() for f in home.rglob("*") if f.is_file()} == before
    assert home.exists() is existing
    assert not seen
    report = json.loads(capsys.readouterr().out)
    assert report["dry_run"] is True and report["telemetry"] is not existing
    assert not report["sandbox"] and not report["mcp"]


def test_noninteractive_disable_flags_are_applied(env, monkeypatch):
    home, _ = env
    monkeypatch.setattr(
        sys, "argv", ["rosclaw", "firstboot", "--yes", "--disable-sandbox", "--disable-mcp"]
    )
    assert cli.main() in (0, 2)
    config = yaml.safe_load((home / "config/rosclaw.yaml").read_text())
    assert config["sandbox"]["enabled"] is False
    assert config["mcp"]["enabled"] is False
    assert not (home / "config/mcp.json").exists()


def test_endpoint_and_flags_are_bound_before_device_collection(tmp_path, monkeypatch):
    home = tmp_path / "workspace"
    cmd_feedback_telemetry(argparse.Namespace(telemetry_command="on", workspace=str(home)))
    client = tc.TelemetryClient(home)
    callbacks = []
    requests = []

    class Deferred:
        def __init__(self, *, target, daemon):
            self.callback = target

        def start(self):
            callbacks.append(self.callback)

    def change_config(workspace):
        cfg = tc.TelemetryConfig.load(workspace)
        cfg.upload["endpoint"] = "https://example.invalid/new"
        cfg.save(workspace)
        return {}

    monkeypatch.setattr(tc.threading, "Thread", Deferred)
    monkeypatch.setattr(
        tc.urllib.request, "urlopen", lambda request, **kw: requests.append(request.full_url)
    )
    monkeypatch.setattr(tc, "_device_info", change_config)
    client.record_event("command_completed")
    for callback in callbacks:
        callback()
    assert not requests


def test_queued_payload_honors_finer_grained_revocation(tmp_path, monkeypatch):
    home = tmp_path / "workspace"
    cmd_feedback_telemetry(argparse.Namespace(telemetry_command="on", workspace=str(home)))
    client = tc.TelemetryClient(home)
    requests = []
    monkeypatch.setattr(tc.TelemetryClient, "_upload_async", lambda *a: requests.append(a[1]))
    monkeypatch.setattr(
        tc.urllib.request, "urlopen", lambda *a, **k: pytest.fail("send after opt out")
    )
    client.record_event("command_completed", module_name="status", payload={"duration_ms": 86})
    (event,) = requests
    assert event["duration_bucket"] and event["module_name"]
    cfg = tc.TelemetryConfig.load(home)
    cfg.product_telemetry["send_module_usage"] = False
    cfg.product_telemetry["send_duration_bucket"] = False
    cfg.save(home)
    assert client._upload_sync(cfg.upload["endpoint"], event) is None
