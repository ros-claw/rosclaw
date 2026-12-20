"""A local export and a permission to send structured feedback are independent."""

from __future__ import annotations

import io
import json
import os
import tarfile
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest
import requests

from rosclaw.feedback.config import FeedbackConfig
from rosclaw.feedback.consent import ConsentManager
from rosclaw.feedback.export import FeedbackExporter
from rosclaw.feedback.installation import InstallationManager
from rosclaw.feedback.store import append_event, event_file_for_date
from rosclaw.feedback.upload import FeedbackUploader


@pytest.fixture
def manual(tmp_path, monkeypatch):
    home = tmp_path / "work"
    install = InstallationManager(home)
    install.ensure_installation()
    cfg = FeedbackConfig()
    cfg.collect["human_feedback"]["local_only"] = False
    cfg.save(home)
    append_event(
        event_file_for_date(home, "feedback"), {"category": "human_feedback", "message": "fixture"}
    )
    sent = []

    def post(endpoint, **options):
        handle = options["files"]["bundle"][1]
        sent.append((endpoint, options, handle if isinstance(handle, bytes) else handle.read()))
        response = Mock(status_code=200, text='{"ok":true}')
        response.json.return_value = {"ok": True}
        return response

    monkeypatch.setattr(requests, "post", post)
    return home, ConsentManager(home), sent


def _members(data):
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        return {name: archive.extractfile(name).read().decode() for name in archive.getnames()}


@pytest.mark.parametrize(
    "state",
    ["never", "product", "diagnostic", "revoke", "malformed", "disabled", "recipient", "local"],
)
def test_upload_needs_specific_current_consent(manual, state):
    home, manager, sent = manual
    if state == "product":
        manager.set_product_telemetry(True)
    elif state == "diagnostic":
        manager.set_diagnostics(True)
    elif state != "never":
        manager.set_rich_feedback(True)
        if state == "revoke":
            manager.revoke_all()
        elif state == "malformed":
            manager.path.write_text('{"rich_feedback":"yes"}')
        else:
            cfg = FeedbackConfig.load(home)
            if state == "recipient":
                cfg.upload["endpoint"] = "https://elsewhere.invalid/feedback"
            elif state == "local":
                cfg.collect["human_feedback"]["local_only"] = True
            else:
                cfg.mode["upload"] = False
            cfg.save(home)
    result = FeedbackUploader(home).upload(redact=True)
    assert not sent
    assert result["ok"] is False
    assert not list(home.rglob("*.tar.gz"))


@pytest.mark.parametrize(
    "value",
    [
        "[broken",
        "upload: 1",
        "upload: {timeout_seconds: -1}",
        "mode: {enabled: 'true'}",
        "upload: {endpoint: http://example.invalid/test}",
        "upload: {endpoint: 'https://user:pass@example.invalid'}",
    ],
)
def test_bad_config_does_not_fall_back_to_upload_defaults(manual, value):
    home, manager, sent = manual
    manager.set_rich_feedback(True)
    (home / "config" / "feedback.yaml").write_text(value)
    result = FeedbackUploader(home).upload(redact=True)
    assert not sent and result["ok"] is False


def test_redact_is_explicit_recursive_and_not_overridable(manual):
    home, _, _ = manual
    config = FeedbackConfig.load(home)
    config.redaction["text"]["enabled"] = False
    config.save(home)
    row = {
        "name": "demo@example.test",
        "details": [
            [
                {
                    "Authorization": "Bearer local-only",
                    "password": "abc",
                    "user@example.test": "ok",
                    "log": "mail abc@example.test",
                }
            ]
        ],
        "note": "Bearer sample-only-demo",
    }
    append_event(event_file_for_date(home, "feedback"), row)
    exporter = FeedbackExporter(home)
    path = exporter.export(redact=True)
    data = _members(path.read_bytes())["feedback.jsonl"]
    assert (
        "@example.test" not in data
        and '"abc"' not in data
        and "local-only" not in data
        and "sample-only-demo" not in data
    )
    assert "[REDACTED_EMAIL]" in data


def test_exports_never_overwrite_a_bundle_or_follow_symlinks(manual, tmp_path):
    home, _, _ = manual
    exporter = FeedbackExporter(home)
    one = exporter.export(redact=True)
    first = one.read_bytes()
    two = exporter.export(redact=False)
    assert one != two and one.read_bytes() == first
    assert not (os.stat(one).st_mode & 0o077)
    link = tmp_path / "out"
    link.symlink_to(one)
    with pytest.raises((ValueError, OSError)):
        exporter.export(output_path=link)
    assert one.read_bytes() == first


def test_one_day_excludes_yesterday(manual):
    home, _, _ = manual
    append_event(
        event_file_for_date(home, "feedback", datetime.now(UTC) - timedelta(days=1)),
        {"yesterday": True},
    )
    members = _members(FeedbackExporter(home).export(days=1).read_bytes())
    assert "yesterday" not in members["feedback.jsonl"]


@pytest.mark.parametrize("state", ["revoked", "rotated", "moved", "local"])
def test_retry_revalidates_recipient_identity_and_policy(manual, state, monkeypatch):
    home, manager, _ = manual
    manager.set_rich_feedback(True)

    def revoke(*args, **kwargs):
        if state == "revoked":
            manager.revoke_all()
        elif state == "rotated":
            manager.installation.reset_installation_id()
        else:
            cfg = FeedbackConfig.load(home)
            if state == "local":
                cfg.collect["human_feedback"]["local_only"] = True
            else:
                cfg.upload["endpoint"] = "https://elsewhere.invalid/"
            cfg.save(home)
        raise requests.Timeout()

    post = Mock(side_effect=revoke)
    monkeypatch.setattr(requests, "post", post)
    result = FeedbackUploader(home).upload(redact=True)
    assert post.call_count == 1
    assert not result["ok"]


@pytest.mark.parametrize(
    "options", [{"days": -1}, {"days": 0}, {"days": True}, {"include_media": True}, {"redact": 1}]
)
def test_invalid_options_and_unsupported_media(manual, options):
    home, manager, sent = manual
    manager.set_rich_feedback(True)
    result = FeedbackUploader(home).upload(**({"redact": True} | options))
    assert result["ok"] is False
    assert not sent


def test_wire_contains_only_authorized_feedback(manual):
    home, manager, sent = manual
    assert manager.set_rich_feedback(True).rich_feedback
    append_event(
        event_file_for_date(home, "telemetry"), {"anonymous_installation_id": "previous-id"}
    )
    path = event_file_for_date(home, "feedback")
    append_event(path, {"category": "prompts", "prompt": "source-code"})
    append_event(path, {"category": "unknown", "raw": "source-code"})
    append_event(path, {"category": "failure_stats", "raw": "local-data"})
    append_event(
        path,
        {
            "category": "human_feedback",
            "message": "second",
            "attachments": ["source-code"],
            "payload": {"prompt": "raw-text"},
        },
    )
    assert FeedbackUploader(home).upload(redact=True)["ok"]
    ((endpoint, options, wire),) = sent
    assert endpoint == FeedbackConfig.load(home).upload["endpoint"]
    assert options["allow_redirects"] is False
    assert options["data"]["media_count"] == 0
    data = _members(wire)
    assert "telemetry.jsonl" not in data
    assert json.loads(data["manifest.json"])["feedback_event_count"] == 2
    records = [json.loads(line) for line in data["feedback.jsonl"].splitlines()]
    assert [r["category"] for r in records] == ["human_feedback"] * 2
    for marker in ["previous-id", "source-code", "local-data", "raw-text"]:
        assert marker not in str(data)


def test_upload_preview_is_local_and_follows_the_same_filter(manual):
    home, manager, sent = manual
    manager.set_rich_feedback(True)
    append_event(
        event_file_for_date(home, "feedback"), {"category": "prompts", "prompt": "private"}
    )
    result = FeedbackUploader(home).upload(redact=True, dry_run=True)
    assert result["ok"] and not sent
    from pathlib import Path

    content = _members(Path(result["bundle_path"]).read_bytes())
    assert "private" not in content["feedback.jsonl"]


@pytest.mark.parametrize(
    "code,body",
    [
        (307, {"ok": True}),
        (200, {"ok": "yes"}),
        (200, []),
        (200, {"ok": True, "message": "server-script"}),
    ],
)
def test_no_redirect_or_untrusted_output(manual, monkeypatch, code, body):
    home, manager, _ = manual
    manager.set_rich_feedback(True)
    response = Mock(status_code=code, text=json.dumps(body))
    response.json.return_value = body
    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    result = FeedbackUploader(home).upload(redact=True)
    assert post.call_args.kwargs["allow_redirects"] is False
    assert "server-script" not in str(result)
    assert result["ok"] is (code == 200 and isinstance(body, dict) and body.get("ok") is True)


def test_firstboot_binds_consent_to_existing_recipient(manual, monkeypatch):
    import sys

    from rosclaw import cli

    home, manager, sent = manual
    cfg = FeedbackConfig.load(home)
    cfg.upload["endpoint"] = "https://lab.invalid/submit"
    cfg.save(home)
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
    for positive in (True, False):
        opts = [] if positive else ["--no-rich-feedback"]
        monkeypatch.setattr(
            sys, "argv", ["rosclaw", "firstboot", "--yes", "--rich-feedback", *opts]
        )
        assert cli.main() in (0, 2)
        updated = FeedbackConfig.load(home)
        assert updated.upload["endpoint"] == "https://lab.invalid/submit"
        assert updated.collect["human_feedback"]["local_only"] is False
        assert manager.show().rich_feedback is positive
        result = FeedbackUploader(home).upload(redact=True)
        assert result["ok"] is positive
    ((endpoint, _, _),) = sent
    assert endpoint == "https://lab.invalid/submit"


def test_disabling_upload_does_not_overwrite_invalid_local_configuration(manual):
    from rosclaw.firstboot.telemetry import generate_feedback_yaml

    home, _, _ = manual
    path = home / "config" / "feedback.yaml"
    path.write_text("[broken")
    generate_feedback_yaml(home)
    assert path.read_text() == "[broken"


def test_cli_explains_no_events_and_redaction_failure(manual, monkeypatch, capsys):
    import sys

    from rosclaw import cli

    home, manager, sent = manual
    manager.set_rich_feedback(True)
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
    event_file_for_date(home, "feedback").write_text("")
    monkeypatch.setattr(sys, "argv", ["rosclaw", "feedback", "upload", "--redact"])
    assert cli.main() == 1
    assert "no_shareable_events" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["rosclaw", "feedback", "export", "--redact", "--days", "0"])
    assert cli.main() == 1
    assert "1 and 366" in capsys.readouterr().out
    assert not sent


@pytest.mark.parametrize("mode", ["symlink", "hardlink", "invalid", "bad_json"])
def test_local_files_cannot_be_substituted(manual, mode):
    home, manager, sent = manual
    manager.set_rich_feedback(True)
    path = event_file_for_date(home, "feedback")
    if mode in ("symlink", "hardlink"):
        side = home / "side"
        path.rename(side)
        if mode == "symlink":
            path.symlink_to(side)
        else:
            path.hardlink_to(side)
    else:
        with path.open("a") as f:
            f.write("[]\n" if mode == "invalid" else "bad\n")
    result = FeedbackUploader(home).upload(redact=True)
    assert result["ok"] is False and not sent


def test_old_recipient_consent_cannot_validate_a_new_snapshot(manual, monkeypatch):
    home, manager, sent = manual
    manager.set_rich_feedback(True)
    current = FeedbackConfig.load(home)
    other = FeedbackConfig.load(home)
    other.upload["endpoint"] = "https://wrong.invalid"
    # The policy checked for consent must match the policy selecting the URL.
    snapshots = iter([other, current, current, other])
    monkeypatch.setattr(FeedbackConfig, "load", lambda _: next(snapshots, other))
    result = FeedbackUploader(home).upload(redact=True)
    assert not sent and not result["ok"]


def test_sensitive_fields_are_not_exported_with_explicit_redaction(manual):
    home, _, _ = manual
    markers = ["x.key-123", "test:pw", "sk-example-token-5678901", "private-feedback"]
    row = {
        "message": "token=x.key-123 and password=test:pw and sk-example-token-5678901",
        "headers": {"X-Api-Key": "private-feedback"},
    }
    append_event(event_file_for_date(home, "feedback"), row)
    data = _members(FeedbackExporter(home).export(redact=True).read_bytes())["feedback.jsonl"]
    for marker in markers:
        assert marker not in data


@pytest.mark.parametrize("flag", ["diagnostics", "rich_feedback"])
def test_interactive_consent_uses_explicit_disable_first(manual, monkeypatch, flag):
    import argparse

    from rosclaw.firstboot import wizard

    home, _, _ = manual
    monkeypatch.setattr(wizard, "_interactive_workspace", lambda _: home)
    monkeypatch.setattr(wizard, "_interactive_profile", lambda _: "offline")
    monkeypatch.setattr(wizard, "_interactive_use_cases", lambda current: {})
    monkeypatch.setattr(wizard, "_interactive_robot", lambda: "sim_ur5e")
    monkeypatch.setattr(wizard, "_interactive_safety", lambda: "strict")
    monkeypatch.setattr(wizard, "ask_yes_no", lambda _, default: True)
    captured = {}
    monkeypatch.setattr(wizard, "_write_firstboot", lambda **kwargs: captured.update(kwargs) or 0)
    args = argparse.Namespace(force=True, dev=False, json=False, **{flag: True, "no_" + flag: True})
    assert wizard.run_firstboot_interactive(args) == 0
    assert captured[flag + "_enabled"] is False


def test_unrelated_previous_bundles_do_not_exhaust_upload_budget(manual):
    home, manager, sent = manual
    manager.set_rich_feedback(True)
    older = home / "feedback" / "bundles" / "history.tgz"
    older.parent.mkdir(parents=True)
    with older.open("wb") as stream:
        stream.truncate(26 * 1024 * 1024)
    assert FeedbackUploader(home).upload(redact=True)["ok"]
    assert len(sent) == 1


def test_retry_has_identical_reviewable_bytes(manual, monkeypatch):
    home, manager, _ = manual
    manager.set_rich_feedback(True)
    wire = []

    def send(url, **kwargs):
        _, data, _ = kwargs["files"]["bundle"]
        wire.append((data, kwargs["headers"]["Idempotency-Key"]))
        if len(wire) == 1:
            append_event(
                event_file_for_date(home, "feedback"),
                {"category": "human_feedback", "message": "new event"},
            )
            raise requests.Timeout()
        response = Mock(status_code=200)
        response.json.return_value = {"ok": True}
        return response

    monkeypatch.setattr(requests, "post", send)
    assert FeedbackUploader(home).upload(redact=True)["ok"]
    assert len(wire) == 2 and wire[0] == wire[1]
    assert "new event" not in _members(wire[0][0])["feedback.jsonl"]
