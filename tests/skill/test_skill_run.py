"""Host software provisioning belongs to the operator. Old jobs stay inspectable."""

import importlib.util
import json
import sys

import pytest

from rosclaw import entrypoint


def _cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["rosclaw", *args])
    try:
        return entrypoint.main()
    except SystemExit as error:
        return error.code


@pytest.mark.parametrize(
    "args",
    [
        ("host", "authorize", "--help"),
        ("host", "execute", "--help"),
        ("skill", "run", "ros-claw/ros_install", "--action", "plan"),
        ("skill", "run", "ros-claw/ros_install", "--action", "install", "--approve", "unused"),
    ],
)
def test_no_host_operation_or_plan_cli(rosclaw_home, monkeypatch, args):
    assert _cli(monkeypatch, *args) == 2
    assert not (rosclaw_home / "skills/jobs").exists()


def test_physical_skill_alias_dispatches_to_invoke(rosclaw_home, monkeypatch):
    from rosclaw.skill import operations

    calls = []

    def stub(args):
        calls.append((args.skill_id, args.input, args.json))
        return 0

    monkeypatch.setattr(operations, "cmd_skill_invoke", stub)
    for alias in ("invoke", "run"):
        assert _cli(monkeypatch, "skill", alias, "read-only", '{"frames":1}', "--json") == 0
    assert calls == [("read-only", '{"frames":1}', True)] * 2


def test_legacy_host_job_is_cli_only_and_immutable(rosclaw_home, monkeypatch, capsys):
    path = rosclaw_home / "skills/jobs/job-7f03242fc460.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "job_id": path.stem,
        "status": "AUTHORIZED",
        "skill": "legacy/plan",
        "receipt_path": "/historical/path",
        "plan_hash": "abc",
    }
    original = json.dumps(record)
    path.write_text(original)
    before = path.stat().st_mtime_ns
    assert _cli(monkeypatch, "skill", "job", path.stem, "--json") == 0
    assert json.loads(capsys.readouterr().out) == record
    assert path.read_text() == original and path.stat().st_mtime_ns == before
    assert _cli(monkeypatch, "skill", "job", path.stem) == 0
    assert "read-only" in capsys.readouterr().out.lower()
    assert not (path.parent / "new").exists()
    assert _cli(monkeypatch, "skill", "job", "../" + path.stem) == 1
    path.rename(path.with_name("moved.json"))
    path.symlink_to(path.with_name("moved.json"))
    assert _cli(monkeypatch, "skill", "job", path.stem) == 1
    path.unlink()
    path.write_text(json.dumps(dict(record, job_id="different")))
    assert _cli(monkeypatch, "skill", "job", path.stem) == 1


def test_no_privileged_runner_or_downloaded_planner():
    from rosclaw.skill import service

    assert importlib.util.find_spec("rosclaw.hostops") is None
    assert not hasattr(service, "load_skill_callable")
    assert not hasattr(service.SkillService, "plan")
    assert not hasattr(service, "build_skill_plan")
