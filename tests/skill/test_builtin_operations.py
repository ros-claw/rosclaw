"""Installed builtins do not select a second robot or import provider handlers."""

import json
import subprocess
import sys

import pytest

from rosclaw.daemon.client import DaemonClient
from rosclaw.entrypoint import _dispatch


def call(monkeypatch, capsys, *args):
    argv = ["skill", *args, "--json"]
    monkeypatch.setattr(sys, "argv", ["rosclaw", *argv])
    code = _dispatch(argv)
    out, err = capsys.readouterr()
    assert "private-value" not in out + err
    return code, json.loads(out)


@pytest.mark.parametrize("alias", ["invoke", "run"])
@pytest.mark.parametrize(
    "args",
    [
        ("not-json-private-value",),
        ("[]",),
        ("null",),
        ('{"body_id":"cam","body_id":"d405"}',),
        ('{"count":1e400}',),
        ('{"body_id":"cam"}', "--body", "different"),
        ('{"workspace":"/tmp/ignored"}', "--workspace", "/tmp/elsewhere"),
        ('{"output_dir":"a"}', "--output", "b"),
        ('{"body_id":"current","action_id":"snap"}',),
        ('{"trace_id":"trace-a"}', "--trace-id", "other"),
        ('{"trace_id":false}',),
        ('{"body_id":false}',),
        ('{"workspace":null}',),
        ('{"metadata":[{"serviceToken":"private-value"}]}',),
        ('{"body_id":"cam","action_id":"snap"}', "--trace-id", "../bad"),
    ],
)
def test_invalid_argument_never_enters_the_executor(alias, args, monkeypatch, capsys, rosclaw_home):
    from rosclaw.skill_manager.executor import SkillExecutor

    monkeypatch.setattr(
        SkillExecutor, "execute", lambda *a, **kw: pytest.fail("invalid input executed")
    )
    code, out = call(monkeypatch, capsys, alias, "realsense_capture_rgbd", *args)
    assert code != 0 and out["status"] == "error" and out["reason"] == "INVALID_ARGUMENT"


@pytest.mark.parametrize(
    "name",
    ["pid_move", "reach", "grasp", "navigate", "inspect", "absent", "realsense_capture_rgbd@0.1.0"],
)
def test_only_shipped_handlers_are_invokable(name, monkeypatch, capsys, rosclaw_home):
    code, out = call(monkeypatch, capsys, "invoke", name)
    assert code != 0 and out["reason"] == "SKILL_NOT_FOUND"
    assert name not in out["available"]


def test_skill_list_matches_check_and_blocked_invocation(monkeypatch, capsys, rosclaw_home):
    code, report = call(monkeypatch, capsys, "list")
    assert not code
    entries = {s["skill_id"]: s for s in report["skills"]}
    assert entries["realsense_capture_rgbd"]["handler_available"]
    assert set(entries) == {"realsense_capture_rgbd", "scene_risk_scan"}
    assert not entries["scene_risk_scan"]["handler_available"]
    code, check = call(monkeypatch, capsys, "check", "scene_risk_scan")
    assert code == 0 and check["found"] and check["status"] == "unavailable"
    assert not check["handler_available"] and not check["usable_for_real_execution"]
    code, out = call(monkeypatch, capsys, "run", "scene_risk_scan")
    assert code != 0 and out["status"] == "blocked" and out["reason"] == "SKILL_HANDLER_UNAVAILABLE"


def test_wrong_manifest_does_not_become_available(rosclaw_home, monkeypatch, capsys):
    path = rosclaw_home / "skills/test.skill.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("skill_id: another\n")
    code, out = call(monkeypatch, capsys, "check", "test")
    assert code != 0 and not out["found"]


def test_readonly_builtin_cannot_be_replaced_by_runtime_plugins(monkeypatch, capsys, rosclaw_home):
    from rosclaw.runtime.plugin import RuntimeSkillPlugin, get_runtime_plugin

    def unexpected(*a, **kw):
        pytest.fail("Receipt requested an unscoped runtime handler")

    monkeypatch.setattr(RuntimeSkillPlugin, "discover_handlers", unexpected)
    monkeypatch.setattr(get_runtime_plugin(), "get_handler", unexpected)
    code, out = call(
        monkeypatch, capsys, "run", "realsense_capture_rgbd", "--trace-id", "trace-test"
    )
    assert code == 1 and out["trace_id"] == "trace-test"
    assert out["status"] == "blocked" and out["reason"] == "GUARDED_CAPTURE_REQUIRED"


def test_skill_invocation_cli_does_not_load_another_runtime(tmp_path, rosclaw_home):
    script = """
from rosclaw.entrypoint import _dispatch
import sys
for args in [["list"],["check","realsense_capture_rgbd"],["run","realsense_capture_rgbd"]]:
    sys.argv=["rosclaw","skill",*args,"--json"]
    assert _dispatch(sys.argv[1:])==(1 if args[0]=="run" else 0)
    heavy={"rosclaw.cli","rosclaw.core.runtime","rosclaw.mcp.server","torch","pyseekdb","mujoco","rosclaw.provider.adapters.generic"} & set(sys.modules)
    assert not heavy,heavy
"""
    p = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=20
    )
    assert p.returncode == 0, p.stderr


def test_handler_exceptions_do_not_disclose_private_context(rosclaw_home, monkeypatch, capsys):
    def failed(*a, **kw):
        raise ValueError("private-value")

    monkeypatch.setattr(DaemonClient, "get_execution_receipt", failed)
    code, out = call(
        monkeypatch,
        capsys,
        "invoke",
        "realsense_capture_rgbd",
        '{"action_id":"snap","body_id":"d405"}',
    )
    assert code != 0 and out["status"] == "error"
