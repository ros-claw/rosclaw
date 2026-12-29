"""T1：四 UID、四真实进程的 operator 安全 e2e（docker 容器内运行）。

本测试**不伪造 peer、不同 UID 绕行**——容器内创建
rosclawd/agent/operator/worker 四个真实用户与四个真实进程，
正向唯一成功、负向全部 fail closed。

仅在 docker 不可用时跳过并如实说明；CI 的
`cross-uid-operator-e2e` job 负责构建镜像并必跑。
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
RUN_SH = REPO / "scripts" / "e2e" / "operator_cross_uid" / "run.sh"


def _docker_ready() -> tuple[bool, str]:
    if shutil.which("docker") is None:
        return False, "docker CLI unavailable"
    try:
        probe = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"docker daemon unavailable: {exc}"
    if probe.returncode != 0:
        return False, f"docker daemon unavailable: {probe.stderr.strip()[:120]}"
    return True, ""


@pytest.mark.integration
def test_cross_uid_operator_e2e() -> None:
    ready, reason = _docker_ready()
    if not ready:
        pytest.skip(f"T1 cross-UID e2e requires docker: {reason}")
    result = subprocess.run(["bash", str(RUN_SH)], capture_output=True, text=True, timeout=1200)
    output = result.stdout + result.stderr
    assert result.returncode == 0, f"T1 cross-UID e2e failed:\n{output[-3000:]}"
    from scripts.e2e.operator_cross_uid import entrypoint as gate

    count = len(gate.REQUIRED)
    assert f"== T1 RESULT: {count}/{count} passed ==" in result.stdout.splitlines()


def test_registry_marker_cannot_skip_a_failed_run(monkeypatch):
    monkeypatch.setitem(globals(), "_docker_ready", lambda: (True, ""))
    failed = subprocess.CompletedProcess(
        [], 1, "REGISTRY_OK\n[FAIL] operator_full_decision_chain", ""
    )
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: failed)
    with pytest.raises((pytest.skip.Exception, AssertionError)) as exc:
        test_cross_uid_operator_e2e()
    assert isinstance(exc.value, AssertionError)


@pytest.mark.parametrize("defect", ["missing", "extra", "duplicate", "failed", "none"])
def test_success_requires_the_complete_unique_matrix(defect, monkeypatch):
    from scripts.e2e.operator_cross_uid import entrypoint as gate

    rows = [(name, True, "") for name in gate.REQUIRED]
    if defect == "missing":
        rows.remove(("operator_full_decision_chain", True, ""))
    if defect == "duplicate":
        rows.append(rows[0])
    if defect == "extra":
        rows.append(("extra", True, ""))
    if defect == "failed":
        rows[0] = (rows[0][0], False, "")
    monkeypatch.setattr(gate, "RESULTS", rows)
    assert gate.finish(0) == int(defect != "none")


@pytest.mark.parametrize(
    ("code", "out", "passed"),
    [
        (0, "DENIED PERMISSION_DENIED\n", True),
        (1, "DENIED PERMISSION_DENIED", False),
        (0, "DENIED PERMISSION_DENIED\nOTHER", False),
        (0, "DENIED_AT_CHALLENGE TIMEOUT", False),
        (0, "DRIVER_ERROR PERMISSION_DENIED", False),
    ],
)
def test_expect_exact_driver_exit_and_message(code, out, passed):
    from scripts.e2e.operator_cross_uid import entrypoint as gate

    assert (
        gate.confirmed(subprocess.CompletedProcess([], code, out, ""), "DENIED PERMISSION_DENIED")
        is passed
    )


@pytest.mark.parametrize("defect", ["missing", "garbled", "duplicate", "wrong", "crash", "none"])
def test_proposal_must_match_expected_action(defect):
    import json

    from rosclaw.operator.store import proposal_id
    from scripts.e2e.operator_cross_uid import entrypoint as gate

    action = "act-e2e-shadow"
    req = proposal_id(action)
    body = json.dumps({"action_id": action, "request_id": req})
    if defect == "garbled":
        body = body[:-1]
    if defect == "duplicate":
        body = '{"request_id": "", ' + body[1:]
    if defect == "missing":
        body = body.replace(req, "")
    if defect == "wrong":
        body = body.replace(action, action + "-other")
    result = subprocess.CompletedProcess([], int(defect == "crash"), body, "")
    assert gate.created(result, action) == (req if defect == "none" else None)


@pytest.mark.parametrize(("build", "runs"), [("ok", True), ("fail", False), ("empty", False)])
def test_run_uses_only_fresh_build_id(tmp_path, build, runs):
    if os.name != "posix" or not shutil.which("bash"):
        pytest.skip("Docker acceptance wrapper requires a POSIX shell")

    # A pre-existing tag must neither skip this build nor be used to run the test.
    docker = tmp_path / "docker"
    docker.write_text(
        """#!/bin/bash
set -eu
echo "$*" >> "$LOG"
if [[ $1 == build ]]; then
  [[ $BUILD != fail ]] || exit 1
  while [[ $# -gt 1 ]]; do
    if [[ $1 == --iidfile && $BUILD == ok ]]; then echo "$BUILT" > "$2"; fi
    shift
  done
fi
"""
    )
    docker.chmod(0o755)
    log = tmp_path / "calls"
    built = "sha256:" + "5" * 64
    result = subprocess.run(
        ["bash", str(RUN_SH)],
        capture_output=True,
        text=True,
        timeout=10,
        env=dict(
            os.environ, PATH=f"{tmp_path}:/usr/bin:/bin", LOG=str(log), BUILD=build, BUILT=built
        ),
    )
    calls = log.read_text().splitlines()
    assert calls[0].startswith("build ")
    assert (result.returncode == 0) is runs
    assert len(calls) == 1 + int(runs)
    if runs:
        assert calls[1].split() == ["run", "--rm", "--pull=never", "--network", "none", built]
