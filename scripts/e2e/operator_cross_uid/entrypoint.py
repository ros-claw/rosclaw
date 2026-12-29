#!/usr/bin/env python3
"""T1 跨 UID 四进程 operator e2e（容器内驱动，root 编排）。

角色（真实不同 UID、真实独立进程、真实 socket IPC）：

* rcd  (uid 2001, rosclawd-test)     — rosclawd + enrollment 管理员
* rca  (uid 2002, rosclaw-agent-test)— Agent 侧：创建 proposal
* rco  (uid 2003, rosclaw-operator)  — operatord 侧：enroll/sign/decide
* rcw  (uid 2004, rosclaw-worker)    — worker：对所有控制 socket 必须 EACCES

正向唯一成功；负向全部 fail closed。退出码 0 = 全部断言通过。
"""

from __future__ import annotations

import grp
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/tmp/e2e")
REPO = Path(os.environ.get("ROSCLAW_REPO", "/repo"))
PYTHON = sys.executable

USERS = {
    "rcd": 2001,
    "rca": 2002,
    "rco": 2003,
    "rcw": 2004,
}
CONTROL_GROUP = "rccontrol"

REQUIRED = frozenset(
    {
        "daemon_starts",
        "daemon_socket_0660_group",
        "worker_daemon_socket_eacces",
        "operator_enroll",
        "rca_operator_key_eacces",
        "rcd_operator_key_eacces",
        "worker_operator_key_eacces",
        "agent_cannot_register_enrollment",
        "admin_registers_operator",
        "agent_creates_proposal",
        "agent_cannot_decide",
        "operator_full_decision_chain",
        "action_terminal_shadow",
        "installed_tty_decline",
        "installed_tty_accept",
        "reviewed_shadow_terminal",
        "foreground_review_decline",
        "foreground_review_accept",
        "internal_arm_permit_not_ipc",
        "enrollment_survives_restart",
        "rca_ledger_eacces",
        "rco_ledger_eacces",
        "rcw_ledger_eacces",
        "restart_clean",
        "history_survives_restart",
        "dispatch_count",
        "shutdown_clean",
    }
)

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def confirmed(result: subprocess.CompletedProcess, message: str) -> bool:
    return result.returncode == 0 and result.stdout.splitlines() == [message]


def payload(result: subprocess.CompletedProcess) -> dict:
    from rosclaw.utils.files import parse_json_value

    if not result.returncode:
        try:
            value = parse_json_value(result.stdout)
        except (ValueError, RecursionError):
            return {}
        if isinstance(value, dict):
            return value
    return {}


def created(result: subprocess.CompletedProcess, action_id: str) -> str | None:
    from rosclaw.operator.store import proposal_id

    expected = proposal_id(action_id)
    if payload(result) == {"request_id": expected, "action_id": action_id}:
        return expected
    return None


def private_file(path: Path, user: str) -> bool:
    st = path.lstat()
    return (
        stat.S_ISREG(st.st_mode)
        and st.st_size > 0
        and st.st_uid == USERS[user]
        and stat.S_IMODE(st.st_mode) == 0o600
    )


def sh(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=120, **kwargs)


def as_user(
    user: str,
    script: str,
    *args: str,
    extra_groups: list[str] | None = None,
    env: dict | None = None,
    background: bool = False,
):
    """以指定用户运行 driver 子命令。"""
    uid = USERS[user]
    cmd = [
        "setpriv",
        f"--reuid={uid}",
        f"--regid={uid}",
        *(["--groups", ",".join(extra_groups)] if extra_groups else ["--clear-groups"]),
        PYTHON,
        str(REPO / "scripts" / "e2e" / "operator_cross_uid" / "driver.py"),
        script,
        *args,
    ]
    full_env = dict(os.environ)
    full_env.update(env or {})
    if background:
        return subprocess.Popen(cmd, env=full_env)
    return sh(cmd, env=full_env)


def setup_users() -> None:
    sh(["groupadd", CONTROL_GROUP], check=True)
    for name, uid in USERS.items():
        sh(["useradd", "-u", str(uid), "-M", "-s", "/usr/sbin/nologin", "-U", name], check=True)
    # 控制组：daemon+agent+operator；worker 绝不入组。
    for name in ("rcd", "rca", "rco"):
        sh(["usermod", "-aG", CONTROL_GROUP, name], check=True)
    shutil.rmtree(ROOT, ignore_errors=True)
    for name in USERS:
        home = ROOT / name
        home.mkdir(parents=True)
        shutil.chown(home, user=name, group=name)
        os.chmod(home, 0o700)
    # daemon runtime 目录在 0700 home 之外：rcd:rccontrol 0750
    # （P0-2 布局——跨 UID 可达，worker 不可达）。
    run_dir = ROOT / "runtime" / "rosclawd"
    run_dir.mkdir(parents=True)
    shutil.chown(run_dir, user="rcd", group=CONTROL_GROUP)
    os.chmod(run_dir, 0o750)
    # shared：operator 导出公钥给管理员（组可写）。
    shared = ROOT / "shared"
    shared.mkdir()
    shutil.chown(shared, user="root", group=CONTROL_GROUP)
    os.chmod(shared, 0o775)


def main() -> int:
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("driver assertions must be enabled")
    setup_users()
    env = {
        "ROSCLAW_DAEMON_UID": "2001",
        "ROSCLAW_DAEMON_SOCKET": str(ROOT / "runtime" / "rosclawd" / "rosclawd.sock"),
    }

    def control(account, command, *args):
        return as_user(account, command, *args, extra_groups=[CONTROL_GROUP], env=env)

    # 1. 启动 rosclawd（uid rcd，控制组 socket）。
    daemon_proc = as_user("rcd", "daemon", extra_groups=[CONTROL_GROUP], env=env, background=True)
    try:
        sock = ROOT / "runtime" / "rosclawd" / "rosclawd.sock"
        for _ in range(100):
            if sock.exists():
                break
            if daemon_proc.poll() is not None:
                record("daemon_starts", False, f"exit={daemon_proc.returncode}")
                return finish(1)
            time.sleep(0.1)
        record("daemon_starts", sock.is_socket() and daemon_proc.poll() is None)
        if not sock.is_socket():
            return finish(1)
        # socket 权限：0660 + rccontrol。
        st = sock.stat()
        record(
            "daemon_socket_0660_group",
            st.st_uid == USERS["rcd"]
            and stat.S_IMODE(st.st_mode) == 0o660
            and st.st_gid == grp.getgrnam(CONTROL_GROUP).gr_gid,
            oct(st.st_mode & 0o777),
        )

        # 2. worker 对所有控制 socket EACCES。
        r = as_user("rcw", "probe_daemon_socket", env=env)
        record("worker_daemon_socket_eacces", confirmed(r, "EACCES"))

        enrollment = payload(control("rco", "enroll"))
        digest = enrollment.get("record_sha256")
        enrollment_id = enrollment.get("enrollment_id")
        ok = (
            isinstance(digest, str)
            and bool(digest)
            and isinstance(enrollment_id, str)
            and bool(enrollment_id)
            and private_file(ROOT / "rco" / "operatord" / "operator-identity.json", "rco")
        )
        record("operator_enroll", ok)
        if not ok:
            return finish(1)
        for account in ("rca", "rcd", "rcw"):
            probe = (
                as_user("rcw", "probe_operator_key", env=env)
                if account == "rcw"
                else control(account, "probe_operator_key")
            )
            prefix = "worker" if account == "rcw" else account
            record(prefix + "_operator_key_eacces", confirmed(probe, "EACCES"))

        r = control("rca", "register_attacker")
        record("agent_cannot_register_enrollment", confirmed(r, "DENIED PERMISSION_DENIED"))
        registered = payload(control("rcd", "register_operator", digest))
        record(
            "admin_registers_operator",
            registered.get("registered") is True
            and registered.get("status") == "active"
            and registered.get("enrollment_id") == enrollment_id
            and registered.get("operator_uid") == USERS["rco"],
        )

        proposal_id = created(control("rca", "create_proposal"), "act-e2e-shadow")
        record("agent_creates_proposal", proposal_id is not None)
        if not proposal_id:
            return finish(1)
        r = control("rca", "agent_self_decide", proposal_id)
        record("agent_cannot_decide", confirmed(r, "DENIED_AT_CHALLENGE PERMISSION_DENIED"))
        r = control("rco", "operator_decide", proposal_id)
        record("operator_full_decision_chain", confirmed(r, "RECEIPT_OK"))
        record("action_terminal_shadow", confirmed(control("rca", "await_action"), "TERMINAL_OK"))

        # Check each real file before asserting that non-owners cannot open it.
        for name in (
            "ledger.sqlite3",
            "ledger.sqlite3.anchor",
            "ledger.key",
            "operator-enrollments.json",
        ):
            if not private_file(ROOT / "rcd" / "state" / name, "rcd"):
                raise RuntimeError("missing or unsafe daemon state: " + name)
        for account in ("rca", "rco", "rcw"):
            probe = (
                as_user("rcw", "probe_ledger", env=env)
                if account == "rcw"
                else control(account, "probe_ledger")
            )
            record(account + "_ledger_eacces", confirmed(probe, "EACCES"))

        for case in ("decline", "accept"):
            r = control("rca", "create_proposal", "-" + case)
            ok = created(r, "act-e2e-shadow-" + case) is not None and confirmed(
                control("rco", "review_shadow_fixture", case), "REVIEW_SHADOW_OK"
            )
            record("installed_tty_" + case, ok)
            if case == "accept":
                record(
                    "reviewed_shadow_terminal",
                    confirmed(control("rca", "await_action"), "TERMINAL_OK"),
                )
        for case in ("decline", "accept"):
            marker = ROOT / "shared" / "fixture-id"
            marker.unlink(missing_ok=True)
            agent = as_user(
                "rca",
                "guarded_shadow_fixture",
                case,
                extra_groups=[CONTROL_GROUP],
                env=env,
                background=True,
            )
            ok = False
            try:
                deadline = time.monotonic() + 12
                while not marker.exists() and agent.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
                if marker.exists():
                    review = as_user(
                        "rco",
                        "review_shadow_fixture",
                        case,
                        "-sdk",
                        extra_groups=[CONTROL_GROUP],
                        env=env,
                    )
                    ok = confirmed(review, "REVIEW_SHADOW_OK") and agent.wait(timeout=15) == 0
            finally:
                if agent.poll() is None:
                    agent.terminate()
                    agent.wait(timeout=5)
            record("foreground_review_" + case, ok)
        r = control("rca", "probe_internal_methods")
        record("internal_arm_permit_not_ipc", confirmed(r, "INTERNAL_OK"))

        daemon_proc.terminate()
        closed = daemon_proc.wait(timeout=15) == 0 and not sock.exists()
        record("restart_clean", closed)
        if not closed:
            return finish(1)
        daemon_proc = as_user(
            "rcd", "daemon", extra_groups=[CONTROL_GROUP], env=env, background=True
        )
        for _ in range(100):
            if sock.is_socket() or daemon_proc.poll() is not None:
                break
            time.sleep(0.1)
        r = control("rcd", "check_registry_after_restart", proposal_id)
        record("enrollment_survives_restart", confirmed(r, "REGISTRY_OK"), r.stderr[-180:])
        r = control("rca", "check_history", proposal_id)
        record("history_survives_restart", confirmed(r, "HISTORY_OK"), r.stderr[-180:])
    finally:
        daemon_proc.terminate()
        try:
            clean = daemon_proc.wait(timeout=15) == 0
        except subprocess.TimeoutExpired:
            daemon_proc.kill()
            daemon_proc.wait(timeout=5)
            clean = False
    record("shutdown_clean", clean and not sock.exists())
    # Record every invocation in the executor, independently of ticket/receipt state.
    calls = (ROOT / "rcd" / "dispatches").read_text().splitlines()
    record(
        "dispatch_count",
        calls == ["act-e2e-shadow", "act-e2e-shadow-accept", "act-e2e-shadow-sdk-accept"],
    )
    return finish(0)


def finish(code: int) -> int:
    seen = {name for name, _, _ in RESULTS}
    if seen != REQUIRED or len(seen) != len(RESULTS):
        print(f"Incomplete or duplicate checks: {sorted(seen ^ REQUIRED)}", flush=True)
        return 1
    failed = [name for name, ok, _ in RESULTS if ok is not True]
    print(f"\n== T1 RESULT: {len(RESULTS) - len(failed)}/{len(RESULTS)} passed ==", flush=True)
    if failed:
        print("FAILED: " + ", ".join(failed), flush=True)
        return 1
    return code


if __name__ == "__main__":
    if os.geteuid() != 0:
        print("entrypoint must run as root (user creation)", file=sys.stderr)
        sys.exit(2)
    sys.exit(main())
