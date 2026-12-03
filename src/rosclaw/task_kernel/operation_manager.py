"""OperationManager V2（P1-B1，0824 总纲 §12）——长任务统一运营层。

Operation ≠ Worker：无模型的确定性执行过程（仿真 rollout、渲染、
数据处理、长测试、编译、ROS 2 Action）。核心不变量：

- 状态机：QUEUED → ADMITTED → RUNNING → SUCCEEDED/FAILED；
  cancel 经 CANCELING（带 reason）→ 原生确认后 CANCELLED，否则 LOST；失联 DEGRADED；
  重启不可证实 LOST。终态不可逆——迟到完成绝不覆盖。
- start() 立即返回 operation_id（不在调用方死等）；
- stdout/progress/heartbeat 全部进 task_events（单调 seq，断线从
  last_seq+1 重放，不重不漏）；
- **没有默认 wall-clock kill**：deadline 是任务语义、lease 是控制权、
  liveness timeout 只标 DEGRADED（§12.2）——sweep 永不杀进程；
- 重启恢复（reattach-or-LOST）：持久化出生身份与活进程匹配才 reattach
  （DEGRADED + pid-watcher）；退出码文件 → 应用真实终态；否则诚实 LOST。
  显式取消只向已证实独立会话的同一出生进程发送信号，确认停止后才 CANCELLED；
  主机进程停止不构成机器人物理停止证据。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rosclaw.contracts.common import new_id
from rosclaw.task_kernel.process_identity import (
    ProcessIdentity,
    session_members,
    signal_owned_members,
)

#: 终态集合（不可逆）。LOST：重启后无法证实结局的诚实终态。
OPERATION_TERMINAL = frozenset({"SUCCEEDED", "FAILED", "CANCELLED", "LOST"})

_LOG = logging.getLogger("rosclaw.operation_manager")

#: 单行输出事件的最大字节（防爆 task_events）。
_MAX_OUTPUT_CHUNK = 4000

#: pid-watcher 轮询间隔（reattach 后等进程消失）。
_WATCH_POLL_S = 2.0


def _now() -> str:
    return datetime.now(UTC).isoformat()


class OperationManager:
    """operations 表 + task_events 事件流的唯一写者。"""

    def __init__(self, kernel, conn: sqlite3.Connection) -> None:
        self._kernel = kernel
        self._conn = conn
        self._procs: dict[str, asyncio.subprocess.Process] = {}
        self._process_admissions: dict[str, asyncio.Event] = {}
        self._drivers: dict[str, asyncio.Task] = {}
        # Cleanup belongs to the operation, even if its requesting task leaves.
        self._cancel_tasks: dict[str, asyncio.Task[None]] = {}
        # operation_id → (client, goal_id)——ROS 2 Action 操作（P1-B3）。
        self._actions: dict[str, tuple[object, str]] = {}
        self._action_results: dict[str, int] = {}
        self._action_terminal: dict[str, asyncio.Event] = {}
        self._lifecycle_lock = asyncio.Lock()
        self._starting: set[asyncio.Task] = set()
        self._closing = False
        self._close_task: asyncio.Task | None = None
        self._closed = False

    # --------------------------------------------------------------
    # 生命周期
    # --------------------------------------------------------------
    async def start(
        self,
        *,
        task_id: str,
        attempt_id: str,
        kind: str,
        argv: list[str],
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        resumable: bool = False,
        goal_id: str = "",
        provider: str = "process",
    ) -> dict[str, Any]:
        """Own admission/spawn even if the requesting transport disconnects."""
        async with self._lifecycle_lock:
            if self._closing:
                raise RuntimeError("Operation supervisor is closing")
            pending = asyncio.create_task(
                self._start_owned(
                    task_id=task_id,
                    attempt_id=attempt_id,
                    kind=kind,
                    argv=argv,
                    cwd=cwd,
                    env=env,
                    resumable=resumable,
                    goal_id=goal_id,
                    provider=provider,
                )
            )
            self._starting.add(pending)
            pending.add_done_callback(self._observe_start)
        return await asyncio.shield(pending)

    def _observe_start(self, task: asyncio.Task) -> None:
        self._starting.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            _LOG.error(
                "Owned operation admission failed",
                exc_info=(type(error), error, error.__traceback__),
            )

    async def close(self) -> None:
        """Explicit supervisor shutdown, not a liveness or duration timeout.

        Reap processes spawned by this manager before its journal closes.
        Abrupt-crash reattachment remains unchanged; unowned recovered PIDs
        are never signalled merely because their watcher is being closed.
        """
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close_owned())
        await asyncio.shield(self._close_task)

    async def _close_owned(self) -> None:
        async with self._lifecycle_lock:
            self._closing = True
            starting = tuple(self._starting)
        if starting:
            await asyncio.gather(*(asyncio.shield(t) for t in starting), return_exceptions=True)
        outcomes = await asyncio.gather(
            *(
                self.cancel(op, reason="supervisor_shutdown")
                for op in set(self._procs) | set(self._actions)
            ),
            return_exceptions=True,
        )
        # An earlier cancellation may already own the process and its pipes.
        cleanup = tuple(self._cancel_tasks.values())
        if cleanup:
            outcomes += await asyncio.gather(
                *(asyncio.shield(t) for t in cleanup), return_exceptions=True
            )
        failures = [r for r in outcomes if isinstance(r, BaseException)]
        if failures:
            raise RuntimeError("Owned operation cleanup is not confirmed") from failures[0]
        watchers = [t for t in self._drivers.values() if not t.done()]
        for task in watchers:
            task.cancel()
        if watchers:
            await asyncio.gather(*watchers, return_exceptions=True)
        self._closed = True

    async def _start_owned(
        self,
        *,
        task_id: str,
        attempt_id: str,
        kind: str,
        argv: list[str],
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        resumable: bool = False,
        goal_id: str = "",
        provider: str = "process",
    ) -> dict[str, Any]:
        """启动后台 operation——QUEUED→ADMITTED，立即返回。"""
        operation_id = new_id("op")
        goal_id = goal_id or new_id("goal")
        now = _now()
        task_row = self._conn.execute(
            "SELECT active_revision FROM tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
        revision = int(task_row["active_revision"]) if task_row else None
        exitcode_path = str(self._operations_dir() / f"{operation_id}.exitcode")
        self._conn.execute(
            "INSERT INTO operations (operation_id, task_id, attempt_id, kind, "
            "state, resumable, started_at, heartbeat_at, revision, goal_id, "
            "provider, exitcode_path) "
            "VALUES (?, ?, ?, ?, 'QUEUED', ?, ?, ?, ?, ?, ?, ?)",
            (
                operation_id,
                task_id,
                attempt_id,
                kind,
                1 if resumable else 0,
                now,
                now,
                revision,
                goal_id,
                provider,
                exitcode_path,
            ),
        )
        self._emit(
            task_id,
            "operation.queued",
            {"operation_id": operation_id, "goal_id": goal_id, "provider": provider, "kind": kind},
            operation_id=operation_id,
            attempt_id=attempt_id,
        )
        admitted = asyncio.Event()
        self._process_admissions[operation_id] = admitted
        try:
            proc = await self._spawn(operation_id, argv, cwd, env, exitcode_path)
            self._procs[operation_id] = proc
            identity = await ProcessIdentity.capture_started(proc)
            checkpoint = {
                "schema_version": "rosclaw.operation.process_checkpoint.v1",
                "process_identity": json.loads(identity.to_json()) if identity else None,
            }
            # Provider-private checkpoint metadata avoids changing any applied
            # migration. Missing birth evidence never authorizes PID adoption.
            self._conn.execute(
                "UPDATE operations SET pid = ?, checkpoint_json = ? WHERE operation_id = ?",
                (proc.pid, json.dumps(checkpoint), operation_id),
            )
            self._transition(
                operation_id,
                "ADMITTED",
                event="operation.admitted",
                payload={"pid": proc.pid, "argv": argv[:5]},
            )
            self._drivers[operation_id] = asyncio.create_task(
                self._drive(operation_id, task_id, attempt_id, proc)
            )
            return self.get(operation_id)
        except BaseException:
            # A failed admission is not proof that a remote/cancelled spawn
            # had no effect. Retain an honest terminal if no handle exists.
            if operation_id not in self._procs:
                self._write_terminal(
                    operation_id, "LOST", failure_code="process_admission_unconfirmed"
                )
            raise
        finally:
            admitted.set()
            self._process_admissions.pop(operation_id, None)

    async def _spawn(
        self,
        operation_id: str,
        argv: list[str],
        cwd: str | None,
        env: dict[str, str] | None,
        exitcode_path: str,
    ) -> asyncio.subprocess.Process:
        """exitcode wrapper：进程退出码落盘——agentd 死后重启 sweep
        仍能恢复真实终态（不靠运气）。"""
        spawn_env = dict(os.environ if env is None else env)
        spawn_env["OP_EXITCODE_FILE"] = exitcode_path
        wrapped = [
            "sh",
            "-c",
            '"$@"; rc=$?; printf %s "$rc" > "$OP_EXITCODE_FILE"',
            "op-wrap",
            *argv,
        ]
        return await asyncio.create_subprocess_exec(
            *wrapped,
            cwd=cwd,
            env=spawn_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )

    async def _drive(
        self,
        operation_id: str,
        task_id: str,
        attempt_id: str,
        proc: asyncio.subprocess.Process,
    ) -> None:
        """后台驱动：置 RUNNING → 读 stdout（output 事件 + heartbeat）
        → 进程退出 → 终态（账本优先于一切）。"""
        self._transition(operation_id, "RUNNING", event=None)
        assert proc.stdout is not None
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                text = line.decode(errors="replace")[:_MAX_OUTPUT_CHUNK]
                self._touch(operation_id, task_id)
                self._emit(
                    task_id,
                    "operation.output",
                    {"text": text},
                    operation_id=operation_id,
                    attempt_id=attempt_id,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - 读失败是数据
            self._emit(
                task_id,
                "operation.failed",
                {"error": f"reader: {exc}"[:300]},
                operation_id=operation_id,
                attempt_id=attempt_id,
            )
        returncode = await proc.wait()
        self._procs.pop(operation_id, None)
        current = self.get(operation_id)["state"]
        if current in ("CANCELING", "CANCELLED"):
            return  # 取消流程持有账本——迟到完成不覆盖
        # 权威退出码在 exitcode 文件（wrapper 自身的 rc 是 printf 的
        # 0——不能拿来判成败）；无文件（wrapper 被信号杀）回落 returncode。
        row = self.get(operation_id)
        file_rc = self._read_exitcode(str(row.get("exitcode_path") or ""))
        effective = file_rc if file_rc is not None else returncode
        await self._record_terminal(
            operation_id,
            "SUCCEEDED" if effective == 0 else "FAILED",
            failure_code="" if effective == 0 else f"exit_{effective}",
        )

    async def _record_terminal(
        self,
        operation_id: str,
        state: str,
        *,
        failure_code: str = "",
        result_ref: str = "",
    ) -> None:
        self._write_terminal(
            operation_id,
            state,
            failure_code=failure_code,
            result_ref=result_ref,
        )

    def _write_terminal(
        self,
        operation_id: str,
        state: str,
        *,
        failure_code: str = "",
        result_ref: str = "",
    ) -> None:
        """终态落账（终态不可逆——CANCELLED/LOST 不被迟到事件覆盖）。
        同步核心：Action result 回调（listener 线程）也走这里。

        CI 实证（p1b3 flake 根治）：CANCELING 也必须被保护——
        action_result(SUCCEEDED) 在取消宽限窗内到达时曾覆盖
        CANCELING（goal2 永远停在 SUCCEEDED）。取消流程持有账本：
        CANCELING 下只接受 CANCELLED（服务端 CANCELED 确认）或
        LOST（取消结果未确认）；SUCCEEDED/FAILED 是迟到完成，拒。"""
        row = self.get(operation_id)
        if row is None or row["state"] in OPERATION_TERMINAL:
            return
        if row["state"] == "CANCELING" and state not in {"CANCELLED", "LOST"}:
            return  # 取消流程持有账本；未确认结果也不能伪造 CANCELLED
        now = _now()
        self._conn.execute(
            "UPDATE operations SET state = ?, ended_at = ?, heartbeat_at = ?, "
            "failure_code = ?, result_ref = ? WHERE operation_id = ?",
            (
                state,
                now,
                now,
                failure_code,
                result_ref or row.get("result_ref") or "",
                operation_id,
            ),
        )
        event_type = {
            "SUCCEEDED": "operation.completed",
            "FAILED": "operation.failed",
            "CANCELLED": "operation.cancelled",
            "LOST": "operation.lost",
        }[state]
        self._emit(
            row["task_id"],
            event_type,
            {"operation_id": operation_id, "state": state, "failure_code": failure_code},
            operation_id=operation_id,
        )

    # --------------------------------------------------------------
    # ROS 2 Action provider（P1-B3，0824 总纲 §12/P1-B）
    # --------------------------------------------------------------
    async def start_action(
        self,
        *,
        task_id: str,
        attempt_id: str,
        action: str,
        action_type: str,
        args: dict,
        client,
        goal_id: str = "",
    ) -> dict[str, Any]:
        """Own native admission across caller loss and supervisor shutdown."""
        async with self._lifecycle_lock:
            if self._closing:
                raise RuntimeError("Operation supervisor is closing")
            pending = asyncio.create_task(
                self._start_action_owned(
                    task_id=task_id,
                    attempt_id=attempt_id,
                    action=action,
                    action_type=action_type,
                    args=args,
                    client=client,
                    goal_id=goal_id,
                )
            )
            self._starting.add(pending)
            pending.add_done_callback(self._observe_start)
        return await asyncio.shield(pending)

    async def _start_action_owned(
        self,
        *,
        task_id: str,
        attempt_id: str,
        action: str,
        action_type: str,
        args: dict,
        client,
        goal_id: str = "",
    ) -> dict[str, Any]:
        """ROS 2 Action → 同一 Operation 契约（QUEUED→ADMITTED→
        RUNNING；feedback→progress；result→终态）。"""
        from rosclaw.connectors.ros.action_client import (
            STATUS_CANCELED,
            STATUS_SUCCEEDED,
        )

        operation_id = new_id("op")
        goal_id = goal_id or new_id("goal")
        now = _now()
        task_row = self._conn.execute(
            "SELECT active_revision FROM tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
        revision = int(task_row["active_revision"]) if task_row else None
        self._conn.execute(
            "INSERT INTO operations (operation_id, task_id, attempt_id, kind, "
            "state, resumable, started_at, heartbeat_at, revision, goal_id, "
            "provider, exitcode_path) "
            "VALUES (?, ?, ?, ?, 'QUEUED', 0, ?, ?, ?, ?, 'ros2_action', '')",
            (operation_id, task_id, attempt_id, "action", now, now, revision, goal_id),
        )
        self._emit(
            task_id,
            "operation.queued",
            {
                "operation_id": operation_id,
                "goal_id": goal_id,
                "provider": "ros2_action",
                "action": action,
                "action_type": action_type,
            },
            operation_id=operation_id,
            attempt_id=attempt_id,
        )

        loop = asyncio.get_running_loop()

        def _marshal(fn):
            def _wrapped(*cb_args):
                try:
                    loop.call_soon_threadsafe(fn, *cb_args)
                except RuntimeError:
                    # 事件循环已关（测试相位）——同步执行；连接为
                    # check_same_thread=False 时安全。生产路径 loop 恒活。
                    fn(*cb_args)

            return _wrapped

        def _on_feedback(values: dict) -> None:
            if not self._closed:
                self.report_progress(operation_id, values)

        def _on_result(status: int, values: dict) -> None:
            if self._closed:
                return  # Unknown outcomes were already persisted; journal may be closed.
            result_ref = json.dumps(values, ensure_ascii=False)[:500]
            self._action_results[operation_id] = status
            self._action_terminal[operation_id].set()
            # Preserve a native terminal even when a prior cancellation owns
            # the Operation outcome. A late success cannot erase that intent.
            self._emit(
                task_id,
                "operation.native_result",
                {
                    "goal_id": goal_id,
                    "status": status,
                    "result_ref": result_ref,
                },
                operation_id=operation_id,
                attempt_id=attempt_id,
            )
            if status == STATUS_SUCCEEDED:
                state, code = "SUCCEEDED", ""
            elif status == STATUS_CANCELED:
                state = "CANCELLED"
                code = str(self.get(operation_id).get("cancel_reason") or "action_canceled")
            else:
                state, code = "FAILED", f"action_status_{status}"
            self._actions.pop(operation_id, None)
            self._write_terminal(
                operation_id,
                state,
                failure_code=code,
                result_ref=result_ref,
            )

        # Register the stable goal before transport. A failed send can have an
        # accepted remote effect and must remain owned for cancel/reconciliation.
        self._action_terminal[operation_id] = asyncio.Event()
        self._actions[operation_id] = (client, goal_id)
        try:
            client.send_goal(
                action=action,
                action_type=action_type,
                args=args,
                goal_id=goal_id,
                on_feedback=_marshal(_on_feedback),
                on_result=_marshal(_on_result),
            )
        except Exception as exc:  # noqa: BLE001 - transport failure is not no-effect proof
            self._conn.execute(
                "UPDATE operations SET state='DEGRADED', failure_code=? WHERE operation_id=?",
                ("action_admission_unknown", operation_id),
            )
            self._emit(
                task_id,
                "operation.degraded",
                {
                    "goal_id": goal_id,
                    "reason": "action_admission_unknown",
                    "error": f"{type(exc).__name__}: {exc}"[:500],
                },
                operation_id=operation_id,
                attempt_id=attempt_id,
            )
            return self.get(operation_id)
        self._transition(
            operation_id,
            "ADMITTED",
            event="operation.admitted",
            payload={"action": action, "goal_id": goal_id},
        )
        self._transition(operation_id, "RUNNING", event=None)
        return self.get(operation_id)

    async def wait(self, operation_id: str, *, timeout: float = 60.0) -> dict:
        """等终态（测试/短操作同步点——不是轮询生产路径）。"""
        driver = self._cancel_tasks.get(operation_id) or self._drivers.get(operation_id)
        if driver is not None:
            await asyncio.wait_for(asyncio.shield(driver), timeout=timeout)
        return self.get(operation_id)

    async def cancel_many(self, operation_ids: list[str], *, reason: str = "user") -> dict:
        """Report actual cancellation outcomes, never just the request count."""
        states = {}
        for operation_id in dict.fromkeys(operation_ids):
            await self.cancel(operation_id, reason=reason)
            states[operation_id] = str(self.get(operation_id).get("state", "UNKNOWN"))
        pending = sum(state == "CANCELING" for state in states.values())
        unknown = sum(state in {"LOST", "UNKNOWN"} for state in states.values())
        return {
            "operations_cancel_requested": len(states),
            "operations_cancelled": sum(state == "CANCELLED" for state in states.values()),
            "operations_cancelling": pending,
            "operations_cancel_unconfirmed": unknown,
            "operation_states": states,
            "reconciliation_required": bool(pending or unknown),
        }

    async def cancel(self, operation_id: str, *, reason: str = "user") -> None:
        """CANCELING（账本+原因）→ 信号 → CANCELLED。

        迟到完成在 CANCELING/CANCELLED 下都不覆盖（§12.1 取消握手）。
        """
        row = self.get(operation_id)
        if not row or row["state"] in OPERATION_TERMINAL or row["state"] == "CANCELING":
            # The first cancellation owns cleanup and its original reason.
            # A repeated caller must not acknowledge a still-open process
            # pipe as CANCELLED after that owner has taken its process handle.
            return
        now = _now()
        self._conn.execute(
            "UPDATE operations SET state = 'CANCELING', cancel_reason = ?, "
            "heartbeat_at = ? WHERE operation_id = ?",
            (reason, now, operation_id),
        )
        self._emit(
            row["task_id"],
            "operation.canceling",
            {"operation_id": operation_id, "reason": reason},
            operation_id=operation_id,
        )
        admission = self._process_admissions.get(operation_id)
        if admission is not None:
            cleanup = asyncio.create_task(
                self._cancel_pending_process(operation_id, admission, reason)
            )
            self._cancel_tasks[operation_id] = cleanup
            cleanup.add_done_callback(self._observe_cancel_cleanup)
            await asyncio.shield(cleanup)
            return
        action_ref = self._actions.get(operation_id)
        if action_ref is not None:
            # Only a native CANCELED result confirms cancellation. Own the
            # reconciliation task even if cancel transport or its caller fails.
            client, goal_id = action_ref
            cleanup = asyncio.create_task(self._cancel_grace(operation_id, reason))
            # Retain the original provider handle while shutdown also joins
            # this same owned cleanup task; there is only one cancellation.
            self._drivers[operation_id] = cleanup
            self._cancel_tasks[operation_id] = cleanup
            cleanup.add_done_callback(self._observe_cancel_cleanup)
            try:
                client.cancel_goal(goal_id)  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001 - no native result means unknown effect
                _LOG.warning(
                    "cancel_goal failed (%s); outcome requires native reconciliation",
                    operation_id,
                    exc_info=True,
                )
            return
        proc = self._procs.pop(operation_id, None)
        if proc is not None:
            cleanup = asyncio.create_task(self._cancel_process(operation_id, proc, reason))
            self._cancel_tasks[operation_id] = cleanup
            cleanup.add_done_callback(self._observe_cancel_cleanup)
            await asyncio.shield(cleanup)
            return
        cleanup = asyncio.create_task(self._cancel_recovered_process(operation_id, reason))
        self._cancel_tasks[operation_id] = cleanup
        cleanup.add_done_callback(self._observe_cancel_cleanup)
        await asyncio.shield(cleanup)

    async def _cancel_pending_process(
        self, operation_id: str, admission: asyncio.Event, reason: str
    ) -> None:
        # Cancellation owns the eventual spawn, not just its queued row.
        await admission.wait()
        proc = self._procs.pop(operation_id, None)
        if proc is not None:
            await self._cancel_process(operation_id, proc, reason)
        else:
            await self._cancel_recovered_process(operation_id, reason)

    @staticmethod
    def _saved_process_identity(row: dict) -> ProcessIdentity | None:
        try:
            checkpoint = json.loads(row.get("checkpoint_json") or "{}")
            if checkpoint.get("schema_version") != "rosclaw.operation.process_checkpoint.v1":
                return None
            identity = ProcessIdentity.parse(json.dumps(checkpoint.get("process_identity")))
            return identity if identity and identity.pid == int(row.get("pid") or 0) else None
        except (TypeError, ValueError, AttributeError):
            return None

    async def _cancel_recovered_process(self, operation_id: str, reason: str) -> None:
        row = self.get(operation_id)
        identity = self._saved_process_identity(row)
        stopped = await self._stop_recovered_session(identity)
        self._emit(
            row["task_id"],
            "operation.process_stopped" if stopped else "operation.cancel_unconfirmed",
            {
                "operation_id": operation_id,
                "stop_confirmed": stopped,
                "scope": "proved_host_session",
            },
            operation_id=operation_id,
        )
        await self._record_terminal(
            operation_id,
            "CANCELLED" if stopped else "LOST",
            failure_code=reason if stopped else "process_cancel_unconfirmed",
        )
        watcher = self._drivers.pop(operation_id, None)
        if watcher is not None and not watcher.done():
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)

    @staticmethod
    async def _stop_recovered_session(identity: ProcessIdentity | None) -> bool:
        if identity is None or not identity.matches():
            return False
        try:
            members = session_members(identity)
            if not identity.matches() or not signal_owned_members(members, signal.SIGTERM):
                return False
            for phase in range(2):
                deadline = asyncio.get_running_loop().time() + 5.0
                while True:
                    try:
                        current: list[ProcessIdentity] | None = session_members(identity)
                    except (OSError, ValueError):
                        # During Linux exit, cmdline/cwd can disappear before
                        # stat becomes Z/X. Unknown is not an empty session;
                        # reconcile within the same original signal grace.
                        current = None
                    if current == []:
                        return True
                    if asyncio.get_running_loop().time() >= deadline:
                        break
                    await asyncio.sleep(0.02)
                if current is None:
                    return False
                if phase == 0:
                    if any(
                        not any(known.same_birth(member) for known in members) for member in current
                    ):
                        return False
                    # The original snapshot proves ownership of the survivors.
                    # Only those still present need a handle for escalation.
                    if not signal_owned_members(current, signal.SIGKILL):
                        return False
            return False
        except (OSError, ValueError, NotImplementedError):
            return False

    @staticmethod
    def _observe_cancel_cleanup(task: asyncio.Task[None]) -> None:
        # A disconnected requester may no longer await the task. Preserve the
        # exception for wait(), and report it without inventing a terminal state.
        if not task.cancelled() and (error := task.exception()) is not None:
            _LOG.error(
                "Operation cancellation cleanup failed; ledger remains CANCELING",
                exc_info=(type(error), error, error.__traceback__),
            )

    async def _cancel_process(
        self, operation_id: str, proc: asyncio.subprocess.Process, reason: str
    ) -> None:
        # start_new_session=True gives the owned group pgid==pid. The wrapper
        # can already have exited while descendants retain the output pipe.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGTERM)

        async def reap_owned_process() -> None:
            await proc.wait()
            driver = self._drivers.get(operation_id)
            if driver is not None:
                # A grace timeout must not cancel the reader draining stdout.
                await asyncio.shield(driver)

        try:
            await asyncio.wait_for(reap_owned_process(), timeout=5)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            # A failed reap leaves CANCELING; no acknowledgement with open pipes.
            await asyncio.wait_for(reap_owned_process(), timeout=5)
        await self._record_terminal(operation_id, "CANCELLED", failure_code=reason)

    async def _cancel_grace(self, operation_id: str, reason: str, grace_s: float = 5.0) -> None:
        """Bound reconciliation; neither cancel ack nor timeout proves a stop."""
        event = self._action_terminal.get(operation_id)
        if event is None:
            await asyncio.sleep(grace_s)
        else:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(event.wait(), timeout=grace_s)
        row = self.get(operation_id)
        if row is None or row["state"] != "CANCELING":
            return
        native = self._action_results.get(operation_id)
        terminal = native if native in {4, 5, 6} else None
        await self._record_terminal(
            operation_id,
            "LOST",
            failure_code="cancel_unconfirmed",
            result_ref=json.dumps(
                {
                    "goal_id": row["goal_id"],
                    "native_terminal_status": terminal,
                    "cancel_confirmed": False,
                    "cancel_reason": row["cancel_reason"] or reason,
                    "physical_stop_verified": None,
                    "reconciliation_required": True,
                }
            ),
        )

    # --------------------------------------------------------------
    # liveness（§12.2：只标 DEGRADED，永不 kill）
    # --------------------------------------------------------------
    async def sweep_liveness(self, *, stale_after_s: float = 30.0) -> dict:
        """heartbeat 过期 → DEGRADED；恢复 → RUNNING。绝不杀进程。"""
        degraded = resumed = 0
        now = datetime.now(UTC).timestamp()
        rows = self._conn.execute(
            "SELECT operation_id, task_id, state, heartbeat_at FROM operations "
            "WHERE state IN ('QUEUED', 'ADMITTED', 'RUNNING', 'DEGRADED')",
        ).fetchall()
        for row in rows:
            heartbeat = datetime.fromisoformat(str(row["heartbeat_at"])).timestamp()
            stale = (now - heartbeat) > stale_after_s
            if stale and row["state"] != "DEGRADED":
                self._transition(
                    row["operation_id"],
                    "DEGRADED",
                    event="operation.degraded",
                    payload={"stale_after_s": stale_after_s},
                    refresh_heartbeat=False,
                )
                degraded += 1
            elif not stale and row["state"] == "DEGRADED":
                self._transition(
                    row["operation_id"],
                    "RUNNING",
                    event="operation.resumed",
                    refresh_heartbeat=False,
                )
                resumed += 1
        return {"degraded": degraded, "resumed": resumed}

    # --------------------------------------------------------------
    # 重启恢复（reattach-or-LOST）
    # --------------------------------------------------------------
    async def recover_on_boot(self) -> dict:
        """agentd 重启后的 operation 对账。

        - CANCELING → 同一取消所有者确认停止或 LOST，不恢复执行；
        - 活进程出生身份与 checkpoint 匹配 → reattach（DEGRADED + watcher）；
        - pid 死 + exitcode 文件 → 应用真实终态；
        - 否则 → 诚实 LOST（事件留痕，绝不留僵尸 RUNNING）。
        """
        report = {"reattached": 0, "terminated": 0, "lost": 0}
        rows = self._conn.execute(
            "SELECT operation_id, task_id, pid, exitcode_path, checkpoint_json, "
            "state, cancel_reason FROM operations "
            "WHERE state IN ('QUEUED', 'ADMITTED', 'RUNNING', 'DEGRADED', "
            "'CANCELING')",
        ).fetchall()
        for row in rows:
            op_id = str(row["operation_id"])
            pid = int(row["pid"] or 0)
            if row["state"] == "CANCELING":
                # The persisted explicit stop owns its original reason. A
                # watcher cannot resolve CANCELING, and a late exitcode must
                # not turn that intent into an ordinary success/failure.
                cleanup = asyncio.create_task(
                    self._cancel_recovered_process(
                        op_id, str(row["cancel_reason"] or "restart_cancel")
                    )
                )
                self._cancel_tasks[op_id] = cleanup
                cleanup.add_done_callback(self._observe_cancel_cleanup)
                await asyncio.shield(cleanup)
                key = "terminated" if self.get(op_id)["state"] == "CANCELLED" else "lost"
                report[key] += 1
                continue
            exitcode = self._read_exitcode(str(row["exitcode_path"] or ""))
            if exitcode is not None:
                await self._record_terminal(
                    op_id,
                    "SUCCEEDED" if exitcode == 0 else "FAILED",
                    failure_code="" if exitcode == 0 else f"exit_{exitcode}",
                )
                report["terminated"] += 1
                continue
            if pid > 0 and self._pid_alive(pid):
                identity = self._saved_process_identity(dict(row))
                if identity is None or not identity.matches():
                    await self._record_terminal(
                        op_id, "LOST", failure_code="restart_process_identity_unconfirmed"
                    )
                    report["lost"] += 1
                    continue
                self._transition(
                    op_id, "DEGRADED", event="operation.reattached", payload={"pid": pid}
                )
                self._drivers[op_id] = asyncio.create_task(
                    self._watch_pid(
                        op_id, str(row["task_id"]), pid, str(row["exitcode_path"] or ""), identity
                    )
                )
                report["reattached"] += 1
                continue
            await self._record_terminal(
                op_id,
                "LOST",
                failure_code="restart_unverifiable",
            )
            report["lost"] += 1
        return report

    async def _watch_pid(
        self,
        operation_id: str,
        task_id: str,
        pid: int,
        exitcode_path: str,
        identity: ProcessIdentity,
    ) -> None:
        """reattach 后的 pid-watcher：等进程消失 → exitcode 定终态
        （无 exitcode = 诚实 LOST——退出码不可考）。"""
        while self._pid_alive(pid):
            exitcode = self._read_exitcode(exitcode_path)
            if exitcode is not None:
                break
            if not identity.matches():
                await self._record_terminal(
                    operation_id, "LOST", failure_code="process_identity_changed"
                )
                return
            await asyncio.sleep(_WATCH_POLL_S)
        current = self.get(operation_id)["state"]
        if current in OPERATION_TERMINAL or current == "CANCELING":
            return
        exitcode = self._read_exitcode(exitcode_path)
        if exitcode is not None:
            await self._record_terminal(
                operation_id,
                "SUCCEEDED" if exitcode == 0 else "FAILED",
                failure_code="" if exitcode == 0 else f"exit_{exitcode}",
            )
        else:
            await self._record_terminal(
                operation_id,
                "LOST",
                failure_code="exit_unverifiable",
            )

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        # kill(pid,0) 对 zombie 也成功——/proc stat 'Z' 必须判死
        # （CI 实证：kill -9 后无人 reap → 僵尸被误判存活 → 假 reattach）。
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            if stat.rpartition(")")[2].split()[0] == "Z":
                return False
        except OSError:
            return False
        return True

    @staticmethod
    def _read_exitcode(path: str) -> int | None:
        if not path:
            return None
        try:
            text = Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            return None
        try:
            return int(text)
        except ValueError:
            return None

    # --------------------------------------------------------------
    # progress / result（§12.3：provider feedback → operation.progress）
    # --------------------------------------------------------------
    def report_progress(self, operation_id: str, progress: dict) -> None:
        """provider 反馈 → progress_json + operation.progress 事件
        （UI 按 operation_id upsert；不进模型上下文）。"""
        row = self.get(operation_id)
        if not row or row["state"] in OPERATION_TERMINAL:
            return
        self._touch(operation_id, str(row["task_id"]))
        self._conn.execute(
            "UPDATE operations SET progress_json = ? WHERE operation_id = ?",
            (json.dumps(progress, ensure_ascii=False), operation_id),
        )
        self._emit(
            str(row["task_id"]),
            "operation.progress",
            {"operation_id": operation_id, "progress": progress},
            operation_id=operation_id,
        )

    # --------------------------------------------------------------
    # 查询/事件流
    # --------------------------------------------------------------
    def get(self, operation_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT * FROM operations WHERE operation_id = ?", (operation_id,)
        ).fetchone()
        return dict(row) if row else {}

    def events_since(self, task_id: str, last_seq: int) -> list[dict]:
        """seq 重放（断线从 last_seq+1——不重不漏）。"""
        rows = self._conn.execute(
            "SELECT seq, session_ref, attempt_id, operation_id, event_type, "
            "payload_json, created_at FROM task_events "
            "WHERE task_id = ? AND seq > ? ORDER BY seq",
            (task_id, last_seq),
        ).fetchall()
        return [
            {
                "seq": r["seq"],
                "session_ref": r["session_ref"],
                "attempt_id": r["attempt_id"],
                "operation_id": r["operation_id"],
                "event_type": r["event_type"],
                "payload": json.loads(r["payload_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # --------------------------------------------------------------
    # 内部
    # --------------------------------------------------------------
    def _operations_dir(self) -> Path:
        db_file = self._conn.execute("PRAGMA database_list").fetchone()["file"]
        directory = Path(str(db_file)).parent / "operations"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def _transition(
        self,
        operation_id: str,
        state: str,
        *,
        event: str | None,
        payload: dict | None = None,
        refresh_heartbeat: bool = True,
    ) -> None:
        row = self.get(operation_id)
        # 终态不可逆；CANCELING 同样不可被普通迁移覆盖（取消流程持有
        # 账本——driver 迟到置 RUNNING 不得踩掉 CANCELING）。
        if (
            not row
            or row["state"] in OPERATION_TERMINAL
            or (row["state"] == "CANCELING" and state != "CANCELLED")
        ):
            return
        if refresh_heartbeat:
            self._conn.execute(
                "UPDATE operations SET state = ?, heartbeat_at = ? WHERE operation_id = ?",
                (state, _now(), operation_id),
            )
        else:
            self._conn.execute(
                "UPDATE operations SET state = ? WHERE operation_id = ?", (state, operation_id)
            )
        if event:
            self._emit(
                str(row["task_id"]),
                event,
                {"operation_id": operation_id, **(payload or {})},
                operation_id=operation_id,
            )

    def _touch(self, operation_id: str, task_id: str) -> None:
        """heartbeat——仅非终态（终态后心跳冻结）。"""
        row = self.get(operation_id)
        if not row or row["state"] in OPERATION_TERMINAL:
            return
        self._conn.execute(
            "UPDATE operations SET heartbeat_at = ? WHERE operation_id = ?",
            (_now(), operation_id),
        )

    def _emit(
        self,
        task_id: str,
        event_type: str,
        payload: dict,
        *,
        operation_id: str = "",
        attempt_id: str = "",
    ) -> None:
        self._conn.execute(
            "INSERT INTO task_events (task_id, attempt_id, operation_id, "
            "event_type, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                task_id,
                attempt_id or None,
                operation_id or None,
                event_type,
                json.dumps(payload, ensure_ascii=False),
                _now(),
            ),
        )
