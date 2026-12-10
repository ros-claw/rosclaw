"""T0（二次复核）：静态边界测试——特权方法与决定面不泄漏到 socket。

- daemon 内部 arm/permit/disarm 方法（P0-4）不在 socket dispatch；
- socket method allowlist 不含任何内部方法名；
- 独立 Operator 与 MCP 能在没有 Native Agent 时处理调用。
"""

from __future__ import annotations

import inspect
from pathlib import Path

from rosclaw.daemon import server as daemon_server

SRC = Path(__file__).resolve().parents[2] / "src"


def test_internal_privileged_methods_not_socket_exposed() -> None:
    internal = {
        "_arm_after_operator_decision",
        "_issue_permit_after_operator_decision",
        "_disarm_after_operator_rollback",
        "_arm_core",
        "_issue_permit_core",
        "_disarm_core",
    }
    for name in internal:
        assert name not in daemon_server._ALLOWED_METHODS, f"{name} 绝不允许经 IPC"
    dispatch_source = inspect.getsource(daemon_server.RosclawDaemon._dispatch)
    for name in internal:
        assert name not in dispatch_source, f"dispatch 不得直调 {name}"


def test_decide_requires_proof_param() -> None:
    from rosclaw.daemon.service import DaemonControlPlane

    signature = inspect.signature(DaemonControlPlane.decide_operator_proposal)
    assert "proof" in signature.parameters
    # 旧的弱参数不得复活。
    for legacy in ("operator_proof", "challenge_nonce", "action_intent_hash_value"):
        assert legacy not in signature.parameters


def test_operator_and_mcp_can_load_without_native_agent() -> None:
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import asyncio
import tempfile
from importlib.abc import MetaPathFinder
from pathlib import Path

class NoNativeAgent(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'rosclaw.agentd' or fullname.startswith('rosclaw.agentd.'):
            raise ImportError(f'Native Agent unavailable: {fullname}')

sys.meta_path.insert(0, NoNativeAgent())
from rosclaw.operatord.server import OperatorDaemon
from rosclaw.mcp.adapters.runtime_client import RuntimeClient
from rosclaw.operatord.enrollment import enroll
from rosclaw.entrypoint import _dispatch

for command in ('daemon', 'operatord', 'robot', 'app', 'mcp'):
    argv = [command, '--help']
    if command == 'robot':
        argv = [command, 'install', '--help']
    if command == 'mcp':
        argv = [command, 'serve', '--help']
    try:
        result = _dispatch(argv)
    except SystemExit as exc:
        result = exc.code
    assert result == 0, (argv, result)

async def check():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        daemon = OperatorDaemon(identity=enroll(root / 'identity'), socket_path=root / 'run/operatord.sock')
        client = RuntimeClient(project_root=root, robot_id=None, runtime_profile={})
        await daemon.start()
        try:
            from unittest.mock import patch
            with patch.dict('os.environ', {'ROSCLAW_HOME': tmp}):
                reply = await client._send_operator_confirmation({})
            assert reply == {'ok': False, 'error': 'rosclawd is not connected'}
        finally:
            await daemon.stop()

asyncio.run(check())
""",
        ],
        check=True,
    )
