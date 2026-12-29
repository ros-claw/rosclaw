#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
WORKSPACE="${ROSCLAW_ACCEPTANCE_HOME:-$(mktemp -d)}"
DAEMON_PID=""

cleanup() {
  if [[ -n "${DAEMON_PID}" ]] && kill -0 "${DAEMON_PID}" 2>/dev/null; then
    kill "${DAEMON_PID}" 2>/dev/null || true
    wait "${DAEMON_PID}" 2>/dev/null || true
  fi
  if [[ -z "${ROSCLAW_ACCEPTANCE_HOME:-}" ]]; then
    rm -rf "${WORKSPACE}"
  fi
}
trap cleanup EXIT

command -v uv >/dev/null 2>&1 || {
  echo "ERROR: clean install acceptance requires uv." >&2
  exit 2
}

unset PYTHONPATH
uv build --wheel --out-dir "${WORKSPACE}/dist" "${ROOT}"
uv venv --python "${PYTHON_VERSION}" "${WORKSPACE}/venv"
uv pip install --compile-bytecode --python "${WORKSPACE}/venv/bin/python" "${WORKSPACE}"/dist/*.whl

export ROSCLAW_HOME="${WORKSPACE}/home"
CLI="${WORKSPACE}/venv/bin/rosclaw"
DAEMON="${WORKSPACE}/venv/bin/rosclawd"
SOCKET="${ROSCLAW_HOME}/run/rosclawd.sock"
# Firstboot and child processes discover console scripts through PATH. A
# developer install or the CI bootstrap must not satisfy those probes.
export PATH="${WORKSPACE}/venv/bin:${PATH}"
for command in rosclaw rosclawd rosclaw-mcp rosclaw-mcp-serve; do
  if [[ "$(command -v "$command")" != "${WORKSPACE}/venv/bin/$command" ]]; then
    echo "ERROR: missing console script in the clean wheel environment: $command" >&2
    exit 1
  fi
done

"${CLI}" --version
(
  cd "${WORKSPACE}"
  "${CLI}" memory powercontext-ready --help >/dev/null
  plugin_root="$("${CLI}" memory powercontext-plugins)"
  deployed="$("${CLI}" memory powercontext-plugins --export "$WORKSPACE/pc-plugins")"
  for plugin in rosclaw-physical-source rosclaw-physical-memory; do
    cmp "$ROOT/plugins/powercontext-physical/$plugin/plugin.py" "$plugin_root/$plugin/plugin.py"
    cmp "$plugin_root/$plugin/plugin.py" "$deployed/$plugin/plugin.py"
    for module in __init__ physical states; do
      cmp "$ROOT/src/rosclaw_receipts/$module.py" "$deployed/$plugin/rosclaw_receipts/$module.py"
    done
  done
  # Exercise the exported plugins without Core, its test conftest, or its MCP SDK.
  uv venv --python "$PYTHON_VERSION" "$WORKSPACE/pc-contract"
  pc_python="$WORKSPACE/pc-contract/bin/python"
  uv pip install --python "$pc_python" 'powercontext==1.6.2' 'pytest>=8,<10'
  ROSCLAW_TEST_PC_PLUGINS="$deployed" PYTHONPATH="$deployed/rosclaw-physical-memory" \
    "$pc_python" -P -B -m pytest -q -c /dev/null --noconftest --import-mode=importlib \
    -p no:cacheprovider "$ROOT/tests/memory/test_powercontext_physical_plugins.py"
  mkdir project
  "${CLI}" agent plugins host-plugins --project-root project --workspace "${ROSCLAW_HOME}" --daemon-socket "${SOCKET}"
  "${WORKSPACE}/venv/bin/python" -I - <<'PY_PLUGINS'
import json
import sys
from pathlib import Path

assert "rosclaw://daemon/status" in Path("project/AGENTS.md").read_text()
for host in ("codex", "claude"):
    plugin = Path("host-plugins") / host / "rosclaw-harness"
    assert (plugin / "skills/rosclaw-robot/SKILL.md").is_file()
    assert (plugin / "LICENSE").is_file()
    assert (plugin / f".{host}-plugin/plugin.json").is_file()
    server = json.loads((plugin / ".mcp.json").read_text())["mcpServers"]["rosclaw"]
    assert server["command"] == sys.executable
    assert server["args"] == ["-m", "rosclaw.entrypoint", "mcp", "serve", "--tool-profile", "harness"]
PY_PLUGINS
)
"${CLI}" daemon --help >/dev/null
"${CLI}" app --help >/dev/null
"${DAEMON}" --help >/dev/null
"${CLI}" app install ros-claw/realsense-inspect --json >"${WORKSPACE}/app-install.json"
"${CLI}" app validate realsense-inspect --json >"${WORKSPACE}/app-validate.json"
"${CLI}" firstboot --yes --profile offline --no-telemetry >/dev/null
"${CLI}" artifact list --json >"${WORKSPACE}/empty-artifact-list.json"
"${WORKSPACE}/venv/bin/python" - <<'PY'
import importlib.metadata
from importlib.util import find_spec

for module in (
    "mujoco", "mujoco_menagerie", "imageio_ffmpeg", "OpenGL", "acp", "openai", "aiohttp", "torch",
    "mcap", "rosclaw_sandbox_mujoco", "rosclaw_sandbox_lean",
):
    assert find_spec(module) is None, f"Default install unexpectedly includes {module}"
assert not any(
    file.parts[:2] == ("rosclaw", "js_stage")
    for file in importlib.metadata.files("rosclaw") or ()
)
files = importlib.metadata.files("rosclaw") or ()
assert not any(file.parts[:2] == ("rosclaw", "eurdf_zoo_data") and file.suffix in {".xml", ".obj", ".stl"} for file in files)
PY
"${CLI}" robot install limo --json >"${WORKSPACE}/limo-pack.json"
"${CLI}" robot configure limo --instance fixture-limo --model LIMO --serial LOCAL-FIXTURE \
  --stable-uri ros1://127.0.0.1:11311/fixture --allow-offline --json >"${WORKSPACE}/limo-instance.json"
"${WORKSPACE}/venv/bin/python" - "${WORKSPACE}/limo-instance.json" <<'PY'
import json
import sys
from pathlib import Path

configuration = json.loads(Path(sys.argv[1]).read_text())
assert configuration["instance"]["body_profile"] == "limo"
assert configuration["instance"]["device"]["offline_configured"] is True
PY
if "${CLI}" acp serve >"${WORKSPACE}/missing-acp.log" 2>&1; then
  echo "ERROR: the retired Native ACP command unexpectedly started." >&2
  exit 1
fi
grep -Fq 'Native ACP server was retired' "${WORKSPACE}/missing-acp.log"
if "${CLI}" demo run ur5e-reach --json >"${WORKSPACE}/missing-simulation.json"; then
  echo "ERROR: the simulation succeeded before its dependencies were installed." >&2
  exit 1
fi
"${WORKSPACE}/venv/bin/python" - "${WORKSPACE}/missing-simulation.json" <<'PY'
import json
import sys
from pathlib import Path

receipt = json.loads(Path(sys.argv[1]).read_text())
assert receipt["final_state"] == "FAILED"
assert any(error["code"] == "PLUGIN_MISSING" for error in receipt["errors"])
assert receipt["verified"] is False
PY
uv build --wheel --out-dir "${WORKSPACE}/plugin-dist" "${ROOT}/packages/rosclaw-sandbox-mujoco"
uv pip install --python "${WORKSPACE}/venv/bin/python" "${WORKSPACE}"/plugin-dist/*.whl
"${CLI}" demo run ur5e-reach --json >"${WORKSPACE}/receipt.json"
"${CLI}" explain latest --json >"${WORKSPACE}/explanation.json"
uv pip check --python "${WORKSPACE}/venv/bin/python"
uv pip uninstall --python "${WORKSPACE}/venv/bin/python" rosclaw-sandbox-mujoco
if "${CLI}" demo run ur5e-reach --json >"${WORKSPACE}/removed-simulation.json"; then
  echo "ERROR: MuJoCo verification succeeded after removal of the plugin." >&2
  exit 1
fi
"${WORKSPACE}/venv/bin/python" - "${WORKSPACE}/removed-simulation.json" <<'PY'
import json
import sys
from pathlib import Path

import mujoco

receipt = json.loads(Path(sys.argv[1]).read_text())
assert receipt["final_state"] == "FAILED"
assert receipt["errors"][0]["code"] == "PLUGIN_MISSING"
PY
if "${CLI}" doctor simulation >"${WORKSPACE}/removed-simulation-doctor.json"; then
  echo "ERROR: doctor reported simulation ready without the plugin." >&2
  exit 1
fi
grep -Fq 'PLUGIN_MISSING' "${WORKSPACE}/removed-simulation-doctor.json"

"${DAEMON}" \
  --socket "${SOCKET}" \
  --robot-id clean_install \
  --log-level ERROR \
  >"${WORKSPACE}/rosclawd.stdout" \
  2>"${WORKSPACE}/rosclawd.stderr" &
DAEMON_PID="$!"

DAEMON_READY=0
for _attempt in $(seq 1 200); do
  if "${CLI}" daemon status \
    --socket "${SOCKET}" \
    --json \
    >"${WORKSPACE}/daemon-status.json" \
    2>/dev/null; then
    DAEMON_READY=1
    break
  fi
  if ! kill -0 "${DAEMON_PID}" 2>/dev/null; then
    cat "${WORKSPACE}/rosclawd.stderr" >&2
    echo "ERROR: wheel-installed rosclawd exited before becoming ready." >&2
    exit 1
  fi
  sleep 0.05
done

if [[ "${DAEMON_READY}" != "1" ]]; then
  cat "${WORKSPACE}/rosclawd.stderr" >&2
  echo "ERROR: wheel-installed rosclawd did not become ready." >&2
  exit 1
fi

"${CLI}" daemon inventory --socket "${SOCKET}" --json >"${WORKSPACE}/daemon-inventory.json"
"${WORKSPACE}/venv/bin/python" - "${SOCKET}" "${WORKSPACE}/daemon-action.json" <<'PY'
import json
import sys

from rosclaw.daemon.client import DaemonClient
from rosclaw.kernel import ActionEnvelope, ExecutionMode

client = DaemonClient(socket_path=sys.argv[1], timeout_sec=2.0)
action = ActionEnvelope(
    action_id="action-clean-install-durable",
    actor_id="clean-install",
    agent_framework="acceptance",
    session_id="clean-install",
    body_id="clean_install",
    body_snapshot_hash="sha256:clean-install-body",
    capability_id="acceptance.no-executor",
    arguments={"value": 1},
    execution_mode=ExecutionMode.SHADOW,
)
ticket = client.request_action(action)
status = client.wait_for_action(ticket["action_id"], timeout_sec=5.0)
with open(sys.argv[2], "w", encoding="utf-8") as output:
    json.dump(status, output)
PY

"${WORKSPACE}/venv/bin/python" -I - "${WORKSPACE}" "${DAEMON_PID}" <<'PY'
import asyncio
import hashlib
from importlib.metadata import distribution
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from rosclaw.agent.tool_catalog import HARNESS_TOOL_NAMES


async def main():
    root = Path(sys.argv[1])
    inventory = json.loads((root / "daemon-inventory.json").read_text())
    generated = json.loads((root / "home/config/mcp.json").read_text())["mcpServers"]["rosclaw"]
    assert generated["command"] == "rosclaw"
    assert generated["args"][:2] == ["mcp", "serve"]
    scripts = {e.name for e in distribution("rosclaw").entry_points if e.group == "console_scripts"}
    assert scripts == {"rosclaw", "rosclawd", "rosclaw-mcp", "rosclaw-mcp-serve"}
    action = json.loads((root / "daemon-action.json").read_text())
    socket = root / "home/run/rosclawd.sock"
    inode = socket.stat().st_ino
    # Check private local metadata on the CLI side. The unconfigured publisher
    # has no feed scope. All public capability and trust fields must still agree.
    assert inventory.pop("daemon_peer") == {
        "pid": int(sys.argv[2]), "uid": os.geteuid(), "gid": os.getegid()
    }
    assert inventory.pop("receipt_feed_scope") is None
    assert inventory["robot_id"] == "clean_install"
    assert inventory["body"]["configured"] is False
    assert inventory["observation"]["state"] == "unavailable"
    assert inventory["capabilities"] == {}
    assert inventory["usable_for_real_execution"] is False

    # All installed launchers must read the same original SHADOW action.
    # No resubmission is permitted when switching clients.
    reports = {}
    for name in sorted(scripts - {"rosclawd"}):
        args = generated["args"] if name == "rosclaw" else generated["args"][2:]
        params = StdioServerParameters(
            command=str(root / "venv/bin" / name), args=args, env=generated["env"]
        )
        async with (
            asyncio.timeout(30),
            stdio_client(params) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            tools = (await session.list_tools()).tools
            assert sorted(t.name for t in tools) == sorted(HARNESS_TOOL_NAMES)
            catalog = json.dumps([t.model_dump(mode="json") for t in tools], sort_keys=True)
            result = await session.call_tool("list_body_capabilities", {})
            envelope = json.loads(result.content[0].text)
            assert envelope["ok"] is True
            assert {"daemon_peer", "authenticated_peer", "receipt_feed_scope"}.isdisjoint(
                envelope["data"]
            )
            assert envelope["data"] == inventory, envelope
            result = await session.call_tool(
                "get_execution_receipt", {"run_reference": action["action_id"]}
            )
            fact = json.loads(result.content[0].text)["data"]
            assert fact["receipt_owner"] == "rosclawd"
            assert fact["action_ref"] == action["action_ref"]
            assert fact["receipt"] == action["receipt"]
            assert socket.stat().st_ino == inode
            reports[name] = {
                "catalog_sha256": hashlib.sha256(catalog.encode()).hexdigest(),
                "daemon_pid": int(sys.argv[2]),
                "daemon_instance_id": envelope["data"]["daemon_instance_id"],
                "socket_inode": inode,
                "action_id": fact["receipt"]["action_id"],
                "action_ref": fact["action_ref"],
            }
    assert all(row == reports["rosclaw"] for row in reports.values())
    (root / "installed-launchers.json").write_text(json.dumps(reports, indent=2))


asyncio.run(main())
PY

"${CLI}" daemon stop \
  --socket "${SOCKET}" \
  --json \
  >"${WORKSPACE}/daemon-stop.json"
wait "${DAEMON_PID}"
DAEMON_PID=""

if [[ -e "${SOCKET}" ]]; then
  echo "ERROR: wheel-installed rosclawd left its socket behind." >&2
  exit 1
fi

"${DAEMON}" \
  --socket "${SOCKET}" \
  --robot-id clean_install \
  --log-level ERROR \
  >>"${WORKSPACE}/rosclawd.stdout" \
  2>>"${WORKSPACE}/rosclawd.stderr" &
DAEMON_PID="$!"

DAEMON_READY=0
for _attempt in $(seq 1 200); do
  if "${CLI}" daemon status \
    --socket "${SOCKET}" \
    --json \
    >"${WORKSPACE}/daemon-restart-status.json" \
    2>/dev/null; then
    DAEMON_READY=1
    break
  fi
  if ! kill -0 "${DAEMON_PID}" 2>/dev/null; then
    cat "${WORKSPACE}/rosclawd.stderr" >&2
    echo "ERROR: wheel-installed rosclawd failed its ledger restart." >&2
    exit 1
  fi
  sleep 0.05
done

if [[ "${DAEMON_READY}" != "1" ]]; then
  cat "${WORKSPACE}/rosclawd.stderr" >&2
  echo "ERROR: restarted wheel-installed rosclawd did not become ready." >&2
  exit 1
fi

"${CLI}" daemon action-status action-clean-install-durable \
  --socket "${SOCKET}" \
  --json \
  >"${WORKSPACE}/daemon-restored-action.json"
"${WORKSPACE}/venv/bin/python" - "${WORKSPACE}" <<'PY'
import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


async def main():
    root = Path(sys.argv[1])
    status = json.loads((root / "daemon-restored-action.json").read_text())
    params = StdioServerParameters(
        command=str(root / "venv/bin/rosclaw"),
        args=["mcp", "serve", "--tool-profile", "harness"],
        env={"ROSCLAW_HOME": str(root / "home")},
    )
    async with asyncio.timeout(15), stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            reference = {"run_reference": status["action_id"]}
            result = await session.call_tool("get_execution_receipt", reference)
            receipt = json.loads(result.content[0].text)["data"]
            result = await session.call_tool("explain_execution", reference)
            outcome = json.loads(result.content[0].text)["data"]["explanation"]
    assert receipt["receipt_owner"] == "rosclawd"
    assert receipt["receipt"] == status["receipt"]
    assert outcome["run_id"] == status["action_id"]
    assert outcome["execution"]["final_state"] == "FAILED"
    assert outcome["verification"]["task_verified"] is False
    (root / "mcp-recovered-receipt.json").write_text(json.dumps(receipt, indent=2))


asyncio.run(main())
PY
"${CLI}" daemon stop \
  --socket "${SOCKET}" \
  --json \
  >"${WORKSPACE}/daemon-restart-stop.json"
wait "${DAEMON_PID}"
DAEMON_PID=""

if [[ -e "${SOCKET}" ]]; then
  echo "ERROR: restarted wheel-installed rosclawd left its socket behind." >&2
  exit 1
fi

"${WORKSPACE}/venv/bin/python" - "${WORKSPACE}" <<'PY'
import json
import sys
from importlib.util import find_spec
from pathlib import Path

root = Path(sys.argv[1])
receipt = json.loads((root / "receipt.json").read_text(encoding="utf-8"))
explanation = json.loads((root / "explanation.json").read_text(encoding="utf-8"))
app_install = json.loads((root / "app-install.json").read_text(encoding="utf-8"))
app_validate = json.loads((root / "app-validate.json").read_text(encoding="utf-8"))
daemon_status = json.loads((root / "daemon-status.json").read_text(encoding="utf-8"))
daemon_stop = json.loads((root / "daemon-stop.json").read_text(encoding="utf-8"))
daemon_action = json.loads((root / "daemon-action.json").read_text(encoding="utf-8"))
restart_status = json.loads(
    (root / "daemon-restart-status.json").read_text(encoding="utf-8")
)
restored_action = json.loads(
    (root / "daemon-restored-action.json").read_text(encoding="utf-8")
)
restart_stop = json.loads(
    (root / "daemon-restart-stop.json").read_text(encoding="utf-8")
)

assert receipt["final_state"] == "COMPLETED"
assert receipt["evidence_level"] == "TASK_VERIFIED"
assert receipt["simulation_result"]["has_physics"] is True
assert receipt["verification_result"]["success"] is True
assert explanation["run_id"] == receipt["action_id"]
assert explanation["verification"]["task_verified"] is True
assert app_install["kind"] == "App"
assert app_install["name"] == "realsense-inspect"
assert app_validate["valid"] is True
assert app_validate["capabilities"] == [
    "camera.capture_rgbd",
    "vlm.risk_assessment",
]
assert daemon_status["running"] is True
assert daemon_status["southbound_owner"] == "rosclawd"
assert daemon_status["robot_id"] == "clean_install"
assert daemon_status["hardware_actions_executed"] == 0
assert daemon_status["ledger"]["integrity_verified"] is True
assert daemon_stop["shutdown_requested"] is True
assert daemon_action["state"] == "FINISHED"
assert daemon_action["receipt"]["final_state"] == "FAILED"
assert daemon_action["error_code"] == "EXECUTOR_UNAVAILABLE"
assert restart_status["ledger"]["integrity_verified"] is True
assert restart_status["ledger"]["write_failed"] is False
assert restart_status["recovery"]["required"] is False
assert restored_action["daemon_peer"]["pid"] != daemon_action["daemon_peer"]["pid"]
assert restored_action["daemon_peer"]["uid"] == daemon_action["daemon_peer"]["uid"]
assert {
    key: value for key, value in restored_action.items() if key != "daemon_peer"
} == {
    key: value for key, value in daemon_action.items() if key != "daemon_peer"
}
assert restart_stop["shutdown_requested"] is True

installed = root / "venv" / "lib"
assert any(installed.glob("python*/site-packages/rosclaw/product/status.yaml"))
assert any(
    installed.glob(
        "python*/site-packages/rosclaw/app/builtins/realsense-inspect/app.yaml"
    )
)
assert find_spec("rosclaw_how") is None
assert find_spec("rosclaw_know") is None
print("PASS clean install", receipt["action_id"])
PY
