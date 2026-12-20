#!/usr/bin/env bash
# Exercise scripts/get.sh twice in a private home using the built wheel.
set -euo pipefail
umask 077
unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_USER PIP_PREFIX
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
base="$(mktemp -d "${TMPDIR:-/tmp}/rosclaw-firstboot-XXXXXXXX")"
export ROSCLAW_HOME="$base/private workspace"
export ROSCLAW_INSTALL_BACKEND="${ROSCLAW_INSTALL_BACKEND:-venv}"
export UV_TOOL_DIR="$base/tools" UV_TOOL_BIN_DIR="$base/bin"
export PIPX_HOME="$base/pipx" PIPX_BIN_DIR="$base/bin" PIPX_MAN_DIR="$base/man"
export HOME="$base" XDG_CACHE_HOME="$base/cache" XDG_CONFIG_HOME="$base/config"
export ROSCLAW_PYTHON="${ROSCLAW_PYTHON:-$(command -v python3)}"
if [[ -f "${ROSCLAW_PIP_SPEC:-}" ]]; then
  ROSCLAW_PIP_SPEC="$(realpath "$ROSCLAW_PIP_SPEC")"
fi
report="${ROSCLAW_FIRSTBOOT_REPORT:-$base/results}"
mkdir -p "$report" "$base/wrong-cli"
report="$(cd "$report" && pwd)"
printf 'Workspace %s\nReports %s\n' "$ROSCLAW_HOME" "$report"
cd "$base"

# The CI job must exercise exactly the checked-out commit from outside the source tree.
expected=""
if [[ "${ROSCLAW_DEV_SOURCE:-0}" == 1 ]]; then
  expected="$(bash "$ROOT/scripts/release/stage_core.sh" "$ROSCLAW_PYTHON" "$base/source")"
  "$ROSCLAW_PYTHON" -I -m pip wheel --no-deps -w "$base/dist" "$base/source"
  wheels=("$base"/dist/rosclaw-*.whl)
  [[ ${#wheels[@]} == 1 && -f "${wheels[0]}" ]]
  export ROSCLAW_PIP_SPEC="${wheels[0]}"
  sha256sum "$ROSCLAW_PIP_SPEC" > "$report/wheel.sha256"
fi

case "$ROSCLAW_INSTALL_BACKEND" in
  uv_tool|pipx) bin="$base/bin" ;;
  venv) bin="$ROSCLAW_HOME/bin" ;;
  *) echo 'Select venv, uv_tool or pipx for acceptance.' >&2; exit 2 ;;
esac
cat > "$base/wrong-cli/rosclaw" <<'STALE'
#!/bin/sh
touch "$HOME/stale-cli-used"
exit 7
STALE
chmod 700 "$base/wrong-cli/rosclaw"
export PATH="$base/wrong-cli:$PATH"
ROSCLAW_DRY_RUN=1 bash "$ROOT/scripts/get.sh"
test ! -e "$ROSCLAW_HOME"
bash "$ROOT/scripts/get.sh"
test ! -e "$ROSCLAW_HOME/config/rosclaw.yaml"
export PATH="$bin:$PATH"
test "$(command -v rosclaw)" = "$bin/rosclaw"
rosclaw --version
rosclaw version --diagnostic --json > "$report/version.json"
rosclaw firstboot --yes --profile offline --no-telemetry --robot sim_ur5e --safety strict --json > "$report/firstboot.json"
for file in config/{rosclaw.yaml,mcp.json,telemetry.yaml} state/{install.json,workspace.json}; do
  test -f "$ROSCLAW_HOME/$file"
done
cp "$ROSCLAW_HOME/state/install.json" "$base/first-install.json"
export PATH="$base/wrong-cli:$PATH"
bash "$ROOT/scripts/get.sh"
test ! -e "$HOME/stale-cli-used"
export PATH="$bin:$PATH"
rosclaw doctor --bootstrap --json > "$report/bootstrap.json"
rosclaw doctor --full --json > "$report/doctor.json"
rosclaw config show > /dev/null
test "$(rosclaw config path)" = "$ROSCLAW_HOME/config/rosclaw.yaml"
test "$(rosclaw profile current)" = offline
"$ROSCLAW_PYTHON" -I - "$expected" "$report" <<'PY'
import json, os, sys
from pathlib import Path

out = Path(sys.argv[2])
home = Path(os.environ["ROSCLAW_HOME"])
version = json.loads((out/"version.json").read_bytes())
first = json.loads(Path("first-install.json").read_bytes())
latest = json.loads((home/"state/install.json").read_bytes())
assert not sys.argv[1] or version["wheel_commit"] == sys.argv[1], version
assert latest["installer_version"] == version["rosclaw_version"]
assert latest["install_backend"] == os.environ["ROSCLAW_INSTALL_BACKEND"]
assert latest["firstboot_completed"] is True
for key in ("firstboot_at","install_id","installed_at"):
    assert first[key] == latest[key]
assert not list(home.glob("telemetry/events/*.jsonl"))
for name in ("firstboot", "bootstrap", "doctor"):
    doc = json.loads((out/f"{name}.json").read_bytes())
    assert doc["exit_code"] == 0 and doc["status"] in ("READY", "READY_WITH_WARNINGS")
    ready = doc["readiness"]
    assert ready["real_execution_ready"] is False and ready["robot_connected"] is False
    if name != "bootstrap":
        assert ready["package_healthy"] is True and ready["configured"] is True
print("First boot and reinstall passed", version["wheel_commit"], latest["install_backend"])
PY
