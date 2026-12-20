#!/usr/bin/env bash
# Install the 1.5 CLI from a reviewed wheel or package index. No device access.
set -euo pipefail
umask 077
unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_USER PIP_PREFIX
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
export ROSCLAW_HOME="${ROSCLAW_HOME:-$HOME/.rosclaw}"

fail() {
  printf '%s\n' "$2" >&2
  exit "$1"
}

case "$(uname -s):$(uname -m)" in
  Linux:x86_64|Linux:amd64|Linux:arm64|Linux:aarch64|Darwin:arm64|Darwin:x86_64) ;;
  *) fail 11 "Use Linux, WSL or macOS on x86_64 or ARM64." ;;
esac

python=""
for candidate in "${ROSCLAW_PYTHON:-python3}" python3.12 python3.11 python3.13; do
  if "$candidate" -I -c 'import sys; sys.exit(not (3,11) <= sys.version_info[:2] < (3,14))' 2>/dev/null; then
    python="$(command -v "$candidate")"
    break
  fi
  [[ -z "${ROSCLAW_PYTHON:-}" ]] || break
done
[[ -n "$python" ]] || fail 10 "Select Python 3.11–3.13 with ROSCLAW_PYTHON."

backend="${ROSCLAW_INSTALL_BACKEND:-auto}"
if [[ "$backend" == auto ]]; then
  if command -v uv >/dev/null; then backend=uv_tool
  elif command -v pipx >/dev/null; then backend=pipx
  else backend=venv
  fi
fi
case "$backend" in
  uv_tool|pipx|venv) ;;
  *) fail 2 "ROSCLAW_INSTALL_BACKEND must be auto, uv_tool, pipx or venv." ;;
esac

spec="${ROSCLAW_PIP_SPEC:-}"
version="${ROSCLAW_VERSION:-stable}"
if [[ -z "$spec" ]]; then
  if [[ "$version" != stable ]]; then
    [[ "$version" =~ ^[0-9]+[.][0-9]+[.][0-9]+((a|b|rc)[0-9]+)?$ ]] || fail 2 "Expected an exact ROSClaw version."
    spec="rosclaw==$version"
  elif [[ "${ROSCLAW_CHANNEL:-}" == dev ]]; then
    spec='git+https://github.com/ros-claw/rosclaw.git@refactor/1.5-convergence'
  else
    spec='rosclaw>=1.5,<1.6'
  fi
fi
[[ "$spec" != -* ]] || fail 2 "Expected a package requirement or wheel path."
printf 'Python %s\nBackend %s\nWorkspace %s\n' "$python" "$backend" "$ROSCLAW_HOME"
if [[ "${ROSCLAW_DRY_RUN:-0}" == 1 ]]; then
  echo "Dry run. No install or workspace changes."
  exit 0
fi

# Keep checks before the first write, including shell logs and venv launchers.
"$python" -I - <<'PY' || fail 23 "Review workspace paths before installing."
import os
from pathlib import Path
home = Path(os.environ["ROSCLAW_HOME"])
if not home.is_absolute() or ".." in home.parts or home == Path(home.anchor):
    raise SystemExit("Choose an absolute ROSCLAW_HOME below the filesystem root.")
for path in (*home.parents, home, *(home / k for k in ("bin", "config", "state", "logs", "venv"))):
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise SystemExit("Expected an unlinked workspace directory.")
PY

case "$backend" in
  uv_tool)
    bin_dir="$(uv tool dir --bin)" || fail 20 "Cannot locate uv tools."
    uv tool install --python "$python" --reinstall-package rosclaw "$spec" || fail 20 "uv install failed."
    ;;
  pipx)
    bin_dir="$(pipx environment --value PIPX_BIN_DIR)" || fail 20 "Cannot locate pipx tools."
    pipx install --python "$python" --force "$spec" || fail 20 "pipx install failed."
    ;;
  venv)
    env_dir="$ROSCLAW_HOME/venv"
    bin_dir="$ROSCLAW_HOME/bin"
    launcher="$bin_dir/rosclaw"
    if [[ -e "$launcher" || -L "$launcher" ]]; then
      [[ -L "$launcher" && "$(readlink "$launcher")" == "$env_dir/bin/rosclaw" ]] ||
        fail 22 "Review the existing workspace launcher. It has been preserved."
    fi
    if [[ ! -e "$env_dir" ]]; then
      "$python" -I -m venv "$env_dir" || fail 20 "Cannot create private venv."
    fi
    [[ -f "$env_dir/pyvenv.cfg" && ! -L "$env_dir/pyvenv.cfg" && ! -L "$env_dir/bin" ]] ||
      fail 22 "Review the existing workspace venv."
    "$env_dir/bin/python" -I -c '
import sys
from pathlib import Path
sys.exit(not (sys.prefix != sys.base_prefix and Path(sys.prefix) == Path(sys.argv[1])
              and (3,11) <= sys.version_info[:2] < (3,14)))' "$env_dir" ||
      fail 22 "Expected an isolated Python 3.11–3.13 venv."
    "$env_dir/bin/python" -I -m pip install --upgrade "$spec" || fail 20 "pip install failed."
    "$env_dir/bin/python" -I -m pip check || fail 20 "Installed package dependencies are inconsistent."
    mkdir -p "$bin_dir"
    [[ -L "$launcher" ]] || ln -s "$env_dir/bin/rosclaw" "$launcher"
    ;;
esac

cli="$bin_dir/rosclaw"
[[ "$bin_dir" = /* && -x "$cli" ]] || fail 22 "ROSClaw launcher missing after install."
export PATH="$bin_dir:$PATH"
"$cli" setup bootstrap --backend "$backend" --json || fail 23 "Workspace setup failed."
"$cli" doctor --bootstrap || fail 24 "Bootstrap diagnostics failed. Review the report above."
printf "ROSClaw CLI installed. For this shell run\n  export PATH=%q:\$PATH\n  rosclaw firstboot\n" "$bin_dir"
