#!/usr/bin/env bash
# Install this checkout into its own Python environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
unset PYTHONHOME PYTHONPATH PIP_TARGET PIP_PREFIX PIP_USER
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 PIP_REQUIRE_VIRTUALENV=1
dev=0
sim=0
for opt in "$@"; do
  case "$opt" in
    --dev) dev=1 ;;
    --sim) sim=1 ;;
    --ros2) echo "Use the ROS 2 distribution's Python environment for the ROS adapter." ;;
    --help|-h)
      echo "bash install.sh [--sim] [--dev] [--ros2]"
      echo "Core installs in .venv. --sim adds headless MuJoCo. --dev installs editable packages and test dependencies."
      exit 0 ;;
    *) echo "Unsupported option $opt. Use --help for checkout installation." >&2; exit 2 ;;
  esac
done
envdir="$PWD/.venv"
python="$envdir/bin/python"
if [[ ! -e "$envdir" && ! -L "$envdir" ]]; then
  found=""
  for candidate in "${ROSCLAW_PYTHON:-python3}" python3.12 python3.11 python3.13; do
    if "$candidate" -I -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] < (3, 14))' 2>/dev/null; then
      found="$candidate"
      break
    fi
    [[ -z "${ROSCLAW_PYTHON:-}" ]] || break
  done
  [[ -n "$found" ]] || { echo "Select Python 3.11–3.13 with ROSCLAW_PYTHON" >&2; exit 2; }
  "$found" -I -m venv "$envdir"
fi
if [[ -L "$envdir" || ! -f "$envdir/pyvenv.cfg" || ! -x "$python" ]] ||
   ! "$python" -I -c '
import sys
from pathlib import Path
sys.exit(not (sys.prefix != sys.base_prefix and Path(sys.prefix).resolve() == Path(".venv").resolve()
              and (3, 11) <= sys.version_info[:2] < (3, 14)))'; then
  echo "Expected a private Python 3.11–3.13 virtual environment at $envdir" >&2
  exit 2
fi
if ! "$python" -I -m pip --version >/dev/null 2>&1; then
  "$python" -I -m ensurepip
fi
if ((dev)); then
  "$python" -I -m pip install -e '.[dev]' -e ./packages/rosclaw-sandbox-mujoco
else
  work="$(mktemp -d)"
  trap 'rm -rf -- "$work"' EXIT
  commit="$(bash scripts/release/stage_core.sh "$python" "$work/source" source)"
  packages=("$work/source")
  if ((sim)); then
    packages+=(./packages/rosclaw-sandbox-mujoco)
  fi
  "$python" -I -m pip install "${packages[@]}"
  "$python" -I -c '
import sys
from rosclaw.version_diag import installed_stamp
if sys.argv[1] != "unknown" and installed_stamp()[1] != sys.argv[1]:
    sys.exit("The installed Core revision differs from the selected checkout")
' "$commit"
  echo "Source revision $commit"
fi
"$python" -I -m pip check
"$envdir/bin/rosclaw" --version
echo "Activate with . .venv/bin/activate from $PWD"
