#!/usr/bin/env bash
# Export exactly the Core inputs, shared by the source installer and Linux bundle.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="$1"
BUILD_SOURCE="$2"
git_root="$(git -C "$REPO_ROOT" rev-parse --show-toplevel 2>/dev/null || true)"
commit=""
if [[ "$git_root" == "$REPO_ROOT" ]]; then
  commit="$(git -C "$REPO_ROOT" rev-parse --verify HEAD)"
fi
archive_commit="${ROSCLAW_RELEASE_COMMIT:-}"
if [[ -n "$commit" && -n "$archive_commit" && "$commit" != "$archive_commit" ]]; then
  echo "ROSCLAW_RELEASE_COMMIT differs from the Git checkout" >&2
  exit 2
fi
commit="${commit:-$archive_commit}"
if [[ -z "$commit" && "${3:-}" = source ]]; then
  commit=unknown
elif [[ ! "$commit" =~ ^[0-9a-f]{40}$ ]]; then
  echo "Build from a Git checkout or supply ROSCLAW_RELEASE_COMMIT for an exported source tree" >&2
  exit 2
fi
mkdir "$BUILD_SOURCE"
# Keep the Git and exported-source inputs aligned with Hatch's Core wheel.
inputs=(scripts/release src configs worker_plugins benchmarks plugins/rosclaw-harness plugins/powercontext-physical pyproject.toml README.md LICENSE
        e-urdf-zoo/ur5e/robot.urdf)
if [[ "$git_root" == "$REPO_ROOT" ]]; then
  if [[ -n "$(git -C "$REPO_ROOT" status --porcelain --untracked-files=no)" ]]; then
    echo "Commit tracked changes first or use scripts/install.sh --dev for an editable checkout" >&2
    exit 2
  fi
  git -C "$REPO_ROOT" archive "$commit" -- "${inputs[@]}" ':(glob)e-urdf-zoo/*/*.yaml' |
    tar -x -C "$BUILD_SOURCE"
else
  (cd "$REPO_ROOT" && tar -cf - "${inputs[@]}" e-urdf-zoo/*/*.yaml) |
    tar -x -C "$BUILD_SOURCE"
fi
"$PYTHON" - "$BUILD_SOURCE/src/rosclaw/_build_stamp.json" "$commit" <<'PY'
import json
import sys
from pathlib import Path

stamp, commit = Path(sys.argv[1]), sys.argv[2]
if commit != "unknown":
    if stamp.exists() and json.loads(stamp.read_text()).get("commit") != commit:
        raise SystemExit("Existing source build stamp differs from the requested commit")
    stamp.write_text(json.dumps({"commit": commit}) + "\n")
elif stamp.exists():
    commit = json.loads(stamp.read_text())["commit"]
print(commit)
PY
