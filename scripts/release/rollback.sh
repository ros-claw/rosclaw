#!/usr/bin/env bash
# Always rebuild from authenticated wheels, ignoring previous/.venv.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${root##*/}" == current && -z "${ROSCLAW_PREFIX:-}" ]]; then
  export ROSCLAW_PREFIX="${root%/*}"
fi
exec python3 -I "$root/manage_bundle.py" rollback "$@"
