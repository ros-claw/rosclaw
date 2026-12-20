#!/usr/bin/env bash
# Software-only session. No camera launcher, ROS setup or serial discovery.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python="${RPS_PYTHON:-python3}"
export PYTHONPATH="$root/src${RPS_ROSCLAW_SRC:+:$RPS_ROSCLAW_SRC}${PYTHONPATH:+:$PYTHONPATH}"
exec "$python" -m rosclaw_rps.rosclaw_cli "$@"
