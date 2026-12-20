#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
bash scripts/install.sh --dev
export ROSCLAW_HOME="${ROSCLAW_HOME:-$PWD/.rosclaw}"
export PATH="$PWD/.venv/bin:$PATH"
.venv/bin/rosclaw firstboot --dev --workspace "$ROSCLAW_HOME" --profile offline --no-telemetry --yes
.venv/bin/rosclaw doctor --full
