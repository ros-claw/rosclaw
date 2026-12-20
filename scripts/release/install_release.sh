#!/usr/bin/env bash
# Use the bootstrap from an authenticated distribution.
set -euo pipefail
exec python3 -I "$(dirname "${BASH_SOURCE[0]}")/manage_bundle.py" install "$@"
