#!/bin/sh
# Check push workflows for a branch head. No merge, tag or publication.
set -eu
exec python3 "$(dirname "$0")/ci/check_candidate.py" "$@"
