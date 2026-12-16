#!/usr/bin/env bash
# Only retry the image download. Every registry must serve the same manifest.
set -euo pipefail
digest=$1
shift
[[ $digest =~ ^sha256:[0-9a-f]{64}$ ]] || exit 2
for repository in "$@"; do
    image="$repository@$digest"
    if docker pull "$image" >&2; then
        printf '%s\n' "$image"
        exit 0
    fi
done
echo "No fixture registry supplied $digest" >&2
exit 1
