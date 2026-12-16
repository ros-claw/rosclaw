#!/usr/bin/env bash
# A mirror can publish a signed Release before it finishes copying Packages.
# APT's transport retries do not retry an index with a mismatched length.
set -euo pipefail
export LC_ALL=C
log=$(mktemp)
trap 'rm -f "$log"' EXIT
for delay in 0 15 45; do
    if (( delay )); then
        echo "Ubuntu package index changed during sync. Refreshing in ${delay}s." >&2
        sleep "$delay"
    fi
    if apt-get -o Acquire::Retries=8 -o Acquire::http::Timeout=30 \
        -o Acquire::https::Timeout=30 -o Acquire::http::No-Cache=true \
        -o APT::Update::Error-Mode=any update >"$log" 2>&1; then
        cat "$log"
        exit 0
    fi
    cat "$log" >&2
    grep -Eq '^E: Failed to fetch https?://[^ ]+ubuntu\.com/.*File has unexpected size .*Mirror sync in progress' "$log" || exit 1
    if grep -E '^(W|E):' "$log" | grep -Ev '^(E: Failed to fetch https?://[^ ]+ubuntu\.com/|E: Some index files failed to download)' >&2; then
        exit 1
    fi
done
exit 1
