#!/usr/bin/env bash
# Match pyseekdb's real ONNX embedder. Validate cache hits as well as downloads.
set -euo pipefail
manifest="$(realpath "$(dirname "$0")/../../src/rosclaw/embedding/minilm.sha256")"
revision=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
base="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/$revision"
cache="$HOME/.cache/pyseekdb/onnx_models/all-MiniLM-L6-v2/onnx"
mkdir -p "$cache"
cd "$cache"
temp=$(mktemp)
trap 'rm -- "$temp"' EXIT
while read -r expected file; do
    if printf '%s  %s\n' "$expected" "$file" | sha256sum --check --status 2>/dev/null; then
        continue
    fi
    remote=$file
    if [[ "$file" == model.onnx ]]; then
        remote=onnx/model.onnx
    fi
    curl --fail --silent --show-error --location --retry 4 --max-time 180 "$base/$remote" -o "$temp"
    printf '%s  %s\n' "$expected" "$temp" | sha256sum --check --status
    install -m 644 "$temp" "$file"
done < "$manifest"
sha256sum --check "$manifest"
