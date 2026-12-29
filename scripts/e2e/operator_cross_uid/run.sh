#!/usr/bin/env bash
# T1 跨 UID operator e2e 主机封装：构建当前源码镜像并运行。
# 用法：scripts/e2e/operator_cross_uid/run.sh
# 环境：ROSCLAW_E2E_IMAGE 可覆盖镜像名。
# ROSCLAW_E2E_BASE_IMAGE 可选择同一基础镜像的已验证分发地址。
set -euo pipefail

IMAGE="${ROSCLAW_E2E_IMAGE:-rosclaw-operator-cross-uid-e2e:local}"
REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"

if ! command -v docker >/dev/null 2>&1; then
    echo "docker unavailable" >&2
    exit 127
fi

# Reuse Docker layer cache, never an unverified image left under the same tag.
iidfile="$(mktemp)"
trap 'rm -f "$iidfile"' EXIT
docker build --iidfile "$iidfile" \
    --build-arg "ROSCLAW_E2E_BASE_IMAGE=${ROSCLAW_E2E_BASE_IMAGE:-python:3.12-slim}" \
    -t "$IMAGE" -f "$REPO_ROOT/scripts/e2e/operator_cross_uid/Dockerfile" "$REPO_ROOT"
iid="$(cat "$iidfile")"
[[ "$iid" =~ ^sha256:[0-9a-f]{64}$ ]] || { echo "missing build image ID" >&2; exit 1; }
docker run --rm --pull=never --network none "$iid"
