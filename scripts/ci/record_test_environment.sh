#!/usr/bin/env bash
set -euo pipefail

destination=${1:?evidence directory required}
python=${2:-python}
mkdir -p "$destination"

checkout_sha=$(git rev-parse HEAD)
if [[ -n ${GITHUB_SHA:-} ]]; then
  test "$checkout_sha" = "$GITHUB_SHA"
fi
{
  printf 'checkout_sha=%s\n' "$checkout_sha"
  printf 'pr_head_sha=%s\n' "${PR_HEAD_SHA:-}"
  printf 'run_id=%s\nrun_attempt=%s\njob=%s\n' "${GITHUB_RUN_ID:-}" "${GITHUB_RUN_ATTEMPT:-}" "${GITHUB_JOB:-}"
  printf 'runner_image=%s %s\nrunner_arch=%s\n' "${ImageOS:-}" "${ImageVersion:-}" "${RUNNER_ARCH:-}"
  uname -srvmo
  printf 'available_cpus=%s\n' "$(nproc)"
  head -n 1 /proc/meminfo
  "$python" --version
} > "$destination/environment.txt"

"$python" - <<'PY' > "$destination/dependencies.txt"
from importlib.metadata import distributions

print("\n".join(sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in distributions())))
PY
