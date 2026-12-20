#!/usr/bin/env bash
# Exercise the exact built wheel. All keys and installations are private to this test.
set -euo pipefail
umask 077
wheel="$(realpath "${1:?pass a stamped Core wheel}")"
build="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/build_release.sh"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
cd "$work"
export ROSCLAW_DIST_DIR="$work/dist" ROSCLAW_SIGNING_HOME="$work/dev-keys"
export ROSCLAW_PREFIX="$work/test install" ROSCLAW_RELEASE_KEY="$work/dev.pub"
bash "$build"
openssl pkey -in "$ROSCLAW_SIGNING_HOME/dev-signing-private.pem" -pubout -out "$ROSCLAW_RELEASE_KEY"
mkdir unpacked
tar -xzf dist/rosclaw-*.tar.gz -C unpacked --strip-components=1
cmp "$wheel" "unpacked/vendor/wheels/$(basename "$wheel")"
reject() {
  local reason="$1"
  shift
  if "$@" >rejected.log 2>&1; then
    echo "unexpected success, expected $reason" >&2
    exit 1
  fi
  grep -F "$reason" rejected.log || { cat rejected.log; exit 1; }
}
reject 'external release key must' unpacked/install.sh --trusted-key unpacked/bundle-signing-public.pem
reject 'fingerprint mismatch' unpacked/install.sh --trusted-fingerprint bad
touch unpacked/unlisted
reject 'missing or unlisted' unpacked/install.sh
rm unpacked/unlisted
unpacked/install.sh --offline
first="$(realpath "$ROSCLAW_PREFIX/current")"
unpacked/install.sh --offline
cd "$ROSCLAW_PREFIX"
test "$first" = "$(realpath previous)"
active="$(realpath current)"
test "$first" != "$active"
# Never reuse a mutable environment, even if all signed files are intact.
printf '%s\n' 'import pathlib; pathlib.Path("unexpected-startup").touch()' \
  > "$(echo previous/.venv/lib/python*/site-packages)/startup.pth"
echo extra >> previous/LICENSE
reject 'tampered: LICENSE' current/rollback.sh
test "$active" = "$(realpath current)"
cp "$work/unpacked/LICENSE" previous/LICENSE
ln -s LICENSE previous/rogue
reject 'unexpected link' current/rollback.sh
rm previous/rogue
env -u ROSCLAW_PREFIX "$ROSCLAW_PREFIX/current/rollback.sh"
test "$active" = "$(realpath previous)"
test "$first" != "$(realpath current)"
for command in rosclaw rosclaw-mcp rosclaw-mcp-serve rosclawd; do
  test "$(realpath bin/"$command")" = "$(realpath current/.venv/bin/"$command")"
  bin/"$command" --help </dev/null >/dev/null
done
HOME="$work" bin/rosclaw skill init bundle_probe --output "$work/probe"
test -f "$work/probe/.rosclaw/lock.yaml"
test ! -e unexpected-startup
echo "Offline install, upgrade and rollback passed"
