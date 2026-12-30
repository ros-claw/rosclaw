#!/usr/bin/env bash
# Exercise the exact built wheel. All keys and installations are private to this test.
set -euo pipefail
umask 077
wheel="$(realpath "${1:?pass a stamped Core wheel}")"
build="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/build_release.sh"
probe="$(dirname "$build")/ci/probe_bundle_daemon.py"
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
reject 'expected a release signing profile' unpacked/install.sh --require-release
reject 'conflicts with' unpacked/install.sh --require-release --allow-untrusted-dev
reject 'ROSCLAW_RELEASE_SIGNER' env -u ROSCLAW_RELEASE_SIGNER bash "$build" --release
# Use a temporary second identity. Production signing material never enters CI.
(
  export ROSCLAW_RELEASE_SIGNER="$work/test signer"
  export ROSCLAW_RELEASE_KEY="$work/test-release.pub"
  export ROSCLAW_DIST_DIR="$work/signed" ROSCLAW_SIGNING_HOME="$work/no-dev-keys"
  export ROSCLAW_PREFIX="$work/signed prefix"
  openssl ecparam -name prime256v1 -genkey -noout -out test.pem
  openssl pkey -in test.pem -pubout -out "$ROSCLAW_RELEASE_KEY"
  cat > "$ROSCLAW_RELEASE_SIGNER" <<'SIGN'
#!/usr/bin/env bash
exec openssl dgst -sha256 -sign test.pem
SIGN
  chmod +x "$ROSCLAW_RELEASE_SIGNER"
  reject 'Specify --release' bash "$build"
  reject 'Verification failure' env ROSCLAW_RELEASE_KEY="$work/dev.pub" bash "$build" --release
  test ! -e "$ROSCLAW_SIGNING_HOME"
  ! compgen -G 'signed/*.tar.gz' || exit 1
  bash "$build" --release
  test ! -e "$ROSCLAW_SIGNING_HOME"
  mkdir candidate
  tar -xzf signed/*.tar.gz -C candidate --strip-components=1
  cmp "$wheel" "candidate/vendor/wheels/$(basename "$wheel")"
  reject 'release bundles require an external key' candidate/install.sh --allow-untrusted-dev
  pin="$(sha256sum candidate/manifest.json | cut -d' ' -f1)"
  candidate/install.sh --require-release --expected-manifest-sha256 "$pin"
  active="$(realpath "$ROSCLAW_PREFIX/current")"
  reject 'cannot replace a release' unpacked/install.sh --trusted-key "$work/dev.pub"
  test "$active" = "$(realpath "$ROSCLAW_PREFIX/current")"
  candidate/install.sh --require-release
  rollback="$ROSCLAW_PREFIX/current/rollback.sh"
  reject 'manifest digest mismatch' "$rollback" --require-release --expected-manifest-sha256 "$(printf '%064d' 0)"
  "$rollback" --require-release --expected-manifest-sha256 "$pin"
  echo "External signing, strict installation and rollback passed"
)
touch unpacked/unlisted
reject 'missing or unlisted' unpacked/install.sh
rm unpacked/unlisted
unpacked/install.sh --offline
"$ROSCLAW_PREFIX/current/.venv/bin/python" -I "$probe" "$work" seed
first="$(realpath "$ROSCLAW_PREFIX/current")"
unpacked/install.sh --offline
cd "$ROSCLAW_PREFIX"
test "$first" = "$(realpath previous)"
active="$(realpath current)"
test "$first" != "$active"
current/.venv/bin/python -I "$probe" "$work" before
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
current/.venv/bin/python -I "$probe" "$work" after
for command in rosclaw rosclaw-mcp rosclaw-mcp-serve rosclawd; do
  test "$(realpath bin/"$command")" = "$(realpath current/.venv/bin/"$command")"
  bin/"$command" --help </dev/null >/dev/null
done
HOME="$work" bin/rosclaw skill init bundle_probe --output "$work/probe"
test -f "$work/probe/.rosclaw/lock.yaml"
test ! -e unexpected-startup
echo "Offline install, upgrade and rollback passed"

# Independent of the Linux bundle, try a single checkout in a fresh location.
if [[ ${2:-} ]]; then
  mkdir "$work/source trial"
  tar -xzf "$2" -C "$work/source trial" --strip-components=1
  cd "$work/source trial"
  export HOME="$work/developer" ROSCLAW_HOME="$work/developer/.rosclaw"
  mkdir "$HOME"
  bash install.sh </dev/null
  .venv/bin/python -I - <<'PYCORE'
import importlib.util
import os
from pathlib import Path
import sys
from rosclaw.runtime.eurdf_loader import EURDFLoader
from rosclaw.version_diag import installed_stamp
urdf = EURDFLoader().zoo_path / "ur5e" / "robot.urdf"
assert urdf.resolve().is_relative_to(Path(sys.prefix))
assert urdf.read_bytes() == Path("e-urdf-zoo/ur5e/robot.urdf").read_bytes()
assert installed_stamp()[1] == os.environ["GITHUB_SHA"]
for module in ("mujoco", "torch", "pyseekdb", "openai", "pytest"):
    assert importlib.util.find_spec(module) is None, module
PYCORE
  export PATH="$PWD/.venv/bin:$PATH"
  .venv/bin/rosclaw firstboot --yes --profile offline --no-telemetry
  .venv/bin/rosclaw doctor --level package
  (
    cd "$HOME"
    rosclaw doctor
    rosclaw doctor --json > "$work/doctor.json"
    python -I - "$work/doctor.json" <<'PYDOCTOR'
import json
import sys
with open(sys.argv[1]) as f:
    report = json.load(f)
assert report["exit_code"] == 0
assert report["readiness"]["package_healthy"]
assert report["readiness"]["configured"]
assert not report["readiness"]["real_execution_ready"]
assert all(c["status"] == "PASS" for c in report["checks"] if c["required"])
PYDOCTOR
  )
  .venv/bin/rosclaw body init --robot limo --name dev_limo
  .venv/bin/rosclaw body inspect --json > "$work/profile.json"
  .venv/bin/python -I - "$work/profile.json" <<'PYBODY'
import json
import sys
from pathlib import Path
body = json.loads(Path(sys.argv[1]).read_text())
assert body["identity"]["robot_class"] == "mobile_base"
assert body["provider_interfaces"]["command"]["required"] == ["move_base"]
assert "limo_direct_cmd_vel" in body["capabilities"]["blocked"]
assert body["sensors"]["depth_camera"]["installed"] is False
PYBODY
  .venv/bin/rosclaw skill check --all --json > "$work/skills.json"
fi
