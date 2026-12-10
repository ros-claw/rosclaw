#!/usr/bin/env bash
# Build a signed, wheel-only Linux bundle for the selected Python environment.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROSCLAW_DIST_DIR:-$REPO_ROOT/dist}"
PYTHON="${ROSCLAW_RELEASE_PYTHON:-python3}"
VERSION="$("$PYTHON" -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["project"]["version"])' "$REPO_ROOT/pyproject.toml")"
ARCH="$(uname -m)"
case "$ARCH" in
  aarch64) ARCH="arm64" ;;
  x86_64) ARCH="x64" ;;
esac
BUNDLE="rosclaw-${VERSION}-linux-${ARCH}"

mkdir -p "$DIST_DIR"
DIST_DIR="$(cd "$DIST_DIR" && pwd)"
BUILD_DIR="$(mktemp -d "$DIST_DIR/.bundle.XXXXXX")"
trap 'rm -rf -- "$BUILD_DIR"' EXIT
STAGE="$BUILD_DIR/$BUNDLE"
WHEELS="$STAGE/vendor/wheels"
mkdir -p "$WHEELS"

uv build --wheel --out-dir "$WHEELS" "$REPO_ROOT"
if [ -n "${ROSCLAW_RELEASE_WHEELHOUSE:-}" ]; then
  for wheel in "${ROSCLAW_RELEASE_WHEELHOUSE%/}"/*.whl; do
    [ -f "$wheel" ] || continue
    case "$(basename "$wheel")" in
      rosclaw-*) continue ;;
    esac
    cp "$wheel" "$WHEELS/"
  done
else
  "$PYTHON" -m pip wheel --wheel-dir "$WHEELS" "$WHEELS"/rosclaw-*.whl
fi

uv venv --python "$PYTHON" "$BUILD_DIR/check"
uv pip install --offline --no-index --find-links "$WHEELS" \
  --python "$BUILD_DIR/check/bin/python" "$WHEELS"/rosclaw-*.whl
uv pip check --python "$BUILD_DIR/check/bin/python"
cp "$REPO_ROOT/LICENSE" "$STAGE/"
cp "$REPO_ROOT/scripts/release/install_release.sh" "$STAGE/install.sh"
cp "$REPO_ROOT/scripts/release/rollback.sh" "$STAGE/"
chmod +x "$STAGE/install.sh" "$STAGE/rollback.sh"
COMMIT="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || true)"
"$BUILD_DIR/check/bin/python" - "$STAGE" "$VERSION" "$ARCH" "$COMMIT" <<'PY'
import hashlib
import json
import platform
import sys
from importlib.metadata import distributions
from pathlib import Path

stage, version, arch, commit = Path(sys.argv[1]), *sys.argv[2:]
components = sorted(
    (
        {"type": "library", "name": dist.metadata["Name"], "version": dist.version,
         "purl": f"pkg:pypi/{dist.metadata['Name'].lower()}@{dist.version}"}
        for dist in distributions() if dist.metadata["Name"].lower() != "rosclaw"
    ),
    key=lambda item: item["name"].lower(),
)
(stage / "sbom-cyclonedx.json").write_text(json.dumps({
    "bomFormat": "CycloneDX", "specVersion": "1.5", "version": 1,
    "metadata": {"component": {"type": "application", "name": "rosclaw", "version": version}},
    "components": components,
}, indent=2))
(stage / "build-info.json").write_text(json.dumps({
    "rosclaw_commit": commit, "python_version": platform.python_version(),
}, indent=2))
files = {}
for path in sorted(stage.rglob("*")):
    if path.is_file():
        with path.open("rb") as handle:
            files[path.relative_to(stage).as_posix()] = hashlib.file_digest(handle, "sha256").hexdigest()
(stage / "manifest.json").write_text(json.dumps({
    "product": "rosclaw", "version": version, "platform": f"linux-{arch}", "files": files,
}, indent=2))
PY

SIGN_DIR="${ROSCLAW_SIGNING_HOME:-$HOME/.rosclaw/signing}"
if [ ! -f "$SIGN_DIR/dev-signing-private.pem" ]; then
  (umask 077; mkdir -p "$SIGN_DIR"; openssl ecparam -name prime256v1 -genkey -noout \
    -out "$SIGN_DIR/dev-signing-private.pem")
fi
openssl pkey -in "$SIGN_DIR/dev-signing-private.pem" -pubout -out "$STAGE/bundle-signing-public.pem"
openssl dgst -sha256 -sign "$SIGN_DIR/dev-signing-private.pem" \
  -out "$STAGE/manifest.sig" "$STAGE/manifest.json"
tar -C "$BUILD_DIR" -czf "$BUILD_DIR/$BUNDLE.tar.gz" "$BUNDLE"
mv -- "$BUILD_DIR/$BUNDLE.tar.gz" "$DIST_DIR/$BUNDLE.tar.gz"
printf '%s\n' "$DIST_DIR/$BUNDLE.tar.gz"
