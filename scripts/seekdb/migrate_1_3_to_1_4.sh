#!/usr/bin/env bash
# Logical migration: old SeekDB 1.3 store -> fresh 1.4 server (PR-SDB-140-2).
#
#   frozen SQLite archive, current domain SQL or old 1.3 collection copy
#     -> dump (JSONL + deterministic checksums)
#     -> restore into the fresh 1.4 instance
#     -> parity validation (table set / counts / id sets / checksums)
#
# Cutover (pointing rosclaw.yaml at the new instance) is a deliberate
# operator step AFTER parity passes — this script never edits config.
#
# Pre-provision a new destination with rosclaw db provision. Pass protected
# credentials via ROSCLAW_MIGRATION_FROM and ROSCLAW_MIGRATION_TO.
# Use --legacy-sql for a ROSClaw 1.3 SQL snapshot on a SQL server.
# Usage for passwordless, local test instances:
#   migrate_1_3_to_1_4.sh --from sqlite:/path/to/knowledge.sqlite   # or embedded:/path | mysql://... \
#                         --to mysql://migrator@127.0.0.1:2881/rosclaw
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

FROM_URL="${ROSCLAW_MIGRATION_FROM:-}"
TO_URL="${ROSCLAW_MIGRATION_TO:-}"
WORK=""
LEGACY_SQL=0
while [ $# -gt 0 ]; do
    case "$1" in
        --from) FROM_URL="$2"; shift 2 ;;
        --to) TO_URL="$2"; shift 2 ;;
        --workdir) WORK="$2"; shift 2 ;;
        --legacy-sql) LEGACY_SQL=1; shift ;;
        *) echo "unknown migration argument" >&2; exit 2 ;;
    esac
done
if [ -z "$FROM_URL" ] || [ -z "$TO_URL" ]; then
    echo "usage: migrate_1_3_to_1_4.sh --from <store-url> --to <store-url> [--legacy-sql] [--workdir DIR]" >&2
    exit 2
fi

if [[ "${TO_URL,,}" == sqlite:* ]]; then
    echo "SQLite is a read-only archive. Use a fresh SeekDB destination." >&2
    exit 2
fi
umask 077
if [ -z "$WORK" ]; then WORK="$(mktemp -d /tmp/seekdb-migrate-XXXXXX)"; fi
mkdir -p "$WORK"
if [ -L "$WORK" ] || [ ! -O "$WORK" ] || [ "$(stat -c %a "$WORK")" != "700" ]; then
    echo "Use a private migration directory (mode 700)." >&2
    exit 2
fi
if [ -n "$(find "$WORK" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    echo "Use a new migration work directory." >&2
    exit 2
fi

REPO_ROOT="$(cd "$HERE/../.." && pwd)"
PYBIN="python3"
[ -x "$REPO_ROOT/.venv/bin/python" ] && PYBIN="$REPO_ROOT/.venv/bin/python"

echo "migration workdir: $WORK"

set +e
export ROSCLAW_MIGRATION_FROM="$FROM_URL" ROSCLAW_MIGRATION_TO="$TO_URL"
PYTHONPATH="$REPO_ROOT/src" "$PYBIN" - "$WORK" "$LEGACY_SQL" <<'PY'
import os
import sys
from rosclaw.storage.migrate import StoreMigrator, manifest_digest
import json
from pathlib import Path

from_url, to_url = os.environ["ROSCLAW_MIGRATION_FROM"], os.environ["ROSCLAW_MIGRATION_TO"]
work = Path(sys.argv[1])

# Keep diagnostics free of connection strings and imported record text.
sys.excepthook = lambda kind, exc, tb: print(f"Migration aborted ({kind.__name__})", file=sys.stderr)
if from_url.startswith(("embedded:", "server:")) != to_url.startswith("server:"):
    raise ValueError("Legacy collection migration requires a fresh server collection target")
if from_url == to_url or to_url.startswith(("sqlite:", "embedded:")):
    raise ValueError("Use a separate server destination")

def open_store(url: str, *, destination=False):
    if url.startswith("sqlite:"):
        from rosclaw.storage.legacy_archive import LegacyArchive
        s = LegacyArchive(url[len("sqlite:"):])
    elif url.startswith("embedded:"):
        # legacy pylibseekdb embedded dir (1.3-era); database via #fragment
        from rosclaw.storage.seekdb_native import SeekDBEmbeddedRetrievalStore
        spec = url[len("embedded:"):]
        path, _, db = spec.partition("#")
        if not Path(path).is_dir() or not any(Path(path).iterdir()):
            raise ValueError("Use an existing offline embedded copy")
        s = SeekDBEmbeddedRetrievalStore(path=path, database=db or "rosclaw")
    elif url.startswith("server:"):
        # seekdb server retrieval store (pyseekdb over MySQL protocol) —
        # the right target for retrieval-side collections (raw records
        # with embeddings, no SQL NOT NULL constraints).
        from urllib.parse import urlparse

        from rosclaw.storage.seekdb_native import SeekDBServerRetrievalStore

        parsed = urlparse("//" + url[len("server:"):])
        if not parsed.username or not parsed.hostname:
            raise ValueError("Use server:USER@HOST:PORT#DATABASE for native migration")
        s = SeekDBServerRetrievalStore(
            host=parsed.hostname, port=parsed.port or 2881, user=parsed.username,
            password=parsed.password or "", database=parsed.fragment or "rosclaw",
            provision=destination,
        )
    else:
        from rosclaw.memory.seekdb_client import SeekDBSQLStore
        s = SeekDBSQLStore(url)
    s.connect()
    return s

src = open_store(from_url)
try:
    manifest = StoreMigrator(src).dump(work / "dump", legacy_sql=sys.argv[2] == "1")
    expected = manifest_digest(manifest)
    print(f"[1/3] manifest sha256={expected}", flush=True)
    if manifest["excluded"]:
        print("Excluded non-domain tables:", manifest["excluded"])
finally:
    src.disconnect()
print(f"[1/3] dump: {sum(t['rows'] for t in manifest['tables'].values())} rows, "
      f"{len(manifest['tables'])} tables")

dst = open_store(to_url, destination=True)
try:
    restored = StoreMigrator(dst).restore(work / "dump", manifest_sha256=expected)
    print(f"[2/3] restore: {sum(restored.values())} rows")
    report = StoreMigrator.parity(manifest, dst)
finally:
    dst.disconnect()
ok = report["ok"]
bad = {t: r for t, r in report["tables"].items() if not r["ok"]}
print(f"[3/3] parity: {'PASS' if ok else 'FAIL'}"
      + ("" if ok else f" — mismatches: {list(bad)[:5]}"))
with (work / "parity_verdict.json").open("x") as fp:
    json.dump({"ok": bool(ok), "report": report, "manifest_sha256": expected}, fp, indent=2)

# pylibseekdb's C++ atexit shutdown OVERRIDES the process exit code to 0
# (verified 2026-09-15: sys.exit(1) after an open/closed embedded store
# exits 0).  os._exit bypasses atexit — the migration verdict must survive.
verdict = 0 if ok else 1
print(f"[3/3] parity verdict={'PASS' if ok else 'FAIL'} exit={verdict}", flush=True)
os._exit(verdict)
PY
RC=$?
set -e
if [ "$RC" = "0" ] && ! grep -q '^  "ok": true,' "$WORK/parity_verdict.json"; then
    RC=1
fi
if [ "$RC" != "0" ]; then
    echo "MIGRATION FAILED (python exit $RC) — parity did not pass; NOT safe to cut over" >&2
    exit "$RC"
fi

echo "migration complete.  Cutover is your deliberate next step:"
echo "  configure the verified destination using the application role"
