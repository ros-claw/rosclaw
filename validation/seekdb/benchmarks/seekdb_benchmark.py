#!/usr/bin/env python3
"""ROSClaw SeekDB benchmark (PR-SDB-140-2, outline §十一/十二/十七).

A REAL SeekDB benchmark: every number below comes from an actual SeekDB
engine (embedded via --seekdb-path or server via --seekdb-url).  SQLite is
available only as an explicitly-labelled control (--control-sqlite), never
presented as SeekDB performance.

Metrics (all with p50/p95/p99 where latency):
  startup_s, idle {rss_mb, cpu_pct, threads, fds}
  write: single upsert, batch 32/256/1024 (throughput rows/s + latency)
  query: metadata filter / BM25 / vector / hybrid / filtered dual-leg RRF
  W2R (write-to-retrievable) latency per BM25/vector/hybrid  — the
  ROSClaw agent-memory KPI (outline §十二)
  embedded reconnect persistence, recall@5 vs brute-force exact baseline

Corpus: synthetic-but-realistic ROSClaw workload (§十七) — mixed zh/en
robot failure semantics across UR5e / RH56 / LIMO / Nova Carter.

Exit: 0 PASS, 1 FAIL (engine error), 2 BLOCKED_EXTERNAL (server down).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import random
import re
import statistics
import sys
import time
import uuid
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any


def runtime_provenance(required_commit: str | None) -> dict[str, Any]:
    """Check the modules used by the timed calls, inside this interpreter."""
    if not required_commit and importlib.util.find_spec("rosclaw") is None:
        # Support standalone checkout runs without shadowing an installed package.
        sys.path.append(str(Path(__file__).resolve().parents[3] / "src"))

    import rosclaw
    from rosclaw import version_diag
    from rosclaw.storage import seekdb_native

    stamp, commit = version_diag.installed_stamp()
    native_path = Path(seekdb_native.__file__).resolve()
    result = {
        "mode": "unverified",
        "module": str(native_path),
        "module_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
        "commit": commit,
        "version": rosclaw.__version__,
    }
    if required_commit is None:
        return result
    if commit != required_commit:
        raise ValueError("missing or mismatched installed build stamp")
    dist = importlib.metadata.distribution("rosclaw")
    files = {str(f): f for f in dist.files or ()}
    for name, path in (
        ("rosclaw/__init__.py", Path(rosclaw.__file__)),
        ("rosclaw/version_diag.py", Path(version_diag.__file__)),
        ("rosclaw/_build_stamp.json", stamp),
        ("rosclaw/storage/seekdb_native.py", native_path),
    ):
        item = files.get(name)
        if item is None or Path(item.locate()).resolve() != path.resolve():
            raise ValueError(f"{name} not loaded from installed distribution")
        record = item.hash
        digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest())
        if not record or record.mode != "sha256" or record.value != digest.decode().rstrip("="):
            raise ValueError(f"{name} does not match installed RECORD")
    result["mode"] = "wheel"
    return result


# --------------------------------------------------------------------------
# workload
# --------------------------------------------------------------------------

_TEMPLATES = [
    ("ur5e", "机械臂关节目标越界导致 sandbox 阻断", "joint limit exceeded triggered sandbox block"),
    ("rh56", "RH56 抓取过程中接触力超过安全阈值", "gripper contact force exceeded safe threshold"),
    ("limo", "LIMO localization drift after lidar packet loss", "激光雷达丢包后定位漂移"),
    (
        "nova_carter",
        "导航任务因禁入区触发重新规划",
        "navigation replanned after keep-out zone trigger",
    ),
    (
        "rh56",
        "左手拇指旋转跟随漂移导致 OK 手势失败",
        "left thumb_rot tracking drift failed the OK gesture",
    ),
    ("ur5e", "camera wedge 导致视觉闭环超时", "camera wedged at pipe.start, vision loop timeout"),
    ("limo", "communication timeout during docking approach", "对接过程中通信超时"),
    ("nova_carter", "gripper failure recovery via rehearsed motion", "夹爪故障通过预演动作恢复"),
]


def make_corpus(n: int, *, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        robot, zh, en = _TEMPLATES[i % len(_TEMPLATES)]
        rows.append(
            {
                "id": f"mem_{i:06d}",
                "robot_id": f"{robot}_{i % 4:02d}",
                "outcome": "failure" if i % 3 else "success",
                "document": f"{zh} (session {i // 50}, attempt {i % 7}). {en}",
                "title": f"{robot} event {i}",
                "embedding": [rng.random() for _ in range(8)],
            }
        )
    return rows


# --------------------------------------------------------------------------
# measurement helpers
# --------------------------------------------------------------------------


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = max(0, min(len(values) - 1, math.ceil(p / 100 * len(values)) - 1))
    return round(values[k], 4)


def lat_stats(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "p50_ms": pct(values, 50),
        "p95_ms": pct(values, 95),
        "p99_ms": pct(values, 99),
        "mean_ms": round(statistics.fmean(values), 4) if values else None,
    }


def _proc_stats(pid: int) -> dict[str, Any]:
    try:
        status = Path(f"/proc/{pid}/status").read_text()
        rss_kb = next(
            int(line.split()[1]) for line in status.splitlines() if line.startswith("VmRSS")
        )
        threads = next(
            int(line.split()[1]) for line in status.splitlines() if line.startswith("Threads")
        )
        fds = len(list(Path(f"/proc/{pid}/fd").iterdir()))
        return {"rss_mb": round(rss_kb / 1024, 1), "threads": threads, "fds": fds}
    except Exception:  # noqa: BLE001
        return {}


def _cpu_pct(pid: int, sample_s: float = 2.0) -> float | None:
    try:

        def _jiffies() -> int:
            parts = Path(f"/proc/{pid}/stat").read_text().split()
            return int(parts[13]) + int(parts[14])

        hz = os.sysconf("SC_CLK_TCK")
        t0 = _jiffies()
        time.sleep(sample_s)
        t1 = _jiffies()
        return round((t1 - t0) / hz / sample_s * 100, 2)
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------
# the benchmark
# --------------------------------------------------------------------------


def visibility_ms(
    rid: str,
    fetch: Callable[[], list[dict]],
    timeout: float,
    poll: float,
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> float | None:
    start = clock()
    while clock() - start < timeout:
        found = any(row.get("id") == rid for row in fetch())
        elapsed = clock() - start
        if elapsed >= timeout:
            return None
        if found:
            return elapsed * 1000
        time.sleep(min(poll, timeout - elapsed))
    return None


def vector_recall(collection: Any, reps: int) -> dict[str, Any]:
    """Compare ANN to exact cosine on the same snapshot before inserting probes."""
    import numpy as np

    if collection.distance != "cosine":
        raise ValueError(f"Expected a cosine collection, got {collection.distance!r}")
    ids = []
    vectors = []
    while True:
        page = collection.get(include=["embeddings"], offset=len(ids), limit=512)
        if not page["ids"]:
            break
        ids.extend(page["ids"])
        vectors.extend(page["embeddings"])
        if len(page["ids"]) < 512:
            break
    if (
        not ids
        or len(set(ids)) != len(ids)
        or len(ids) != len(vectors)
        or len(ids) != collection.count()
    ):
        raise ValueError("Incomplete or duplicate vectors in recall snapshot")
    matrix = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(matrix, axis=1)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Invalid cosine vector")
    matrix /= norms[:, None]
    k = min(5, len(ids))
    samples = random.Random(7).sample(
        sorted(range(len(ids)), key=ids.__getitem__), min(reps, len(ids))
    )
    positions = {key: idx for idx, key in enumerate(ids)}
    scores = []
    for idx in samples:
        similarities = matrix @ matrix[idx]
        cutoff = np.partition(similarities, -k)[-k]
        hits = collection.query(
            query_embeddings=[list(vectors[idx])], n_results=k, include=["distances"]
        )
        returned = set(hits["ids"][0][:k])
        # Credit interchangeable neighbors at a tied boundary only after
        # accounting for every strictly closer neighbor.
        close = int(np.sum(similarities > cutoff))
        actual = [similarities[positions[key]] for key in returned if key in positions]
        scores.append(
            (sum(v > cutoff for v in actual) + min(k - close, sum(v == cutoff for v in actual))) / k
        )
    return {
        "recall_at_5": float(statistics.fmean(scores)),
        "queries": len(scores),
        "vectors": len(ids),
        "k": k,
    }


def valid_hits(kind: str, rows: list[dict], corpus: dict[str, dict]) -> bool:
    """Check identity and hard filters without billing validation to query latency."""
    if not rows or len(rows) > (10 if kind == "metadata_filter" else 5):
        return False
    filters = {"metadata_filter": {"robot_id": "rh56_01"}, "hybrid_rrf": {"outcome": "failure"}}
    seen = set()
    for row in rows:
        key = row.get("id")
        if key in seen or key not in corpus:
            return False
        seen.add(key)
        for field, expected in filters.get(kind, {}).items():
            if row.get(field) != expected or corpus[key].get(field) != expected:
                return False
    return True


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    provenance = args.runtime
    Path(args.workdir).mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "engine": args.engine_label,
        "target": args.seekdb_path or ("server" if args.seekdb_url else "control_sqlite"),
        "corpus_size": args.corpus,
        "started_at": time.time(),
    }

    if provenance:
        report["runtime"] = provenance
    corpus = make_corpus(args.corpus)

    # -- connect (startup timed) ---------------------------------------------
    t0 = time.perf_counter()
    if args.control_sqlite:
        import sqlite3

        con = sqlite3.connect(str(Path(args.workdir) / "control.sqlite"))
        con.execute("CREATE TABLE IF NOT EXISTS bench (id TEXT PRIMARY KEY, doc TEXT, meta TEXT)")
        store = None
        report["note"] = "CONTROL sqlite — NOT SeekDB numbers"
    elif args.seekdb_path:
        from rosclaw.storage.seekdb_native import SeekDBEmbeddedRetrievalStore

        store = SeekDBEmbeddedRetrievalStore(path=args.seekdb_path, database="bench")
        store.connect()
    else:
        # Server mode: the retrieval store speaks the MySQL protocol via
        # pyseekdb and gives us the real BM25/vector/hybrid legs — the SQL
        # store alone would measure only structured writes.
        from urllib.parse import urlparse

        from rosclaw.storage.seekdb_native import SeekDBServerRetrievalStore

        parsed = urlparse(args.seekdb_url)
        store = SeekDBServerRetrievalStore(
            provision=True,
            host=parsed.hostname or "127.0.0.1",
            port=parsed.port or 2881,
            user=parsed.username or "",
            password=parsed.password or "",
            database=(parsed.path or "/bench").lstrip("/"),
        )
        try:
            store.connect()
        except Exception as exc:  # noqa: BLE001
            print(f"BLOCKED_EXTERNAL: server unreachable: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
    report["startup_s"] = round(time.perf_counter() - t0, 3)

    pid = os.getpid() if args.seekdb_path or args.control_sqlite else args.server_pid
    if pid:
        idle = _proc_stats(pid)
        idle["cpu_pct"] = _cpu_pct(pid, sample_s=min(2.0, args.sample_s))
        report["idle"] = idle

    # -- writes ---------------------------------------------------------------
    write: dict[str, Any] = {}
    if store is not None:
        single_lat = []
        for row in corpus[: args.single_writes]:
            t = time.perf_counter()
            store.insert("memory_items", row)
            single_lat.append((time.perf_counter() - t) * 1000)
        write["single_upsert"] = lat_stats(single_lat)
        write["single_upsert"]["throughput_rows_s"] = round(
            len(single_lat) / (sum(single_lat) / 1000), 1
        )

        for size in (32, 256, 1024):
            batches = [
                corpus[i : i + size]
                for i in range(0, len(corpus) if size == 1024 else min(len(corpus), size * 4), size)
            ]
            lat = []
            for batch in batches:
                t = time.perf_counter()
                insert_many = getattr(store, "insert_many", None)
                if callable(insert_many):
                    insert_many("memory_items", batch)
                else:
                    for row in batch:
                        store.insert("memory_items", row)
                lat.append((time.perf_counter() - t) * 1000)
            write[f"batch_{size}"] = lat_stats(lat)
            write[f"batch_{size}"]["throughput_rows_s"] = round(
                sum(len(b) for b in batches) / (sum(lat) / 1000), 1
            )
    else:
        # control sqlite: plain executemany
        rows = [(r["id"], r["document"], json.dumps({"robot_id": r["robot_id"]})) for r in corpus]
        t = time.perf_counter()
        con.executemany("INSERT OR REPLACE INTO bench VALUES (?,?,?)", rows)
        con.commit()
        write["batch_all"] = {"throughput_rows_s": round(len(rows) / (time.perf_counter() - t), 1)}
    report["write"] = write

    # -- queries ---------------------------------------------------------------
    if store is not None:
        refresh = getattr(store, "refresh_index", None)
        if callable(refresh):
            refresh("memory_items")  # strict: visibility must be provable
        time.sleep(args.settle_s)

        queries: dict[str, Any] = {}
        originals = {row["id"]: row for row in corpus}

        def timed(kind: str, fn, n: int = args.query_reps) -> None:
            lat = []
            valid = 0
            for _ in range(n):
                t = time.perf_counter()
                rows = fn()
                lat.append((time.perf_counter() - t) * 1000)
                valid += valid_hits(kind, rows, originals)
            queries[kind] = {**lat_stats(lat), "valid": valid}

        timed(
            "metadata_filter",
            lambda: store.query("memory_items", {"robot_id": "rh56_01"}, limit=10),
        )
        timed(
            "bm25",
            lambda: store.fulltext_search(
                "memory_items", "接触力超过安全阈值", filters=None, limit=5
            ),
        )
        timed(
            "vector",
            lambda: store.similar("memory_items", "lidar packet loss", limit=5),
        )
        hybrid_fn = getattr(store, "hybrid_search", None)
        if callable(hybrid_fn):
            timed(
                "hybrid_rrf",
                lambda: hybrid_fn(
                    "memory_items",
                    "抓取 接触力 超限",
                    filters={"outcome": "failure"},
                    limit=5,
                ),
            )
        report["query"] = queries

        if args.recall_probe:
            report["recall"] = vector_recall(store._collection("memory_items"), args.query_reps)
            if report["recall"]["vectors"] < len(corpus):
                raise ValueError("Recall snapshot is smaller than the requested corpus")

        # Separate writes give each retrieval path its own post-ack clock.
        w2r = {}
        for kind, search in (
            ("metadata", None),
            ("bm25", store.fulltext_search),
            ("vector", store.similar),
            ("hybrid", store.hybrid_search),
        ):
            lat = []
            missed = []
            for _ in range(args.w2r_reps):
                rid = f"w2r{uuid.uuid4().hex}"
                store.insert("memory_items", {"id": rid, "document": rid})
                if search is None:
                    fetch = partial(store.query, "memory_items", {"id": rid}, limit=1)
                else:
                    fetch = partial(search, "memory_items", rid, limit=5)
                elapsed = visibility_ms(rid, fetch, args.w2r_timeout_s, args.w2r_poll_s)
                if elapsed is None:
                    missed.append(rid)
                else:
                    lat.append(elapsed)
            w2r[kind] = {
                **lat_stats(lat),
                "attempts": args.w2r_reps,
                "missed_ids": missed,
                "timeout_s": args.w2r_timeout_s,
                "visible_fraction": len(lat) / args.w2r_reps,
            }
        report["w2r"] = w2r

        # -- restart persistence -------------------------------------------------
        if args.seekdb_path and args.restart_check:
            probe_id = f"restart_probe_{uuid.uuid4().hex}"
            store.insert("memory_items", {"id": probe_id, "title": "restart probe"})
            store.disconnect()
            store2 = type(store)(path=args.seekdb_path, database="bench")
            store2.connect()
            rows = store2.query("memory_items", {"id": probe_id})
            report["restart_persistence"] = {"ok": [row.get("id") for row in rows] == [probe_id]}
            store2.disconnect()
        else:
            store.disconnect()

    out = Path(args.workdir) / f"bench_{args.engine_label}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nwrote {out}")
    return report


def measurements_complete(report: dict[str, Any], args: argparse.Namespace) -> bool:
    for kind in ("metadata", "bm25", "vector", "hybrid"):
        leg = report.get("w2r", {}).get(kind, {})
        if not (
            leg.get("n") == leg.get("attempts") == args.w2r_reps
            and leg.get("missed_ids") == []
            and leg.get("visible_fraction") == 1.0
        ):
            return False
    for kind in ("metadata_filter", "bm25", "vector", "hybrid_rrf"):
        result = report.get("query", {}).get(kind, {})
        if result.get("n") != args.query_reps or result.get("valid") != args.query_reps:
            return False
    recall = report.get("recall", {})
    score = recall.get("recall_at_5")
    return (
        type(score) in (int, float)
        and 0 < score <= 1
        and recall.get("queries") == min(args.query_reps, args.corpus)
        and recall.get("vectors") == args.corpus
        and recall.get("k") == min(5, args.corpus)
        and (not args.seekdb_path or report.get("restart_persistence", {}).get("ok") is True)
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--seekdb-path", help="embedded engine dir (pylibseekdb)")
    src.add_argument("--seekdb-url", help="mysql://root@host:2881/db (server)")
    src.add_argument("--control-sqlite", action="store_true", help="labelled control only")
    p.add_argument(
        "--require-wheel-commit",
        help="Require this full packaged Git SHA and verify loaded files against wheel RECORD",
    )
    p.add_argument("--workdir", default="/tmp/seekdb_bench")
    p.add_argument(
        "--engine-label", required=True, help="e.g. engine_1_3_embedded / engine_1_4_server"
    )
    p.add_argument("--corpus", type=int, default=2000, help="rows (full ROSClaw workload: 35000)")
    p.add_argument("--single-writes", type=int, default=200)
    p.add_argument("--query-reps", type=int, default=50)
    p.add_argument("--w2r-reps", type=int, default=20)
    p.add_argument("--w2r-poll-s", type=float, default=0.01)
    p.add_argument("--w2r-timeout-s", type=float, default=5.0)
    p.add_argument("--settle-s", type=float, default=1.0)
    p.add_argument("--sample-s", type=float, default=2.0)
    p.add_argument("--server-pid", type=int, default=None, help="server engine pid for /proc stats")
    p.add_argument("--recall-probe", action="store_true", default=True)
    p.add_argument("--restart-check", action="store_true", default=True)
    args = p.parse_args()
    if min(args.w2r_reps, args.corpus, args.single_writes, args.query_reps) < 1:
        p.error("corpus and repetition counts must be positive")
    if not all(
        math.isfinite(value) and value > 0 for value in (args.w2r_timeout_s, args.w2r_poll_s)
    ):
        p.error("W2R timeout and polling interval must be finite and positive")
    if not args.control_sqlite and args.corpus < 2:
        p.error("at least two rows are needed for the RH56 and failure filters")
    if not (
        math.isfinite(args.sample_s)
        and args.sample_s > 0
        and math.isfinite(args.settle_s)
        and args.settle_s >= 0
    ):
        p.error("invalid sampling or settle interval")
    if args.require_wheel_commit is not None and (
        args.control_sqlite or not re.fullmatch("[0-9a-f]{40}", args.require_wheel_commit)
    ):
        p.error("require a full lowercase wheel commit for a SeekDB run")
    try:
        args.runtime = (
            None if args.control_sqlite else runtime_provenance(args.require_wheel_commit)
        )
    except (ImportError, ValueError, OSError) as exc:
        p.error(f"wheel provenance: {exc}")
    report = run_benchmark(args)
    return 0 if args.control_sqlite or measurements_complete(report, args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
