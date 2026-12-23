"""Offline TUM RGB-D trajectory retrieval protocol. See tum_spatial.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
import time
from decimal import Decimal
from pathlib import Path
from statistics import mean

from rosclaw.contracts.common import fact_digest
from rosclaw.contracts.physical_memory import PhysicalMemoryQuery
from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade
from rosclaw.practice.storage.layout import PracticeLayout
from rosclaw.practice.writers.mcap_writer import McapWriter
from rosclaw.storage.recording_index import build_chunk_index

SOURCES = {
    "freiburg1_xyz": "aac0319a6ef4e1cdf61e779d2152b95aa7e9f7b1749d6d18717b43ddabffede2",
    "freiburg2_desk": "0d8e0119a4e9592b886c5ca954472c3270c01814dd2059fbe196d5c24c8f3d17",
    "freiburg3_walking_xyz": "4117699f2b027a6e305f84d3b17f1928aa5361db300d5df10639824540d92b6d",
}
SCOPE = "tum-spatial-v1"


def load(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected TUM input: {path}")
    rows = []
    for line in raw.decode().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        stamp, *pose = line.split()
        ns = Decimal(stamp) * 10**9
        if len(pose) != 7 or int(ns) != ns or not all(math.isfinite(float(x)) for x in pose):
            raise ValueError("Invalid trajectory sample")
        rows.append((int(ns), list(map(float, pose))))
    return rows


def record(root, name, rows):
    identity = {"scope_id": SCOPE, "practice_id": name, "episode_id": name}
    window = {
        "clock_id": "tum",
        "clock_epoch": 0,
        "frame_id": "map",
        "stream_id": "pose",
        "map_revision": name,
        "calibration_revision": name,
        "tf_revision": name,
    }
    path = PracticeLayout(root).mcap_path(name)
    with McapWriter(path, chunk_size_bytes=256 * 1024) as writer:
        for i, (ns, pose) in enumerate(rows):
            if not writer.write(
                dict(
                    **window,
                    robot_id=name,
                    body_id=name,
                    practice_id=name,
                    event_id=f"p{i:06d}",
                    timestamp_ns=ns,
                    source_timestamp_ns=ns,
                    source="tum",
                    event_type="dds.odometry",
                    payload={
                        "frame_id": "map",
                        "child_frame_id": "camera",
                        "position_xyz": pose[:3],
                        "orientation_xyzw": pose[3:],
                    },
                )
            ):
                raise ValueError("MCAP write failed")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open("rb") as stream:
        chunks = build_chunk_index(stream, digest, expected_event_count=len(rows))
    asset = {
        "sha256": digest,
        "media_type": "application/mcap",
        "size_bytes": path.stat().st_size,
        "path": path.relative_to(root).as_posix(),
        "chunks_v1": chunks,
    }
    fact = dict(
        **identity,
        id=fact_digest(identity),
        session_id=name,
        robot_id=name,
        manifest_sha256=fact_digest({"input": SOURCES[name], "asset": digest}),
        outcome="UNKNOWN",
        event_count=len(rows),
        body_id=name,
        evidence_domain="UNKNOWN",
        recorded_at="2026-01-01T00:00:00Z",
        asset=asset,
    )
    fact["content_hash"] = fact_digest(fact)
    return fact, window


def cases(rows):
    # Query points are excluded from the MCAP. Use only the previous two seconds.
    held = {len(rows) * i // 22 for i in range(2, 22)}
    corpus = [r for i, r in enumerate(rows) if i not in held]
    for i in sorted(held):
        t, pose = rows[i]
        yield corpus, (t - 2_000_000_000, t - 1), pose[:3]
    for i in range(1, len(corpus)):
        if corpus[i][0] == corpus[i - 1][0]:
            yield corpus, (corpus[i][0],) * 2, corpus[i][1][:3]


def oracle(corpus, interval, center):
    # Independent brute force on the original text, without the ROSClaw ranker.
    candidates = []
    for i, (ns, pose) in enumerate(corpus):
        if interval[0] <= ns <= interval[1]:
            squared = sum((a - b) ** 2 for a, b in zip(pose[:3], center, strict=True))
            if squared <= 100:
                candidates.append((squared, -ns, f"p{i:06d}", pose[:3]))
    return sorted(candidates)


def score(report, fact, expected, denial=None):
    if (
        report.get("authorization_granted") is not False
        or report.get("usable_for_real_execution", False) is not False
    ):
        return False, None if denial else 0.0
    hits = report.get("hits")
    if denial:
        return (
            hits == []
            and report["status"] == "ABSTAIN"
            and report["expert_status"]["spatial"] == denial
        ), None
    if not expected or report["status"] != "FOUND" or len(hits) != 1:
        return False, 0.0
    hit = hits[0]
    window = hit["value"]["window"]
    matches = window["matches"]
    ids = [m["event_id"] for m in matches]
    top = expected[:5]
    recall = len(set(ids[:5]) & {p[2] for p in top}) / len(top)
    ok = (
        hit["historical"] is True
        and hit["usable_for_real_execution"] is False
        and hit["evidence"]["scope_id"] == SCOPE
        and hit["evidence"]["domain"] == "UNKNOWN"
        and hit["value"]["body_id"] == fact["body_id"]
        and hit["evidence"]["digest_sha256"] == fact["content_hash"]
        and hit["evidence"]["evidence_id"] == fact["id"]
        and window["match_count"] == len(expected)
        and window["matches_truncated"] is (len(expected) > 5)
        and ids == [p[2] for p in top]
        and all(
            m["recording_sha256"] == fact["asset"]["sha256"]
            and m["log_time_ns_decimal"] == str(-stamp)
            and m["log_time_ns"] == m["source_timestamp_ns"] == -stamp
            and m["position_xyz_m"] == xyz
            and math.isclose(m["distance_m"], math.sqrt(d2), abs_tol=1e-12, rel_tol=0)
            for m, (d2, stamp, _, xyz) in zip(matches, top, strict=True)
        )
    )
    return ok, recall


def run(inputs, root, publish):
    results = []
    for name, digest in SOURCES.items():
        rows = load(inputs / f"{name}.txt", digest)
        for index, (corpus, interval, center) in enumerate(cases(rows)):
            if index == 0:
                fact, window = record(root, name, corpus)
                query = publish(fact)
            expected = oracle(corpus, interval, center)
            controls = ["positive"]
            if index == 0:
                controls += [
                    "body_id",
                    "map_revision",
                    "calibration_revision",
                    "clock_epoch",
                    "tf_revision",
                    "frame_id",
                ]
            for control in controls:
                selector = dict(**window, start_ns=interval[0], end_ns=interval[1])
                denial = None
                if control == "body_id":
                    denial = "FACT_SCOPE_MISMATCH"
                elif control != "positive":
                    selector[control] = 1 if control == "clock_epoch" else "wrong"
                    denial = "RECORDED_OBSERVATION_MATCH_MISSING"
                request = PhysicalMemoryQuery(
                    body_id="other" if control == "body_id" else name,
                    allowed_domains=["UNKNOWN"],
                    recording_id=fact["id"],
                    top_k=5,
                    recording_window=selector,
                    recording_search={
                        "modality": "spatial",
                        "near_xyz_m": center,
                        "radius_m": 10.0,
                    },
                )
                start = time.perf_counter()
                report = None
                try:
                    report = query(request)
                    elapsed = (time.perf_counter() - start) * 1000
                    ok, recall = score(report, fact, expected, denial)
                except Exception as exc:  # Keep failed queries in the denominator.
                    elapsed = (time.perf_counter() - start) * 1000
                    ok, recall = False, None if denial else 0.0
                    report = {"error": type(exc).__name__}
                results.append(
                    {
                        "sequence": name,
                        "case": index,
                        "control": control,
                        "passed": ok,
                        "recall": recall,
                        "ms": elapsed,
                        "query": request.model_dump(),
                        "expected": expected[:5],
                        "count": len(expected),
                        "response": report,
                    }
                )
    return results


def summarize(results):
    positive = [r for r in results if r["control"] == "positive"]
    elapsed = sorted(r["ms"] for r in results)
    return {
        "protocol": SCOPE,
        "inputs": SOURCES,
        "cases": len(results),
        "passed": sum(r["passed"] for r in results),
        "positive": len(positive),
        "recall_at_5": mean(r["recall"] for r in positive),
        "p95_ms": elapsed[math.ceil(len(results) * 0.95) - 1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seekdb",
        action="store_true",
        help="Use a dedicated empty benchmark database with a writer and reader",
    )
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.seekdb:
        import os

        from rosclaw.memory.seekdb_client import SeekDBAddress

        writer_url = os.environ["TUM_BENCH_WRITER_URL"]
        reader_url = os.environ["ROSCLAW_MEMORY_SEEKDB_URL"]
        for url in (writer_url, reader_url):
            if SeekDBAddress.parse(url).database != "tum_spatial_bench":
                parser.error("Use the dedicated tum_spatial_bench database")
    facade = build_retrieval_facade()
    with tempfile.TemporaryDirectory() as tmp:

        def publish(fact):
            if args.seekdb:
                import asyncio

                from rosclaw.mcp.tools import _query_physical_memory
                from rosclaw.memory.seekdb_client import SeekDBSQLStore

                os.environ.update(ROSCLAW_MEMORY_SCOPE=SCOPE, ROSCLAW_PRACTICE_DATA_ROOT=tmp)
                writer = SeekDBSQLStore(writer_url)
                try:
                    writer.write_practice_recording_fact(fact)
                finally:
                    writer.disconnect()
                return lambda q: asyncio.run(
                    _query_physical_memory(q.model_dump(exclude_none=True))
                )

            class Catalog:
                def read_practice_recording_fact(self, *, scope_id, fact_id):
                    if scope_id == fact["scope_id"] and fact_id == fact["id"]:
                        return fact
                    return None

            return lambda q: facade.retrieve_physical(
                q, trusted_scope_id=SCOPE, store=Catalog(), recordings_root=Path(tmp)
            )

        results = run(args.inputs, Path(tmp), publish)
    summary = summarize(results)
    summary["backend"] = "seekdb-mcp" if args.seekdb else "offline"
    with args.output.open("x") as f:
        json.dump({"summary": summary, "results": results}, f, allow_nan=False)
    print(json.dumps(summary))
    return int(summary["passed"] != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
