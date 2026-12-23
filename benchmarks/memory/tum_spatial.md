# Spatial memory retrieval on TUM RGB-D trajectories

This ROSClaw regression uses camera positions from the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) by Sturm et al. It evaluates retrieval given known coordinates. It does not estimate poses, process RGB or depth, measure navigation accuracy or produce an official SLAM leaderboard score. Only input checksums and code are included. Consult the provider's terms before downloading or redistributing data.

## Reproduce

From a checkout with ROSClaw and its recording extra installed, download the three ground-truth text files into a local data directory. Each file is checked against a pinned SHA-256 before ingestion. Use an unused output filename. The JSON contains coordinates and detailed query results.

```bash
set -eu
inputs=$(mktemp -d)
for name in freiburg1_xyz freiburg2_desk freiburg3_walking_xyz; do
  curl --fail --location --silent --show-error \
    "https://cvg.cit.tum.de/rgbd/dataset/${name%%_*}/rgbd_dataset_${name}-groundtruth.txt" \
    --output "$inputs/$name.txt"
done
python -m benchmarks.memory.tum_spatial "$inputs" "$inputs/offline.json"
```

The default path uses an in-memory fact catalog with the real MCAP writer, chunk index, physical retrieval facade and evidence checks. For a separate integration run provision an isolated, empty SeekDB database named `tum_spatial_bench` with ROSClaw's schema. Set `TUM_BENCH_WRITER_URL` (SELECT and INSERT on practice_recording_facts) and `ROSCLAW_MEMORY_SEEKDB_URL` (SELECT only) for this database. Run:

```bash
python -m benchmarks.memory.tum_spatial "$inputs" "$inputs/sql.json" --seekdb
```

This invokes the MCP tool implementation in process. It writes three immutable benchmark facts, uses temporary MCAP files and leaves the SQL records in the disposable database. Discard the database with the test environment. No robot, model or separate MCP transport is involved.

## Protocol tum-spatial-v1

- Parse timestamps with decimal precision. Retain distinct events at equal timestamps. Per sequence, withhold the 20 zero-based rows at floor(N × i / 22) for i from 2 through 21. Never insert those rows into the recording.
- Convert the other samples to indexed MCAP odometry with UNKNOWN provenance. Map, clock, body and calibration labels are controlled metadata for testing isolation. They are not TUM-provided physical identities.
- Query the preceding two seconds, excluding the reference instant, within 10 metres. An independent scan over the original numeric rows ranks by squared Euclidean distance, latest timestamp and event ID.
- Add one exact-time check on the two equal timestamps in freiburg2_desk. This checks duplicate retention separately from the 60 held-out queries. For each sequence alter the body, map, calibration, clock epoch, transform revision and frame one at a time. Each of these 18 controls must abstain for the expected reason. A timeout fails the control.
- Require correct order, count, truncation, coordinates, distance, timestamps, recording digest, fact identity and historical-only flags. Recall@5 averages set overlap divided by min(5, available) across 61 positive queries. Also inspect individual case outcomes since recall alone misses order and evidence errors.
- The process exits nonzero on a failed check. The nearest-rank p95 covers all 79 calls, including negative cases, and excludes data preparation. SQL timings include local event loop and connection setup. Compare repeated runs under the same conditions before drawing performance conclusions.

Run the independent scorer controls with `python -m pytest tests/benchmarks/test_tum_spatial.py`.
