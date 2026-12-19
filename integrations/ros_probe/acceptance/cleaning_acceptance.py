"""Supplemental acceptance of a completed live MCP/daemon cleaning journey."""

import argparse
import gzip
import hashlib
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

from observations import latest_completed_observation
from simulation_memory import verified_experience

from rosclaw.connectors.ros.verification.mission import verify_mission


def main(root, fixture, output):
    receipts = {
        name: json.loads((root / f"{name}.receipt.json").read_text())
        for name in ("golden-localize", "golden-coverage", "golden-remember")
    }
    by_action = {row["receipt"]["action_id"]: row for row in receipts.values()}
    if len(by_action) != 3:
        raise RuntimeError("distinct canonical action IDs required")
    if any(
        r["receipt"]["final_state"] != "COMPLETED"
        or r["receipt"]["evidence_domain"] != "SIMULATION"
        or r["receipt"]["usable_for_real_execution"]
        for r in receipts.values()
    ):
        raise RuntimeError("three completed SIM canonical receipts required")
    artifact_path = next(
        p
        for p in (root / "actions").glob("rosevidence_*.json")
        if not p.name.endswith(".verification.json")
    )
    evidence = json.loads(artifact_path.read_text())
    original = json.loads(artifact_path.with_suffix(".verification.json").read_text())

    class SavedCanonicalReceipts:
        def get_execution_receipt(self, action_id):
            return by_action[action_id]

    replay = verify_mission(evidence, daemon=SavedCanonicalReceipts())
    if replay != original or not replay["success"]:
        raise RuntimeError("independent coverage replay or exact receipt binding failed")
    canonical = receipts["golden-coverage"]["receipt"]
    expected_duration = (
        datetime.fromisoformat(canonical["finished_at"])
        - datetime.fromisoformat(canonical["started_at"])
    ).total_seconds()
    config = json.loads((root / "execution_config.json").read_text())
    if (
        config.get("record_verified_mission") is not True
        or config.get("mission_id") != evidence["mission_id"]
        or config.get("body_id") != evidence["body_id"]
    ):
        raise RuntimeError("coverage mission or Body differs from the configured SIM run")
    row, queries = verified_experience(original, expected_duration)
    episode = root / "practice/sessions/gazebo-room-cleaning/episode.json"
    if json.loads(episode.read_text())["outcome"] != "SUCCESS":
        raise RuntimeError("Practice was not closed successfully")
    samples = []
    until = time.monotonic() + 3
    while time.monotonic() < until:
        sample = latest_completed_observation(fixture / "witness.jsonl")
        age = (datetime.now(UTC) - datetime.fromisoformat(sample["captured_at"])).total_seconds()
        if (
            not 0 <= age < 0.3
            or not sample["observation_complete"]
            or sample["cleaning_enabled"]
            or sample["lease_remaining_sec"] > 0
            or sample["collision_count"]
        ):
            raise RuntimeError("fresh independent cleanup/standstill observation failed")
        samples.append(sample)
        time.sleep(0.1)
    displacement = max(
        math.hypot(s["x"] - samples[0]["x"], s["y"] - samples[0]["y"]) for s in samples
    )
    rotation = max(
        abs(
            math.atan2(
                math.sin(s["yaw"] - samples[0]["yaw"]), math.cos(s["yaw"] - samples[0]["yaw"])
            )
        )
        for s in samples
    )
    if displacement > 0.01 or rotation > 0.03:
        raise RuntimeError("post-cleaning independent standstill failed")
    output.mkdir(exist_ok=False, parents=True)
    files = []

    def archive(source, name, compressed=False):
        raw = source.read_bytes() if isinstance(source, Path) else source
        target = output / name
        target.write_bytes(gzip.compress(raw, mtime=0) if compressed else raw)
        files.append(
            {
                "path": name,
                "source_sha256": hashlib.sha256(raw).hexdigest(),
                "archive_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "gzip": compressed,
            }
        )

    for name in receipts:
        archive(root / f"{name}.receipt.json", f"{name}.receipt.json")
    archive(artifact_path, artifact_path.name + ".gz", True)
    archive(
        artifact_path.with_suffix(".verification.json"),
        artifact_path.with_suffix(".verification.json").name,
    )
    archive(episode, "practice-episode.json")
    # Retain only the exact accepted record. The rest of the database is private.
    archive(
        (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode(),
        "verified-experience.json",
    )
    archive(root / "practice/sessions/gazebo-room-cleaning/manifest.yaml", "practice-manifest.yaml")
    for name in (
        "body.json",
        "execution_config.json",
        "measured_map.json",
        "robot.urdf",
        "daemon.log",
    ):
        archive(root / name, name + ".gz", True)
    for name in ("snapshot.json", "task_graph.json", "solution.json"):
        archive(root / name, name + ".gz", True)
    result = {
        "status": "PASS",
        "source_commit": json.loads((root / "source-freeze.json").read_text())["git_sha"],
        "evidence_domain": "SIMULATION",
        "autonomous_llm": False,
        "memory_store": "SeekDB",
        "hardware_verified": False,
        "causal_memory_benefit_verified": False,
        "mission_id": evidence["mission_id"],
        "coverage_ratio": replay["coverage"]["coverage_ratio"],
        "collision_count": replay["safety"]["collision_count"],
        "trace_gaps": replay["coverage"]["trace_gaps"],
        "complete_independent_observations": replay["safety"]["observation_complete"],
        "duration_sec": expected_duration,
        "memory_instruction": row["instruction"],
        "memory_duration_sec": row["duration_sec"],
        "retrieval_after_reopen": queries,
        "practice_outcome": "SUCCESS",
        "canonical_receipts": "3 COMPLETED / SIMULATION",
        "post_cleanup_displacement_m": displacement,
        "post_cleanup_yaw_change_rad": rotation,
        "post_cleanup_observations": samples,
        "files": files,
        "verification_replay_uses_saved_canonical_receipts": True,
    }
    (output / "acceptance.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("files", "post_cleanup_observations")},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "fixture", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    main(args.root, args.fixture, args.output)
