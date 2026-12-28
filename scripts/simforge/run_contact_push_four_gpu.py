#!/usr/bin/env python3
"""Launch four isolated ContactPush MJWarp shards and verify completeness."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from rosclaw.simforge.contact_push_stress import (
    STRESS_GPUS,
    SUMMARY_SCHEMA,
    build_stress_summary,
    sign_contact_push_stress,
    stress_candidate,
)
from rosclaw.utils.files import read_json_object


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--worlds-per-gpu", type=int, default=250)
    parser.add_argument("--group-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--timeout-sec", type=float, default=7200.0)
    parser.add_argument("--signing-key", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    checkout = Path(__file__).resolve().parents[2]
    output = args.output_dir.expanduser().resolve()
    candidate = args.candidate.expanduser().absolute()
    signing_key = args.signing_key.expanduser().absolute()
    if output.is_relative_to(checkout):
        parser.error("--output-dir must stay outside the source checkout")
    if signing_key.resolve().is_relative_to(checkout):
        parser.error("--signing-key must stay outside the source checkout")
    if not candidate.is_file():
        parser.error("--candidate must identify an existing artifact")
    gpus = [value.strip() for value in args.gpus.split(",")]
    if tuple(gpus) != STRESS_GPUS:
        parser.error("--gpus must be 0,1,2,3 in qualification order")
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be in [0, 2**63)")
    if not 1 <= args.worlds_per_gpu <= 4096:
        parser.error("--worlds-per-gpu must be in [1, 4096]")
    if not 1 <= args.group_size <= 256:
        parser.error("--group-size must be in [1, 256]")
    if not math.isfinite(args.timeout_sec) or not 0 < args.timeout_sec <= 86_400:
        parser.error("--timeout-sec must be in (0, 86400]")
    python = checkout / ".venv-mjwarp" / "bin" / "python"
    worker = Path(__file__).with_name("contact_push_mjwarp_worker.py")
    if not python.is_file() or not worker.is_file():
        parser.error("MJWarp Python environment or worker is missing")
    proposal = stress_candidate(read_json_object(candidate))
    output.mkdir(parents=True, exist_ok=False)
    processes = []
    started = time.perf_counter()
    try:
        for shard_index, gpu in enumerate(gpus):
            shard_path = output / f"gpu_{gpu}.json"
            log = (output / f"gpu_{gpu}.log").open("w", encoding="utf-8")
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = gpu
            environment["ROSCLAW_PHYSICAL_GPU"] = gpu
            environment["PYTHONPATH"] = str(checkout / "src")
            process = subprocess.Popen(
                [
                    str(python),
                    str(worker),
                    "--candidate",
                    str(candidate),
                    "--worlds",
                    str(args.worlds_per_gpu),
                    "--group-size",
                    str(args.group_size),
                    "--seed",
                    str(args.seed + shard_index),
                    "--world-offset",
                    str(shard_index * args.worlds_per_gpu),
                    "--output",
                    str(shard_path),
                ],
                cwd=checkout,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            processes.append((gpu, shard_path, log, process))
    except Exception:
        _terminate(processes)
        raise
    deadline = started + args.timeout_sec
    timed_out: set[str] = set()
    for gpu, _path, _log, process in processes:
        try:
            process.wait(timeout=max(0.0, deadline - time.perf_counter()))
        except subprocess.TimeoutExpired:
            timed_out.add(gpu)
            _terminate(processes)
            break
    shards = []
    failures = []
    for gpu, path, log, process in processes:
        try:
            returncode = process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            returncode = process.wait()
            timed_out.add(gpu)
        log.close()
        if returncode != 0 or gpu in timed_out or not path.is_file():
            failures.append(
                {
                    "gpu": gpu,
                    "returncode": returncode,
                    "timed_out": gpu in timed_out,
                    "log": str(path.with_suffix(".log")),
                }
            )
            continue
        try:
            shards.append(read_json_object(path))
        except (OSError, ValueError, RecursionError) as exc:
            failures.append({"gpu": gpu, "error": type(exc).__name__})
    try:
        if failures:
            raise ValueError("one or more ContactPush shards failed")
        summary = build_stress_summary(
            candidate=proposal,
            shards=shards,
            seed=args.seed,
            group_size=args.group_size,
            worlds_per_gpu=args.worlds_per_gpu,
        )
        summary["wall_time_sec"] = time.perf_counter() - started
        summary["aggregate_world_steps_per_sec"] = summary["world_steps"] / summary["wall_time_sec"]
        summary["attestation"] = sign_contact_push_stress(summary, private_key_path=signing_key)
    except (OSError, ValueError) as exc:
        summary = {
            "schema_version": SUMMARY_SCHEMA,
            "candidate_hash": proposal.candidate_hash,
            "requested_gpus": gpus,
            "failures": failures or [{"error": str(exc)}],
            "complete": False,
        }
    _atomic_json(output / "summary.json", summary)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in {"candidate", "shards"}}, sort_keys=True
        )
    )
    return 0 if summary["complete"] else 2


def _terminate(processes: list[tuple[str, Path, Any, subprocess.Popen[Any]]]) -> None:
    for _gpu, _path, _log, process in processes:
        if process.poll() is None:
            process.terminate()
    for _gpu, _path, _log, process in processes:
        if process.poll() is None:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
