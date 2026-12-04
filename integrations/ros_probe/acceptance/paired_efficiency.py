"""Isolated seeded SIM pairs through the existing MCP/daemon journey."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from observations import latest_completed_observation
from profiles import PROFILES

from experiments import (
    COVERAGE_PRESETS,
    OPEN_BOUNDARY_PRESETS,
    TRACKING_REPAIR_STRATEGY,
    completed_open_boundary,
    open_boundary_registration,
    planning_parameters,
    validate_seed,
)

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parents[2]


def repair_request_counts(directory, *, repair_tracking=False):
    """Retain requested goals and waypoints separately; neither proves arrival."""
    from rosclaw.connectors.ros.diagnosis.coverage_audit import read_audit

    if type(repair_tracking) is not bool:
        raise ValueError("repair tracking count mode must be a boolean")
    goals, targets, identities = 0, 0, set()
    for path in sorted((directory / "actions").glob("coverage-audit-*.jsonl")):
        for row in read_audit(path):
            if row["kind"] != "goal_started" or row["payload"].get("stage") != "REPAIR":
                continue
            payload = row["payload"]
            identity = (row["run_id"], payload["nav_goal_id"])
            if identity in identities:
                raise ValueError("duplicate original repair goal identity")
            identities.add(identity)
            args = payload["goal"]
            if set(args) == {"pose"}:
                count = 1
            elif (
                set(args) == {"poses"}
                and type(args["poses"]) is list
                and 1 <= len(args["poses"]) <= 2
            ):
                count = len(args["poses"])
            elif (
                repair_tracking
                and set(args) == {"poses", "behavior_tree"}
                and type(args["poses"]) is list
                and len(args["poses"]) == 2
                and args["behavior_tree"] == "/evidence/repair-tracking-through-poses.xml"
            ):
                count = 2
            else:
                raise ValueError("closed one/two waypoint repair request required")
            goals += 1
            targets += count
    return {"repair_requested_goal_count": goals, "repair_requested_waypoint_count": targets}


def command(args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def isolated_network_id(name):
    inspection = command(
        [
            "docker",
            "network",
            "inspect",
            "--format",
            '{{.Driver}} {{.Internal}} {{index .Options "com.docker.network.bridge.enable_icc"}} '
            '{{index .Options "com.docker.network.bridge.enable_ip_masquerade"}} {{.Id}}',
            name,
        ]
    ).split()
    if (
        len(inspection) != 5
        or inspection[:4] != ["bridge", "false", "false", "false"]
        or len(inspection[4]) != 64
        or any(c not in "0123456789abcdef" for c in inspection[4])
    ):
        raise ValueError(
            "SIM network requires a bridge with peer forwarding and masquerading disabled"
        )
    return inspection[4]


def wait_ready(directory, container, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if command(["docker", "inspect", "--format", "{{.State.Running}}", container]) != "true":
            raise RuntimeError("owned SIM stack exited during startup")
        try:
            sample = latest_completed_observation(directory / "witness.jsonl")
            age = (
                datetime.now(UTC) - datetime.fromisoformat(sample["captured_at"])
            ).total_seconds()
            if (
                0 <= age < 0.5
                and sample["observation_complete"]
                and sample["collision_count"] == 0
                and not sample["cleaning_enabled"]
                and (directory / "measured_map.json").exists()
                and all(
                    "Managed nodes are active" in (directory / name).read_text()
                    for name in ["nav2.log", "coverage_lifecycle.log"]
                )
            ):
                return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(0.5)
    raise TimeoutError("complete fresh independent SIM startup observations missing")


def journey(directory, port, profile, timeout):
    env = {
        **os.environ,
        "PYTHONPATH": str(REPOSITORY / "src") + os.pathsep + os.getenv("PYTHONPATH", ""),
    }
    with (directory / "acceptance-run.log").open("x") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "run.py"),
                "--directory",
                str(directory),
                "--endpoint",
                f"ws://127.0.0.1:{port}",
                "--profile",
                profile,
                "--mission-timeout",
                str(timeout),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout + 120)
            if code:
                raise RuntimeError(f"MCP/daemon journey exited {code}; see acceptance-run.log")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    with (directory / "supplement.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "cleaning_acceptance.py"),
                "--root",
                str(directory),
                "--fixture",
                str(directory),
                "--output",
                str(directory / "accepted"),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
            timeout=60,
        )


def run_arm(pair, arm, args, ordinal, image_id, commit):
    directory = pair / arm
    directory.mkdir()
    (directory / "protocol.json").write_bytes((pair / "protocol.json").read_bytes())
    name = f"reh-n02-{args.profile}-{args.seed}-{arm}-{time.time_ns()}"
    port, domain = args.port_base + ordinal, args.domain_base + ordinal
    launched = False
    tracked_pair = getattr(args, "tracking_repair", False)
    tracked_candidate = tracked_pair and arm == "candidate"
    network_id = getattr(args, "network_id", None)
    row = {
        "profile": args.profile,
        "seed": args.seed,
        "arm": arm,
        "preset": "baseline" if arm == "baseline" else args.candidate,
        "source_commit": commit,
        "image_id": image_id,
        "directory": str(directory),
        "status": "RUNNING",
        "port": port,
        "ros_domain_id": domain,
    }
    if tracked_pair:
        row["repair_strategy"] = TRACKING_REPAIR_STRATEGY if tracked_candidate else "greedy"
    if network_id is not None:
        row["container_network_id"] = network_id
    (directory / "run-result.json").write_text(json.dumps(row, indent=2) + "\n")
    try:
        stack = (
            "source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash && "
            "python3 /workspace/integrations/ros_probe/acceptance/stack.py "
            f"--controller-watchdog --profile {args.profile} --coverage-preset {row['preset']} "
            f"--seed {args.seed}"
        )
        command(
            [
                "docker",
                "run",
                "-d",
                "--name",
                name,
                *(["--network", network_id] if network_id is not None else []),
                "--gpus",
                "all",
                "-e",
                "NVIDIA_DRIVER_CAPABILITIES=all",
                "-e",
                f"ROS_DOMAIN_ID={domain}",
                "-e",
                "ROS_LOCALHOST_ONLY=1",
                "-p",
                f"127.0.0.1:{port}:9090",
                "-v",
                f"{REPOSITORY}:/workspace:ro",
                "-v",
                f"{directory}:/evidence",
                image_id,
                "bash",
                "-c",
                stack,
            ]
        )
        launched = True
        row["container"] = name
        wait_ready(directory, name)
        journey(directory, port, args.profile, args.mission_timeout)
    except KeyboardInterrupt:
        row.update(status="INTERRUPTED", failure="Interrupted before paired arm completed")
        raise
    except Exception as exc:
        row.update(status="FAIL", failure=f"{type(exc).__name__}: {exc}")
    finally:
        if launched:
            # Owned fixture shutdown invokes its established zero/flush cleanup.
            # Preserve the container and all failed evidence; never remove it.
            try:
                command(["docker", "stop", "-t", "45", name], timeout=60)
            except Exception as exc:
                row.update(status="FAIL", shutdown_failure=str(exc))
            try:
                logs = command(["docker", "logs", name], stderr=subprocess.STDOUT, timeout=20)
                (directory / "container.log").write_text(logs + "\n")
            except Exception as exc:
                row["container_log_failure"] = str(exc)
        if row["status"] == "RUNNING":
            try:
                with (directory / "audit.log").open("x") as log:
                    subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / "coverage_audit.py"),
                            "--directory",
                            str(directory),
                            "--output",
                            str(directory / "audit"),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=120,
                        env={**os.environ, "PYTHONPATH": str(REPOSITORY / "src")},
                    )
                audit = json.loads((directory / "audit/plan-versus-execution.json").read_text())
                accepted = json.loads((directory / "accepted/acceptance.json").read_text())
                if (
                    not audit["audit_complete"]
                    or audit["canonical_verifier_replay_equal"] is not True
                ):
                    raise RuntimeError("diagnostic integrity or canonical replay gate failed")
                row.update(
                    status="PASS",
                    measured_distance_m=audit["total_metrics"]["observed_distance_m"],
                    sim_duration_sec=audit["total_metrics"]["sim_duration_sec"],
                    main_coverage_ratio=audit["main_observed_coverage_ratio"],
                    primary_coverage_ratio=audit.get("primary_before_repair_coverage_ratio"),
                    boundary_nav_goal_result=audit.get("boundary_nav_goal_result"),
                    coverage_ratio=accepted["coverage_ratio"],
                    canonical_duration_sec=accepted["duration_sec"],
                    collision_count=accepted["collision_count"],
                    trace_gaps=accepted["trace_gaps"],
                    post_cleanup_displacement_m=accepted["post_cleanup_displacement_m"],
                    post_cleanup_yaw_change_rad=accepted["post_cleanup_yaw_change_rad"],
                    run_id=audit["run_id"],
                    audit_complete=True,
                    main_nav_goal_result=audit.get("main_nav_goal_result"),
                    optimization_status="PILOT_OBSERVATION_ONLY",
                )
                if row["preset"] in OPEN_BOUNDARY_PRESETS.values() and not completed_open_boundary(
                    row["boundary_nav_goal_result"]
                ):
                    raise RuntimeError("registered open boundary did not complete both Nav2 goals")
                if tracked_pair:
                    row.update(repair_request_counts(directory, repair_tracking=tracked_candidate))
            except Exception as exc:
                row.update(status="FAIL", failure=f"{type(exc).__name__}: {exc}")
        (directory / "run-result.json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row), flush=True)
    return row


def main():
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--candidate", choices=COVERAGE_PRESETS[1:], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--phase", choices=["pilot", "evaluation"], default="pilot")
    parser.add_argument("--image", default="rosclaw/ros-expert-rebuilt:dad31022")
    parser.add_argument("--docker-network", help="Use a verified isolated bridge for this SIM pair")
    parser.add_argument("--port-base", type=int, default=20191)
    parser.add_argument("--domain-base", type=int, default=201)
    parser.add_argument("--mission-timeout", type=int, default=900)
    args = parser.parse_args()
    validate_seed(args.seed)
    planning_parameters(PROFILES[args.profile], args.candidate)
    if not 1024 <= args.port_base < 65535 or not 0 <= args.domain_base < 232:
        parser.error("pair requires two valid ports and two ROS domains")
    if not 60 <= args.mission_timeout <= 1800:
        parser.error("mission timeout must be between 60 and 1800 seconds")
    protocol_bytes = args.protocol.read_bytes()
    protocol = json.loads(protocol_bytes)
    if args.seed not in protocol[f"{args.phase}_seeds"]:
        parser.error("seed is not preregistered for this phase")
    if args.phase == "evaluation" and not protocol.get("evaluation_freeze"):
        parser.error("evaluation requires a recorded post-pilot configuration freeze")
    registration = None
    if args.candidate in OPEN_BOUNDARY_PRESETS.values():
        if args.phase != "pilot":
            parser.error("open boundary requalification is registered for pilot runs only")
        try:
            registration = open_boundary_registration(
                protocol, args.profile, args.candidate, args.seed
            )
        except ValueError as exc:
            parser.error(str(exc))
    if command(["git", "status", "--porcelain"], cwd=REPOSITORY):
        parser.error("physical paired runs require a clean committed worktree")
    commit = command(["git", "rev-parse", "HEAD"], cwd=REPOSITORY)
    if args.phase == "evaluation":
        freeze = protocol["evaluation_freeze"]
        if (
            freeze["source_commit"] != commit
            or freeze["selected_presets"].get(args.profile) != args.candidate
        ):
            parser.error("source or candidate differs from preregistered evaluation freeze")
    image_id = command(["docker", "image", "inspect", "--format", "{{.Id}}", args.image])
    if registration is not None and (
        registration["source_commit"] != commit or registration["image_id"] != image_id
    ):
        parser.error("source or image differs from the open boundary pilot registration")
    args.tracking_repair = (
        registration is not None and registration["repair_strategy"] == TRACKING_REPAIR_STRATEGY
    )
    args.network_id = None
    if args.docker_network:
        try:
            args.network_id = isolated_network_id(args.docker_network)
        except (ValueError, subprocess.CalledProcessError) as exc:
            parser.error(str(exc))
    if registration is not None and "container_network_ids" in registration:
        networks = registration["container_network_ids"]
        if (
            not isinstance(networks, dict)
            or not args.network_id
            or networks.get(args.profile) != args.network_id
        ):
            parser.error("Docker network differs from the open boundary pilot registration")
    pair = args.directory.resolve()
    pair.mkdir(parents=True, exist_ok=False)
    (pair / "protocol.json").write_bytes(protocol_bytes)
    manifest = {
        "schema_version": "rosclaw.paired_efficiency_run.v1",
        "phase": args.phase,
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "source_commit": commit,
        "image_id": image_id,
        "profile": args.profile,
        "seed": args.seed,
        "candidate": args.candidate,
        "v1_done": False,
    }
    if args.tracking_repair:
        manifest["candidate_repair_strategy"] = TRACKING_REPAIR_STRATEGY
    if args.network_id is not None:
        manifest["container_network_id"] = args.network_id
    (pair / "pair-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    arms = ["baseline", "candidate"] if args.seed % 2 else ["candidate", "baseline"]
    try:
        results = [
            run_arm(pair, arm, args, ordinal, image_id, commit) for ordinal, arm in enumerate(arms)
        ]
    except KeyboardInterrupt:
        manifest.update(
            status="INTERRUPTED",
            runs=[json.loads(p.read_text()) for p in pair.glob("*/run-result.json")],
        )
        (pair / "paired-efficiency-results.json").write_text(json.dumps(manifest, indent=2) + "\n")
        raise SystemExit(130) from None
    manifest.update(
        status="PASS" if all(r["status"] == "PASS" for r in results) else "FAIL", runs=results
    )
    if manifest["status"] == "PASS":
        baseline = next(r for r in results if r["arm"] == "baseline")
        candidate = next(r for r in results if r["arm"] == "candidate")
        manifest["paired_measured_reduction"] = {
            key: 1 - candidate[key] / baseline[key]
            for key in ["measured_distance_m", "sim_duration_sec"]
        }
        manifest["statistical_note"] = (
            "One pair is a pilot observation, not a median improvement or P0 acceptance."
        )
    (pair / "paired-efficiency-results.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if manifest["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
