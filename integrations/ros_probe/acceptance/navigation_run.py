"""Known-model navigation-only SIM journey through MCP and a separate daemon.

The operator-owned stack prepares the compiled Body before starting physics.
This Agent-side process neither opens ROS nor constructs an execution Runtime.
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from observations import latest_completed_observation
from simulation_tools import call_simulation_tool

from rosclaw.body.resolver import BodyResolver
from rosclaw.connectors.ros.action_client import STATUS_CANCELED
from rosclaw.connectors.ros.mission.navigation_binding import SimulationNavigationBinding
from rosclaw.daemon.client import DaemonClient
from rosclaw.mcp import tools
from rosclaw.mcp.adapters.runtime_client import RuntimeClient


def check_stop(case, action_id, receipt, acknowledgement):
    """Require separate original control, ROS and independent simulation evidence."""
    verification = receipt.get("verification_result") or {}
    if (
        receipt.get("action_id") != action_id
        or receipt.get("evidence_domain") != "SIMULATION"
        or receipt.get("execution_mode") != "SIMULATION"
        or receipt.get("usable_for_real_execution") is not False
        or receipt.get("verified") is not False
        or verification.get("physical_stop_verified") is not True
    ):
        raise RuntimeError("missing independent stop evidence for the interrupted SIM action")
    if case == "cancel":
        if (
            acknowledgement.get("action_id") != action_id
            or acknowledgement.get("cancel_requested") is not True
            or acknowledgement.get("cancelled") is not False
            or receipt.get("final_state") != "CANCELLED"
            or verification.get("goal_id") != action_id
            or verification.get("goal_status") != STATUS_CANCELED
            or verification.get("cancel_dispatched") is not True
            or verification.get("cancel_confirmed") is not True
        ):
            raise RuntimeError("scoped SIM cancellation was not confirmed")
    elif (
        case != "emergency"
        or receipt.get("final_state") != "FAILED"
        or acknowledgement.get("execution_mode") != "SIMULATION"
        or acknowledgement.get("driver_acknowledged") is not True
        or acknowledgement.get("physical_stop_observed") is not True
        or acknowledgement.get("final_status") != "PHYSICALLY_VERIFIED"
        or acknowledgement.get("verification_source") != "gazebo_ground_truth_and_revoked_sim_lease"
    ):
        raise RuntimeError("emergency SIM stop was not confirmed")


async def interrupt_motion(root, binding, ticket, case):
    if (
        ticket["execution_mode"] != "SIMULATION"
        or ticket["body_id"] != binding.body_id
        or ticket["action_id"] != "golden-navigation"
    ):
        raise RuntimeError("refusing foreign SIM action")
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        sample = latest_completed_observation(root / "witness.jsonl")
        binding.validate_observation(sample)
        age = (datetime.now(UTC) - datetime.fromisoformat(sample["captured_at"])).total_seconds()
        if not 0 <= age <= 0.5:
            raise RuntimeError("missing fresh independent motion witness")
        if sample["lease_enabled"] and abs(sample["linear_speed_mps"]) > binding.stop_speed_mps:
            break
        await asyncio.sleep(0.02)
    else:
        raise RuntimeError("no independently observed motion to interrupt")
    trigger = {"case": case, "motion": sample, "requested_at": datetime.now(UTC).isoformat()}
    started = time.monotonic()
    if case == "cancel":
        response = await call_simulation_tool(tools.cancel_action, action_id=ticket["action_id"])
    else:
        response = await call_simulation_tool(tools.emergency_stop, reason="isolated SIM stop test")
    trigger.update(response=response, response_time_sec=time.monotonic() - started)
    (root / "stop-request.json").write_text(json.dumps(trigger, indent=2) + "\n")
    return response


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--stop-during-motion", choices=("cancel", "emergency"))
    args = parser.parse_args()
    root = args.directory.resolve()
    if len(os.fsencode(root / "run/rosclawd.sock")) >= 104:
        raise ValueError("use a shorter isolated directory for the rosclawd Unix socket")
    config = json.loads((root / "execution_config.json").read_text())
    if config.get("executor_kind") != "navigation_only":
        raise ValueError("operator-prepared navigation-only Body required")
    binding = None
    if args.stop_during_motion:
        if (
            not Path("/.dockerenv").is_file()
            or os.getenv("ROS_LOCALHOST_ONLY") != "1"
            or args.endpoint != "ws://127.0.0.1:9090"
        ):
            raise ValueError("stop tests require the isolated SIM container and loopback bridge")
        resolver = BodyResolver(workspace=root / "home", body_id=config["body_id"])
        binding = SimulationNavigationBinding.from_body(
            resolver.get_effective_body(recompile_if_stale=False)
        )
        if binding.body_snapshot_hash != config["body_snapshot_hash"]:
            raise ValueError("navigation fixture does not match the compiled Body")
    os.environ["ROSCLAW_HOME"] = str(root / "home")
    os.environ["ROSCLAW_ROS_EXPERT"] = "1"
    ready = root / "daemon_ready.json"
    if ready.exists():
        raise ValueError("fresh isolated journey directory required")
    with (root / "daemon.log").open("x") as log:
        daemon = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).with_name("daemon.py")),
                "--directory",
                str(root),
                "--endpoint",
                args.endpoint,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        runtime_client = None
        try:
            deadline = time.monotonic() + 45
            while not ready.exists():
                if daemon.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("navigation daemon failed to start; inspect daemon.log")
                await asyncio.sleep(0.2)
            client = DaemonClient(socket_path=root / "run/rosclawd.sock")
            client.arm_runtime("isolated known-model navigation-only SIM acceptance")
            runtime_client = RuntimeClient(
                project_root=Path.cwd(),
                robot_id=config["body_id"],
                runtime_profile={},
                daemon_client=client,
            )
            tools.set_client(runtime_client)
            ticket = await call_simulation_tool(
                tools.request_action,
                capability_id="navigation.navigate_to_pose",
                arguments={
                    "pose": {
                        "header": {"frame_id": "map"},
                        "pose": {
                            "position": {"x": 0.35, "y": 0.0, "z": 0.0},
                            "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                        },
                    }
                },
                execution_mode="SIMULATION",
                body_id=config["body_id"],
                body_snapshot_hash=config["body_snapshot_hash"],
                action_id="golden-navigation",
                timeout_sec=60,
                wait_timeout_sec=0,
            )
            (root / "golden-navigation.ticket.json").write_text(json.dumps(ticket, indent=2) + "\n")
            if binding:
                ack = await interrupt_motion(root, binding, ticket, args.stop_during_motion)
            deadline = time.monotonic() + 80
            while time.monotonic() < deadline:
                status = client.get_action_status("golden-navigation")
                if status.get("state") in {"FINISHED", "CANCELLED"}:
                    receipt = client.get_execution_receipt("golden-navigation")
                    (root / "golden-navigation.receipt.json").write_text(
                        json.dumps(receipt, indent=2) + "\n"
                    )
                    if binding:
                        check_stop(
                            args.stop_during_motion, ticket["action_id"], receipt["receipt"], ack
                        )
                    elif receipt.get("receipt", {}).get("final_state") != "COMPLETED":
                        raise RuntimeError("navigation was not independently verified COMPLETED")
                    print(
                        json.dumps(
                            {
                                "status": receipt["receipt"]["final_state"],
                                "body_id": config["body_id"],
                                "stop_test": args.stop_during_motion,
                            }
                        ),
                        flush=True,
                    )
                    return
                await asyncio.sleep(0.2)
            raise TimeoutError("navigation action deadline")
        finally:
            if runtime_client is not None:
                await runtime_client.aclose()
                tools.set_client(None)
            daemon.terminate()
            try:
                daemon.wait(timeout=15)
            except subprocess.TimeoutExpired:
                daemon.kill()
                daemon.wait(timeout=5)


if __name__ == "__main__":
    asyncio.run(main())
