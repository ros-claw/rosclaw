"""Read-only check for push workflows on one ROSClaw branch revision."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import quote, urlencode

CI = ".github/workflows/ci.yml"
REQUIRED = {
    CI: {
        "Release to PyPI",
        "Full Regression (Python 3.11)",
        "Evidence Pack Verify",
        "Type Check",
        "Installed Core container",
        "Lint",
        "Installed Physics Validation",
        "Cross-UID Operator E2E",
        "Cross-UID Boundary",
        "Core Linux ARM64 (Python 3.11)",
        "ROS2 Sense DDS",
        "ROS Docker Deployment Test",
        "Product Acceptance",
        "Hub Tests",
        "Integration Test",
        "Build Package",
        "Test (3.11)",
        "Test (3.12)",
        "Test (3.13)",
        "Sim Cross-Platform (macos-latest)",
        "Sim Cross-Platform (ubuntu-latest)",
    },
    ".github/workflows/firstboot-acceptance.yml": {"First Boot Acceptance"},
    ".github/workflows/data-flywheel-gate.yml": {"gate"},
    ".github/workflows/seekdb-engine-gate.yml": {
        "Gate H1 — SeekDB Engine 1.4 Server (amd64)",
        "Gate H2 — SeekDB 1.4 Local Runtime (x86_64 bindings, no mocks)",
    },
}


def check(branch, sha, runs, jobs):
    errors = []
    for path, required in REQUIRED.items():
        matching = [
            r
            for r in runs
            if r["path"] == path
            and r["head_branch"] == branch
            and r["head_sha"] == sha
            and r["event"] == "push"
        ]
        if len(matching) != 1:
            errors.append(f"{path} expected one push run, found {len(matching)}")
            continue
        run = matching[0]
        if run["status"] != "completed" or run["conclusion"] != "success":
            errors.append(f"{path} run {run['id']} {run['status']} {run['conclusion']}")
            continue
        seen = set()
        job_ids = set()
        for job in jobs(run):
            name = job["name"]
            expected = "skipped" if path == CI and name == "Release to PyPI" else "success"
            if (
                job["head_sha"] != sha
                or job["run_id"] != run["id"]
                or job["run_attempt"] != run["run_attempt"]
                or job["id"] in job_ids
                or name in seen
                or job["status"] != "completed"
                or job["conclusion"] != expected
            ):
                errors.append(f"{path} job {job['id']} {name} unexpected result or identity")
            job_ids.add(job["id"])
            seen.add(name)
        if missing := required - seen:
            errors.append(f"{path} missing {sorted(missing)}")
    return errors


def api(route):
    result = subprocess.check_output(["gh", "api", "repos/ros-claw/rosclaw/" + route], timeout=60)
    return json.loads(result)


def select(record, keys):
    return {k: record[k] for k in keys.split()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch")
    parser.add_argument("--sha", help="Expected full branch head")
    parser.add_argument(
        "--github-output", type=Path, help="Append verified CI artifact coordinates"
    )
    parser.add_argument("--evidence", type=Path, help="Write run and job IDs to a new JSON file")
    args = parser.parse_args()
    route = "branches/" + quote(args.branch, safe="")
    sha = api(route)["commit"]["sha"]
    if not re.fullmatch("[0-9a-f]{40}", sha) or (args.sha is not None and args.sha != sha):
        parser.error(f"unexpected branch head {sha}")
    query = urlencode({"branch": args.branch, "head_sha": sha, "event": "push", "per_page": 100})
    data = api("actions/runs?" + query)
    runs = data["workflow_runs"]
    fields = "id run_attempt path event head_sha head_branch status conclusion html_url"
    runs = sorted((select(run, fields) for run in runs), key=lambda r: r["id"])
    evidence = {"branch": args.branch, "sha": sha, "runs": runs}

    def jobs(run):
        url = f"actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs?per_page=100"
        page = api(url)
        if page["total_count"] != len(page["jobs"]):
            raise ValueError(f"incomplete job list for {url}")
        fields = "id run_id run_attempt head_sha name status conclusion html_url labels"
        run["jobs"] = sorted((select(j, fields) for j in page["jobs"]), key=lambda j: j["id"])
        return run["jobs"]

    errors = check(args.branch, sha, runs, jobs)
    if len({run["id"] for run in runs}) != len(runs):
        errors.append("duplicate run ID")
    if data["total_count"] != len(runs):
        errors.append("incomplete run list")
    for run in runs:
        print(run["path"], run["id"], run["status"], run["conclusion"])
    if not errors:
        latest = api("actions/runs?" + query)
        current = {run["id"]: select(run, fields) for run in latest["workflow_runs"]}
        if (
            latest["total_count"] != len(runs)
            or len(latest["workflow_runs"]) != len(runs)
            or current != {run["id"]: select(run, fields) for run in runs}
        ):
            errors.append("runs changed during verification")
    if api(route)["commit"]["sha"] != sha:
        errors.append("branch changed during verification")
    evidence["errors"] = errors
    if args.evidence:
        with args.evidence.open("x") as stream:
            json.dump(evidence, stream, indent=2)
    if errors:
        raise SystemExit("\n".join(errors))
    if args.github_output:
        run = next(r for r in runs if r["path"] == CI)
        if any(type(run[k]) is not int or run[k] < 1 for k in ("id", "run_attempt")):
            parser.error("invalid artifact coordinates")
        with args.github_output.open("a") as stream:
            print(f"run_id={run['id']}", f"attempt={run['run_attempt']}", sep="\n", file=stream)
    print(f"Required push checks passed for {sha}")


if __name__ == "__main__":
    main()
