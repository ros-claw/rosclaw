"""Release readiness must be attached to the entire candidate, including retries."""

from copy import deepcopy

import pytest

from scripts.ci import check_candidate as gate

SHA = "a" * 40


def runs():
    return [
        {
            "id": i,
            "path": path,
            "status": "completed",
            "conclusion": "success",
            "run_attempt": 1,
            "event": "push",
            "head_branch": "main",
            "head_sha": SHA,
        }
        for i, path in enumerate(gate.REQUIRED, 1)
    ]


def jobs(run):
    result = [
        {
            "id": i,
            "name": name,
            "status": "completed",
            "conclusion": "success",
            "head_sha": SHA,
            "run_id": run["id"],
            "run_attempt": run["run_attempt"],
        }
        for i, name in enumerate(gate.REQUIRED[run["path"]], 1)
    ]
    for job in result:
        if job["name"] == "Release to PyPI":
            job["conclusion"] = "skipped"
    return result


def test_nonpublishing_push():
    assert not gate.check("main", SHA, runs(), jobs)


@pytest.mark.parametrize("damage", ["missing", "prefix", "pr", "branch", "retry", "duplicate"])
def test_all_workflows_must_match(damage):
    data = runs()
    if damage == "missing":
        data.pop()
    elif damage == "retry":
        data[-1].update(run_attempt=2, conclusion=None, status="in_progress")
    elif damage == "prefix":
        data[-1]["head_sha"] = SHA[:7] + "b" * 33
    elif damage == "duplicate":
        data.append(deepcopy(data[-1]))
    elif damage == "branch":
        data[-1]["head_branch"] = "other"
    else:
        data[-1]["event"] = "pull_request"
    assert gate.check("main", SHA, data, jobs)


@pytest.mark.parametrize(
    "damage", ["missing", "skipped", "old", "other", "publish", "duplicate_id", "failed"]
)
def test_green_run_cannot_hide_bad_job(damage):
    def broken(run):
        result = jobs(run)
        if damage == "missing":
            result.pop()
        elif damage == "duplicate_id":
            result[-1]["id"] = result[0]["id"]
        elif damage == "skipped":
            next(j for j in result if j["conclusion"] == "success")["conclusion"] = "skipped"
        elif damage == "old":
            result[0]["run_attempt"] = 0
        elif damage == "other":
            result[0]["head_sha"] = "f" * 40
        elif damage == "publish":
            result.append(dict(result[0], name="Release to PyPI"))
        else:
            result.append(dict(result[0], name="New job", conclusion="failure"))
        return result

    assert gate.check("main", SHA, runs(), broken)


@pytest.mark.parametrize("changed", ["branch", "attempt", "short", "duplicate", "none"])
def test_changes_during_job_collection(monkeypatch, tmp_path, changed):
    import json
    import sys

    evidence = tmp_path / "checks.json"
    run_list = runs()
    for run in run_list:
        run.update(html_url="test")
    queries = []
    output = tmp_path / "output"

    def api(route):
        queries.append(route)
        if route.startswith("branches/"):
            moved = len(queries) > 1 and changed == "branch"
            return {"commit": {"sha": "f" * 40 if moved else SHA}}
        if "attempts" in route:
            assert "/attempts/1/jobs?" in route
            run = run_list[int(route.split("/")[2]) - 1]
            items = [dict(job, labels=["linux"], html_url="test") for job in jobs(run)]
            return {"jobs": items, "total_count": len(items)}
        assert "head_sha=" + SHA in route
        if changed == "attempt" and queries.count(route) > 1:
            run_list[0]["run_attempt"] += 1
        page = list(run_list)
        if queries.count(route) > 1:
            if changed == "short":
                page.pop()
            if changed == "duplicate":
                page[-1] = page[0]
        return {"total_count": len(run_list), "workflow_runs": page}

    monkeypatch.setattr(gate, "api", api)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check",
            "main",
            "--sha",
            SHA,
            "--evidence",
            str(evidence),
            "--github-output",
            str(output),
        ],
    )
    if changed == "none":
        gate.main()
        assert output.read_text() == "run_id=1\nattempt=1\n"
    else:
        with pytest.raises(SystemExit, match="changed"):
            gate.main()
        assert not output.exists()
    report = json.loads(evidence.read_text())
    assert bool(report["errors"]) == (changed != "none")
    assert len(report["runs"]) == 4
