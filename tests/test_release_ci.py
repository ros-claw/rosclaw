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


def _passing_engine_report():
    import xml.etree.ElementTree as ET

    from scripts.ci.verify_seekdb import REQUIRED

    root = ET.Element("testsuites")
    suite = ET.SubElement(root, "testsuite")
    for module, name in sorted(REQUIRED):
        case = ET.SubElement(suite, "testcase", classname=module, name=name)
        if name == "test_current_body_against_scoped_seekdb":
            props = ET.SubElement(case, "properties")
            for key, expected in {
                "same": "MATCH",
                "foreign": "CURRENT_BODY_SCOPE_MISMATCH",
                "unscoped": "CURRENT_OBSERVATION_UNAVAILABLE",
                "unknown_origin": "CURRENT_OBSERVATION_UNAVAILABLE",
                "detached": "CURRENT_OBSERVATION_UNAVAILABLE",
                "invalid_age": "CURRENT_OBSERVATION_UNAVAILABLE",
            }.items():
                ET.SubElement(props, "property", name=key, value=",".join([expected] * 3))
            ET.SubElement(
                props, "property", name="foreign_body",
                value="BODY_MISMATCH,CURRENT_BODY_SCOPE_MISMATCH,CURRENT_BODY_SCOPE_MISMATCH",
            )
            ET.SubElement(
                props, "property", name="foreign_domain",
                value="DOMAIN_MISMATCH,CURRENT_BODY_DOMAIN_NOT_ALLOWED,CURRENT_BODY_DOMAIN_NOT_ALLOWED",
            )
        if name == "test_candidate_authority_isolation":
            props = ET.SubElement(case, "properties")
            common = (
                "daemon_receipt_facts=1142,practice_recording_facts=1142,truth=1142,permits=1142"
            )
            for key, value in {
                "author_id": "d" * 64,
                "judge_id": "e" * 64,
                "attempts": "1",
                "reviewed": "1",
                "author_denied": common + ",answers=1142,grade=1142",
                "judge_denied": common + ",attempt=1142",
                "before_sha256": "a" * 64,
                "after_sha256": "a" * 64,
            }.items():
                ET.SubElement(props, "property", name=key, value=value)
        if name.startswith("test_fact_consumer_dies_after_sql_commit["):
            props = ET.SubElement(case, "properties")
            for key, value in {
                "lost_ack": "47",
                "before": "1",
                "after": "1",
                "confirmed": "1",
                "staged_sha256": "a" * 64,
                "sql_sha256": "a" * 64,
            }.items():
                ET.SubElement(props, "property", name=key, value=value)
        if name == "test_sql_projection_recovers_unprovisioned_index":
            props = ET.SubElement(case, "properties")
            for key, value in {
                "offline_mode": "source_memory_v2_lexical",
                "online_mode": "active_bm25_metadata",
                "readback": "current revision",
                "other_database": "rejected",
                "confirmed": "2",
            }.items():
                ET.SubElement(props, "property", name=key, value=value)
        if name.startswith("test_seekdb_restore_lock_dies_with_transaction["):
            props = ET.SubElement(case, "properties")
            phase = name.split("[")[1].split("-")[0]
            for key, value in {
                "phase": phase,
                "exit_signal": "9",
                "guard_released_ms": "4",
                "guard_conflicts_after_kill": "0",
                "visible_at_cut": "0" if phase == "before_commit" else "2",
                "rows": "2",
                "assets": "2",
                "source_sha256": "a" * 64,
                "sql_sha256": "a" * 64,
                "expected_assets_sha256": "b" * 64,
                "restored_assets_sha256": "b" * 64,
            }.items():
                ET.SubElement(props, "property", name=key, value=value)
        if name.startswith("test_live_fact_followers_recover_without_manual_flush["):
            props = ET.SubElement(case, "properties")
            for key, value in {
                "backlog": "3",
                "verified_unique_facts": "3",
                "source_position": "4" if name.endswith("[receipt]") else "3",
                "indexed_through": "4" if name.endswith("[receipt]") else "3",
                "outage_age_s": "1.2",
                "recovery_s": "0.5",
                "sql_sha256": "a" * 64,
                "staged_sha256": "a" * 64,
            }.items():
                ET.SubElement(props, "property", name=key, value=value)
    return root, suite


@pytest.mark.parametrize(
    "mode", ["absent", "skipped", "repeat", "foreign", "renamed", "failed", "error"]
)
def test_seekdb_gate_requires_each_critical_case_once(tmp_path, mode):
    import xml.etree.ElementTree as ET

    from scripts.ci.verify_seekdb import REQUIRED, verify

    report = tmp_path / "exact-sql.xml"
    root, suite = _passing_engine_report()
    assert (
        "tests.integration.seekdb.test_sql_concurrency",
        "test_advice_citations_and_attempts_survive_reconnect",
    ) in REQUIRED
    for feed in ("receipt", "recording"):
        assert (
            "tests.integration.seekdb.test_sql_concurrency",
            f"test_live_fact_followers_recover_without_manual_flush[{feed}]",
        ) in REQUIRED
    assert any("immutable_fact_conflict" in case.get("name") for case in suite)
    assert (
        "tests.integration.seekdb.test_sql_concurrency",
        "test_domain_13_requires_all_historical_tables_and_version_checksums",
    ) in REQUIRED
    assert any("knowledge_usage_proof_survives_upgrade_and_restore" in case.get("name") for case in suite)
    assert any("knowledge_usage_filters_retain_opaque_identities" in case.get("name") for case in suite)
    assert any("knowledge_usage_ledger_failure" in case.get("name") for case in suite)
    assert any("stop_and_ledger_replay" in case.get("name") for case in suite)
    assert any("exact_receipt_isolation" in case.get("name") for case in suite)
    assert ("tests.integration.seekdb.test_fact_roles", "test_candidate_authority_isolation") in REQUIRED
    assert ("tests.integration.seekdb.test_fact_roles", "test_current_body_against_scoped_seekdb") in REQUIRED
    ET.ElementTree(root).write(report)
    verify(report)
    case = suite[0]
    if mode == "absent":
        suite.remove(case)
    elif mode == "repeat":
        suite.append(deepcopy(case))
    elif mode == "foreign":
        case.set("classname", "tests.other")
    elif mode == "renamed":
        case.set("name", case.get("name") + "_similar")
    else:
        ET.SubElement(case, "failure" if mode == "failed" else mode)
    ET.ElementTree(root).write(report)
    with pytest.raises(ValueError):
        verify(report)


def test_seekdb_gate_checks_report_and_runs_on_retrieval_changes():
    from pathlib import Path

    import yaml

    workflow = Path(__file__).parents[1] / ".github/workflows/seekdb-engine-gate.yml"
    spec = yaml.safe_load(workflow.read_text())
    paths = spec.get("on", spec.get(True))["pull_request"]["paths"]
    assert {
        "src/rosclaw/memory/runtime_retrieval/**",
        "src/rosclaw/memory/retrieval.py",
        "src/rosclaw/memory/models.py",
        "tests/memory/v2/runtime_retrieval/**",
        "src/rosclaw/daemon/service.py",
        "src/rosclaw/contracts/observation.py",
        "src/rosclaw/memory/physical_cli.py",
        "src/rosclaw/sense/collectors/file_replay_collector.py",
    } <= set(paths)
    assert "scripts/ci/verify_seekdb.py" in paths
    assert "tests/fixtures/practice/**" in paths
    assert {
        "src/rosclaw/core/runtime.py", "src/rosclaw/cli.py", "src/rosclaw/utils/files.py",
        "src/rosclaw/contracts/common.py", "src/rosclaw/memory/repository.py", "tests/practice/**",
    } <= set(paths)
    steps = spec["jobs"]["gate-h1-server"]["steps"]
    (native,) = (s["run"] for s in steps if "native-server.xml" in s.get("run", ""))
    assert "test_integration_engine.py::test_scoped_shortlist_on_server" in native
    assert '"test_scoped_shortlist_on_server"' in native
    (run,) = (s["run"] for s in steps if "exact-sql.xml" in s.get("run", ""))
    assert "tests/integration/seekdb/test_fact_roles.py" in run
    assert "junit_family=legacy" in run
    assert "tests/storage/test_practice_legacy.py" in run
    for file in ("tests/storage/test_runtime_routes.py", "tests/storage/test_outbox_v2.py",
                 "tests/practice/test_fallback_sync.py", "tests/storage/test_retrieval_projection.py"):
        assert file in run
    assert run.index("--junitxml=") < run.index(
        'python scripts/ci/verify_seekdb.py "$RUNNER_TEMP/exact-sql.xml"'
    )


@pytest.mark.parametrize(
    "feed,metric,bad",
    [
        ("receipt", "backlog", ""),
        ("recording", "backlog", "0"),
        ("receipt", "indexed_through", "5"),
        ("recording", "staged_sha256", "b" * 64),
        ("receipt", "indexed_through", "2"),
        ("recording", "indexed_through", "4"),
        ("receipt", "outage_age_s", "0"),
        ("recording", "recovery_s", "nan"),
        ("receipt", "recovery_s", "-1"),
        ("recording", "outage_age_s", "inf"),
        ("receipt", "verified_unique_facts", "2"),
        ("recording", "sql_sha256", "g" * 64),
        ("receipt", "sql_sha256", "duplicate"),
    ],
)
def test_seekdb_gate_rejects_incomplete_recovery_evidence(tmp_path, feed, metric, bad):
    import xml.etree.ElementTree as ET

    from scripts.ci.verify_seekdb import verify

    report = tmp_path / "report.xml"
    root, suite = _passing_engine_report()
    name = f"test_live_fact_followers_recover_without_manual_flush[{feed}]"
    case = next(case for case in suite if case.get("name") == name)
    props = case.find("properties")
    value = next(item for item in props if item.get("name") == metric)
    if not bad:
        props.remove(value)
    elif bad == "duplicate":
        props.append(deepcopy(value))
    else:
        value.set("value", bad)
    ET.ElementTree(root).write(report)
    with pytest.raises(ValueError, match="recovery evidence"):
        verify(report)


@pytest.mark.parametrize(
    "metric,bad",
    [
        ("phase", "before_commit"),
        ("exit_signal", "0"),
        ("guard_released_ms", "inf"),
        ("guard_released_ms", "30001"),
        ("guard_released_ms", "-1"),
        ("guard_released_ms", ""),
        ("guard_conflicts_after_kill", "1.5"),
        ("visible_at_cut", "0"),
        ("rows", "1"),
        ("assets", "1"),
        ("source_sha256", "b" * 64),
        ("sql_sha256", ""),
        ("restored_assets_sha256", "a" * 64),
        ("expected_assets_sha256", "duplicate"),
    ],
)
def test_seekdb_gate_requires_each_restore_cut_and_readback(tmp_path, metric, bad):
    import xml.etree.ElementTree as ET

    from scripts.ci.verify_seekdb import REQUIRED, verify

    report = tmp_path / "restore.xml"
    root, suite = _passing_engine_report()
    for name in ("before_commit", "before_ack", "after_commit"):
        for combined in (True, False):
            assert (
                "tests.storage.test_physical_backup",
                f"test_seekdb_restore_lock_dies_with_transaction[{name}-{combined}]",
            ) in REQUIRED
    props = next(
        case.find("properties") for case in suite if case.get("name").endswith("[before_ack-True]")
    )
    value = next(prop for prop in props if prop.get("name") == metric)
    if not bad:
        props.remove(value)
    elif bad == "duplicate":
        props.append(deepcopy(value))
    else:
        value.set("value", bad)
    ET.ElementTree(root).write(report)
    with pytest.raises(ValueError, match="restore evidence"):
        verify(report)


@pytest.mark.parametrize("corruption", ["missing", "wrong_source", "other_db", "no_index", "stale", "pending", "duplicate"])
def test_seekdb_gate_checks_projection_recovery_readback(tmp_path, corruption):
    import xml.etree.ElementTree as ET

    from scripts.ci.verify_seekdb import REQUIRED, verify

    key = ("tests.integration.seekdb.test_sql_concurrency", "test_sql_projection_recovers_unprovisioned_index")
    assert key in REQUIRED
    root, suite = _passing_engine_report()
    case = suite.find(f"./testcase[@name='{key[1]}']")
    props = case.find("properties")
    if corruption == "missing":
        case.remove(props)
    elif corruption == "duplicate":
        ET.SubElement(props, "property", name="confirmed", value="2")
    else:
        name, value = {
            "wrong_source": ("offline_mode", "abstain"),
            "other_db": ("other_database", "started"),
            "no_index": ("online_mode", "source_memory_v2_lexical"),
            "stale": ("readback", "cold startup"),
            "pending": ("confirmed", "1"),
        }[corruption]
        props.find(f"./property[@name='{name}']").set("value", value)
    report = tmp_path / "incomplete.xml"
    ET.ElementTree(root).write(report)
    with pytest.raises(ValueError, match="projection"):
        verify(report)


@pytest.mark.parametrize("feed", ["receipt", "recording"])
@pytest.mark.parametrize("field", ["lost_ack", "before", "after", "confirmed", "sql_sha256"])
def test_seekdb_gate_rejects_missing_or_changed_consumer_recovery(tmp_path, feed, field):
    import xml.etree.ElementTree as ET

    from scripts.ci.verify_seekdb import REQUIRED, SQL, verify

    name = f"test_fact_consumer_dies_after_sql_commit[{feed}]"
    assert (SQL, name) in REQUIRED
    root, suite = _passing_engine_report()
    case = next(c for c in suite if c.get("name") == name)
    prop = case.find(f"properties/property[@name='{field}']")
    prop.set("value", "0" if field != "sql_sha256" else "b" * 64)
    report = tmp_path / "wrong-recovery.xml"
    ET.ElementTree(root).write(report)
    with pytest.raises(ValueError, match="consumer"):
        verify(report)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("judge_id", "d" * 64),
        ("author_id", ""),
        ("judge_id", "private"),
        ("author_id", "duplicate"),
        ("attempts", "0"),
        ("reviewed", "0"),
        ("author_denied", ""),
        ("judge_denied", "duplicate"),
        ("author_denied", "receipt,recording"),
        ("judge_denied", "bad-code"),
        ("before_sha256", "abc"),
        ("after_sha256", "b" * 64),
        ("after_sha256", "duplicate"),
    ],
)
def test_seekdb_gate_requires_role_isolation_evidence(tmp_path, field, bad):
    import xml.etree.ElementTree as ET

    from scripts.ci.verify_seekdb import verify

    root, suite = _passing_engine_report()
    case = next(item for item in suite if item.get("name") == "test_candidate_authority_isolation")
    props = case.find("properties")
    item = next(p for p in props if p.get("name") == field)
    if not bad:
        props.remove(item)
    elif bad == "duplicate":
        props.append(deepcopy(item))
    elif bad == "bad-code":
        item.set("value", item.get("value").replace("1142", "1062"))
    else:
        item.set("value", bad)
    report = tmp_path / "roles.xml"
    ET.ElementTree(root).write(report)
    with pytest.raises(ValueError, match="authority isolation"):
        verify(report)


@pytest.mark.parametrize(
    "defect", ["missing", "duplicate", "foreign-match", "unbound", "missing-route",
               "foreign_body", "foreign_domain", "invalid_age"]
)
def test_seekdb_gate_requires_scope_comparisons(tmp_path, defect):
    import xml.etree.ElementTree as ET

    from scripts.ci.verify_seekdb import verify

    root, suite = _passing_engine_report()
    case = next(
        item for item in suite if item.get("name") == "test_current_body_against_scoped_seekdb"
    )
    props = case.find("properties")
    foreign = props.find("property[@name='foreign']")
    if defect == "missing":
        props.remove(foreign)
    elif defect == "duplicate":
        props.append(deepcopy(foreign))
    elif defect in ("foreign_body", "foreign_domain", "invalid_age"):
        props.remove(props.find(f"property[@name='{defect}']"))
    elif defect == "foreign-match":
        foreign.set("value", "CURRENT_BODY_SCOPE_MISMATCH,MATCH,CURRENT_BODY_SCOPE_MISMATCH")
    elif defect == "unbound":
        props.find("property[@name='unscoped']").set("value", "MATCH,MATCH,MATCH")
    else:
        props.find("property[@name='same']").set("value", "MATCH,MATCH")
    report = tmp_path / "comparison.xml"
    ET.ElementTree(root).write(report)
    with pytest.raises(ValueError, match="body comparison"):
        verify(report)


def test_seekdb_requires_relocated_practice_proof():
    from scripts.ci.verify_seekdb import REQUIRED, SQL

    assert (SQL, "test_practice_relocated_replay_uses_only_selected_root") in REQUIRED


def test_seekdb_requires_scoped_practice_proof():
    from scripts.ci.verify_seekdb import REQUIRED, SQL

    assert (SQL, "test_scoped_practice_rejects_late_owner_changes_before_sql") in REQUIRED
    assert (SQL, "test_practice_intervention_scope_precedes_the_sql_window") in REQUIRED
