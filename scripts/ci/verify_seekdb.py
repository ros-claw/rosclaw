"""Require a complete, passing set of critical engine tests in pytest JUnit output."""

import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

SQL = "tests.integration.seekdb.test_sql_concurrency"
ROLES = "tests.integration.seekdb.test_fact_roles"
BODY_COMPARISON = (ROLES, "test_current_body_against_scoped_seekdb")
ISOLATION = (ROLES, "test_candidate_authority_isolation")
CONSUMER = {
    (SQL, f"test_fact_consumer_dies_after_sql_commit[{feed}]")
    for feed in ("receipt", "recording")
}
PROJECTION = (SQL, "test_sql_projection_recovers_unprovisioned_index")
RECOVERY = {
    (SQL, f"test_live_fact_followers_recover_without_manual_flush[{feed}]"): feed
    for feed in ("receipt", "recording")
}
RESTORE = {
    (
        "tests.storage.test_physical_backup",
        f"test_seekdb_restore_lock_dies_with_transaction[{phase}-{combined}]",
    ): phase
    for phase in ("before_commit", "before_ack", "after_commit")
    for combined in (False, True)
}
REQUIRED = {
    (SQL, "test_practice_relocated_replay_uses_only_selected_root"),
    (SQL, "test_scoped_practice_rejects_late_owner_changes_before_sql"),
    (SQL, "test_practice_intervention_scope_precedes_the_sql_window"),
    ("tests.storage.test_practice_legacy", "test_legacy_practice_replay_keeps_scope_and_outcome"),
    (SQL, "test_immutable_fact_conflict_rolls_back_sibling_writes"),
    PROJECTION,
    ISOLATION,
    *CONSUMER,
    *RECOVERY,
    *RESTORE,
    (
        "tests.storage.test_physical_backup",
        "test_recovery_aborts_on_destination_mismatch_and_after_full_disk",
    ),
    (
        "tests.how.test_recorded_regime",
        "test_recorded_thermal_review_rechecks_the_sql_history_after_removal",
    ),
    (
        "tests.integration.seekdb.test_experiment_fork",
        "test_experiment_conflict_cannot_merge_authority",
    ),
    (SQL, "test_time_and_confidence_require_observations_before_sql_window"),
    (SQL, "test_sparse_memory_inserts_do_not_supply_or_erase_confidence"),
    (SQL, "test_scoped_retrieval_filters_before_candidate_window"),
    (SQL, "test_memory_query_scope_is_explicit_before_sql_window"),
    (SQL, "test_intervention_policy_is_exact_before_sql_window"),
    (SQL, "test_advice_citations_and_attempts_survive_reconnect"),
    (SQL, "test_domain_13_requires_all_historical_tables_and_version_checksums"),
    (SQL, "test_knowledge_usage_filters_retain_opaque_identities"),
    (SQL, "test_knowledge_usage_proof_survives_upgrade_and_restore"),
    (SQL, "test_withdrawn_support_cannot_credit_an_outcome_after_verification"),
    (ROLES, "test_site_roles_reject_cross_scope_sql_and_cannot_rebind"),
    (ROLES, "test_episode_discovery_against_scoped_seekdb"),
    BODY_COMPARISON,
    *(
        (SQL, f"test_knowledge_usage_ledger_failure_isolates_one_attempt[{phase}]")
        for phase in ("second_unit", "before_commit", "after_commit")
    ),
    *(
        (SQL, f"test_stop_and_ledger_replay_while_receipt_insert_is_blocked[{phase}]")
        for phase in ("before_send", "in_flight", "after_commit")
    ),
    *(
        (ROLES, f"test_exact_receipt_isolation[{fault}]")
        for fault in ("damaged-fixture", "damaged-simulation", "duplicate-view", "second-source")
    ),
}


def _check_body_comparison(case: ET.Element) -> None:
    """Check direct, action-ID and episode routes, including their omission reasons."""
    expected = {
        "same": "MATCH",
        "foreign": "CURRENT_BODY_SCOPE_MISMATCH",
        "unscoped": "CURRENT_OBSERVATION_UNAVAILABLE",
        "unknown_origin": "CURRENT_OBSERVATION_UNAVAILABLE",
        "detached": "CURRENT_OBSERVATION_UNAVAILABLE",
        "invalid_age": "CURRENT_OBSERVATION_UNAVAILABLE",
    }
    props = case.findall("properties/property")
    values = {p.get("name"): p.get("value") for p in props}
    required = {name: ",".join([verdict] * 3) for name, verdict in expected.items()}
    required["foreign_body"] = (
        "BODY_MISMATCH,CURRENT_BODY_SCOPE_MISMATCH,CURRENT_BODY_SCOPE_MISMATCH"
    )
    required["foreign_domain"] = (
        "DOMAIN_MISMATCH,CURRENT_BODY_DOMAIN_NOT_ALLOWED,CURRENT_BODY_DOMAIN_NOT_ALLOWED"
    )
    if len(props) != len(values) or values != required:
        raise ValueError("missing or inconsistent body comparison evidence")


def _check_isolation(case: ET.Element) -> None:
    """Require two actual database principals, protected rows and every denied operation."""
    props = case.findall("properties/property")
    values = {p.get("name"): p.get("value", "") for p in props}
    protected = ("daemon_receipt_facts", "practice_recording_facts", "truth", "permits")

    def denied(role: str, *other: str) -> bool:
        operations = (*protected, *other)
        checks = values.get(f"{role}_denied", "").split(",")
        return len(checks) == len(operations) and all(
            re.fullmatch(f"{name}=(1044|1142|1143)", result)
            for name, result in zip(operations, checks, strict=True)
        )

    if not (
        len(props) == len(values)
        and values.get("attempts") == values.get("reviewed") == "1"
        and all(
            re.fullmatch("[0-9a-f]{64}", values.get(key, ""))
            for key in ("author_id", "judge_id", "before_sha256")
        )
        and values["author_id"] != values["judge_id"]
        and values["before_sha256"] == values.get("after_sha256")
        and denied("author", "answers", "grade")
        and denied("judge", "attempt")
    ):
        raise ValueError("missing or inconsistent candidate authority isolation evidence")


def _check_recovery(case: ET.Element, feed: str) -> None:
    """The fixed three-fact outage must include measurable, consistent evidence."""
    props = case.findall("properties/property")
    data = {prop.get("name"): prop.get("value", "") for prop in props}
    try:
        age = float(data["outage_age_s"])
        elapsed = float(data["recovery_s"])
        cursor = int(data["indexed_through"])
        valid = (
            len(props) == len(data)
            and data["backlog"] == data["verified_unique_facts"] == "3"
            and str(cursor) == data["source_position"] == data["indexed_through"]
            and (cursor >= 3 if feed == "receipt" else cursor == 3)
            and math.isfinite(age)
            and age > 0
            and math.isfinite(elapsed)
            and elapsed >= 0
            and data["staged_sha256"] == data["sql_sha256"]
            and re.fullmatch(r"[0-9a-f]{64}", data["sql_sha256"]) is not None
        )
    except (KeyError, ValueError):
        valid = False
    if not valid:
        raise ValueError(f"missing or inconsistent {feed} recovery evidence")


def _check_restore(case: ET.Element, phase: str) -> None:
    """Require both facts and both sealed assets after a real SIGKILL."""
    props = case.findall("properties/property")
    data = {prop.get("name"): prop.get("value", "") for prop in props}
    if not (
        len(props) == len(data)
        and data.get("phase") == phase
        and data.get("exit_signal") == "9"
        and re.fullmatch(r"[0-9]{1,5}", data.get("guard_released_ms", ""))
        and int(data["guard_released_ms"]) <= 30_000
        and re.fullmatch(r"[0-9]{1,5}", data.get("guard_conflicts_after_kill", ""))
        and data.get("visible_at_cut") == ("0" if phase == "before_commit" else "2")
        and data.get("rows") == data.get("assets") == "2"
        and data.get("source_sha256") == data.get("sql_sha256")
        and data.get("expected_assets_sha256") == data.get("restored_assets_sha256")
        and re.fullmatch(r"[0-9a-f]{64}", data.get("sql_sha256", ""))
        and re.fullmatch(r"[0-9a-f]{64}", data.get("restored_assets_sha256", ""))
    ):
        raise ValueError(f"missing or inconsistent {phase} restore evidence")


def verify(report: Path) -> None:
    cases = ET.parse(report).findall(".//testcase")
    counts = Counter((case.get("classname"), case.get("name")) for case in cases)
    missing = sorted(REQUIRED - counts.keys())
    repeated = [key for key, count in counts.items() if count != 1]
    incomplete = [
        case.get("name")
        for case in cases
        if any(case.find(tag) is not None for tag in ("skipped", "failure", "error"))
    ]
    if missing or repeated or incomplete:
        raise ValueError(f"SeekDB gate incomplete. {missing=}, {repeated=}, {incomplete=}")
    for case in cases:
        key = case.get("classname", ""), case.get("name", "")
        if key == BODY_COMPARISON:
            _check_body_comparison(case)
        if key == ISOLATION:
            _check_isolation(case)
        if key == PROJECTION or key in CONSUMER:
            props = case.findall("properties/property")
            values = {p.get("name"): p.get("value") for p in props}
            if key in CONSUMER:
                if (
                    len(props) != len(values)
                    or values.get("lost_ack") != "47"
                    or values.get("before") != "1"
                    or values.get("after") != "1"
                    or values.get("confirmed") != "1"
                    or not re.fullmatch(r"[0-9a-f]{64}", values.get("sql_sha256", ""))
                    or values.get("staged_sha256") != values.get("sql_sha256")
                ):
                    raise ValueError("missing or inconsistent consumer recovery evidence")
            elif (
                len(props) != len(values)
                or values.get("offline_mode") != "source_memory_v2_lexical"
                or values.get("online_mode") != "active_bm25_metadata"
                or values.get("readback") != "current revision"
                or values.get("other_database") != "rejected"
                or values.get("confirmed") != "2"
            ):
                raise ValueError("missing or inconsistent projection recovery evidence")
        if phase := RESTORE.get(key):
            _check_restore(case, phase)
        feed = RECOVERY.get(key)
        if feed:
            _check_recovery(case, feed)
    print(f"SeekDB gate verified {len(cases)} cases including {len(REQUIRED)} required cases")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
