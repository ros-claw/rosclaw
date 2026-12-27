"""Require a complete, passing set of critical engine tests in pytest JUnit output."""

import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

SQL = "tests.integration.seekdb.test_sql_concurrency"
ROLES = "tests.integration.seekdb.test_fact_roles"
REQUIRED = {
    (SQL, "test_immutable_fact_conflict_rolls_back_sibling_writes"),
    *(
        (SQL, f"test_live_fact_followers_recover_without_manual_flush[{feed}]")
        for feed in ("receipt", "recording")
    ),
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
    (SQL, "test_advice_citations_and_attempts_survive_reconnect"),
    (SQL, "test_withdrawn_support_cannot_credit_an_outcome_after_verification"),
    (ROLES, "test_site_roles_reject_cross_scope_sql_and_cannot_rebind"),
    (ROLES, "test_episode_discovery_against_scoped_seekdb"),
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
    print(f"SeekDB gate verified {len(cases)} cases including {len(REQUIRED)} required cases")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
