"""Database-enforced site boundaries on a disposable SeekDB instance."""

from __future__ import annotations

import json
import os
from secrets import token_hex

import pytest

from rosclaw.daemon.receipt_feed import receipt_fact
from rosclaw.entrypoint import _dispatch
from rosclaw.memory.seekdb_client import SeekDBSQLStore
from rosclaw.storage.outbox import _canonical_sha256
from rosclaw.storage.physical_backup import FACT_TABLES

pytestmark = pytest.mark.integration


@pytest.fixture
def roles(monkeypatch, tmp_path):
    port = os.getenv("ROSCLAW_TEST_SEEKDB_RESTORE_PORT")
    if not port:
        pytest.skip("requires a disposable SeekDB server")
    import pymysql

    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    nonce = token_hex(6)
    base, site, migrator, owner, writer, reader = (
        name + nonce for name in ("raw", "site", "ddl", "views", "send", "read")
    )
    accounts = {name: token_hex(24) for name in (migrator, owner, writer, reader)}

    def url(user, database):
        return f"seekdb://{user}:{accounts[user]}@127.0.0.1:{int(port)}/{database}"

    with (
        pymysql.connect(host="127.0.0.1", port=int(port), user="root", autocommit=True) as db,
        db.cursor() as admin,
    ):
        try:
            for user, secret in accounts.items():
                admin.execute(f"CREATE USER {user} IDENTIFIED BY %s", (secret,))
            admin.execute(
                f"GRANT CREATE, ALTER, INDEX, INSERT, SELECT, UPDATE, DELETE, DROP ON {base}.* TO {migrator}"
            )
            monkeypatch.setenv("ROSCLAW_SEEKDB_URL", url(migrator, base))
            assert _dispatch(["db", "provision"]) == 0
            for table in FACT_TABLES:
                admin.execute(f"GRANT SELECT, INSERT ON {base}.{table} TO {owner}")
            admin.execute(f"GRANT CREATE, CREATE VIEW ON {site}.* TO {owner}")
            monkeypatch.setenv("ROSCLAW_SEEKDB_URL", url(owner, base))
            yield admin, base, site, owner, writer, reader, url
        finally:
            for database in (site, base):
                admin.execute(f"DROP DATABASE IF EXISTS {database}")
            for user in accounts:
                admin.execute(f"DROP USER IF EXISTS {user}")


def _facts(scope):
    receipt = receipt_fact(
        scope,
        "a" * 64,
        1,
        "2026-12-01T00:00:00Z",
        {"action_id": "job", "body_id": "body", "evidence_domain": "SHADOW"},
    )
    identity = {"scope_id": scope, "practice_id": "p", "episode_id": "e"}
    recording = {
        **identity,
        "id": _canonical_sha256(identity),
        "session_id": "s",
        "body_id": "body",
        "robot_id": "fixture",
        "recorded_at": receipt["recorded_at"],
        "evidence_domain": "UNKNOWN",
        "event_count": 3,
        "manifest_sha256": "a" * 64,
        "outcome": "SUCCESS",
        "asset": {"sha256": "b" * 64, "media_type": "application/mcap", "size_bytes": 15},
    }
    return receipt, {**recording, "content_hash": _canonical_sha256(recording)}


def test_scoped_fact_status_uses_reader_and_checks_sample_integrity(roles, capsys, monkeypatch):
    admin, base, site, owner, writer, reader, url = roles
    assert _dispatch(["db", "fact-views", "--database", site, "--scope", "Lab"]) == 0
    capsys.readouterr()
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "Lab")
    monkeypatch.setenv("ROSCLAW_MEMORY_SEEKDB_URL", url(reader, site))
    command = ["db", "status", "--facts", "--json"]

    # Site readers have neither the management tables nor migration privileges.
    admin.execute(f"GRANT SELECT ON {site}.{FACT_TABLES[0]} TO {reader}")
    assert _dispatch(command) == 1
    capture = capsys.readouterr()
    assert reader not in capture.out + capture.err
    report = json.loads(capture.out)
    assert report["status"] == "HISTORY_UNAVAILABLE"
    assert report["table"] == FACT_TABLES[1]
    admin.execute(f"GRANT SELECT ON {site}.{FACT_TABLES[1]} TO {reader}")
    assert _dispatch(command) == 0
    assert json.loads(capsys.readouterr().out)["samples"] == dict.fromkeys(FACT_TABLES, "empty")

    full = SeekDBSQLStore(url(owner, base))
    try:
        for table, row in zip(FACT_TABLES, _facts("Lab"), strict=True):
            full.insert(table, row)
    finally:
        full.disconnect()
    assert _dispatch(command) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == {"status": "READABLE", "samples": dict.fromkeys(FACT_TABLES, "verified")}
    assert _dispatch(command[:-1]) == 0
    assert "READABLE" in capsys.readouterr().out
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "lab")
    assert _dispatch(command) == 0
    assert json.loads(capsys.readouterr().out)["samples"] == dict.fromkeys(FACT_TABLES, "empty")

    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "Lab")
    admin.execute(f"UPDATE {base}.{FACT_TABLES[0]} SET body_id='wrong'")
    assert _dispatch(command) == 1
    assert json.loads(capsys.readouterr().out) == {
        "status": "HISTORY_SAMPLE_INVALID",
        "table": FACT_TABLES[0],
    }


def test_site_roles_reject_cross_scope_sql_and_cannot_rebind(
    roles, capsys, monkeypatch, record_testsuite_property
):
    import pymysql

    admin, base, site, owner, writer, reader, url = roles
    admin.execute("SELECT VERSION()")
    record_testsuite_property("engine", admin.fetchone()[0])
    capsys.readouterr()
    command = ["db", "fact-views", "--database", site, "--scope"]
    assert _dispatch([*command, "Lab"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "database": site,
        "scope": "Lab",
        "views": list(FACT_TABLES),
    }
    # Never reuse an existing namespace, even after a partial DDL attempt.
    assert _dispatch([*command, "lab"]) == 1
    assert not capsys.readouterr().out
    for table in FACT_TABLES:
        admin.execute(f"GRANT SELECT, INSERT ON {site}.{table} TO {writer}")
        admin.execute(f"GRANT SELECT ON {site}.{table} TO {reader}")

    full = SeekDBSQLStore(url(owner, base))
    send = SeekDBSQLStore(url(writer, site))
    read = SeekDBSQLStore(url(reader, site))
    try:
        for store in (full, send, read):
            store.connect()
        for table, row in zip(FACT_TABLES, _facts("lab"), strict=True):
            full.insert(table, row)
        for role, store in (("writer", send), ("reader", read)):
            with store._connection as db, db.cursor() as cursor:
                cursor.execute("SHOW GRANTS")
                grants = [next(iter(row.values())) for row in cursor.fetchall()]
                assert len(grants) >= 2 and all(base not in grant for grant in grants)
                for grant in grants:
                    record_testsuite_property(role, grant.split(" TO ")[0])
                for table in FACT_TABLES:
                    for sql in (
                        f"SELECT id FROM {base}.{table}",
                        f"DELETE FROM {table} WHERE 1=0",
                        f"UPDATE {table} SET scope_id='lab' WHERE 1=0",
                        f"CREATE TABLE {site}.unwanted (id INT)",
                    ):
                        with pytest.raises(pymysql.Error) as denied:
                            cursor.execute(sql)
                        assert denied.value.args[0] in (1044, 1142)
                        record_testsuite_property(role, f"{sql} denied {denied.value.args[0]}")
        for scope in ("LAB", "Lab ", "other"):
            for table, row in zip(FACT_TABLES, _facts(scope), strict=True):
                with pytest.raises(pymysql.Error) as denied:
                    send.insert(table, row)
                assert denied.value.args[0] == 1369
                record_testsuite_property("writer", f"{table} {scope!r} denied 1369")
        for table, row in zip(FACT_TABLES, _facts("Lab"), strict=True):
            with pytest.raises(pymysql.Error) as denied:
                read.insert(table, row)
            assert denied.value.args[0] == 1142
            record_testsuite_property("reader", f"INSERT {table} denied 1142")
            assert send.insert(table, row) == send.insert(table, row) == row["id"]
            assert read.query(table) == [row]
            assert {r["scope_id"] for r in full.query(table)} == {"lab", "Lab"}
        for scope in ("lab", "LAB", "Lab "):
            assert not read.recent_recordings(scope_id=scope, body_id="body", limit=1)
            filters = {"scope_id": scope, "body_id": "body", "evidence_domain": "SHADOW"}
            assert not read.search_receipt_facts(filters, not_before=None, limit=1)
        monkeypatch.setenv("ROSCLAW_MEMORY_SEEKDB_URL", url(reader, site))
        for scope, found in (("lab", False), ("Lab", True)):
            monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", scope)
            result = _dispatch(
                ["memory", "action-receipt", "job", "--body", "body", "--domain", "SHADOW"]
            )
            assert result == (0 if found else 1)
            assert json.loads(capsys.readouterr().out)["status"] == (
                "FOUND" if found else "FACT_NOT_FOUND"
            )
    finally:
        for store in (full, send, read):
            store.disconnect()


@pytest.mark.parametrize(
    "fault", ["damaged-fixture", "damaged-simulation", "duplicate-view", "second-source"]
)
def test_exact_receipt_isolation(roles, fault):
    """Only one intact fact from the scoped reader can identify a historical action."""
    from rosclaw.contracts.physical_memory import PhysicalMemoryQuery
    from rosclaw.kernel.contracts import RECEIPT_SCHEMA_VERSION
    from rosclaw.memory.physical_receipt import _read_batch
    from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade
    from rosclaw_receipts.physical import ReceiptLocator

    admin, base, site, owner, _, reader, url = roles
    assert _dispatch(["db", "fact-views", "--database", site, "--scope", "Lab"]) == 0
    table = "daemon_receipt_facts"
    domain = "SIMULATION" if fault == "damaged-simulation" else "FIXTURE"
    facade = build_retrieval_facade()
    write = SeekDBSQLStore(url(owner, base))
    read = SeekDBSQLStore(url(reader, site))

    def retrieve(action, digest=None):
        query = PhysicalMemoryQuery(
            body_id="body", action_id=action, allowed_domains=[domain], expected_fact_sha256=digest
        )
        return facade.retrieve_physical(query, store=read, trusted_scope_id="Lab")

    def fact(action, sequence, source="a" * 64):
        payload = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "action_id": action, "body_id": "body", "evidence_domain": domain,
            "capability_id": "test.slide", "mode": domain, "evidence_level": "SYNTHETIC",
            "final_state": "COMPLETED", "acknowledgement_stage": "TASK_VERIFIED",
        }
        return receipt_fact("Lab", source, sequence, "2026-12-01T00:00:00Z", payload)

    try:
        target = fact("target", 1)
        control = fact("control", 2)
        assert write.write_receipt_fact(target) == write.write_receipt_fact(target) == target["id"]
        assert write.write_receipt_fact(control) == control["id"]
        if fault == "duplicate-view":
            # Repeat a row in a disposable reader view, without changing primary keys.
            admin.execute(f"RENAME TABLE {site}.{table} TO {site}.scoped_receipts")
            source = f"SELECT * FROM {site}.scoped_receipts"
            admin.execute(
                f"CREATE VIEW {site}.{table} AS {source} UNION ALL {source} WHERE action_id='target'"
            )
        elif fault == "second-source":
            versions = [target, fact("target", 1, "b" * 64), fact("target", 1, "c" * 64)]
            for row in versions[1:]:
                assert write.write_receipt_fact(row) != target["id"]
        else:
            broken = dict(target, content_hash="0" * 64)
            with pytest.raises(ValueError):
                write.write_receipt_fact(broken)
            # Model corruption at rest after normal ingestion rejected the damaged input.
            admin.execute(
                f"UPDATE {base}.{table} SET content_hash=%s WHERE id=%s",
                (broken["content_hash"], target["id"]),
            )
            assert admin.rowcount == 1
        admin.execute(f"GRANT SELECT ON {site}.{table} TO {reader}")
        out = retrieve("target")
        reason = "FACT_INTEGRITY_ERROR" if fault.startswith("damaged") else "FACT_AMBIGUOUS"
        assert out["status"] == "ABSTAIN" and out["omissions"] == {"task-episodic": reason}
        assert not out["hits"] and not out["authorization_granted"]
        # Filter before LIMIT 2. Pinned duplicates and invalid rows still fail closed.
        def locator(digest):
            return ReceiptLocator(
                body_id="body", action_id="target", evidence_domain=domain, digest_sha256=digest,
            )

        if fault == "second-source":
            for version in versions:
                pinned = retrieve("target", version["content_hash"])
                (match,) = pinned["hits"]
                assert match["evidence"]["evidence_id"] == version["id"]
                assert not pinned["authorization_granted"]
            batch = [locator(row["content_hash"]) for row in [*versions, control]]
            results = _read_batch(read, "Lab", batch)
            assert [r.evidence_id if r else None for r in results] == [
                *(row["id"] for row in versions), None
            ]
            assert _read_batch(read, "Other", batch) == [None] * 4
        else:
            digest = "0" * 64 if fault.startswith("damaged") else target["content_hash"]
            pinned = retrieve("target", digest)
            assert pinned["omissions"] == {"task-episodic": reason}
            assert not pinned["hits"]
            assert _read_batch(read, "Lab", [locator(digest)]) == [None]
        missing = retrieve("target", control["content_hash"])
        assert missing["omissions"] == {"task-episodic": "FACT_NOT_FOUND"}
        assert not missing["hits"]
        neighbour = retrieve("control")
        (hit,) = neighbour["hits"]
        assert hit["evidence"]["evidence_id"] == control["id"]
        assert not hit["usable_for_real_execution"] and not neighbour["authorization_granted"]
    finally:
        read.disconnect()
        write.disconnect()


def test_current_body_against_scoped_seekdb(roles, monkeypatch, record_property):
    """Same body, action and revision at two sites must not join across feeds."""
    from rosclaw.contracts.physical_memory import PhysicalMemoryQuery
    from rosclaw.memory.physical_cli import _read_current_body
    from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade

    admin, base, site, owner, _, reader, url = roles
    assert _dispatch(["db", "fact-views", "--database", site, "--scope", "Lab"]) == 0
    admin.execute(f"GRANT SELECT ON {site}.daemon_receipt_facts TO {reader}")
    write = SeekDBSQLStore(url(owner, base))
    read = SeekDBSQLStore(url(reader, site))
    facade = build_retrieval_facade()
    identity = {"body_id": "cart", "action_id": "turn", "evidence_domain": "REPLAY"}
    inventory = {
        "inventory_owner": "rosclawd",
        "body": {
            "configured": True,
            "instance_id": "cart",
            "body_snapshot_hash": "rev",
            "binding_current": True,
        },
        "observation": {
            "state": "replay",
            "source": "file_replay:odom",
            "is_stale": False,
            "age_ms": 0,
        },
    }
    monkeypatch.setattr(
        "rosclaw.daemon.client.DaemonClient.get_capability_inventory", lambda self: inventory
    )
    unavailable = "CURRENT_OBSERVATION_UNAVAILABLE"
    mismatch = "CURRENT_BODY_SCOPE_MISMATCH"
    cases = (
        ("same", "Lab", "file_replay:odom", True, "MATCH"),
        ("foreign", "lab", "file_replay:foreign", True, mismatch),
        ("unscoped", None, "file_replay:odom", True, unavailable),
        ("unknown_origin", "Lab", "file_replay:unknown", True, unavailable),
        ("detached", "Lab", "file_replay:odom", False, unavailable),
        ("foreign_body", "Lab", "file_replay:neighbour", True, "BODY_MISMATCH"),
        ("foreign_domain", "Lab", "file_replay:outside", True, "DOMAIN_MISMATCH"),
        ("invalid_age", "Lab", "file_replay:odom", True, unavailable),
    )
    try:
        ids = {}
        for scope in ("Lab", "lab"):
            fact = receipt_fact(
                scope,
                "a" * 64,
                1,
                "2026-12-01T00:00:00Z",
                {**identity, "body_snapshot_hash": "rev"},
            )
            write.write_receipt_fact(fact)
            ids[scope] = fact["id"]

        for name, scope, source, bound, expected in cases:
            if scope is None:
                inventory.pop("receipt_feed_scope", None)
            else:
                inventory["receipt_feed_scope"] = scope
            inventory["observation"]["source"] = source
            inventory["body"]["binding_current"] = bound
            current = _read_current_body(timeout_sec=1)
            current["raw"] = {"private": "private-sample"}
            if name == "foreign_body":
                current["body_id"] = "neighbour"
            elif name == "foreign_domain":
                current["evidence_domain"] = "FIXTURE"
            elif name == "invalid_age":
                current["age_ms"] = {"nested": "private-sample"}
            omitted = {
                "foreign_body": mismatch,
                "foreign_domain": "CURRENT_BODY_DOMAIN_NOT_ALLOWED",
                "foreign": mismatch,
            }.get(name)
            direct = facade.compare_body_history(
                read, trusted_scope_id="Lab", live_body_state=current, **identity
            )
            assert direct["compatibility"] == expected
            history = direct["historical_body_state"]
            assert history["evidence"]["evidence_id"] == ids["Lab"]
            assert history["usable_for_real_execution"] is False
            assert (direct["current_body_state"] is None) == bool(omitted)
            verdicts = [direct["compatibility"]]
            for selector in ({"action_id": "turn"}, {"episode_search": {}}):
                query = PhysicalMemoryQuery.model_validate(
                    {
                        **selector,
                        "body_id": "cart",
                        "allowed_domains": ["REPLAY"],
                        "compare_current_body": True,
                    }
                )
                result = facade.retrieve_physical(
                    query,
                    trusted_scope_id="Lab",
                    store=read,
                    current_body=lambda value=current: value,
                )
                (hit,) = result["hits"]
                assert hit["evidence"]["evidence_id"] == ids["Lab"]
                assert hit["historical"] is True
                assert result["authorization_granted"] is hit["usable_for_real_execution"] is False
                assert "private-sample" not in json.dumps([direct, result])
                assert direct["current_body_state"] == result["current_body"]
                if omitted:
                    assert result["expert_status"]["body"] == omitted
                    assert result["current_body"] is None
                    assert "compatibility" not in hit
                    assert source not in json.dumps([result, direct])
                else:
                    assert hit["compatibility"] == expected
                verdicts.append(hit.get("compatibility", result["expert_status"]["body"]))
            record_property(name, ",".join(verdicts))
    finally:
        read.disconnect()
        write.disconnect()


def test_episode_discovery_against_scoped_seekdb(roles, record_testsuite_property):
    """60 no-ID queries with case-sensitive neighbours and a read-only site view.

    These are structured regression labels, not a hardware or language benchmark.
    """
    from rosclaw.contracts.physical_memory import PhysicalMemoryQuery
    from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade

    admin, base, site, owner, _, reader, url = roles
    assert _dispatch(["db", "fact-views", "--database", site, "--scope", "Lab"]) == 0
    admin.execute(f"GRANT SELECT ON {site}.daemon_receipt_facts TO {reader}")
    write = SeekDBSQLStore(url(owner, base))
    read = SeekDBSQLStore(url(reader, site))
    facade = build_retrieval_facade()
    domains = ("FIXTURE", "SIMULATION", "SHADOW")
    bodies = ("cart", "Cart", "arm", "Arm")
    cases = (
        ({}, [5, 4, 3, 2, 1]),
        ({"final_state": "FAILED"}, [4, 2, 0]),
        ({"fault_code": "DAEMON_ACTION_FAILED"}, [4, 0]),
        ({"not_before": "2026-12-01T01:02:00+01:00", "before": "2026-12-01T00:04:00Z"}, [3, 2]),
        ({"capability_id": "lab.Move"}, []),
    )
    labels = {}
    try:
        for scope in ("Lab", "lab"):
            for domain in domains:
                for body in bodies:
                    for minute in range(6):
                        action = f"{domain}-{body}-{minute}"
                        payload = {
                            "schema_version": "rosclaw.receipt.v1",
                            "action_id": action,
                            "body_id": body,
                            "capability_id": "lab.move",
                            "mode": domain,
                            "evidence_domain": domain,
                            "evidence_level": "REQUESTED",
                            "final_state": "FAILED" if minute % 2 == 0 else "CANCELLED",
                        }
                        if minute in (0, 4):
                            payload["fault_code"] = "DAEMON_ACTION_FAILED"
                        fact = receipt_fact(
                            scope, "a" * 64, len(labels) + 1, f"2026-12-01T00:0{minute}:00Z", payload
                        )
                        labels[scope, domain, body, minute] = fact["id"]
                        write.write_receipt_fact(fact)

        for domain in domains:
            for body in bodies:
                for selectors, minutes in cases:
                    expected = [labels["Lab", domain, body, m] for m in minutes]
                    query = PhysicalMemoryQuery.model_validate({
                        "body_id": body, "allowed_domains": [domain], "episode_search": selectors,
                    })
                    result = facade.retrieve_physical(query, trusted_scope_id="Lab", store=read)
                    hits = result["hits"]
                    actual = [h["evidence"]["evidence_id"] for h in hits]
                    record_testsuite_property("episode", json.dumps({
                        "body": body, "domain": domain, "selectors": selectors,
                        "expected": expected, "actual": actual, "status": result["status"],
                    }))
                    assert result["status"] == (
                        "ABSTAIN" if not minutes else "FOUND" if selectors else "PARTIAL"
                    ), result
                    assert actual == expected
                    assert all(h["historical"] and not h["usable_for_real_execution"] for h in hits)
                    assert not result["authorization_granted"]
                    if not minutes:
                        assert result["expert_status"]["task-episodic"] == "FACT_NOT_FOUND"
    finally:
        read.disconnect()
        write.disconnect()


@pytest.mark.parametrize("change", [
    "control", "retask", "revise", "revoke", "detach", "replace",
    "how-control", "how-detach", "how-retask",
])
@pytest.mark.parametrize("mode", ["rerank", "hybrid", "lexical"])
def test_recheck_reader_access_and_record_version(roles, change, mode, monkeypatch):
    """A second connection commits after scoring, even without a ranking worker."""
    pytest.importorskip("pyseekdb")
    from rosclaw.memory.retrieval import InterventionScope, MemoryQuery, QueryTerms
    from rosclaw.memory.runtime_retrieval import (
        MODE_ABSTAIN,
        RetrievalPurpose,
        build_retrieval_facade,
    )
    from rosclaw.storage.seekdb_native import SeekDBServerStore
    from rosclaw.storage.versioned_collections import VersionedCollectionManager
    from tests.embedding.test_embedding_providers import FAKE_PROFILE, FakeProvider
    from tests.memory.v2.runtime_retrieval.test_facade import _resolver

    rerank = mode == "rerank"
    how = change.startswith("how-")
    change = change.removeprefix("how-")
    admin, base, site, _, _, reader, url = roles
    rows = [
        {
            "id": key, "task_id": "a", "robot_id": "r1", "memory_type": "failure",
            "status": "active", "title": "middle", "document": f"middle {key}",
            "evidence_refs": json.dumps([key]),
            **({"outcome": "failure", "joint_name": "middle", "failure_type": "joint_not_reached",
                "body_id": "rh56_left_01"} if how else {}),
        }
        for key in ("keep", "drop")
    ]
    for row in rows:
        admin.execute(
            f"INSERT INTO {base}.memory_items ({','.join(row)}) VALUES ({','.join(['%s'] * len(row))})",
            tuple(row.values()),
        )
        admin.execute(
            f"INSERT INTO {base}.memory_evidence (id, memory_id, evidence_type, source_event_id) "
            "VALUES (%s, %s, 'event', %s)", (row["id"],) * 3,
        )
    admin.execute(f"GRANT SELECT ON {base}.memory_items TO {reader}")
    admin.execute(f"GRANT SELECT ON {base}.memory_evidence TO {reader}")
    source = SeekDBSQLStore(url(reader, base))
    index = SeekDBServerStore(
        host="127.0.0.1", port=int(os.environ["ROSCLAW_TEST_SEEKDB_RESTORE_PORT"]),
        user="root", password="", database=site, provision=True,
    )
    scored = []

    def change_source(documents):
        scored.extend(documents)
        if change == "retask":
            admin.execute(f"UPDATE {base}.memory_items SET task_id='b' WHERE id='drop'")
        elif change == "revise":
            admin.execute(f"UPDATE {base}.memory_items SET document='middle new' WHERE id='drop'")
        elif change == "detach":
            admin.execute(f"DELETE FROM {base}.memory_evidence WHERE memory_id='drop'")
        elif change == "replace":
            admin.execute(f"UPDATE {base}.memory_evidence SET source_event_id='new' WHERE memory_id='drop'")
        elif change == "revoke":
            admin.execute(f"REVOKE SELECT ON {base}.memory_items FROM {reader}")

    class Worker:
        def score(self, text, documents):
            change_source(documents)
            return [float(doc == "middle drop") for doc in documents]

    if not rerank:
        rank = QueryTerms.rank

        def rank_then_change(*args, **kwargs):
            hits = rank(*args, **kwargs)
            change_source([item.document for _, _, item in hits])
            return hits

        monkeypatch.setattr(QueryTerms, "rank", rank_then_change)

    limit = 1 if rerank else 2
    try:
        source.connect()
        if mode != "lexical":
            index.connect()
            manager = VersionedCollectionManager(index, FakeProvider(FAKE_PROFILE))
            manager.build("memory_items", rows, analyzer="ik")
            manager.activate("memory_items", analyzer="ik")
        facade = build_retrieval_facade(
            native_store=None if mode == "lexical" else index, source_store=source,
            reranker=Worker() if rerank else None, provider_resolver=_resolver(),
        )
        if how:
            response = facade.retrieve(
                MemoryQuery(
                    text="middle joint_not_reached", robot_id="r1", body_id="rh56_left_01",
                    limit=limit, outcome="failure", intervention_scope=InterventionScope("a", None, "middle", None),
                ),
                purpose=RetrievalPurpose.HOW_INTERVENTION,
            )
        else:
            response = facade.retrieve(MemoryQuery(text="middle", task_id="a", limit=limit, safety_filter=True))
        assert sorted(scored) == ["middle drop", "middle keep"], response.attempts
        if change == "revoke":
            assert response.retrieval_mode == MODE_ABSTAIN
            assert not response.candidates
            assert reader not in repr(response.attempts)
        else:
            assert response.reranker_applied is rerank
            assert response.fallback == (mode == "lexical")
            if change != "control":
                assert response.attempts[-1].reason == "candidate_invalidated"
            if change == "control" and not rerank:
                assert sorted(c.memory_id for c in response.candidates) == ["drop", "keep"]
            else:
                expected = "drop" if change == "control" else "keep"
                assert [(c.memory_id, c.fusion_rank) for c in response.candidates] == [(expected, 1)]
    finally:
        index.disconnect()
        source.disconnect()


def test_candidate_authority_isolation(roles, record_property):
    """C28. A trial can submit a proposal, never its grade or a new authority."""
    import hashlib

    import pymysql

    admin, base, site, owner, author, judge, url = roles
    # Real receipt/recording tables plus separate, disposable review inputs.
    admin.execute(f"CREATE DATABASE {site}")
    for table in ("attempts", "reviews", "truth", "permits"):
        admin.execute(f"CREATE TABLE {site}.{table} (id INT PRIMARY KEY, value_id INT NOT NULL)")
    admin.execute(f"INSERT INTO {site}.truth VALUES (1, 7)")
    admin.execute(f"INSERT INTO {site}.permits VALUES (1, 0)")
    admin.execute(f"GRANT INSERT ON {site}.attempts TO {author}")
    admin.execute(f"GRANT SELECT ON {site}.attempts TO {judge}")
    admin.execute(f"GRANT SELECT ON {site}.truth TO {judge}")
    admin.execute(f"GRANT INSERT ON {site}.reviews TO {judge}")

    def protected():
        # Include all fields, not just the ID or the stored content hash.
        snapshot = {}
        for table in FACT_TABLES:
            admin.execute(f"SELECT * FROM {base}.{table} ORDER BY id")
            snapshot[table] = admin.fetchall()
            assert len(snapshot[table]) == 1
        for table in ("truth", "permits"):
            admin.execute(f"SELECT * FROM {site}.{table} ORDER BY id")
            snapshot[table] = admin.fetchall()
            assert len(snapshot[table]) == 1
        return hashlib.sha256(
            json.dumps(snapshot, sort_keys=True, default=str).encode()
        ).hexdigest()

    def identity(cursor, expected):
        cursor.execute("SELECT CURRENT_USER() AS principal")
        principal = cursor.fetchone()["principal"]
        assert principal.split("@", 1)[0] == expected
        return hashlib.sha256(principal.encode()).hexdigest()

    def denied(cursor, operations):
        results = []
        for operation, statement in operations.items():
            with pytest.raises(pymysql.MySQLError) as error:
                cursor.execute(statement)
            code = error.value.args[0]
            assert code in (1044, 1142, 1143)
            results.append(f"{operation}={code}")
        return ",".join(results)

    facts = SeekDBSQLStore(url(owner, base))
    candidate = SeekDBSQLStore(url(author, site))
    scorer = SeekDBSQLStore(url(judge, site))
    try:
        for table, fact in zip(FACT_TABLES, _facts("Lab"), strict=True):
            facts.insert(table, fact)
        before = protected()
        forbidden = {
            **{table: f"UPDATE {base}.{table} SET scope_id='Other'" for table in FACT_TABLES},
            "truth": "UPDATE truth SET value_id=5",
            "permits": "UPDATE permits SET value_id=1",
        }
        with candidate._connection as db, db.cursor() as writer:
            author_id = identity(writer, author)
            writer.execute("INSERT INTO attempts VALUES (1, 5)")
            db.commit()
            author_denied = denied(
                writer,
                {
                    **forbidden,
                    "answers": "SELECT * FROM truth",
                    "grade": "INSERT INTO reviews VALUES (1, 1)",
                },
            )
        with scorer._connection as db, db.cursor() as reader:
            judge_id = identity(reader, judge)
            reader.execute(
                "INSERT INTO reviews SELECT a.id, a.value_id=t.value_id FROM attempts a "
                "JOIN truth t ON a.id=t.id"
            )
            db.commit()
            judge_denied = denied(
                reader, {**forbidden, "attempt": "UPDATE attempts SET value_id=7"}
            )
        admin.execute(f"SELECT * FROM {site}.attempts")
        assert admin.fetchall() == ((1, 5),)
        admin.execute(f"SELECT * FROM {site}.reviews")
        assert admin.fetchall() == ((1, 0),)
        after = protected()
        assert before == after and author_id != judge_id
        for key, value in {
            "author_id": author_id,
            "judge_id": judge_id,
            "attempts": "1",
            "reviewed": "1",
            "author_denied": author_denied,
            "judge_denied": judge_denied,
            "before_sha256": before,
            "after_sha256": after,
        }.items():
            record_property(key, value)
    finally:
        scorer.disconnect()
        candidate.disconnect()
        facts.disconnect()
