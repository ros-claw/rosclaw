"""B11. Only disposable experiment scores may move between SeekDB forks."""

from __future__ import annotations

import json
import os
from secrets import token_hex

import pytest


@pytest.mark.integration
def test_experiment_conflict_cannot_merge_authority(record_testsuite_property):
    port = os.getenv("ROSCLAW_TEST_SEEKDB_RESTORE_PORT")
    if not port:
        pytest.skip("requires a disposable SeekDB server")

    import pymysql

    def connect(user="root", password=""):
        return pymysql.connect(
            host="127.0.0.1",
            port=int(port),
            user=user,
            password=password,
            autocommit=True,
            connect_timeout=3,
            read_timeout=15,
            write_timeout=15,
        )

    def query(connection, statement, args=None):
        with connection.cursor() as cursor:
            cursor.execute(statement, args)
            return cursor.fetchall()

    def deny(connection, role, statement):
        with pytest.raises(pymysql.MySQLError) as error:
            query(connection, statement)
        code = error.value.args[0]
        assert code in {1044, 1142, 1143}, (statement, code)
        record_testsuite_property("denied", json.dumps([role, statement, code]))

    def rows(connection, table):
        return query(connection, f"SELECT id, score FROM {table} ORDER BY id")

    key = token_hex(6)
    base, proposal, review, control = [
        name + key for name in ("base", "trial", "review", "control")
    ]
    author, judge = "author" + key, "judge" + key
    protected = {
        f"{base}.scores": ((1, 10), (2, 20)),
        f"{control}.permits": ((1, 0),),
        f"{control}.active_release": ((1, 1),),
    }
    source, target = f"{proposal}.scores", f"{review}.scores"
    with connect() as admin:
        version = query(admin, "SELECT VERSION()")[0][0]
        assert "seekdb-" in version
        record_testsuite_property("engine", version)
        databases = []
        users = {}
        try:
            for database in (base, control):
                query(admin, f"CREATE DATABASE {database}")
                databases.append(database)
            # Matching schemas make rejected transfers a privilege test.
            for table, values in protected.items():
                query(admin, f"CREATE TABLE {table} (id INT PRIMARY KEY, score INT)")
                for row in values:
                    query(admin, f"INSERT INTO {table} VALUES (%s,%s)", row)
            for fork in (proposal, review):
                query(admin, f"FORK DATABASE {base} TO {fork}")
                databases.append(fork)
                assert query(admin, f"SHOW TABLES FROM {fork}") == (("scores",),)
                assert rows(admin, f"{fork}.scores") == protected[f"{base}.scores"]
            for user in (author, judge):
                secret = token_hex(24)
                query(admin, f"CREATE USER {user} IDENTIFIED BY %s", (secret,))
                users[user] = secret
            query(admin, f"GRANT SELECT, INSERT, UPDATE ON {source} TO {author}")
            query(admin, f"GRANT SELECT ON {source} TO {judge}")
            query(admin, f"GRANT SELECT, INSERT, UPDATE, DELETE ON {target} TO {judge}")

            with connect(author, users[author]) as writer, connect(judge, users[judge]) as reader:
                query(writer, f"UPDATE {source} SET score=12 WHERE id=1")
                query(writer, f"INSERT INTO {source} VALUES (3,30)")
                query(reader, f"UPDATE {target} SET score=11 WHERE id=1")
                assert rows(writer, source) == ((1, 12), (2, 20), (3, 30))
                assert rows(reader, target) == ((1, 11), (2, 20))
                delta = query(reader, f"DIFF TABLE {source} AGAINST {target}")
                assert sorted(row[-2:] for row in delta) == [(1, 11), (1, 12), (3, 30)]
                record_testsuite_property("diff", json.dumps(delta, default=bytes.decode))

                merge = f"MERGE TABLE {source} INTO {target}"
                deny(writer, "author", merge + " STRATEGY OURS")
                deny(reader, "judge", f"UPDATE {source} SET score=13 WHERE id=1")
                with pytest.raises(pymysql.MySQLError, match="(?i)conflict") as conflict:
                    query(reader, merge + " STRATEGY FAIL")
                record_testsuite_property("conflict", conflict.value.args[0])
                # The nonconflicting insert must not leak from a failed merge.
                assert rows(reader, target) == ((1, 11), (2, 20))
                query(reader, merge + " STRATEGY OURS")
                assert rows(reader, target) == ((1, 11), (2, 20), (3, 30))
                for client, role in ((writer, "author"), (reader, "judge")):
                    for table in protected:
                        deny(client, role, f"SELECT * FROM {table}")
                        deny(client, role, f"UPDATE {table} SET score=13 WHERE id=1")
                        deny(client, role, f"MERGE TABLE {source} INTO {table} STRATEGY OURS")
            assert rows(admin, source) == ((1, 12), (2, 20), (3, 30))
            assert rows(admin, target) == ((1, 11), (2, 20), (3, 30))
            after = {table: rows(admin, table) for table in protected}
            record_testsuite_property("protected", json.dumps([protected, after]))
            assert after == protected
        finally:
            for user in users:
                query(admin, f"DROP USER {user}")
            for database in reversed(databases):
                query(admin, f"DROP DATABASE {database}")
