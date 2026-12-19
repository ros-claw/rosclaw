"""0901 体验探讨 P0-1 红测试：artifact CLI 必须经 `rosclaw` 入口可达。

0901 实证：`rosclaw artifact open art_xxx` 打顶层帮助——artifact
list/open/export 只在 rosclaw-agentd 可达，entrypoint dispatch 链
没有 artifact 分支。R0-4 的测试只测 handler 函数（假绿），从没在
`rosclaw` 入口跑过 subprocess。

硬 Gate B（文档 §十二）：真实入口 subprocess 下——
- `rosclaw artifact list` 不打顶层帮助（不回落 legacy parser）；
- `rosclaw artifact path <id>` 输出绝对路径（SSH/脚本可用）；
- `rosclaw artifact open <id>` 不打帮助（无显示环境打路径）；
- `rosclaw artifact export <id> <dest>` 复制且 sha256 一致；
- `rosclaw artifact show <id>` 显示类型/大小/任务/血缘。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest


def _make_artifact(
    home: Path,
    *,
    content: bytes = b"rosclaw-0901-artifact-payload" * 8,
    producer: str = "kernel:test",
) -> tuple[str, Path, str]:
    """Populate the last Native artifact schema without a live task writer."""
    import sqlite3
    from contextlib import closing
    from uuid import uuid4

    db_path = home / "agentd" / "missions.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    payload = home / "demo.bin"
    payload.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    artifact_id = "art_" + uuid4().hex[:24]
    snapshot = home / artifact_id / payload.name
    snapshot.parent.mkdir()
    snapshot.write_bytes(content)
    snapshot.chmod(0o400)
    metadata = {"role": "report", "source_path": str(payload), "payload_storage": "owned_snapshot_v1"}
    schema = Path(__file__).parents[1] / "fixtures" / "legacy_tasks.sql"
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executescript(schema.read_text())
        conn.execute(
            "INSERT INTO artifacts (artifact_id,task_id,path,media_type,sha256,size_bytes,"
            "producer,metadata_json,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (artifact_id, "task_1", str(snapshot), "application/octet-stream", digest,
             len(content), producer, json.dumps(metadata), "2026-08-21T00:00:00Z"),
        )
    return artifact_id, payload, digest


def _run(home: Path, *argv: str) -> subprocess.CompletedProcess:
    import os

    return subprocess.run(
        [sys.executable, "-m", "rosclaw.entrypoint", *argv],
        capture_output=True, text=True, timeout=60,
        env={**os.environ, "ROSCLAW_HOME": str(home)},
    )


@pytest.mark.parametrize(
    "link", ["agentd", "missions.db", "missions.db-wal", "missions.db-shm", "missions.db-journal"]
)
def test_legacy_artifact_reader_refuses_linked_missions(tmp_path, link):
    artifact_id, _, _ = _make_artifact(tmp_path)
    path = tmp_path / "agentd"
    if link != "agentd":
        path = path / link
    original = tmp_path / "other"
    if path.exists():
        path.rename(original)
    else:
        original.touch()
    path.symlink_to(original)
    result = _run(tmp_path, "artifact", "show", artifact_id, "--json")
    assert result.returncode == 3
    assert "ARTIFACT_LEDGER_UNAVAILABLE" in result.stderr
    assert not result.stdout


def test_historical_artifacts_only_read_committed_wal(tmp_path):
    import sqlite3
    from contextlib import closing

    artifact_id, _, _ = _make_artifact(tmp_path)
    db = tmp_path / "agentd" / "missions.db"
    with closing(sqlite3.connect(db)) as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("UPDATE artifacts SET producer = 'committed'")
        con.commit()
        con.execute("UPDATE artifacts SET producer = 'not-committed'")
        before = db.read_bytes(), db.with_suffix(".db-wal").read_bytes()
        result = _run(tmp_path, "artifact", "show", artifact_id, "--json")
        assert result.returncode == 0
        assert json.loads(result.stdout)["producer"] == "committed"
        assert before == (db.read_bytes(), db.with_suffix(".db-wal").read_bytes())


def test_absent_or_damaged_mission_archive_cannot_start_a_writer(tmp_path):
    db = tmp_path / "agentd" / "missions.db"
    result = _run(tmp_path, "artifact", "list", "--json")
    assert result.returncode == 0 and not db.parent.exists()
    db.parent.mkdir()
    db.write_bytes(b"corrupt archive")
    result = _run(tmp_path, "artifact", "list", "--json")
    assert result.returncode == 3 and not result.stdout
    assert "ARTIFACT_LEDGER_UNAVAILABLE" in result.stderr
    assert "Traceback" not in result.stderr
    assert db.read_bytes() == b"corrupt archive"


def test_artifact_table_with_unrecognized_columns_is_not_an_empty_result(tmp_path):
    import sqlite3
    from contextlib import closing

    db = tmp_path / "agentd" / "missions.db"
    db.parent.mkdir()
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE artifacts (artifact_id TEXT, created_at TEXT)")
        conn.execute("INSERT INTO artifacts VALUES ('art_1', '2026-12-12')")
        conn.commit()
    result = _run(tmp_path, "artifact", "list", "--json")
    assert result.returncode == 3 and not result.stdout
    assert "ARTIFACT_LEDGER_UNAVAILABLE" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.fixture
def typed_artifact(tmp_path, request):
    content = getattr(request, "param", b'{"report":"original"}\n')
    artifact_id, source, _ = _make_artifact(
        tmp_path,
        content=content,
        producer="model:rosclaw_artifact_register",
    )
    shown = json.loads(_run(tmp_path, "artifact", "show", artifact_id, "--json").stdout)
    schema = tmp_path / "schema.json"
    schema.write_bytes(
        b'{"type":"object","required":["report"],"properties":{"report":{"type":"string"}},'
        b'"additionalProperties":false}'
    )
    options = {
        "--schema": str(schema),
        "--schema-sha256": hashlib.sha256(schema.read_bytes()).hexdigest(),
        "--expect-task": shown["task_id"],
        "--expect-revision": str(shown["revision"]),
        "--expect-role": shown["role"],
    }
    dest = tmp_path / "out" / "report.json"
    return artifact_id, source, Path(shown["path"]), schema, content, options, dest


def _typed_export(home, artifact_id, dest, options):
    return _run(home, "artifact", "export", artifact_id, str(dest),
                *(part for option in options.items() for part in option))


def test_typed_export_binds_ledger_scope_and_exact_schema_bytes(tmp_path, typed_artifact):
    artifact_id, source, snapshot, _, content, opts, dest = typed_artifact
    source.write_bytes(b'{"report":"changed!"}\n')
    db_path = tmp_path / "agentd" / "missions.db"
    before = db_path.read_bytes()
    result = _typed_export(tmp_path, artifact_id, dest, opts)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt == {
        "artifact_id": artifact_id,
        "task_id": opts["--expect-task"],
        "revision": 1,
        "role": "report",
        "producer": "model:rosclaw_artifact_register",
        "artifact_digest": "sha256:" + hashlib.sha256(content).hexdigest(),
        "schema_digest": "sha256:" + opts["--schema-sha256"],
        "path": str(dest),
    }
    assert dest.read_bytes() == content == snapshot.read_bytes()
    assert not dest.samefile(snapshot)
    assert db_path.read_bytes() == before


@pytest.mark.parametrize(
    ("field", "other"),
    [("--expect-task", "other-task"), ("--expect-revision", "2"), ("--expect-role", "diagnostic")],
)
def test_typed_export_rejects_scope_mismatch_before_destination(tmp_path, typed_artifact, field, other):
    artifact_id, _, _, _, _, opts, dest = typed_artifact
    result = _typed_export(tmp_path, artifact_id, dest, {**opts, field: other})
    assert result.returncode == 3
    assert "ARTIFACT_SCHEMA_SCOPE_MISMATCH" in result.stderr
    assert not dest.parent.exists()


@pytest.mark.parametrize(
    ("typed_artifact", "schema_json", "error"),
    [
        (
            b"9007199254740992.0",
            b'{"minimum":9007199254740993.0}',
            "ARTIFACT_SCHEMA_VALIDATION_FAILED",
        ),
        (b"1e-999", b'{"const":0}', "ARTIFACT_SCHEMA_VALIDATION_FAILED"),
        (b"1.000000000000000001", b'{"const":1}', "ARTIFACT_SCHEMA_VALIDATION_FAILED"),
        (b"1.000000000000000001", b'{"enum":[1]}', "ARTIFACT_SCHEMA_VALIDATION_FAILED"),
        (b"1.0", b'{"type":"integer"}', "ARTIFACT_SCHEMA_VALIDATION_FAILED"),
        (b"0e999999999", b'{"const":0}', "ARTIFACT_JSON_INVALID"),
        (b"0.0" + b"0" * 5000, b'{"const":0}', "ARTIFACT_JSON_INVALID"),
        (b"0", b'{"const":0e999999999}', "ARTIFACT_SCHEMA_INVALID"),
    ],
    indirect=["typed_artifact"],
)
def test_typed_export_rejects_inexact_or_unbounded_numbers(
    tmp_path, typed_artifact, schema_json, error
):
    artifact_id, _, _, schema, _, opts, dest = typed_artifact
    schema.write_bytes(schema_json)
    opts["--schema-sha256"] = hashlib.sha256(schema_json).hexdigest()
    db_path = tmp_path / "agentd" / "missions.db"
    before = db_path.read_bytes()
    result = _typed_export(tmp_path, artifact_id, dest, opts)
    assert result.returncode == 3, result
    assert error in result.stderr, result
    assert not dest.parent.exists()
    assert db_path.read_bytes() == before


@pytest.mark.parametrize(
    ("typed_artifact", "schema_json"),
    [
        (b"9007199254740993.00\n", b'{"type":"number","minimum":9007199254740993.0}'),
        (b"1e-999\n", b'{"enum":[1e-999]}'),
        (b"1\n", b'{"type":"integer","const":1.0}'),
        (b"[1]\n", b'{"items":{"type":"integer"},"minItems":1.0}'),
    ],
    indirect=["typed_artifact"],
)
def test_typed_export_accepts_exact_numbers_without_rewriting_bytes(
    tmp_path, typed_artifact, schema_json
):
    artifact_id, _, _, schema, content, opts, dest = typed_artifact
    schema.write_bytes(schema_json)
    opts["--schema-sha256"] = hashlib.sha256(schema_json).hexdigest()
    result = _typed_export(tmp_path, artifact_id, dest, opts)
    assert result.returncode == 0, result
    assert dest.read_bytes() == content


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ("schema-drift", "ARTIFACT_SCHEMA_DIGEST_MISMATCH"),
        ("schema-invalid", "ARTIFACT_SCHEMA_INVALID"),
        ("remote-ref", "ARTIFACT_SCHEMA_UNSUPPORTED"),
        ("not-matching", "ARTIFACT_SCHEMA_VALIDATION_FAILED"),
        ("snapshot-drift", "ARTIFACT_PAYLOAD_CHANGED"),
        ("symlink", "ARTIFACT_SCHEMA_UNAVAILABLE"),
        ("parent-symlink", "ARTIFACT_SCHEMA_UNAVAILABLE"),
        ("fifo", "ARTIFACT_SCHEMA_UNAVAILABLE"),
        ("schema-limit", "ARTIFACT_SCHEMA_TOO_LARGE"),
        ("partial", "ARTIFACT_SCHEMA_SCOPE_REQUIRED"),
    ],
)
def test_typed_export_rejects_changed_or_unsafe_evidence_before_destination(
    tmp_path, typed_artifact, change, code,
):
    artifact_id, _, snapshot, schema, content, opts, dest = typed_artifact
    if change == "schema-drift":
        schema.write_bytes(schema.read_bytes().replace(b"report", b"hidden"))
    elif change in {"schema-invalid", "remote-ref", "not-matching"}:
        schema.write_bytes({
            "schema-invalid": b'{"type":"object","type":"object"}',
            "remote-ref": b'{"properties":{"report":{"$ref":"https://invalid.example/s.json"}}}',
            "not-matching": b'{"type":"object","required":["secret-key"]}',
        }[change])
        opts["--schema-sha256"] = hashlib.sha256(schema.read_bytes()).hexdigest()
    elif change == "snapshot-drift":
        snapshot.chmod(0o600)
        snapshot.write_bytes(content.replace(b"original", b"modified"))
    elif change == "symlink":
        origin = schema.with_name("schema-origin.json")
        schema.rename(origin)
        schema.symlink_to(origin)
    elif change == "parent-symlink":
        alias = tmp_path / "alias"
        alias.symlink_to(tmp_path, target_is_directory=True)
        opts["--schema"] = str(alias / schema.name)
    elif change == "fifo":
        import os

        schema.unlink()
        os.mkfifo(schema)
    elif change == "schema-limit":
        schema.write_bytes(b" " * (64 * 1024 + 1))
    else:
        del opts["--schema-sha256"]
    before = (tmp_path / "agentd" / "missions.db").read_bytes()
    result = _typed_export(tmp_path, artifact_id, dest, opts)
    assert result.returncode == (2 if change == "partial" else 3), result
    assert code in result.stderr, result
    assert "secret-key" not in result.stderr
    assert not dest.parent.exists()
    assert (tmp_path / "agentd" / "missions.db").read_bytes() == before


def test_typed_export_requires_owned_snapshot_and_bounded_payload(tmp_path, typed_artifact):
    import sqlite3
    from contextlib import closing

    artifact_id, source, _, _, _, opts, dest = typed_artifact
    db_path = tmp_path / "agentd" / "missions.db"
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "UPDATE artifacts SET path = ?, metadata_json = ? WHERE artifact_id = ?",
            (str(source), '{"role":"report"}', artifact_id),
        )
    result = _typed_export(tmp_path, artifact_id, dest, opts)
    assert result.returncode == 3 and "ARTIFACT_SCHEMA_SNAPSHOT_REQUIRED" in result.stderr
    oversized_id, _, _ = _make_artifact(tmp_path, content=b" " * (256 * 1024 + 1))
    shown = json.loads(_run(tmp_path, "artifact", "show", oversized_id, "--json").stdout)
    opts["--expect-task"] = shown["task_id"]
    result = _typed_export(tmp_path, oversized_id, dest, opts)
    assert result.returncode == 3 and "ARTIFACT_SCHEMA_PAYLOAD_TOO_LARGE" in result.stderr
    assert not dest.parent.exists()


class TestArtifactCliReachable:
    def test_list_not_top_level_help(self, tmp_path: Path) -> None:
        _make_artifact(tmp_path)
        result = _run(tmp_path, "artifact", "list")
        assert "usage: rosclaw" not in result.stdout, (
            f"artifact list 回落到顶层帮助（dispatch 缺失）：{result.stdout[:200]}"
        )
        assert "demo.bin" in result.stdout, result.stdout

    def test_path_prints_absolute_path(self, tmp_path: Path) -> None:
        artifact_id, payload, _ = _make_artifact(tmp_path)
        result = _run(tmp_path, "artifact", "path", artifact_id)
        assert result.returncode == 0, result.stderr
        assert len(result.stdout.splitlines()) == 1
        snapshot = Path(result.stdout.strip())
        assert snapshot.is_absolute() and snapshot != payload
        assert snapshot.read_bytes() == payload.read_bytes()
        assert not snapshot.samefile(payload)
        shown = _run(tmp_path, "artifact", "show", artifact_id, "--json")
        view = json.loads(shown.stdout)
        assert view["path"] == str(snapshot) and view["source_path"] == str(payload)
        assert view["revision"] == 1
        assert view["producer"] == "kernel:test"
        assert view["role"] == "report"
        assert view["payload_storage"] == "owned_snapshot_v1"

    def test_path_rejects_same_length_payload_mutation(self, tmp_path: Path) -> None:
        artifact_id, source, _ = _make_artifact(tmp_path)
        listed = _run(tmp_path, "artifact", "show", artifact_id, "--json")
        snapshot = Path(json.loads(listed.stdout)["path"])
        source.unlink()
        snapshot.chmod(0o600)
        snapshot.write_bytes(b"X" * snapshot.stat().st_size)
        result = _run(tmp_path, "artifact", "path", artifact_id)
        assert result.returncode == 3
        assert not result.stdout
        assert "ARTIFACT_PAYLOAD_CHANGED" in result.stderr

    def test_open_never_prints_help(self, tmp_path: Path) -> None:
        artifact_id, _payload, _ = _make_artifact(tmp_path)
        result = _run(tmp_path, "artifact", "open", artifact_id)
        assert "usage: rosclaw" not in result.stdout, result.stdout[:200]
        # 无显示环境：打路径（SSH 一等）。
        snapshot = _run(tmp_path, "artifact", "path", artifact_id).stdout.strip()
        assert snapshot in result.stdout, result.stdout

    def test_export_digest_consistent(self, tmp_path: Path) -> None:
        artifact_id, _payload, digest = _make_artifact(tmp_path)
        dest = tmp_path / "export" / "out.bin"
        result = _run(tmp_path, "artifact", "export", artifact_id, str(dest))
        assert result.returncode == 0, result.stderr
        assert dest.exists()
        assert hashlib.sha256(dest.read_bytes()).hexdigest() == digest

    def test_show_details(self, tmp_path: Path) -> None:
        artifact_id, payload, digest = _make_artifact(tmp_path)
        result = _run(tmp_path, "artifact", "show", artifact_id)
        assert result.returncode == 0, result.stderr
        assert artifact_id in result.stdout
        assert f"sha256:{digest}" in result.stdout, result.stdout
        assert str(payload) in result.stdout


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
