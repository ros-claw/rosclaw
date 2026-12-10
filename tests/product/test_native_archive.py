from __future__ import annotations

import hashlib
import json
import sqlite3
import stat
from pathlib import Path
from zipfile import ZipFile

from rosclaw.entrypoint import _dispatch


def test_export_preserves_transcript_bytes_without_copying_credentials(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    home = tmp_path / "legacy"
    sessions = home / "agent" / "sessions"
    (sessions / "workspace").mkdir(parents=True)
    transcript = sessions / "workspace" / "old.jsonl"
    original = b'{"type":"session","id":"old"}\nunfinished line\n'
    transcript.write_bytes(original)
    (home / "agent" / "auth.json").write_text("credential", encoding="utf-8")
    (sessions / "workspace" / "linked.jsonl").symlink_to(home / "agent" / "auth.json")
    output = tmp_path / "archive.zip"
    monkeypatch.setenv("ROSCLAW_HOME", str(home))

    args = ["migrate", "export-native-sessions", "--output", str(output)]
    assert _dispatch(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["transcripts"] == 1
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    with ZipFile(output) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {"sessions/workspace/old.jsonl", "manifest.json"}
        assert archive.read("sessions/workspace/old.jsonl") == original
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["files"][0]["sha256"] == hashlib.sha256(original).hexdigest()
    before = output.read_bytes()
    assert _dispatch(args) == 1
    assert output.read_bytes() == before
    assert transcript.read_bytes() == original


def test_export_requires_legacy_session_directory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "missing"))
    output = tmp_path / "archive.zip"
    assert _dispatch(["migrate", "export-native-sessions", "--output", str(output)]) == 1
    assert not output.exists()


def test_acp_command_explains_external_host_migration(capsys) -> None:
    assert _dispatch(["acp", "serve"]) == 2
    message = capsys.readouterr().err
    assert "Native ACP server was retired" in message
    assert "rosclaw agent install" in message


def test_old_chat_command_routes_to_migration(monkeypatch, capsys) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "rosclaw.agentd", None)
    assert _dispatch(["chat"]) == 2
    message = capsys.readouterr().err
    assert "rosclaw migrate export-native-sessions" in message
    assert "rosclaw agent install" in message


def test_setup_reports_host_owned_model_without_native_probe(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    assert _dispatch(["setup", "status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["model"]["owner"] == "external_host"
    assert _dispatch(["setup", "model"]) == 2
    assert "rosclaw agent install" in capsys.readouterr().err


def test_core_metadata_has_no_native_distribution_paths() -> None:
    import tomllib

    root = Path(__file__).resolve().parents[2]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert "rosclaw-agentd" not in config["project"]["scripts"]
    assert "native" not in config["project"]["optional-dependencies"]
    assert "hooks" not in config["tool"]["hatch"]["build"]
    assert not (root / "packages" / "rosclaw-agent").joinpath("package.json").exists()

def test_export_can_include_consistent_mission_database_with_wal(tmp_path, monkeypatch, capsys):
    home = tmp_path / "legacy"
    state = home / "agentd"
    state.mkdir(parents=True)
    source = state / "missions.db"
    output = tmp_path / "archive.zip"
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
    with sqlite3.connect(source) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA wal_autocheckpoint=0")
        connection.execute("CREATE TABLE legacy (message TEXT)")
        connection.execute("INSERT INTO legacy VALUES ('committed in WAL')")
        connection.commit()
        wal = source.with_suffix(".db-wal")
        originals = {file: file.read_bytes() for file in (source, wal)}
        assert _dispatch([
            "migrate", "export-native-sessions", "--output", str(output), "--include-missions"
        ]) == 0
        assert {file: file.read_bytes() for file in originals} == originals
    report = json.loads(capsys.readouterr().out)
    assert report["mission_snapshot"] is True
    with ZipFile(output) as archive:
        dump = archive.read("legacy/missions.db")
        manifest = json.loads(archive.read("manifest.json"))
    assert manifest["files"][0]["sha256"] == hashlib.sha256(dump).hexdigest()
    restored = tmp_path / "restored.db"
    restored.write_bytes(dump)
    with sqlite3.connect(restored) as connection:
        assert connection.execute("SELECT * FROM legacy").fetchall() == [("committed in WAL",)]
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_export_refuses_a_linked_mission_database(tmp_path, monkeypatch, capsys):
    home = tmp_path / "legacy"
    (home / "agentd").mkdir(parents=True)
    unrelated = tmp_path / "other.db"
    unrelated.write_text("private", encoding="utf-8")
    (home / "agentd" / "missions.db").symlink_to(unrelated)
    output = tmp_path / "archive.zip"
    monkeypatch.setenv("ROSCLAW_HOME", str(home))
    assert _dispatch([
        "migrate", "export-native-sessions", "--output", str(output), "--include-missions"
    ]) == 1
    assert "linked" in capsys.readouterr().err
    assert not output.exists()
