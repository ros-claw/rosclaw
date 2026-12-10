from __future__ import annotations

import hashlib
import json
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
