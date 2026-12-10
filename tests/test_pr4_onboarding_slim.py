"""Setup preserves its machine-readable status contract."""

from __future__ import annotations

from rosclaw import setup_cli


class TestSetupStatus:
    def test_json_still_full_report(self, tmp_path, monkeypatch, capsys) -> None:
        """--json 仍输出全量区域（详细页契约不变）。"""
        import json

        monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
        args = type("A", (), {"json": True})()
        setup_cli._cmd_status(args)
        doc = json.loads(capsys.readouterr().out)
        for area in ("model", "body", "worker", "integration"):
            assert area in doc
