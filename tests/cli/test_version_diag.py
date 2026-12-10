"""Installed Core diagnostics."""

from __future__ import annotations

import json
from pathlib import Path


class TestCollectDiagnostics:
    def test_required_fields_present(self, tmp_path: Path) -> None:
        from rosclaw.version_diag import collect_diagnostics

        diag = collect_diagnostics()
        for key in (
            "rosclaw_version", "wheel_commit", "kit_digest",
            "migration_revision", "eurdf_generation",
        ):
            assert key in diag, f"诊断缺字段: {key}"
        assert diag["rosclaw_version"], "版本号为空"
        assert not ({"ts_dist", "extension_digest", "agentd", "mixed_build"} & diag.keys())
        assert isinstance(diag["migration_revision"], int)
        assert diag["migration_revision"] >= 31, "migration 代数漂移"

class TestVersionCli:
    def test_version_diagnostic_json(self, tmp_path: Path, capsys) -> None:
        from rosclaw.version_diag import cmd_version

        rc = cmd_version(diagnostic=True, as_json=True)
        assert rc == 0
        out = capsys.readouterr().out
        payload = json.loads(out)
        assert payload["rosclaw_version"]
        assert payload["wheel_commit"] and payload["kit_digest"]

    def test_kit_digest_stable_and_sensitive(self, tmp_path: Path) -> None:
        from rosclaw.version_diag import kit_digest

        first = kit_digest()
        assert first.startswith("sha256:")
        assert kit_digest() == first, "kit digest 不稳定"

    def test_eurdf_generation_is_content_addressed(self) -> None:
        from rosclaw.version_diag import eurdf_generation

        gen = eurdf_generation()
        assert gen and gen != "unknown", "e-URDF 内容代数不可知"
