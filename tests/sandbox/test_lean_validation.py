"""End-to-end formal evidence checks against the provisioned Lean release."""

import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("proof", "change", "expected", "code"),
    [
        ("Nat.min_le_right requested limit", {}, "PASS", "FORMAL_PROOF_CHECKED"),
        ("Nat.le_refl limit", {}, "FAIL", "LEAN_PROOF_REJECTED"),
        ("sorry", {}, "FAIL", "PROOF_TERM_UNSUPPORTED"),
        ("axiom replace : False", {}, "FAIL", "PROOF_TERM_UNSUPPORTED"),
        (
            "Nat.min_le_right requested limit",
            {"theorem_digest": "0" * 64},
            "FAIL",
            "THEOREM_DIGEST_MISMATCH",
        ),
        ("Nat.min_le_right requested limit", {"timeout_ms": 1}, "TIMEOUT", "LEAN_CHECK_TIMEOUT"),
    ],
)
def test_lean_clamp_proof(tmp_path, proof, change, expected, code):
    if not os.environ.get("ROSCLAW_LEAN_HOME"):
        pytest.skip("requires the optional Lean 4.19.0 toolchain")
    from rosclaw_sandbox_lean import ASSUMPTION_DIGEST, PROPERTY, THEOREM_DIGEST

    artifact = tmp_path / "clamp.proof"
    artifact.write_text(proof)
    config = tmp_path / "request.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": "rosclaw.validation-request.v1",
                "request_id": "formal-a",
                "scope_id": "dev",
                "backend_id": "lean",
                "backend_version": "4.19.0",
                "evidence_kind": "FORMAL_PROOF",
                "subject_digest": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                "assumption_digest": ASSUMPTION_DIGEST,
                "property_ids": [PROPERTY],
                "details": {"theorem_digest": THEOREM_DIGEST} | change,
            }
        ),
    )
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "rosclaw.entrypoint",
            "sandbox",
            "validate-evidence",
            str(config),
            str(artifact),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    result = json.loads(process.stdout)
    assert process.returncode == (0 if expected == "PASS" else 1)
    assert result["verdict"] == expected, result
    assert result["properties"][0]["reason"] == code
    assert result["usable_for_real_execution"] is False
    if expected == "PASS":
        assert result["evidence_kind"] == "FORMAL_PROOF"
        assert result["details"]["axioms"] == ["propext"]
        assert result["details"]["theorem_digest"] == THEOREM_DIGEST
        assert len(result["toolchain_digest"]) == 64


def test_plugin_refuses_uncontained_invocation(monkeypatch):
    plugin = pytest.importorskip("rosclaw_sandbox_lean")
    monkeypatch.setenv("ROSCLAW_LEAN_HOME", "/lean")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("toolchain launched"))
    result = plugin.check_proof(
        b"Nat.min_le_right requested limit",
        {"theorem_digest": plugin.THEOREM_DIGEST},
        plugin.ASSUMPTION_DIGEST,
    )
    assert (result.verdict, result.reason) == ("UNSUPPORTED", "LEAN_ISOLATION_UNAVAILABLE")


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("bwrap", path=os.defpath) is None,
    reason="requires Linux Bubblewrap",
)
@pytest.mark.parametrize(
    ("toolchain", "code"),
    [
        ("missing", "LEAN_TOOLCHAIN_MISSING"),
        ("mismatched", "LEAN_TOOLCHAIN_DIGEST_MISMATCH"),
        ("linked", "PLUGIN_INSTALLATION_INVALID"),
    ],
)
def test_unqualified_toolchain_never_checks_a_proof(tmp_path, monkeypatch, toolchain, code):
    plugin = pytest.importorskip("rosclaw_sandbox_lean")
    from rosclaw.sandbox import validation

    monkeypatch.delenv("ROSCLAW_LEAN_HOME", raising=False)
    if toolchain != "missing":
        root = tmp_path / "lean"
        (root / "bin").mkdir(parents=True)
        (root / "lib/lean").mkdir(parents=True)
        (root / "lib/lean/Init.olean").write_bytes(b"unqualified")
        if toolchain == "linked":
            (root / "bin/lean").symlink_to(root / "lib/lean/Init.olean")
        else:
            (root / "bin/lean").write_bytes(b"unqualified")
        monkeypatch.setenv("ROSCLAW_LEAN_HOME", str(root))
    proof = tmp_path / "clamp.proof"
    proof.write_bytes(b"Nat.min_le_right requested limit")
    request = validation.ValidationRequest(
        schema_version="rosclaw.validation-request.v1",
        request_id="formal-test",
        scope_id="dev",
        backend_id="lean",
        backend_version="4.19.0",
        evidence_kind="FORMAL_PROOF",
        subject_digest=hashlib.sha256(proof.read_bytes()).hexdigest(),
        assumption_digest=plugin.ASSUMPTION_DIGEST,
        property_ids=[plugin.PROPERTY],
        details={"theorem_digest": plugin.THEOREM_DIGEST},
    )
    result = validation.validate(request, proof)
    assert result["verdict"] == "UNSUPPORTED", result
    assert result["properties"][0]["reason"] == code
    assert result["usable_for_real_execution"] is False
