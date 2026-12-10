"""End-to-end formal evidence checks against the provisioned Lean release."""

import hashlib
import json
import os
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
