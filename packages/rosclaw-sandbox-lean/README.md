# Experimental Lean Sandbox backend

From a ROSClaw source checkout, install Core and the optional backend.

```sh
python -m pip install . ./packages/rosclaw-sandbox-lean
```

The backend uses the upstream [Lean 4.19.0 x86-64 Linux archive](https://github.com/leanprover/lean4/releases/tag/v4.19.0)
and the system `bwrap` and `prlimit` commands. Extract the archive into a
deployment-managed directory and set `ROSCLAW_LEAN_HOME` to its root.
The checker pins the kernel, Init modules and shared library bytes. Bubblewrap
runs the checker and Lean in a single supervised Linux namespace without
the host network or robot devices. Only pinned toolchain inputs are mounted
read-only. The checker sends a fixed theorem with the supplied term via stdin.
The host needs user namespaces and Bubblewrap namespace reporting. Direct
plugin calls outside the launcher cannot produce proof evidence.

Save a proof term and generate the request file.

```sh
printf '%s\n' 'Nat.min_le_right requested limit' > clamp.proof
python - <<'PY'
import hashlib
import json
from pathlib import Path

from rosclaw_sandbox_lean import ASSUMPTION_DIGEST, PROPERTY, THEOREM_DIGEST

request = {
    "schema_version": "rosclaw.validation-request.v1",
    "request_id": "clamp-review",
    "scope_id": "lab",
    "backend_id": "lean",
    "backend_version": "4.19.0",
    "evidence_kind": "FORMAL_PROOF",
    "subject_digest": hashlib.sha256(Path("clamp.proof").read_bytes()).hexdigest(),
    "assumption_digest": ASSUMPTION_DIGEST,
    "property_ids": [PROPERTY],
    "details": {"theorem_digest": THEOREM_DIGEST, "timeout_ms": 5000},
}
Path("request.json").write_text(json.dumps(request))
PY
rosclaw sandbox validate-evidence request.json clamp.proof
```

The input is a restricted application term. ROSClaw supplies the theorem,
imports and axiom audit. Lean checks that `Nat.min requested limit ≤ limit` for
natural numbers and that the proof relies only on the allowed axiom `propext`.
The output includes the theorem digest, transitive axiom list and checker output.
The result applies to the abstract numeric model and carries
`usable_for_real_execution: false`.
