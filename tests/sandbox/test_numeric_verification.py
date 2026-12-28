"""Signed third-party verifier discovery and runtime isolation."""

import hashlib
import json
import os
import shutil
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from rosclaw.contracts.common import canonical_json
from rosclaw.sandbox import validation

TEST_SOURCE = """
import json

def verify(content, assumptions):
    # The example only checks a signed numeric interval contract.
    value = json.loads(content)["position"]
    inside = assumptions["minimum"] <= value <= assumptions["maximum"]
    return {
        "verdict": "PASS" if inside else "FAIL",
        "reason": "POSITION_IN_BOUNDS" if inside else "POSITION_OUT_OF_BOUNDS",
        "details": {"position": value},
    }
"""


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def _write_plugin(root, trust, *, source=TEST_SOURCE, abi=1, core=">=1.5.0a1,<1.6"):
    root.mkdir(exist_ok=True)
    dist = root / "interval_verifier-0.4.2.dist-info"
    dist.mkdir(exist_ok=True)
    (dist / "METADATA").write_text("Name: interval-verifier\nVersion: 0.4.2\n")
    (dist / "entry_points.txt").write_text(
        "[rosclaw.verification_plugins]\ninterval = interval_example:verify\n"
    )
    (root / "interval_example.py").write_text(source)
    manifest = {
        "api_version": abi,
        "plugin_id": "interval",
        "kind": "verification",
        "backend_version": "0.4.2",
        "compatible_core_range": core,
        "entry_point": "interval_example:verify",
        "evidence_kind": "NUMERIC_CHECK",
        "property_ids": ["control.position.interval"],
        "isolation_class": "linux-python-stdlib",
        "max_artifact_bytes": 128,
        "source_sha256": _digest(source.encode()),
    }
    key = Ed25519PrivateKey.generate()
    signature = key.sign(
        b"ROSCLAW-VERIFICATION-PLUGIN-V1\x00" + canonical_json(manifest).encode()
    )
    envelope = canonical_json({"manifest": manifest, "signature": signature.hex()}).encode()
    (root / "interval_example.rosclaw-verifier.json").write_bytes(envelope)
    (dist / "RECORD").write_text(
        "interval_example.py,,\ninterval_example.rosclaw-verifier.json,,\n"
    )
    trust.write_text(canonical_json({
        "version": 1,
        "plugins": {
            "interval": {
                "public_key": key.public_key().public_bytes_raw().hex(),
                "manifest_sha256": _digest(envelope),
            },
        },
    }))


@pytest.fixture
def numeric(tmp_path):
    root = tmp_path / "plugins"
    trust = tmp_path / "trusted.json"
    artifact = tmp_path / "position.json"
    artifact.write_text('{"position":2}')
    assumptions = {"minimum": 0, "maximum": 5}
    request = validation.ValidationRequest(
        schema_version="rosclaw.validation-request.v1",
        request_id="test-position",
        scope_id="local",
        backend_id="interval",
        backend_version="0.4.2",
        evidence_kind="NUMERIC_CHECK",
        subject_digest=_digest(artifact.read_bytes()),
        assumption_digest=_digest(canonical_json(assumptions).encode()),
        property_ids=["control.position.interval"],
        details=assumptions,
    )
    _write_plugin(root, trust)
    return request, artifact, root, trust


def _registry(root, trust):
    from rosclaw.sandbox.verification_plugins import VerificationPluginRegistry

    return VerificationPluginRegistry(root, trust)


requires_isolation = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("bwrap", path=os.defpath) is None,
    reason="Linux Bubblewrap is required for the numeric verifier",
)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("key", "PLUGIN_SIGNATURE_INVALID"),
        ("source", "PLUGIN_SOURCE_MISMATCH"),
        ("manifest", "PLUGIN_MANIFEST_UNPINNED"),
        ("abi", "PLUGIN_INCOMPATIBLE"),
        ("core", "PLUGIN_INCOMPATIBLE"),
        ("duplicate", "PLUGIN_DUPLICATE"),
        ("unknown", "PLUGIN_UNTRUSTED"),
    ],
)
def test_discovery_checks_metadata_without_importing_plugin(numeric, change, reason):
    request, artifact, root, trust = numeric
    _write_plugin(root, trust, source='raise RuntimeError("cannot import in host")\n')
    if change == "source":
        (root / "interval_example.py").write_text("raise SystemExit(5)")
    elif change == "manifest":
        with (root / "interval_example.rosclaw-verifier.json").open("a") as file:
            file.write(" ")
    elif change == "abi":
        _write_plugin(root, trust, abi=2)
    elif change == "core":
        _write_plugin(root, trust, core=">=2")
    elif change == "duplicate":
        shutil.copytree(root / "interval_verifier-0.4.2.dist-info", root / "other-0.4.2.dist-info")
    elif change == "key":
        payload = json.loads(trust.read_text())
        payload["plugins"]["interval"]["public_key"] = Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex()
        trust.write_text(canonical_json(payload))
    elif change == "unknown":
        trust.write_text('{"version":1,"plugins":{}}')
    registry = _registry(root, trust)
    catalog, = registry.discover()
    assert catalog == {"backend_id": "interval", "status": "UNSUPPORTED", "reason": reason}
    result = validation.validate(request, artifact, plugins=registry)
    assert result["properties"][0]["reason"] == reason
    assert "interval_example" not in sys.modules


@requires_isolation
def test_signed_numeric_plugin_checks_bounds_in_namespace(numeric):
    request, artifact, root, trust = numeric
    registry = _registry(root, trust)
    assert registry.discover()[0]["status"] == "READY"
    result = validation.validate(request, artifact, plugins=registry)
    assert result["verdict"] == "PASS", result
    assert result["evidence"][0]["domain"] == "NUMERIC"
    assert result["provenance"]["trust_state"] == "signed-plugin-result"
    assert result["usable_for_real_execution"] is False
    artifact.write_text('{"position":6}')
    result = validation.validate(
        request.model_copy(update={"subject_digest": _digest(artifact.read_bytes())}),
        artifact, plugins=registry,
    )
    assert result["verdict"] == "FAIL", result
    assert result["properties"][0]["reason"] == "POSITION_OUT_OF_BOUNDS"


def test_missing_isolation_and_assumption_mismatch_refuse(numeric, monkeypatch):
    request, artifact, root, trust = numeric
    registry = _registry(root, trust)
    monkeypatch.setattr(validation.shutil, "which", lambda *args, **kwargs: None)
    result = validation.validate(request, artifact, plugins=registry)
    assert result["verdict"] == "UNSUPPORTED"
    assert result["properties"][0]["reason"] == "VALIDATION_WORKER_ISOLATION_UNAVAILABLE"
    result = validation.validate(
        request.model_copy(update={"assumption_digest": "0" * 64}), artifact, plugins=registry
    )
    assert result["properties"][0]["reason"] == "ASSUMPTION_DIGEST_MISMATCH"


@requires_isolation
def test_numeric_worker_has_no_host_file_environment_or_socket(numeric, tmp_path, monkeypatch):
    request, artifact, root, trust = numeric
    secret = tmp_path / "fake-device"
    secret.write_text("canary-fixture")
    monkeypatch.setenv("ROSCLAW_FAKE_CREDENTIAL", "unexported-fixture")
    socket_path = str(tmp_path / "host.sock")
    source = f"""
import os
import socket
import sys

def verify(content, assumptions):
    assert not os.path.exists({str(secret)!r})
    assert not os.path.exists({str(root)!r})
    assert not os.path.exists("/dev/tty")
    assert "ROSCLAW_FAKE_CREDENTIAL" not in os.environ
    assert all("site-packages" not in path for path in sys.path)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        try:
            connection.connect({socket_path!r})
        except OSError:
            pass
        else:
            return {{"verdict": "FAIL", "reason": "HOST_SOCKET_VISIBLE", "details": {{}}}}
    return {{"verdict": "PASS", "reason": "HOST_RESOURCES_UNAVAILABLE", "details": {{}}}}
"""
    _write_plugin(root, trust, source=source)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(socket_path)
        listener.listen(1)
        result = validation.validate(request, artifact, plugins=_registry(root, trust))
    assert result["verdict"] == "PASS", result
    assert result["properties"][0]["reason"] == "HOST_RESOURCES_UNAVAILABLE"


@requires_isolation
def test_job_timeout_and_cancellation_use_existing_worker(numeric):
    request, artifact, root, trust = numeric
    _write_plugin(root, trust, source="import time\ndef verify(*args):\n    time.sleep(10)\n")
    registry = _registry(root, trust)
    timed_out = validation.validate(request, artifact, plugins=registry, timeout_s=0.2)
    assert timed_out["verdict"] == "TIMEOUT", timed_out
    with ThreadPoolExecutor(max_workers=1) as executor:
        gate = Event()
        previous = executor.submit(gate.wait)
        try:
            job = validation.submit_validation(executor, request, artifact, plugins=registry)
            assert job.status() == "QUEUED"
            job.cancel()
        finally:
            gate.set()
        previous.result(timeout=2)
        assert job.result(timeout=2)["verdict"] == "CANCELLED"
        assert job.status() == "CANCELLED"


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        ("def verify(*args): return 'bad result'\n", "VALIDATION_WORKER_OUTPUT_INVALID"),
        ("raise RuntimeError('fail closed')\n", "VALIDATION_WORKER_FAILED"),
    ],
)
@requires_isolation
def test_malformed_and_failed_worker_results(numeric, source, reason):
    request, artifact, root, trust = numeric
    _write_plugin(root, trust, source=source)
    result = validation.validate(request, artifact, plugins=_registry(root, trust))
    assert result["verdict"] == "ERROR", result
    assert result["properties"][0]["reason"] == reason


@requires_isolation
def test_cancel_terminates_running_numeric_worker_and_its_descendants(numeric):
    request, artifact, root, trust = numeric
    # The worker's subprocess uses a token visible only through the OS
    # process table. Neither the worker nor its child sees the host filesystem.
    token = f"validation-child-{os.getpid()}-{id(request)}"
    _write_plugin(
        root,
        trust,
        source=(
            "import subprocess, sys, time\n"
            "def verify(*args):\n"
            f"    subprocess.Popen([sys.executable, '-I', '-S', '-c', 'import time; time.sleep(10)', {token!r}], start_new_session=True)\n"
            "    time.sleep(10)\n"
        ),
    )

    def child_pid():
        for process in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                if token.encode() in process.read_bytes().split(b"\x00"):
                    return int(process.parent.name)
            except (PermissionError, ProcessLookupError, FileNotFoundError):
                continue
        return None

    with ThreadPoolExecutor(max_workers=1) as executor:
        job = validation.submit_validation(executor, request, artifact, plugins=_registry(root, trust))
        try:
            deadline = monotonic() + 3
            child = child_pid()
            while child is None and monotonic() < deadline:
                sleep(0.02)
                child = child_pid()
            assert child is not None
            assert job.status() == "RUNNING"
        finally:
            job.cancel()
        assert job.result(timeout=3)["verdict"] == "CANCELLED"
        assert child_pid() is None


@pytest.mark.parametrize("record", ["trust", "manifest"])
def test_duplicate_plugin_identity_cannot_be_pinned(numeric, record):
    _, _, root, trust = numeric
    if record == "trust":
        trust.write_text('{"plugins":{},' + trust.read_text()[1:])
        expected = "PLUGIN_TRUST_INVALID"
    else:
        path = root / "interval_example.rosclaw-verifier.json"
        path.write_text('{"manifest":{},' + path.read_text()[1:])
        pins = json.loads(trust.read_text())
        pins["plugins"]["interval"]["manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        trust.write_text(json.dumps(pins))
        expected = "PLUGIN_MANIFEST_INVALID"
    catalog, = _registry(root, trust).discover()
    assert catalog == {"backend_id": "interval", "status": "UNSUPPORTED", "reason": expected}
