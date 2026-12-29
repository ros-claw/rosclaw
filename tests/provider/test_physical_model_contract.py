"""Proposal-only model invocation through the provider CLI and a local HTTP endpoint."""

import base64
import hashlib
import json
import sys
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from time import monotonic_ns, sleep, time_ns

import pytest

MODEL = {
    "id": "regions-fixture",
    "version": "r1",
    "artifact_sha256": "a" * 64,
    "framework": "fixture",
    "device": "cpu",
}
SCOPE = {
    "body_revision": "body-r1",
    "calibration_revision": "calibration-r1",
    "world_revision": "world-r1",
    "frame_id": "camera-front",
}
PACK_REF = "rosclaw://robot_pack/model-tests/regions@1.0.0"
SIGNED_LIMITS = {"timeout_ms": 1000, "max_age_ms": 5000, "min_confidence": 0.75}
WORKER_REVISION = "fixture-worker-r42"
HORIZON_CASES = {"result_horizon", "clipped_horizon", "wrong_worker", "missing_worker"}


def _install_fixture_pack(monkeypatch, tmp_path, provider_manifest, *, with_policy=True):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from rosclaw.robot_pack import verifier
    from rosclaw.robot_pack.store import RobotPackStore

    key = Ed25519PrivateKey.generate()
    trust = tmp_path / "trust.json"
    trust.write_text(
        json.dumps(
            {
                "schema_version": "rosclaw.robot_pack.trust.v1",
                "keys": {
                    "model-tests-key": {
                        "algorithm": "ed25519",
                        "public_key_base64": base64.b64encode(
                            key.public_key().public_bytes_raw()
                        ).decode(),
                        "status": "trusted",
                        "scopes": ["model-tests/regions@1.0.0"],
                    }
                },
            }
        )
    )
    monkeypatch.setattr(verifier, "default_trust_store_path", lambda: trust)
    home = tmp_path / "home"
    monkeypatch.setenv("ROSCLAW_HOME", str(home))

    pack = tmp_path / "pack"
    (pack / "signatures").mkdir(parents=True)
    readme = b"Synthetic perception-only test pack.\n"
    (pack / "README.md").write_bytes(readme)
    checksums = f"{hashlib.sha256(readme).hexdigest()}  README.md\n".encode()
    (pack / "checksums.txt").write_bytes(checksums)
    manifest = {
        "schema_version": "rosclaw.robot_pack.v1",
        "pack": {
            "namespace": "model-tests",
            "name": "regions",
            "version": "1.0.0",
            "title": "Regions test fixture",
            "summary": "Synthetic signed perception policy",
            "vendor": "Test fixture",
            "kind": "sensor",
        },
        "compatibility": {"os": ["linux"], "arch": ["x86_64"]},
        "components": [
            {"kind": "hardware_adapter", "id": "fixture", "ref": "fixture", "version": "1.0.0"}
        ],
        "device": {
            "type": "camera",
            "vendor_ids": ["0000"],
            "variants": [
                {
                    "model": "fixture",
                    "model_patterns": ["fixture"],
                    "product_ids": ["0000"],
                    "body_profile": "fixture",
                }
            ],
        },
        "discovery": {"backend": "manual", "required_identity_fields": ["model"]},
        "adapter": {"component_id": "fixture", "transport": "mcp_stdio"},
        "capabilities": [
            {
                "id": "camera.capture_fixture",
                "title": "Fixture camera",
                "safety_class": "read_only",
                "adapter_component_id": "fixture",
                "adapter_tools_any_of": ["capture_fixture"],
                "execution_modes": ["FIXTURE"],
                "required_evidence": "REQUESTED",
            }
        ],
        "safety": {
            "perception_only": True,
            "actuation": "forbidden",
            "direct_driver_access": "forbidden",
        },
        "verification": [
            {
                "id": "contract",
                "target_tier": "H0_INDEXED",
                "checks": ["signature"],
                "requires_hardware": False,
            }
        ],
        "support": {"baseline_tier": "H0_INDEXED", "candidate_tier": "H0_INDEXED"},
        "integrity": {"signature": {"key_id": "model-tests-key"}},
    }
    if with_policy:
        manifest["physical_model_policy"] = {
            "provider_manifest_sha256": hashlib.sha256(provider_manifest).hexdigest(),
            **SIGNED_LIMITS,
        }
    content = json.dumps(manifest).encode()
    (pack / "robot-pack.yaml").write_bytes(content)
    (pack / "signatures/manifest.ed25519").write_bytes(
        base64.b64encode(key.sign(verifier.signature_payload(content, checksums)))
    )
    return RobotPackStore(home).install(pack)


STANDALONE_CASES = [
    (None, None, 1),
    ("rgb_binding", None, 1),
    ("stale", "MODEL_OBSERVATION_STALE", 0),
    ("clock_reset", "MODEL_OBSERVATION_STALE", 1),
    ("clock_rewind_while_fresh", "MODEL_OBSERVATION_STALE", 1),
    ("response_at_expiry", "MODEL_OBSERVATION_STALE", 1),
    ("malformed_manifest", "MODEL_DESCRIPTOR_INVALID", 0),
    ("malformed_capabilities", "MODEL_DESCRIPTOR_INVALID", 0),
    ("wrong_frame", "MODEL_SCOPE_MISMATCH", 0),
    ("wrong_version", "MODEL_IDENTITY_MISMATCH", 1),
    ("wrong_worker", "MODEL_WORKER_MISMATCH", 1),
    ("missing_worker", "MODEL_WORKER_MISMATCH", 1),
    ("wrong_binding", "MODEL_REQUEST_MISMATCH", 1),
    ("malformed", "MODEL_OUTPUT_INVALID", 1),
    ("executable", "MODEL_OUTPUT_INVALID", 1),
    ("ood", "MODEL_OUT_OF_DISTRIBUTION", 1),
    ("missing_ood_status", "MODEL_OUTPUT_INVALID", 1),
    ("result_horizon", None, 1),
    ("clipped_horizon", None, 1),
    ("low_confidence", "MODEL_CONFIDENCE_TOO_LOW", 1),
    ("timeout", "MODEL_TIMEOUT", 1),
    ("late_success", "MODEL_TIMEOUT", 1),
    ("redirect", "MODEL_ENDPOINT_FAILED", 1),
    ("missing_http", "MODEL_PROVIDER_UNAVAILABLE", 0),
]

PACK_CASES = STANDALONE_CASES + [
    ("pack_missing", "MODEL_PACK_INVALID", 0),
    ("pack_alias", "MODEL_PACK_INVALID", 0),
    ("pack_tampered", "MODEL_PACK_INVALID", 0),
    ("pack_revoked", "MODEL_PACK_INVALID", 0),
    ("pack_lock_corrupt", "MODEL_PACK_INVALID", 0),
    ("pack_policy_missing", "MODEL_PACK_POLICY_MISSING", 0),
    ("provider_tampered", "MODEL_PACK_PROVIDER_MISMATCH", 0),
]


@pytest.mark.parametrize(
    ("pack_bound", "fault", "reason", "calls"),
    [pytest.param(False, *case, id=f"standalone-{case[0] or 'ok'}") for case in STANDALONE_CASES]
    + [pytest.param(True, *case, id=f"pack-{case[0] or 'ok'}") for case in PACK_CASES],
)
def test_provider_cli_physical_model_contract(
    monkeypatch, capsys, tmp_path, request, pack_bound, fault, reason, calls
):
    import aiohttp

    from rosclaw.cli import main
    from rosclaw.provider import physical_model

    requests = []
    http_timeouts = []
    client_timeout = aiohttp.ClientTimeout

    def observe_timeout(**options):
        timeout = client_timeout(**options)
        http_timeouts.append(timeout)
        return timeout

    monkeypatch.setattr(aiohttp, "ClientTimeout", observe_timeout)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            if fault == "timeout":
                sleep(0.4)
            if fault == "redirect":
                self.send_response(307)
                self.send_header("Location", "/disallowed")
                self.end_headers()
                return
            request_digest = hashlib.sha256(
                json.dumps(request, separators=(",", ":"), sort_keys=True).encode()
            ).hexdigest()
            regions = [{"label": "red circle", "box": [0.2, 0.2, 0.4, 0.4], "confidence": 0.8}]
            body = {
                "schema_version": "rosclaw.model-response.v1",
                "request_digest": request_digest,
                "model": MODEL.copy(),
                "status": "ok",
                "regions": regions,
            }
            if fault in HORIZON_CASES and fault != "missing_worker":
                body["worker_revision"] = WORKER_REVISION
            if fault == "wrong_version":
                body["model"]["version"] = "r2"
            elif fault == "wrong_worker":
                body["worker_revision"] = "different-worker"
            elif fault == "wrong_binding":
                body["request_digest"] = "b" * 64
            elif fault == "malformed":
                regions[0]["box"][0] = 1.1
            elif fault == "executable":
                body["executable"] = True
            elif fault == "ood":
                body.update(status="ood", regions=[])
            elif fault == "missing_ood_status":
                del body["status"]
            elif fault == "low_confidence":
                regions[0]["confidence"] = 0.7 if pack_bound else 0.1
            output = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(output)))
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(output)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def stop_server():
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    request.addfinalizer(stop_server)
    manifest = tmp_path / "provider.yaml"
    manifest_data = {
        "name": "physical-fixture",
        "version": "1.0",
        "type": "physical_model",
        "capabilities": ["perception.regions"],
        "runtime": {
            "backend": "http",
            "endpoint": f"http://127.0.0.1:{server.server_port}/infer",
        },
        "physical_model": {
            "model": MODEL,
            "scope": SCOPE,
            "timeout_ms": 150 if fault == "timeout" else 6000,
            "max_age_ms": 10000,
            "min_confidence": 0.5,
        },
    }
    if fault == "malformed_manifest":
        manifest_data["runtime"] = []
    elif fault == "malformed_capabilities":
        manifest_data["capabilities"] = 42
    if fault in HORIZON_CASES:
        manifest_data["physical_model"].update(
            worker_revision=WORKER_REVISION,
            output_validity_ms=1000 if fault == "result_horizon" else 20000,
        )
    manifest.write_text(json.dumps(manifest_data))
    pack_record = None
    if pack_bound:
        pack_record = _install_fixture_pack(
            monkeypatch, tmp_path, manifest.read_bytes(), with_policy=fault != "pack_policy_missing"
        )
        if fault == "pack_tampered":
            installed_manifest = Path(pack_record.path) / "robot-pack.yaml"
            installed_manifest.write_bytes(installed_manifest.read_bytes() + b"\n")
        elif fault == "pack_revoked":
            trust_path = tmp_path / "trust.json"
            trust = json.loads(trust_path.read_text())
            trust["keys"]["model-tests-key"]["status"] = "revoked"
            trust_path.write_text(json.dumps(trust))
        elif fault == "pack_lock_corrupt":
            (tmp_path / "home" / "robots" / "robot-packs.lock.json").write_text("[]")
        if fault == "provider_tampered":
            manifest_data["runtime"]["endpoint"] += "/another"
            manifest.write_text(json.dumps(manifest_data))
    source = tmp_path / "input.json"
    now = time_ns()
    max_age = SIGNED_LIMITS["max_age_ms"] if pack_bound else 10000
    if fault == "late_success":
        # Transport completion can race a delayed event-loop timeout callback.
        budget_ms = SIGNED_LIMITS["timeout_ms"] if pack_bound else 6000
        started = monotonic_ns()
        monkeypatch.setattr(
            physical_model,
            "monotonic_ns",
            lambda: started + (budget_ms * 1_000_000 if requests else 0),
        )
    if fault == "clock_reset":
        started = monotonic_ns()
        monkeypatch.setattr(
            physical_model,
            "time_ns",
            lambda: now + (0 if requests else (max_age - 1000) * 1_000_000),
        )
        monkeypatch.setattr(
            physical_model, "monotonic_ns", lambda: started + (2_000_000_000 if requests else 0)
        )
    elif fault in HORIZON_CASES or fault == "response_at_expiry":
        elapsed_ms = max_age if fault == "response_at_expiry" else 250
        monkeypatch.setattr(
            physical_model, "time_ns", lambda: now + (elapsed_ms * 1_000_000 if requests else 0)
        )
    elif fault == "clock_rewind_while_fresh":
        monkeypatch.setattr(
            physical_model, "time_ns", lambda: now + (0 if requests else 250_000_000)
        )
    image = b"pixels"
    if fault == "rgb_binding":
        import io

        from PIL import Image

        pixels = bytes(range(18))
        stream = io.BytesIO()
        Image.frombytes("RGB", (3, 2), pixels).save(stream, format="PNG")
        image = stream.getvalue()
    source.write_text(
        json.dumps(
            {
                "schema_version": "rosclaw.model-request.v1",
                "request_id": "fixture-frame",
                "captured_at_ns": now - (max_age + 1000) * 1_000_000 if fault == "stale" else now,
                "scope": SCOPE | ({"frame_id": "wrong"} if fault == "wrong_frame" else {}),
                "image_base64": base64.b64encode(image).decode(),
                "labels": ["red circle"],
            }
        )
    )
    argv = [
        "rosclaw",
        "provider",
        "infer",
        "--type",
        "physical_model",
        "--manifest",
        str(manifest),
        "--input",
        str(source),
        "--output",
        str(tmp_path / "receipt.json"),
        "--json",
    ]
    if pack_bound:
        pack_ref = {
            "pack_missing": "rosclaw://robot_pack/model-tests/regions@2.0.0",
            "pack_alias": "regions",
        }.get(fault, PACK_REF)
        argv.extend(["--robot-pack", pack_ref])
    monkeypatch.setattr(sys, "argv", argv)
    if fault == "missing_http":
        monkeypatch.setitem(sys.modules, "aiohttp", None)
    status = main()
    output = json.loads(capsys.readouterr().out)

    assert status == (1 if reason else 0), output
    assert len(requests) == calls
    assert output["executable"] is False
    assert output["requires_guard"] is True
    if reason not in {
        "MODEL_DESCRIPTOR_INVALID",
        "MODEL_PACK_INVALID",
        "MODEL_PACK_POLICY_MISSING",
        "MODEL_PACK_PROVIDER_MISMATCH",
    }:
        assert output["model"] == MODEL
    if pack_bound and reason != "MODEL_PACK_INVALID":
        assert output["robot_pack"] == {
            "ref": PACK_REF,
            "manifest_digest": pack_record.manifest_digest,
        }
    else:
        assert output["robot_pack"] is None
    assert output["latency_ms"] >= 0
    if reason:
        assert output["error_code"] == reason
        assert output["proposal"] is None
        if fault == "missing_http":
            assert "rosclaw[provider]" in output["hint"]
            assert not http_timeouts and output["raw"] is None
            assert output == json.loads((tmp_path / "receipt.json").read_text())
        if fault == "malformed":
            assert output["raw"]["regions"][0]["box"][0] == 1.1
        elif fault == "ood":
            assert output["raw"]["status"] == "ood"
    else:
        (timeout,) = http_timeouts
        assert timeout.total == (1 if pack_bound else 6)
        assert timeout.ceil_threshold > timeout.total
        assert output["proposal"]["scope"] == SCOPE
        assert output["proposal"]["regions"][0]["confidence"] == 0.8
        assert output["proposal"]["units"] == "normalized_xyxy"
        assert output["request_id"] == "fixture-frame"
        expected_expiry_ms = 1250 if fault == "result_horizon" else max_age
        assert output["proposal"]["valid_until_ns"] == now + expected_expiry_ms * 1_000_000
        assert output["proposal"]["capture_timestamp_ns"] == now
        if fault in HORIZON_CASES:
            assert output["proposal"]["issued_at_ns"] == now + 250_000_000
        assert (
            output["proposal"]["request_digest"]
            == hashlib.sha256(
                json.dumps(requests[0], sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
        )
        assert output["request_digest"] == output["proposal"]["request_digest"]
        provenance = output["proposal"]["provenance"]
        if fault == "rgb_binding":
            assert provenance["image"] == {
                "width": 3,
                "height": 2,
                "rgb8_sha256": hashlib.sha256(pixels).hexdigest(),
                "sha256": hashlib.sha256(image).hexdigest(),
            }
        else:
            assert provenance.get("image") is None
        assert (
            provenance["provider_manifest_sha256"]
            == hashlib.sha256(manifest.read_bytes()).hexdigest()
        )
        assert provenance["robot_pack"] == output["robot_pack"]
        assert provenance["model"] == MODEL
        assert provenance["worker_revision"] == (
            WORKER_REVISION if fault in HORIZON_CASES else None
        )
        canonical_reply = json.dumps(
            output["raw"], ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
        assert provenance["response_sha256"] == hashlib.sha256(canonical_reply).hexdigest()
        assert provenance["ood_status"] == "unknown"


def test_16bit_png_cannot_claim_lossless_rgb8_binding():
    import struct
    import zlib

    from rosclaw.provider.physical_model import _rgb_binding

    def chunk(tag, value):
        return (
            struct.pack(">I", len(value)) + tag + value + struct.pack(">I", zlib.crc32(tag + value))
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 16, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00\xff\xfc\x00\x01\x02\x03"))
        + chunk(b"IEND", b"")
    )
    assert _rgb_binding(base64.b64encode(png).decode()) is None
