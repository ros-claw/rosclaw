"""Proposal-only model invocation through the provider CLI and a local HTTP endpoint."""

import hashlib
import json
import sys
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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


@pytest.mark.parametrize(
    ("fault", "reason", "calls"),
    [
        (None, None, 1),
        ("stale", "MODEL_OBSERVATION_STALE", 0),
        ("clock_reset", "MODEL_OBSERVATION_STALE", 1),
        ("malformed_manifest", "MODEL_DESCRIPTOR_INVALID", 0),
        ("malformed_capabilities", "MODEL_DESCRIPTOR_INVALID", 0),
        ("wrong_frame", "MODEL_SCOPE_MISMATCH", 0),
        ("wrong_version", "MODEL_IDENTITY_MISMATCH", 1),
        ("wrong_binding", "MODEL_REQUEST_MISMATCH", 1),
        ("malformed", "MODEL_OUTPUT_INVALID", 1),
        ("executable", "MODEL_OUTPUT_INVALID", 1),
        ("ood", "MODEL_OUT_OF_DISTRIBUTION", 1),
        ("low_confidence", "MODEL_CONFIDENCE_TOO_LOW", 1),
        ("timeout", "MODEL_TIMEOUT", 1),
        ("redirect", "MODEL_ENDPOINT_FAILED", 1),
    ],
)
def test_provider_cli_physical_model_contract(monkeypatch, capsys, tmp_path, fault, reason, calls):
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
            if fault == "wrong_version":
                body["model"]["version"] = "r2"
            elif fault == "wrong_binding":
                body["request_digest"] = "b" * 64
            elif fault == "malformed":
                regions[0]["box"][0] = 1.1
            elif fault == "executable":
                body["executable"] = True
            elif fault == "ood":
                body.update(status="ood", regions=[])
            elif fault == "low_confidence":
                regions[0]["confidence"] = 0.1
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
    manifest.write_text(json.dumps(manifest_data))
    source = tmp_path / "input.json"
    now = time_ns()
    if fault == "clock_reset":
        started = monotonic_ns()
        monkeypatch.setattr(
            physical_model, "time_ns", lambda: now + (0 if requests else 9_000_000_000)
        )
        monkeypatch.setattr(
            physical_model, "monotonic_ns", lambda: started + (2_000_000_000 if requests else 0)
        )
    source.write_text(
        json.dumps(
            {
                "schema_version": "rosclaw.model-request.v1",
                "request_id": "fixture-frame",
                "captured_at_ns": now - 20_000_000_000 if fault == "stale" else now,
                "scope": SCOPE | ({"frame_id": "wrong"} if fault == "wrong_frame" else {}),
                "image_base64": "cGl4ZWxz",
                "labels": ["red circle"],
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rosclaw",
            "provider",
            "infer",
            "--type",
            "physical_model",
            "--manifest",
            str(manifest),
            "--input",
            str(source),
            "--json",
        ],
    )
    try:
        status = main()
        output = json.loads(capsys.readouterr().out)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert status == (1 if reason else 0), output
    assert len(requests) == calls
    assert output["executable"] is False
    assert output["requires_guard"] is True
    if reason != "MODEL_DESCRIPTOR_INVALID":
        assert output["model"] == MODEL
    assert output["latency_ms"] >= 0
    if reason:
        assert output["error_code"] == reason
        assert output["proposal"] is None
        if fault == "malformed":
            assert output["raw"]["regions"][0]["box"][0] == 1.1
    else:
        (timeout,) = http_timeouts
        assert timeout.total == 6
        assert timeout.ceil_threshold > timeout.total
        assert output["proposal"]["scope"] == SCOPE
        assert output["proposal"]["regions"][0]["confidence"] == 0.8
        assert output["proposal"]["units"] == "normalized_xyxy"
        assert output["request_id"] == "fixture-frame"
