"""Owner-only, digest-bound export of the two original, verified PNGs."""

import base64
import hashlib
from unittest.mock import Mock

import pytest

from rosclaw.daemon import cli
from rosclaw.daemon.client import DaemonClient, DaemonClientError
from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.daemon.service import ControlPlaneError, DaemonControlPlane


@pytest.mark.parametrize("uid", [None, 123])
def test_daemon_requires_deliberate_opt_in(uid, monkeypatch):
    serve = Mock(return_value=0)
    monkeypatch.setattr(cli, "run_daemon", serve)
    args = [] if uid is None else ["--rgbd-export-uid", str(uid)]
    assert cli.main(args) == 0
    assert serve.call_args.kwargs["rgbd_export_uid"] == uid
    assert cli.dispatch_daemon_argv(["daemon", "serve", *args]) == 0
    assert serve.call_args.kwargs["rgbd_export_uid"] == uid


@pytest.mark.parametrize("uid", [-1, True, 1.2, "1", 2**32 - 1])
def test_invalid_uid_rejected_before_start(uid):
    with pytest.raises(ValueError, match="UID"):
        DaemonControlPlane(runtime=object(), rgbd_export_uid=uid)


@pytest.mark.parametrize("uid", [None, 701])
def test_cannot_discover_other_owners_images(uid):
    from tests.daemon.test_cli import _runtime

    plane = DaemonControlPlane(runtime=_runtime(), rgbd_export_uid=uid)
    try:
        with pytest.raises(ControlPlaneError) as error:
            plane.read_rgbd(
                "a", "cam", "f" * 64, "color", 0, PeerCredentials(uid=700, gid=100, pid=999)
            )
        assert error.value.code == "RGBD_EXPORT_DENIED"
    finally:
        plane.close()


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "truncated",
        "changed",
        "length",
        "offset",
        "plane",
        "identity",
        "body",
        "other_digest",
        "empty",
        "b64",
        "extra",
        "oversize",
        "short",
        "bad_second",
        "bool",
        "not_text",
        "split",
        "bad_hashes",
        "missing_hash",
    ],
)
def test_chunk_verification_checks_content_and_reassembly(monkeypatch, fault):
    import rosclaw.daemon.client as sdk
    from rosclaw.contracts.common import fact_digest

    images = {"color": b"a" * 552345, "depth": b"b" * 100}
    hashes = {k: "sha256:" + hashlib.sha256(v).hexdigest() for k, v in images.items()}
    if fault == "bad_hashes":
        hashes = None
    if fault == "missing_hash":
        del hashes["depth"]
    receipt = {"body_id": "cam", "action_id": "a"}
    digest = fact_digest(receipt)
    daemon = DaemonClient()
    monkeypatch.setattr(daemon, "get_execution_receipt", lambda action: {"receipt": receipt})
    monkeypatch.setattr(
        sdk, "recheck_rgbd", lambda *a: {"artifact_hashes": hashes, "verified": True}
    )
    calls = []

    def rpc(method, params):
        assert method == "action.read_rgbd"
        plane, offset = params["plane"], params["offset"]
        calls.append((plane, offset))
        assert len(calls) <= 4
        assert params == {
            "action_id": "a",
            "body_id": "cam",
            "receipt_sha256": digest,
            "plane": plane,
            "offset": offset,
        }
        blob = images[plane]
        part = blob[offset : offset + 524288]
        reply = {**params, "total_bytes": len(blob), "data": base64.b64encode(part).decode()}
        if fault == "changed":
            reply["data"] = base64.b64encode(b"x" * len(part)).decode()
        if fault == "truncated":
            reply["total_bytes"] = len(part)
        if fault == "length" and offset:
            reply["total_bytes"] += 1
        if fault == "offset":
            reply["offset"] = offset + 1
        if fault == "bool":
            reply["offset"] = False
        if fault == "plane":
            reply["plane"] = "other"
        if fault == "identity":
            reply["action_id"] = "b"
        if fault == "body":
            reply["body_id"] = "other"
        if fault == "other_digest":
            reply["receipt_sha256"] = "0" * 64
        if fault == "empty":
            reply["data"] = ""
        if fault == "b64":
            reply["data"] += "?"
        if fault == "extra":
            reply["total_bytes"] += 5
        if fault == "oversize":
            reply["total_bytes"] = 2**60
        if fault == "short":
            reply["data"] = reply["data"][:10]
        if fault == "bad_second" and plane == "depth":
            reply["total_bytes"] = True
        if fault == "not_text":
            reply["data"] = []
        if fault == "split" and offset:
            reply["receipt_sha256"] = "b" * 64
        return reply

    monkeypatch.setattr(daemon, "call", rpc)
    if fault == "none":
        info, data = daemon.read_rgbd("a", "cam")
        assert info["receipt_sha256"] == digest and data == images
        assert calls == [("color", 0), ("color", 524288), ("depth", 0)]
    else:
        with pytest.raises(DaemonClientError) as err:
            daemon.read_rgbd("a", "cam")
        assert err.value.code == "INVALID_RESPONSE"
        assert "aaa" not in str(err.value)
        if fault in {"bad_hashes", "missing_hash"}:
            assert not calls
