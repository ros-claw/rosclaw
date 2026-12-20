"""The same RGB-D evidence must pass at dispatch and offline qualification."""

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from rosclaw.robot_pack.runtime_loader import RealSenseCaptureExecutor
from rosclaw.robot_pack.verification import verify_installed_robot_pack

from .test_runtime_loader import _action, _instance, _now
from .test_verification import _discovery, _receipt, _tools

CASES = [
    "text",
    "truncated",
    "wrong_depth",
    "wrong_color",
    "jpeg",
    "size",
    "hardlink",
    "same",
    "indirect",
    "empty_depth",
    "trailing",
]


def _images(output, case):
    color = output / "color.png"
    depth = output / "depth.png"
    Image.new("L" if case == "wrong_color" else "RGB", (640, 480), 1).save(
        color, format="JPEG" if case == "jpeg" else "PNG"
    )
    Image.new(
        "L" if case == "wrong_depth" else "I;16",
        (640, 479 if case == "size" else 480),
        0 if case == "empty_depth" else 7,
    ).save(depth)
    if case == "text":
        color.write_bytes(b"color")
    if case == "truncated":
        depth.write_bytes(depth.read_bytes()[:-16])
    if case == "hardlink":
        (output / "other").hardlink_to(color)
    if case == "same":
        depth = color
    if case == "indirect":
        (output / "alias").symlink_to(output, target_is_directory=True)
        color = output / "alias/color.png"
    if case == "trailing":
        depth.write_bytes(depth.read_bytes() + b"trailing")
    return {"color": color, "depth": depth}


@pytest.mark.parametrize("case", CASES)
def test_invalid_capture_cannot_claim_physical_observation(installed_pack, monkeypatch, case):
    from rosclaw.skill.builtins.realsense_capture_rgbd import runner

    home = installed_pack[0]
    instance = _instance(home)

    def run(params):
        files = _images(Path(params["output_dir"]), case)
        return {
            "status": "success",
            "serial": "DAEMON123",
            "timestamp": _now(),
            "server_name": "librealsense-mcp",
            "tool": "capture_aligned_rgbd",
            "artifacts": {name: str(path) for name, path in files.items()},
            "mcp_result": {"width": 640, "height": 480, "aligned": True},
        }

    monkeypatch.setattr(runner, "run", run)
    outcome = RealSenseCaptureExecutor(instance, home=home)(_action(instance))
    assert outcome.final_state.value == "FAILED"
    assert outcome.evidence_level.value == "REQUESTED"
    assert not outcome.observations


@pytest.mark.parametrize(
    "case",
    [
        *CASES,
        "list",
        "query",
        "fragment",
        "two",
        "verification_hash",
        "duplicate",
        "parent_move",
        "duplicates",
        "trailing_iend",
        "bad_state",
        "bad_stage",
        "bad_time",
        "overflow",
        "no_obs",
        "embedded_nul",
        "rogue_mode",
        "misleading_dimensions",
    ],
)
def test_matching_hash_alone_cannot_qualify_a_recording(installed_pack, case):
    home = installed_pack[0]
    instance = _instance(home)
    path = _receipt(home, instance)
    raw = json.loads(path.read_bytes())
    folder = home / "artifacts/robot-packs/acceptance"
    obs = raw["observations"][0]
    files = _images(folder, case)
    uris = {name: asset.as_uri() for name, asset in files.items()}
    obs["artifacts"] = uris
    obs["artifact_hashes"] = {
        k: "sha256:" + hashlib.sha256(v.read_bytes()).hexdigest() for k, v in files.items()
    }
    if case == "query":
        uris["color"] += "?different"
    if case == "fragment":
        uris["color"] += "#different"
    if case == "list":
        obs["artifacts"] = []
    raw["artifacts"] = [*uris.values(), path.as_uri()]
    if case == "two":
        raw["observations"].append(obs.copy())
    if case == "misleading_dimensions":
        obs["metrics"]["width"] = 2
    if case == "verification_hash":
        raw["verification_result"]["artifact_hashes"] = {"color": "sha256:" + "1" * 64}
    if case == "parent_move":
        outside = folder.parent / "different"
        outside.mkdir()
        files["color"].rename(outside / "color.png")
        uris["color"] = (outside / "color.png").as_uri()
        raw["artifacts"][0] = uris["color"]
    if case == "duplicates":
        raw["artifacts"].append(uris["color"])
    if case == "trailing_iend":
        depth = files["depth"]
        body = depth.read_bytes()
        depth.write_bytes(body + body[-12:])
        obs["artifact_hashes"]["depth"] = "sha256:" + hashlib.sha256(depth.read_bytes()).hexdigest()
    if case == "bad_state":
        raw["evidence_level"] = []
    if case == "bad_stage":
        raw["acknowledgement_stage"] = {}
    if case == "bad_time":
        raw["finished_at"] = "0001-01-01T00:00:00Z"
    if case == "overflow":
        raw["finished_at"] = "9999-12-31T23:59:59Z"
    if case == "no_obs":
        raw["observations"] = 1
    if case == "embedded_nul":
        uris["depth"] += "%00"
        raw["artifacts"][1] = uris["depth"]
    if case == "rogue_mode":
        raw["transitions"].append({"state": "FAILED", "at": raw["finished_at"]})
    text = json.dumps(raw)
    if case == "duplicate":
        text = '{"verified":false,' + text[1:]
    path.write_text(text)
    report = verify_installed_robot_pack(
        instance.instance_id,
        stage="read-only",
        home=home,
        discovery_report=_discovery(instance.device.serial),
        adapter_probe=_tools,
        receipt_path=path,
    )
    check = next(item for item in report.checks if item.id == "read-only.rgbd-artifact-receipt")
    assert check.status == "fail"
    assert report.observed_candidate_tier is None and not report.passed


@pytest.mark.parametrize("cause", ["duplicate", "receipt", "data", "symlink", "parentlink"])
def test_report_publication_does_not_change_evidence(installed_pack, cause):
    home = installed_pack[0]
    instance = _instance(home)
    receipt = _receipt(home, instance)
    artifact = receipt.parent / "color.png"
    before = {path: path.read_bytes() for path in [receipt, artifact]}
    output = home / "my-evidence.json"
    if cause == "duplicate":
        output.write_text("prior report")
    if cause == "receipt":
        output = receipt
    if cause == "data":
        output = artifact
    if cause == "symlink":
        output.symlink_to(receipt)
    if cause == "parentlink":
        parent = home / "linked"
        parent.symlink_to(receipt.parent, target_is_directory=True)
        output = parent / "extra.json"
    with pytest.raises(ValueError, match="evidence report"):
        verify_installed_robot_pack(
            instance.instance_id,
            stage="read-only",
            home=home,
            discovery_report=_discovery(instance.device.serial),
            adapter_probe=_tools,
            receipt_path=receipt,
            output_path=output,
        )
    assert all(path.read_bytes() == payload for path, payload in before.items())
    if cause == "duplicate":
        assert output.read_text() == "prior report"
    if cause == "parentlink":
        assert not output.exists()
