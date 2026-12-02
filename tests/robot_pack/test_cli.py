from __future__ import annotations

import json
from pathlib import Path

from rosclaw.robot_pack.cli import dispatch_robot_pack_argv


def test_fast_path_add_and_contract_verify(tmp_path: Path, capsys) -> None:
    home = tmp_path / "home"

    add_code = dispatch_robot_pack_argv(
        ["robot", "add", "realsense", "--home", str(home), "--json"]
    )
    add_payload = json.loads(capsys.readouterr().out)
    verify_code = dispatch_robot_pack_argv(
        [
            "robot",
            "verify",
            "realsense",
            "--stage",
            "contract",
            "--home",
            str(home),
            "--json",
        ]
    )
    verify_payload = json.loads(capsys.readouterr().out)

    assert add_code == 0
    assert add_payload["signature_status"] == "valid"
    assert verify_code == 0
    assert verify_payload["passed"] is True
    assert verify_payload["support_tier"] == "H1_CONTRACT_VERIFIED"


def test_install_and_status_use_robot_integration_product_language(
    tmp_path: Path,
    capsys,
) -> None:
    home = tmp_path / "home"
    install_code = dispatch_robot_pack_argv(
        ["robot", "install", "realsense", "--home", str(home), "--json"]
    )
    install_payload = json.loads(capsys.readouterr().out)
    status_code = dispatch_robot_pack_argv(
        ["robot", "status", "realsense", "--home", str(home), "--json"]
    )
    status_payload = json.loads(capsys.readouterr().out)

    assert install_code == 0
    assert install_payload["kind"] == "RobotIntegration"
    assert install_payload["internal_kind"] == "RobotPack"
    assert status_code == 0
    assert status_payload["kind"] == "RobotIntegration"
    assert status_payload["configured"] is False
    assert status_payload["readiness"]["contract_verified"] is True


def test_install_reports_signature_rejection_as_json(copied_pack, tmp_path, capsys) -> None:
    (copied_pack / "signatures/manifest.ed25519").unlink()
    home = tmp_path / "home"

    code = dispatch_robot_pack_argv(
        ["robot", "install", str(copied_pack), "--home", str(home), "--json"]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert code == 2
    assert payload["ok"] is False
    assert payload["error"]["code"] == "ROBOT_PACK_INSTALL_FAILED"
    assert "required signature missing" in payload["error"]["message"]
    assert captured.err == ""
    assert not home.exists()


def test_offline_configuration_does_not_pass_read_only_verification(
    tmp_path: Path,
    capsys,
) -> None:
    home = tmp_path / "home"
    assert (
        dispatch_robot_pack_argv(["robot", "add", "realsense", "--home", str(home), "--json"]) == 0
    )
    capsys.readouterr()
    assert (
        dispatch_robot_pack_argv(
            [
                "robot",
                "configure",
                "realsense",
                "--home",
                str(home),
                "--instance",
                "offline-camera",
                "--model",
                "D405",
                "--serial",
                "OFFLINE",
                "--allow-offline",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()

    code = dispatch_robot_pack_argv(
        [
            "robot",
            "verify",
            "offline-camera",
            "--stage",
            "read-only",
            "--home",
            str(home),
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == 3
    assert payload["passed"] is False
    assert payload["support_tier"] == "H1_CONTRACT_VERIFIED"
    assert payload["observed_candidate_tier"] is None
