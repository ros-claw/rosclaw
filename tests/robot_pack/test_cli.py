from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from rosclaw.robot_pack.cli import dispatch_robot_pack_argv


@pytest.mark.parametrize("target", ["lab", "realsense", "realsense-d400"])
def test_status_uses_the_current_binding_for_instances_and_aliases(installed_pack, target, capsys):
    from rosclaw.robot_pack.instance import configure_robot_instance

    home, _, _ = installed_pack
    configure_robot_instance(
        "realsense", home=home, instance_id="lab", serial="SN", model="D405", allow_offline=True
    )
    cmd = ["robot", "status", target, "--home", str(home), "--json"]
    assert dispatch_robot_pack_argv(cmd) == 0
    loaded = json.loads(capsys.readouterr().out)
    assert loaded["configured"] and loaded["instance"]["instance_id"] == "lab"
    body = home / "bodies/lab/body.yaml"
    data = yaml.safe_load(body.read_bytes())
    data["body_instance"]["serial_number"] = "OTHER"
    body.write_text(yaml.safe_dump(data))
    assert dispatch_robot_pack_argv(cmd) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "ROBOT_PACK_BINDING_INVALID"


def test_status_reports_ambiguous_alias_without_falling_back_to_unconfigured_pack(
    installed_pack, capsys
):
    from rosclaw.robot_pack.instance import configure_robot_instance

    home, _, _ = installed_pack
    for name in ("cam1", "cam2"):
        configure_robot_instance(
            "realsense", home=home, instance_id=name, serial=name, model="D405", allow_offline=True
        )
    assert (
        dispatch_robot_pack_argv(["robot", "status", "realsense", "--home", str(home), "--json"])
        == 2
    )
    assert "Multiple configured" in json.loads(capsys.readouterr().out)["error"]["message"]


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


def test_robot_install_rechecks_the_installed_adapter(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from rosclaw.mcp.onboarding import source_installer

    def installed(*args, **kwargs):
        return SimpleNamespace(
            success=True, commit=kwargs["revision"], errors=[], to_dict=lambda: {}
        )

    monkeypatch.setattr(source_installer, "install_from_git", installed)
    code = dispatch_robot_pack_argv(
        ["robot", "install", "limo", "--install-adapter", "--home", str(tmp_path), "--json"]
    )
    result = json.loads(capsys.readouterr().out)
    assert code == 2 and not result["ok"]
    assert result["pack_installed"] and result["status"] == "pack_installed_adapter_failed"
    assert result["transport_adapter"]["status"] == "not_installed"
    assert result["transport_adapter"]["error"]
