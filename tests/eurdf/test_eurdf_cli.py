"""Tests for ``rosclaw.eurdf.cli``."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pytest
import yaml

from rosclaw.eurdf.cli import (
    add_eurdf_subparser,
    cmd_eurdf_cache_list,
    cmd_eurdf_pull,
    dispatch_eurdf_command,
)
from rosclaw.eurdf.zoo_client import E_URDF_ZOO_AVAILABLE

pytestmark = pytest.mark.skipif(
    not E_URDF_ZOO_AVAILABLE,
    reason="e_urdf_zoo package is not installed",
)


@pytest.fixture
def zoo_path() -> Path:
    return Path(__file__).parent.parent.parent / "e-urdf-zoo" / "robots"


@pytest.fixture
def parser(zoo_path: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    add_eurdf_subparser(subparsers)
    return parser


def test_cli_info_human(parser: argparse.ArgumentParser, zoo_path: Path) -> None:
    args = parser.parse_args(
        ["eurdf", "info", "dexhands/inspire_hand/right", "--zoo-path", str(zoo_path)]
    )
    assert dispatch_eurdf_command(args) == 0


def test_cli_info_json(parser: argparse.ArgumentParser, zoo_path: Path) -> None:
    args = parser.parse_args(
        ["eurdf", "info", "dexhands/inspire_hand/right", "--json", "--zoo-path", str(zoo_path)]
    )
    assert dispatch_eurdf_command(args) == 0


def test_info_respects_safety_even_when_manifest_allows_motion(parser, tmp_path, zoo_path, capsys):
    hand = "dexhands/inspire_hand/right"
    source = shutil.copytree(zoo_path / hand, tmp_path / "model")
    manifest = source / "manifest.yaml"
    data = yaml.safe_load(manifest.read_text())
    data["runtime_policy"]["real_robot_execution_allowed"] = True
    manifest.write_text(yaml.safe_dump(data))
    args = parser.parse_args(["eurdf", "info", hand, "--json", "--source", str(source)])
    assert dispatch_eurdf_command(args) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["real_robot_execution_allowed"] is False
    assert all(c["real_robot_execution_allowed"] is False for c in info["capabilities"])


def test_cli_search_json(parser: argparse.ArgumentParser, zoo_path: Path) -> None:
    args = parser.parse_args(["eurdf", "search", "inspire", "--json", "--zoo-path", str(zoo_path)])
    assert dispatch_eurdf_command(args) == 0


def test_cli_validate(parser: argparse.ArgumentParser, zoo_path: Path) -> None:
    args = parser.parse_args(
        ["eurdf", "validate", "dexhands/inspire_hand/right", "--zoo-path", str(zoo_path)]
    )
    assert dispatch_eurdf_command(args) == 0


def test_cli_pull_and_cache_list(
    parser: argparse.ArgumentParser,
    zoo_path: Path,
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    args = parser.parse_args(
        [
            "eurdf",
            "pull",
            "dexhands/inspire_hand/right",
            "--zoo-path",
            str(zoo_path),
            "--source",
            str(zoo_path / "dexhands" / "inspire_hand" / "right"),
        ]
    )
    assert cmd_eurdf_pull(args) == 0
    assert "right@1.0.0" in capsys.readouterr().out
    assert cmd_eurdf_pull(args) == 0
    capsys.readouterr()
    assert cmd_eurdf_cache_list(parser.parse_args(["eurdf", "cache", "list", "--json"])) == 0
    (cached,) = json.loads(capsys.readouterr().out)
    assert cached["version"] == "1.0.0"
    assert cached["asset_id"] == args.asset_id


def test_cli_cache_list_empty(parser: argparse.ArgumentParser, tmp_path: Path) -> None:
    args = parser.parse_args(["eurdf", "cache", "list", "--json"])
    # The default cache dir is empty in CI; command should still succeed.
    assert cmd_eurdf_cache_list(args) == 0


def test_cli_help_when_no_subcommand(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args(["eurdf"])
    assert dispatch_eurdf_command(args) == 1
