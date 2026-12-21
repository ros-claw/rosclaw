"""Robot profile discovery must not initialize the legacy runtime or probe devices."""

import json
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "command, status",
    [
        (["list"], 0),
        (["inspect", "d405"], 0),
        (["inspect", "missing_profile"], 1),
        (["validate", "ur5e"], 0),
    ],
)
def test_offline_profiles(command, status, tmp_path, monkeypatch):
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path))
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from rosclaw.entrypoint import main
status=main()
assert not {'rosclaw.cli','rosclaw.core.runtime','mujoco','rospy','pyseekdb'} & sys.modules.keys()
sys.exit(status)
""",
            "robot",
            *command,
            "--json",
        ],
        text=True,
        capture_output=True,
        timeout=35,
    )
    assert result.returncode == status, result.stderr
    data = json.loads(result.stdout)
    if status:
        assert data["error"] == "PROFILE_NOT_FOUND"
    elif command[0] == "list":
        rows = data["profiles"]
        profiles = {r["robot_id"]: r["aliases"] for r in rows}
        assert len(rows) == len(profiles)
        assert "d405" in profiles["realsense_d405"]
        assert "sim_ur5e" in profiles["ur5e"]
        assert not set(profiles).intersection(a for row in rows for a in row["aliases"])
    elif command[0] == "inspect":
        assert data["robot_id"] == "realsense_d405"
        assert data["safety"]["environment"]["perception_only"] is True
    else:
        assert data["valid"] is True
    assert not list(tmp_path.iterdir())
