"""Product discovery must work without any local database or writable checkout."""

from rosclaw.cognition.index.query import health, robot_chain, search
from rosclaw.cognition.resolver import resolve_resource


def test_live_product_discovery(tmp_path):
    robot = tmp_path / "e-urdf-zoo" / "tiny"
    robot.mkdir(parents=True)
    profile = robot / "robot.eurdf.yaml"
    profile.write_text("version: 1")
    skills = tmp_path / "plugins" / "rosclaw-harness" / "skills" / "robot"
    skills.mkdir(parents=True)
    (skills / "SKILL.md").write_text("使用机械臂")
    assert health(tmp_path)["entity_count"] == 4
    assert search(tmp_path, "机械臂")[0]["kind"] == "skill"
    assert search(tmp_path, "tiny", limit=0) == []
    chain = robot_chain(tmp_path, "sim/tiny")
    assert chain["eurdf_path"] == str(profile)
    profile.write_text("version: 2")
    assert robot_chain(tmp_path, "tiny")["digest"] != chain["digest"]
    assert robot_chain(tmp_path, "../tiny") is None
    assert resolve_resource("robot", "tiny", product_root=tmp_path)["paths"]["profile"] == str(
        profile
    )
    profile.unlink()
    assert robot_chain(tmp_path, "tiny") is None
    assert not (tmp_path / ".rosclaw-index").exists()
