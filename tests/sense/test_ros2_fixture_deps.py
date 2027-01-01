"""The isolated ROS Sense fixture must import Core pydantic v2 APIs."""

from pathlib import Path

DOCKERFILE = Path(__file__).resolve().parent / "integration" / "Dockerfile"


def test_sense_fixture_installs_pydantic_v2_for_typeadapter():
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert "python3-pydantic" not in text
    assert "pydantic>=2.0,<3" in text
    assert "from pydantic import TypeAdapter" in text
