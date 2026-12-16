"""Stage the five qualification archives before parallel regression starts."""

import hashlib
import subprocess
from pathlib import Path

import mujoco_menagerie as mm

MODELS = ("dynamixel_2r", "ufactory_xarm7", "hello_robot_stretch_3", "unitree_go2", "unitree_g1")


def prepare(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        robot = mm.get(name)
        archive = directory / robot.asset
        if archive.is_file() and hashlib.sha256(archive.read_bytes()).hexdigest() == robot.sha256:
            print("Verified cached", archive.name, flush=True)
            continue
        # curl honors Retry-After on 429. Never publish a partial or mismatched archive.
        temp = archive.with_suffix(".part")
        print("Fetching", archive.name, flush=True)
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry",
                "6",
                "--retry-max-time",
                "240",
                "--max-time",
                "90",
                "--output",
                str(temp),
                f"{mm.Cache().base_url}/{robot.asset}",
            ],
            check=True,
        )
        if hashlib.sha256(temp.read_bytes()).hexdigest() != robot.sha256:
            raise ValueError(f"Menagerie checksum mismatch for {robot.asset}")
        temp.replace(archive)
    # The upstream loader checks the archive size and SHA-256 again before extraction.
    mm.prefetch(MODELS, cache=mm.Cache(base_url=directory.resolve().as_uri()))


if __name__ == "__main__":
    prepare(Path.home() / ".cache/rosclaw-menagerie-archives")
