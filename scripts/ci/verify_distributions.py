"""Check the complete Core and Sandbox distribution set without importing it."""

import argparse
import hashlib
import json
import re
import tarfile
import tomllib
import zipfile
from email.parser import BytesHeaderParser
from pathlib import Path

PACKAGES = ("rosclaw", "rosclaw_sandbox_lean", "rosclaw_sandbox_mujoco")


def verify_metadata(path: Path, name: str, version: str, sha: str) -> None:
    base = f"{name}-{version}"
    stamp = "rosclaw/_build_stamp.json"
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            if len(set(wheel.namelist())) != len(wheel.namelist()):
                raise ValueError(f"duplicate wheel entry in {path}")
            metadata = wheel.read(f"{base}.dist-info/METADATA")
            if name == "rosclaw":
                commit = wheel.read(stamp)
    else:
        with tarfile.open(path, "r:gz") as source:
            names = source.getnames()
            if len(set(names)) != len(names):
                raise ValueError(f"duplicate source entry in {path}")

            def read_file(member: str) -> bytes:
                info = source.getmember(f"{base}/{member}")
                if not info.isfile() or (stream := source.extractfile(info)) is None:
                    raise ValueError(f"missing regular file {member} in {path}")
                return stream.read()

            metadata = read_file("PKG-INFO")
            if name == "rosclaw":
                commit = read_file(f"src/{stamp}")
    headers = BytesHeaderParser().parsebytes(metadata)
    if headers.get_all("Name") != [name.replace("_", "-")] or headers.get_all("Version") != [
        version
    ]:
        raise ValueError(f"wrong package or version in {path}")
    if name == "rosclaw":
        if json.loads(commit) != {"commit": sha}:
            raise ValueError(f"wrong build stamp in {path}")
    elif f"rosclaw=={version}" not in headers.get_all("Requires-Dist", []):
        raise ValueError(f"wrong Core pin in {path}")


def verify(dist: Path, version: str, sha: str, approved: str | None = None) -> str:
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("expected a full commit SHA")
    files = {
        f"{name}-{version}{suffix}": name
        for name in PACKAGES
        for suffix in ("-py3-none-any.whl", ".tar.gz")
    }
    entries = list(dist.iterdir())
    if {p.name for p in entries} != set(files) | {"SHA256SUMS"} or any(
        p.is_symlink() or not p.is_file() for p in entries
    ):
        raise ValueError("expected only six regular distributions and SHA256SUMS")
    manifest = (dist / "SHA256SUMS").read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    if approved is not None and approved != digest:
        raise ValueError("manifest differs from approved digest")
    # Never use paths supplied by the manifest to read files.
    expected = []
    for filename in files:
        with (dist / filename).open("rb") as stream:
            expected.append(f"{hashlib.file_digest(stream, 'sha256').hexdigest()}  {filename}")
    if sorted(manifest.decode("ascii").splitlines()) != sorted(expected):
        raise ValueError("incomplete or incorrect SHA256SUMS")
    for filename, name in files.items():
        verify_metadata(dist / filename, name, version, sha)
    return digest


def check_target(version: str, tag: str, tag_sha: str, sha: str, rehearsal: bool) -> None:
    if rehearsal:
        if tag or tag_sha:
            raise ValueError("TestPyPI does not accept a production tag")
    elif (
        not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version)
        or tag != f"v{version}"
        or tag_sha != sha
    ):
        raise ValueError("production requires the stable version tag at the exact candidate SHA")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--approved-digest")
    parser.add_argument("--tag", default="")
    parser.add_argument("--tag-sha", default="")
    parser.add_argument("--rehearsal", action="store_true")
    args = parser.parse_args()
    with Path("pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]
    if args.approved_digest is not None or args.tag or args.tag_sha or args.rehearsal:
        if not args.approved_digest:
            parser.error("missing approved manifest digest")
        check_target(version, args.tag, args.tag_sha, args.sha, args.rehearsal)
    print("SHA256SUMS digest", verify(args.dist, version, args.sha, args.approved_digest))


if __name__ == "__main__":
    main()
