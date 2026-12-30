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


def _installed_path(name: str, member: str, moves: dict[str, str]) -> str | None:
    """Map source files to the installed paths used by the three Hatch builds."""
    if member.startswith("src/"):
        return member[4:]
    if member.startswith("e-urdf-zoo/"):
        if name == "rosclaw_sandbox_mujoco":
            return f"{name}/{member}"
        if name == "rosclaw" and (
            member == "e-urdf-zoo/ur5e/robot.urdf"
            or (member.count("/") == 2 and member.endswith(".yaml"))
        ):
            return "rosclaw/eurdf_zoo_data/" + member.split("/", 1)[1]
    for before, after in moves.items():
        if member == before or member.startswith(before + "/"):
            return after + member[len(before) :]
    return None


def _source(
    path: Path, name: str, base: str, stamp: str
) -> tuple[bytes, bytes | None, dict[str, bytes]]:
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        if len({m.name for m in members}) != len(members):
            raise ValueError(f"duplicate source entry in {path}")

        def read_file(member: str) -> bytes:
            info = archive.getmember(f"{base}/{member}")
            if not info.isfile() or (stream := archive.extractfile(info)) is None:
                raise ValueError(f"missing regular file {member} in {path}")
            return stream.read()

        moves = {}
        if name == "rosclaw":
            config = tomllib.loads(read_file("pyproject.toml").decode())
            moves = config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
        files = {}
        for member in members:
            if member.isdir():
                continue
            if not member.isfile() or not member.name.startswith(f"{base}/"):
                raise ValueError(f"unexpected source payload in {path}")
            dest = _installed_path(name, member.name.removeprefix(f"{base}/"), moves)
            if dest is None:
                continue
            if dest in files:
                raise ValueError(f"duplicate installed payload in {path}: {dest}")
            with archive.extractfile(member) as stream:
                files[dest] = hashlib.file_digest(stream, "sha256").digest()
        commit = read_file(f"src/{stamp}") if stamp in files else None
        return read_file("PKG-INFO"), commit, files


def verify_metadata(path: Path, name: str, version: str, sha: str) -> dict[str, bytes]:
    """Validate the identity and return hashes for source/wheel comparison."""
    base = f"{name}-{version}"
    stamp = f"{name}/_build_stamp.json"
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            names = wheel.namelist()
            if len(set(names)) != len(names):
                raise ValueError(f"duplicate wheel entry in {path}")
            metadata = wheel.read(f"{base}.dist-info/METADATA")
            files = {
                n: hashlib.sha256(wheel.read(n)).digest()
                for n in names
                if not n.startswith(f"{base}.dist-info/") and not n.endswith("/")
            }
            commit = wheel.read(stamp) if stamp in names else None
    else:
        metadata, commit, files = _source(path, name, base, stamp)
    if not commit or json.loads(commit) != {"commit": sha}:
        raise ValueError(f"wrong build stamp in {path}")
    headers = BytesHeaderParser().parsebytes(metadata)
    if headers.get_all("Name") != [name.replace("_", "-")] or headers.get_all("Version") != [
        version
    ]:
        raise ValueError(f"wrong package or version in {path}")
    if name != "rosclaw" and f"rosclaw=={version}" not in headers.get_all("Requires-Dist", []):
        raise ValueError(f"wrong Core pin in {path}")
    files[f"{base}.dist-info/METADATA"] = hashlib.sha256(metadata).digest()
    return files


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
    for name in PACKAGES:
        wheel = verify_metadata(dist / f"{name}-{version}-py3-none-any.whl", name, version, sha)
        source = verify_metadata(dist / f"{name}-{version}.tar.gz", name, version, sha)
        if wheel != source:
            changed = sorted(
                k for k in wheel.keys() | source.keys() if wheel.get(k) != source.get(k)
            )
            raise ValueError(f"{name} wheel/source payload mismatch: {changed[:5]}")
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
