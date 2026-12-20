"""Install immutable catalog versions. Only the atomic index makes a tree visible."""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import time
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from rosclaw.firstboot.workspace import get_rosclaw_home
from rosclaw.hub._compat import extract_tar_gz
from rosclaw.skill.catalog_service import SkillCatalogService
from rosclaw.skill.installed import (
    checked_manifest,
    installed_index,
    read_manifest,
    skill_path,
    tree_digest,
)
from rosclaw.skill.sources import CatalogHit, CatalogSourceError
from rosclaw.utils.files import open_directory, publish_bytes, regular_file

_FETCH_TIMEOUT = 60.0
_MAX_DOWNLOAD = 64 * 1024 * 1024
_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    EOFError,
    RecursionError,
    tarfile.TarError,
    yaml.YAMLError,
    CatalogSourceError,
    zlib.error,
)


class SkillInstallError(Exception):
    """A requested skill could not be verified or activated."""


def sha256_dir(path: Path) -> str:
    """Directory digest matching the official registry builder's recipe:
    sha256 over sorted ``relpath_bytes + file_bytes`` (ros-claw/skills
    ``scripts/build_registry.py``)."""
    h = hashlib.sha256()
    for p in sorted(path.rglob("*")):
        if p.is_file() and ".git" not in p.parts:
            h.update(str(p.relative_to(path)).encode())
            with regular_file(p.absolute(), None) as (stream, _):
                hashlib.file_digest(stream, lambda: h)
    return "sha256:" + h.hexdigest()


@dataclass
class InstallReceipt:
    name: str
    version: str
    package_digest: str
    install_dir: Path
    trust: str  # Catalog provenance only. No signature claim.
    source_commit: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "package_digest": self.package_digest,
            "install_dir": str(self.install_dir),
            "trust": self.trust,
            "source_commit": self.source_commit,
        }


class SkillInstaller:
    """Installs catalog skills into ``$ROSCLAW_HOME/skills``."""

    def __init__(
        self, home: Path | None = None, catalog: SkillCatalogService | None = None
    ) -> None:
        self._home = Path(home) if home is not None else get_rosclaw_home()
        self._catalog = catalog or SkillCatalogService.default(self._home)

    @property
    def skills_dir(self) -> Path:
        return self._home.absolute() / "skills"

    @property
    def lockfile(self) -> Path:
        return self.skills_dir / "installed.lock.json"

    def installed(self, ref: str) -> InstallReceipt | None:
        """Use the local pin only after rechecking its actual content."""
        try:
            entry = installed_index(self._home).get(ref)
            if entry is None:
                return None
            checked_manifest(self._home, ref, entry)
            if "tree_sha256" not in entry:
                return None
            return InstallReceipt(
                ref,
                entry["version"],
                entry["package_digest"],
                skill_path(self._home, ref, entry["version"]),
                entry["trust"],
                entry.get("source_commit", ""),
            )
        except _ERRORS as exc:
            raise SkillInstallError(f"Invalid installed skill: {exc}") from exc

    def install(self, ref: str) -> InstallReceipt:
        if "/" not in ref:
            raise SkillInstallError("Expected a namespaced skill")
        try:
            hit = self._catalog.install_candidate(ref)
            if hit is None:
                raise SkillInstallError(f"Skill {ref!r} not found in catalog")
            if not hit.installable:
                raise SkillInstallError(f"Skill {ref!r} is not installable")
            target = skill_path(self._home, ref, hit.version)
            digest = hit.raw.get("checksums", {}).get("package_sha256")
            if not isinstance(digest, str) or not re.fullmatch("sha256:[0-9a-f]{64}", digest):
                raise SkillInstallError("Missing or invalid package_sha256")
            url, commit, subdir = _source(hit)
            payload = _fetch(url, local=hit.local_registry)
            if not subdir and "sha256:" + hashlib.sha256(payload).hexdigest() != digest:
                raise SkillInstallError("Package digest mismatch")
            with (
                open_directory(self.skills_dir, create=True) as directory,
                tempfile.TemporaryDirectory(dir=self.skills_dir, prefix=".install-") as tmp,
            ):
                root = Path(tmp) / "contents"
                extract_tar_gz(io.BytesIO(payload), root)
                if subdir or not (root / "skill.yaml").is_file():
                    roots = list(root.iterdir())
                    if len(roots) != 1 or not roots[0].is_dir():
                        raise ValueError("Ambiguous skill archive root")
                    root = roots[0] / subdir
                if subdir and sha256_dir(root) != digest:
                    raise SkillInstallError("Package digest mismatch")
                read_manifest(root, ref, hit.version)
                pin = tree_digest(root)
                receipt = InstallReceipt(
                    ref,
                    hit.version,
                    digest,
                    target,
                    "official" if hit.official else "third_party",
                    commit,
                )
                # Downloads and extraction happen before the short activation lock.
                fcntl.flock(directory, fcntl.LOCK_EX)
                return self._activate(directory, root, receipt, pin, hit)
        except _ERRORS as exc:
            raise SkillInstallError(f"Cannot install {ref!r}: {exc}") from exc

    def _activate(
        self, directory: int, root: Path, receipt: InstallReceipt, pin: str, hit: CatalogHit
    ) -> InstallReceipt:
        entries = installed_index(self._home)
        name, version, target = receipt.name, receipt.version, receipt.install_dir
        previous = entries.get(name, {})
        if (
            previous.get("version") == version
            and previous.get("package_digest") != receipt.package_digest
        ):
            raise ValueError("A different digest already pins this skill version")
        if previous.get("version") == version and previous.get("tree_sha256") == pin:
            existing = self.installed(name)
            if existing is not None:
                return existing
        if previous.get("version") == version and "tree_sha256" in previous:
            raise ValueError("Skill version content conflict")

        with open_directory(target.parent, create=True) as parent:
            created = False
            if target.is_symlink():
                raise ValueError("Linked skill version directory")
            if target.exists():
                # A crash after the rename can leave an unindexed complete tree.
                # A retry may adopt only the same verified bytes.
                if not target.is_dir() or tree_digest(target) != pin:
                    raise ValueError("Refusing to replace an existing skill directory")
            else:
                os.rename(root, version, dst_dir_fd=parent)
                created = True
            try:
                os.fsync(parent)
                entries[name] = {
                    "version": version,
                    "source_commit": receipt.source_commit,
                    "package_digest": receipt.package_digest,
                    "tree_sha256": pin,
                    "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "trust": receipt.trust,
                    "verification_status": hit.verification_status,
                }
                publish_bytes(directory, self.lockfile.name, json.dumps(entries, indent=2).encode())
            except Exception:
                # A failed fsync after a successful replace must keep the active tree.
                if created and installed_index(self._home).get(name, {}).get("version") != version:
                    shutil.rmtree(version, dir_fd=parent)
                raise
        return receipt


def _source(hit: CatalogHit) -> tuple[str, str, str]:
    source = hit.raw["source"]
    if source.get("type") == "tarball":
        return source["url"], "", ""
    if source.get("type") != "github_subdir":
        raise ValueError("Unsupported catalog source")
    repo = source["repo"].rstrip("/").removesuffix(".git").removeprefix("https://github.com/")
    ref, subdir = source.get("ref", "main"), source["subdir"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("Invalid GitHub repository")
    for path in (repo, ref, subdir):
        if not all(re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", part) for part in path.split("/")):
            raise ValueError("Invalid GitHub skill path")
    commit = ref
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        commit = json.loads(_fetch(f"https://api.github.com/repos/{repo}/commits/{ref}"))["sha"]
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("Invalid GitHub commit")
    url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
    if "archive_url" in source:
        if not hit.local_registry or urlsplit(source["archive_url"]).scheme != "file":
            raise ValueError("Archive overrides require a local catalog and file")
        url = source["archive_url"]
    return url, commit, subdir


def _fetch(url: str, *, local: bool = False) -> bytes:
    allowed = {"https", "file"} if local else {"https"}
    if not isinstance(url, str) or urlsplit(url).scheme not in allowed:
        raise ValueError("Invalid skill source URL")
    with urllib.request.urlopen(url, timeout=_FETCH_TIMEOUT) as response:
        if urlsplit(response.geturl()).scheme not in allowed:
            raise ValueError("Invalid skill source redirect")
        data = response.read(_MAX_DOWNLOAD + 1)
    if len(data) > _MAX_DOWNLOAD:
        raise ValueError("Skill package exceeds download limit")
    return data
