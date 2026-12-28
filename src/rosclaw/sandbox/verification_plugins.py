"""Discover signed numeric verifier modules without importing plugin code."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from rosclaw import __version__
from rosclaw.contracts.common import canonical_json
from rosclaw.sandbox.validation import Digest, Identifier, _read_regular_file
from rosclaw.utils.files import parse_json_object

ENTRY_POINT_GROUP = "rosclaw.verification_plugins"
MAX_MANIFEST_BYTES = 32 * 1024
MAX_SOURCE_BYTES = 64 * 1024
SIGNATURE_DOMAIN = b"ROSCLAW-VERIFICATION-PLUGIN-V1\x00"
_ENTRY_POINT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*:[A-Za-z_][A-Za-z0-9_]*", re.ASCII)


class VerificationPluginError(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class VerificationPluginManifest(_StrictModel):
    api_version: int
    plugin_id: Identifier
    kind: Literal["verification"]
    backend_version: Identifier
    compatible_core_range: str = Field(min_length=1, max_length=128)
    entry_point: str = Field(min_length=3, max_length=160)
    evidence_kind: Literal["NUMERIC_CHECK"]
    property_ids: list[Identifier] = Field(min_length=1, max_length=32)
    isolation_class: Literal["linux-python-stdlib"]
    max_artifact_bytes: int = Field(gt=0, le=16 * 1024 * 1024)
    source_sha256: Digest

    @field_validator("property_ids")
    @classmethod
    def unique_properties(cls, properties: list[str]) -> list[str]:
        if len(properties) != len(set(properties)):
            raise ValueError("Duplicate verification property")
        return properties


class _SignedManifest(_StrictModel):
    manifest: VerificationPluginManifest
    signature: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{128}$")]


class _Pin(_StrictModel):
    public_key: Digest
    manifest_sha256: Digest


class _Trust(_StrictModel):
    version: Literal[1]
    plugins: dict[Identifier, _Pin]


@dataclass(frozen=True)
class VerificationPlugin:
    manifest: VerificationPluginManifest
    manifest_sha256: str
    source: bytes


class VerificationPluginRegistry:
    """Read packages from an operator-selected wheel installation directory.

    The directory must not be on the host's import path. The caller supplies
    trust separately from the installed distributions and requests.
    """

    def __init__(self, install_root: Path, trust_path: Path):
        self._install_root = install_root.resolve()
        self._trust_path = trust_path

    def _entries(self) -> dict[str, list[metadata.EntryPoint]]:
        entries: dict[str, list[metadata.EntryPoint]] = {}
        for distribution in metadata.distributions(path=[str(self._install_root)]):
            for entry in distribution.entry_points:
                if entry.group == ENTRY_POINT_GROUP and len(entry.name) <= 160:
                    entries.setdefault(entry.name, []).append(entry)
        return entries

    def discover(self) -> list[dict[str, Any]]:
        catalog = []
        for name, entries in sorted(self._entries().items()):
            try:
                plugin = self._resolve(name, entries)
            except VerificationPluginError as exc:
                catalog.append({"backend_id": name, "status": "UNSUPPORTED", "reason": exc.code})
            else:
                catalog.append({
                    "backend_id": name,
                    "status": "READY",
                    "manifest_sha256": plugin.manifest_sha256,
                    "manifest": plugin.manifest.model_dump(),
                })
        return catalog

    def resolve(self, name: str) -> VerificationPlugin:
        return self._resolve(name, self._entries().get(name, []))

    def _resolve(self, name: str, entries: list[metadata.EntryPoint]) -> VerificationPlugin:
        if not entries:
            raise VerificationPluginError("PLUGIN_MISSING")
        if len(entries) != 1:
            raise VerificationPluginError("PLUGIN_DUPLICATE")
        try:
            raw = _read_regular_file(self._trust_path, MAX_MANIFEST_BYTES)
            trust = _Trust.model_validate(parse_json_object(raw))
        except (OSError, ValueError, RecursionError) as exc:
            raise VerificationPluginError("PLUGIN_TRUST_INVALID") from exc
        pin = trust.plugins.get(name)
        if pin is None:
            raise VerificationPluginError("PLUGIN_UNTRUSTED")

        entry = entries[0]
        if not _ENTRY_POINT.fullmatch(entry.value):
            raise VerificationPluginError("PLUGIN_ENTRY_POINT_INVALID")
        module, _ = entry.value.split(":")
        manifest_bytes = self._read_package_file(entry, f"{module}.rosclaw-verifier.json", MAX_MANIFEST_BYTES)
        if hashlib.sha256(manifest_bytes).hexdigest() != pin.manifest_sha256:
            raise VerificationPluginError("PLUGIN_MANIFEST_UNPINNED")
        try:
            signed = _SignedManifest.model_validate(parse_json_object(manifest_bytes))
            manifest = signed.manifest
            Ed25519PublicKey.from_public_bytes(bytes.fromhex(pin.public_key)).verify(
                bytes.fromhex(signed.signature),
                SIGNATURE_DOMAIN + canonical_json(manifest.model_dump()).encode(),
            )
        except InvalidSignature as exc:
            raise VerificationPluginError("PLUGIN_SIGNATURE_INVALID") from exc
        except (ValueError, RecursionError) as exc:
            raise VerificationPluginError("PLUGIN_MANIFEST_INVALID") from exc
        if (
            manifest.plugin_id != name or manifest.entry_point != entry.value
            or entry.dist is None or entry.dist.version != manifest.backend_version
        ):
            raise VerificationPluginError("PLUGIN_MANIFEST_IDENTITY_MISMATCH")
        try:
            compatible = SpecifierSet(manifest.compatible_core_range).contains(__version__, prereleases=True)
        except InvalidSpecifier as exc:
            raise VerificationPluginError("PLUGIN_INCOMPATIBLE") from exc
        if manifest.api_version != 1 or not compatible:
            raise VerificationPluginError("PLUGIN_INCOMPATIBLE")
        source = self._read_package_file(entry, f"{module}.py", MAX_SOURCE_BYTES)
        if hashlib.sha256(source).hexdigest() != manifest.source_sha256:
            raise VerificationPluginError("PLUGIN_SOURCE_MISMATCH")
        return VerificationPlugin(manifest, pin.manifest_sha256, source)

    def _read_package_file(self, entry: metadata.EntryPoint, name: str, limit: int) -> bytes:
        # A root-level module is the whole v1 plugin payload. It is staged
        # from verified bytes, never imported from the installation directory.
        dist = entry.dist
        if dist is None or not any(path == PurePosixPath(name) for path in (dist.files or ())):
            raise VerificationPluginError("PLUGIN_PACKAGE_FILE_INVALID")
        path = Path(str(dist.locate_file(name)))
        if path.parent.resolve() != self._install_root:
            raise VerificationPluginError("PLUGIN_PACKAGE_FILE_INVALID")
        try:
            return _read_regular_file(path, limit)
        except (OSError, ValueError) as exc:
            raise VerificationPluginError("PLUGIN_PACKAGE_FILE_INVALID") from exc
