"""Capture the local MJCF dependency graph before invoking the native parser."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

from rosclaw.contracts.common import canonical_json
from rosclaw.sim.store import DEFAULT_MAX_BYTES


def _relative(name: str) -> str:
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or ":" in name or "\\" in name:
        raise ValueError(f"MODEL_PATH_ESCAPE: invalid relative asset {name!r}")
    return path.as_posix()


def _collect(xml: str, read: Callable[[str], bytes]) -> tuple[dict[str, bytes], dict[str, bytes]]:
    """Resolve includes and binary assets separately, as required by MjSpec."""
    includes: dict[str, bytes] = {}
    blobs: dict[str, bytes] = {}
    files: list[tuple[str, str]] = []
    directories: dict[str, str] = {}
    size = len(xml.encode())

    def fetch(key: str) -> bytes:
        nonlocal size
        if len(includes) + len(blobs) >= 4096:
            raise ValueError("SIM_BUDGET_EXCEEDED: too many model files")
        data = read(key)
        size += len(data)
        if size > 512 * 1024 * 1024:
            raise ValueError("SIM_BUDGET_EXCEEDED: model assets")
        return data

    def visit(text: str, depth: int) -> None:
        if depth > 32 or "<!DOCTYPE" in text or "\x00" in text:
            raise ValueError("MODEL_COMPILE_FAILED: unsupported MJCF document")
        try:
            tree = ET.fromstring(text)
        except ET.ParseError as exc:
            raise ValueError(f"MODEL_COMPILE_FAILED: {exc}") from exc
        for node in tree.iter():
            if node.tag == "compiler":
                for attr in ("assetdir", "meshdir", "texturedir"):
                    if attr in node.attrib:
                        value = node.attrib[attr]
                        directories[attr] = _relative(value) if value not in ("", ".", "./") else ""
            if node.tag == "include":
                key = _relative(node.get("file", ""))
                if key in includes:
                    raise ValueError(f"MODEL_COMPILE_FAILED: repeated include {key!r}")
                includes[key] = fetch(key)
                visit(includes[key].decode("utf-8"), depth + 1)
            elif node.tag in ("extension", "plugin"):
                raise ValueError("MODEL_COMPILE_FAILED: native plugins are unsupported")
            else:
                for attr, name in node.attrib.items():
                    if attr == "file" or (node.tag == "texture" and attr.startswith("file")):
                        if node.tag not in ("mesh", "texture", "hfield", "skin"):
                            raise ValueError(
                                f"MODEL_COMPILE_FAILED: unsupported file on {node.tag}"
                            )
                        files.append((node.tag, _relative(name)))

    visit(xml, 0)
    for tag, name in files:
        attr = "texturedir" if tag == "texture" else "meshdir"
        directory = directories.get(attr, directories.get("assetdir", ""))
        key = str(PurePosixPath(directory, name))
        if key not in blobs:
            blobs[key] = fetch(key)
    return includes, blobs


def capture_model(path: Path) -> tuple[str, dict[str, bytes]]:
    root = path.resolve().parent

    def read(name: str) -> bytes:
        source = (root / name).resolve()
        if not source.is_relative_to(root):
            raise ValueError(f"MODEL_PATH_ESCAPE: asset {name!r} escapes model directory")
        if not source.is_file():
            raise ValueError(f"MODEL_NOT_FOUND: asset {name!r}")
        if source.stat().st_size > DEFAULT_MAX_BYTES:
            raise ValueError(f"SIM_BUDGET_EXCEEDED: model file {name!r}")
        return source.read_bytes()

    xml = read(path.resolve().name).decode("utf-8")
    includes, blobs = _collect(xml, read)
    return xml, {**includes, **blobs}


def spec_from_assets(xml: str, assets: dict[str, bytes]) -> Any:
    import mujoco

    def read(name: str) -> bytes:
        if name not in assets:
            raise ValueError(f"MODEL_NOT_FOUND: missing captured asset {name!r}")
        return assets[name]

    includes, blobs = _collect(xml, read)
    try:
        return mujoco.MjSpec.from_string(xml, include=includes or None, assets=blobs or None)
    except Exception as exc:
        raise ValueError(f"MODEL_COMPILE_FAILED: {exc}") from exc


def model_digest(xml: str, assets: dict[str, bytes]) -> str:
    payload = {
        "xml": hashlib.sha256(xml.encode()).hexdigest(),
        "assets": sorted([name, hashlib.sha256(blob).hexdigest()] for name, blob in assets.items()),
    }
    return "sha256:" + hashlib.sha256(canonical_json(payload).encode()).hexdigest()
