"""Daemon-side Limo pose sampling with a revision-bound ROS1 worker."""

from __future__ import annotations

import json
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rosclaw.sense.collectors.base import BodyStateCollector
from rosclaw.sense.schemas import BodyState

_PROTOCOL = "rosclaw.limo.robot-pose-worker.v2"
_WORKER = Path("src/limo_ros_mcp/workers/limo_tf_observation_worker.py")
_NANOSECONDS = 1_000_000_000
_REPLY_FIELDS = {
    "ok",
    "protocol",
    "parent_frame",
    "child_frame",
    "source_clock",
    "source_time",
    "received_ros_time",
    "received_wall_time",
    "source_age_sec",
    "translation",
    "rotation",
}


def observation_master_uri(stable_uri: str, configured_uri: str | None) -> str | None:
    """Require the daemon's operator configuration to name the same ROS master."""
    if not configured_uri or any(char.isspace() for char in stable_uri + configured_uri):
        return None
    try:
        binding, master = urlsplit(stable_uri), urlsplit(configured_uri)
        if (
            binding.scheme != "ros1"
            or master.scheme != "http"
            or not binding.hostname
            or not master.hostname
            or binding.username is not None
            or master.username is not None
            or binding.query
            or binding.fragment
            or master.query
            or master.fragment
            or master.path not in ("", "/")
        ):
            return None
        binding_port = binding.port if binding.port is not None else 11311
        master_port = master.port
    except ValueError:
        return None
    if binding.hostname != master.hostname or binding_port != master_port or master_port == 0:
        return None
    return configured_uri


def _locked_worker(source: Path, revision: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Invalid Limo observation worker revision")
    path = source / _WORKER
    if path.resolve() != source.resolve() / _WORKER or path.is_symlink():
        raise ValueError("Limo observation worker must be a checked-out regular file")
    try:
        if not path.is_file():
            raise ValueError("Limo observation worker is missing from the adapter")
        blob = subprocess.check_output(
            [
                "git",
                "--no-replace-objects",
                "-C",
                str(source),
                "show",
                f"{revision}:{_WORKER.as_posix()}",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        if not blob or len(blob) > 32768 or path.read_bytes() != blob:
            raise ValueError("Limo observation worker does not match the locked revision")
        return blob.decode("utf-8")
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise ValueError("Limo observation worker could not be verified") from exc


def _finite(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Expected a numeric Limo observation field")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("Limo observation field overflowed") from exc
    if not math.isfinite(result):
        raise ValueError("Non-finite Limo observation field")
    return result


def _stamp(value: object) -> int:
    if not isinstance(value, dict) or set(value) != {"secs", "nsecs"}:
        raise ValueError("Invalid Limo observation time")
    secs, nsecs = value["secs"], value["nsecs"]
    if type(secs) is not int or not 0 <= secs <= 0xFFFFFFFF:
        raise ValueError("Invalid Limo observation time seconds")
    if type(nsecs) is not int or not 0 <= nsecs < _NANOSECONDS:
        raise ValueError("Invalid Limo observation time nanoseconds")
    absolute = secs * _NANOSECONDS + nsecs
    if absolute == 0:
        raise ValueError("Limo observation has no source time")
    return absolute


def _vector(value: object, fields: tuple[str, ...]) -> dict[str, float]:
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError("Invalid Limo pose coordinates")
    return {field: _finite(value[field]) for field in fields}


class LimoPoseCollector(BodyStateCollector):
    """Background source for a fixed map-to-base transform. It grants no readiness."""

    name = "ros1:limo_tf"

    def __init__(
        self,
        robot_id: str,
        source: Path,
        revision: str,
        *,
        max_age_ms: int,
        python_executable: str,
        environment: dict[str, str],
    ) -> None:
        self._robot_id = robot_id
        self._worker = _locked_worker(source, revision)
        self._max_age_ms = max_age_ms
        self._python = python_executable
        self._environment = environment.copy()

    def collect(self) -> BodyState:
        try:
            # Use the verified bytes even if the file is replaced after loading.
            completed = subprocess.run(
                [self._python, "-B", "-c", self._worker],
                input=json.dumps({"protocol": _PROTOCOL, "timeout_sec": 0.5}),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=self._environment,
                cwd="/",
                timeout=1.5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
            raise ValueError("Limo observation worker is unavailable") from exc
        if completed.returncode != 0 or len(completed.stdout) > 8192:
            raise ValueError("Limo observation worker did not return a sample")
        reply = json.loads(completed.stdout)
        if not isinstance(reply, dict) or reply.get("ok") is not True:
            raise ValueError("Limo pose is unavailable")
        return self._state_from_reply(reply)

    def _state_from_reply(self, reply: dict[str, Any]) -> BodyState:
        if set(reply) != _REPLY_FIELDS or reply["protocol"] != _PROTOCOL:
            raise ValueError("Unexpected Limo observation protocol")
        if (reply["parent_frame"], reply["child_frame"]) != ("map", "base_link"):
            raise ValueError("Unexpected Limo pose frames")
        if reply["source_clock"] != "ros_wall":
            raise ValueError("Live Limo observation requires the ROS wall clock")

        source_ns = _stamp(reply["source_time"])
        received_ns = _stamp(reply["received_ros_time"])
        received_wall = _finite(reply["received_wall_time"])
        now = time.time()
        if (
            source_ns > received_ns
            or not 0 < received_wall <= now
            or received_ns / _NANOSECONDS > now
        ):
            raise ValueError("Future Limo observation time")
        age_in_worker = (received_ns - source_ns) / _NANOSECONDS
        if abs(_finite(reply["source_age_sec"]) - age_in_worker) > 1 / _NANOSECONDS:
            raise ValueError("Inconsistent Limo observation age")
        source_time = source_ns / _NANOSECONDS
        if (now - source_time) * 1000 > self._max_age_ms:
            raise ValueError("Limo observation is stale")
        rotation = _vector(reply["rotation"], ("x", "y", "z", "w", "yaw_rad"))
        if abs(sum(rotation[key] * rotation[key] for key in ("x", "y", "z", "w")) - 1) > 0.001:
            raise ValueError("Invalid Limo pose quaternion")
        return BodyState(
            robot_id=self._robot_id,
            timestamp=source_time,
            source=self.name,
            raw={
                "pose": {
                    "translation": _vector(reply["translation"], ("x", "y", "z")),
                    "rotation": rotation,
                    "parent_frame": "map",
                    "child_frame": "base_link",
                },
                "source_time": reply["source_time"],
                "received_wall_time": received_wall,
            },
        )
