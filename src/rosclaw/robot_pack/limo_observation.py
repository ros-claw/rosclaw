"""Daemon-side Limo sensor sampling with a revision-bound ROS1 worker."""

from __future__ import annotations

import json
import math
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rosclaw.contracts.observation import (
    LIMO_MAX_SOURCE_SPAN_NS,
    LIMO_SCAN_MAX_AGE_MS,
    ros_stamp_ns,
)
from rosclaw.robot_pack.limo_dispatch import locked_worker_source
from rosclaw.sense.collectors.base import (
    BodyStateCollector,
    ObservationFailure,
    ObservationUnavailableError,
)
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


def _vector(value: object, fields: tuple[str, ...]) -> dict[str, float]:
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError("Invalid Limo pose coordinates")
    return {field: _finite(value[field]) for field in fields}


class _LimoCollector(BodyStateCollector):
    worker: Path
    request: dict[str, Any]
    response_limit: int
    worker_timeout_sec = 1.5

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
        self._worker = locked_worker_source(source, revision, self.worker, 32768)
        self._max_age_ms = max_age_ms
        self._python = python_executable
        self._environment = environment.copy()

    def collect(self) -> BodyState:
        with tempfile.TemporaryDirectory(prefix="rosclaw-sense-") as workdir:
            return self._sample(workdir)

    def _sample(self, workdir: str) -> BodyState:
        try:
            # Use the verified bytes even if the file is replaced after loading.
            completed = subprocess.run(
                [self._python, "-B", "-c", self._worker],
                input=json.dumps(self.request),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env={**self._environment, "HOME": workdir, "ROS_LOG_DIR": workdir},
                cwd="/",
                timeout=self.worker_timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ObservationUnavailableError(ObservationFailure.TIMEOUT) from exc
        except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
            raise ObservationUnavailableError(ObservationFailure.WORKER) from exc
        return self._decode_output(completed.returncode, completed.stdout)

    def _decode_output(self, status: int, output: str) -> BodyState:
        if len(output) > self.response_limit or not output:
            raise ObservationUnavailableError(ObservationFailure.WORKER)
        reply = json.loads(output)
        if status != 0 or not isinstance(reply, dict) or reply.get("ok") is not True:
            error = reply.get("error") if isinstance(reply, dict) else None
            if isinstance(error, str):
                if error.startswith("ImportError:"):
                    raise ObservationUnavailableError(ObservationFailure.DEPENDENCY)
                if error.startswith("ROSException:"):
                    raise ObservationUnavailableError(ObservationFailure.TOPIC)
            raise ValueError("Limo sample is unavailable")
        return self._state_from_reply(reply)

    def _state_from_reply(self, reply: dict[str, Any]) -> BodyState:
        raise NotImplementedError


class LimoPoseCollector(_LimoCollector):
    """Background source for a fixed map-to-base transform. It grants no readiness."""

    name = "ros1:limo_tf"

    worker = _WORKER
    request = {"protocol": _PROTOCOL, "timeout_sec": 0.5}
    response_limit = 8192

    def _state_from_reply(self, reply: dict[str, Any]) -> BodyState:
        return self.decode(self._robot_id, reply, max_age_ms=self._max_age_ms)

    @classmethod
    def decode(cls, robot_id: str, reply: dict[str, Any], *, max_age_ms: int) -> BodyState:
        if set(reply) != _REPLY_FIELDS or reply["protocol"] != _PROTOCOL or reply["ok"] is not True:
            raise ValueError("Unexpected Limo observation protocol")
        if (reply["parent_frame"], reply["child_frame"]) != ("map", "base_link"):
            raise ValueError("Unexpected Limo pose frames")
        if reply["source_clock"] != "ros_wall":
            raise ValueError("Live Limo observation requires the ROS wall clock")

        source_ns = ros_stamp_ns(reply["source_time"])
        received_ns = ros_stamp_ns(reply["received_ros_time"])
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
        if (now - source_time) * 1000 > max_age_ms:
            raise ValueError("Limo observation is stale")
        rotation = _vector(reply["rotation"], ("x", "y", "z", "w", "yaw_rad"))
        if abs(sum(rotation[key] * rotation[key] for key in ("x", "y", "z", "w")) - 1) > 0.001:
            raise ValueError("Invalid Limo pose quaternion")
        return BodyState(
            robot_id=robot_id,
            timestamp=source_time,
            source=cls.name,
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


# Python 2 (Melodic) and Python 3 (fixtures). Keep the revision-bound v1
# validator, serializer and exact one-input/one-response interface intact.
_SCAN_LOOP = r"""
import sys
try:
    from cStringIO import StringIO
except ImportError:
    from io import StringIO
_control, _responses = sys.stdin, sys.stdout
while _control.read(1) == '?':
    sys.stdin = StringIO(_fixed_request)
    sys.stdout = StringIO()
    _status = main()
    _responses.write(str(_status) + sys.stdout.getvalue())
    _responses.flush()
"""


class _PersistentObserver(_LimoCollector):
    """Only for read-only workers with a bounded request/response channel."""

    response_limit = 262144

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._sampling = threading.Lock()
        self._interrupted = threading.Event()
        self._directory: tempfile.TemporaryDirectory[str] | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._channel: socket.socket | None = None

    # Melodic imports and node registration happen once, before the first scan.
    # Neither deadline changes the sensor wait or admissible source age.
    startup_timeout_sec = 15.0
    worker_timeout_sec = 1.5

    def start(self) -> None:
        self._interrupted.clear()

    def interrupt(self) -> None:
        self._interrupted.set()

    def stop(self) -> None:
        self.interrupt()
        with self._sampling:
            self._close()

    def _close(self) -> None:
        if self._channel is not None:
            self._channel.close()
            self._channel = None
        if self._process is not None:
            try:
                self._process.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._process = None
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None

    def _open(self) -> None:
        self._directory = tempfile.TemporaryDirectory(prefix="rosclaw-scan-")
        home = self._directory.name
        self._channel, child = socket.socketpair()
        with child:
            script = self._script()
            self._process = subprocess.Popen(
                [self._python, "-B", "-u", "-c", script],
                stdin=child.fileno(),
                stdout=child.fileno(),
                stderr=subprocess.DEVNULL,
                env={**self._environment, "HOME": home, "ROS_LOG_DIR": home},
                cwd="/",
            )

    def _exchange(self) -> tuple[int, str]:
        timeout = self.worker_timeout_sec
        if self._channel is None:
            timeout = self.startup_timeout_sec
            self._open()
        channel = self._channel
        assert channel is not None
        deadline = time.monotonic() + timeout
        channel.settimeout(timeout)
        channel.sendall(b"?")
        frame = bytearray()
        # One status byte plus the bounded JSON line, no unsolicited samples.
        while not self._interrupted.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            channel.settimeout(min(remaining, 0.1))
            try:
                chunk = channel.recv(self.response_limit + 2 - len(frame))
            except TimeoutError:
                continue
            if not chunk:
                break
            frame.extend(chunk)
            if b"\n" in chunk:
                if frame[:1] in (b"0", b"1") and frame.count(b"\n") == 1 and frame.endswith(b"\n"):
                    return int(frame[:1]), frame[1:-1].decode("utf-8")
                break
            if len(frame) > self.response_limit + 1:
                break
        raise OSError("Invalid or interrupted scan")

    def collect(self) -> BodyState:
        with self._sampling:
            if self._interrupted.is_set():
                raise ObservationUnavailableError(ObservationFailure.WORKER)
            try:
                status, output = self._exchange()
                return self._decode_output(status, output)
            except ObservationUnavailableError as exc:
                if exc.failure != ObservationFailure.TOPIC:
                    self._close()
                raise
            except TimeoutError as exc:
                self._close()
                raise ObservationUnavailableError(ObservationFailure.TIMEOUT) from exc
            except (OSError, UnicodeError, subprocess.SubprocessError) as exc:
                self._close()
                raise ObservationUnavailableError(ObservationFailure.WORKER) from exc
            except Exception:
                self._close()
                raise

    def _script(self) -> str:
        raise NotImplementedError


class LimoScanCollector(_PersistentObserver):
    """Compact read-only diagnostics. The v1 header cannot attest the ROS clock domain."""

    name = "ros1:limo_scan"
    worker = Path("worker/limo_readiness_worker.py")
    request = {
        "protocol": "rosclaw.limo.readiness-worker.v1",
        "observation": "laser_scan",
        "timeout_sec": 0.5,
    }
    max_age_ms = LIMO_SCAN_MAX_AGE_MS

    def _script(self) -> str:
        return (
            "__name__ = 'limo_readiness'\n"
            + self._worker
            + "\n_fixed_request = "
            + repr(json.dumps(self.request))
            + "\n"
            + _SCAN_LOOP
        )

    def _state_from_reply(self, reply: dict[str, Any]) -> BodyState:
        return self.decode(self._robot_id, reply)

    @classmethod
    def decode(cls, robot_id: str, reply: dict[str, Any]) -> BodyState:
        if (
            reply.get("ok") is not True
            or reply.get("protocol") != cls.request["protocol"]
            or reply.get("observation") != "laser_scan"
        ):
            raise ValueError("Unexpected Limo laser protocol")
        scan = reply.get("message")
        header = scan.get("header") if isinstance(scan, dict) else None
        if not isinstance(scan, dict) or not isinstance(header, dict):
            raise ValueError("Missing laser header")
        frame = header.get("frame_id")
        if (
            not isinstance(frame, str)
            or not 0 < len(frame) <= 128
            or not all(c.isascii() and (c.isalnum() or c in "/_-") for c in frame)
        ):
            raise ValueError("Invalid laser frame")
        stamp = ros_stamp_ns(header.get("stamp")) / _NANOSECONDS
        received = _finite(reply.get("received_wall_time"))
        now = time.time()
        if not stamp <= received <= now:
            raise ValueError("Inconsistent laser timestamp")
        if (now - stamp) * 1000 > cls.max_age_ms:
            raise ObservationUnavailableError(ObservationFailure.STALE)
        low, high = _finite(scan.get("range_min")), _finite(scan.get("range_max"))
        start, end, step = (
            _finite(scan.get(k)) for k in ("angle_min", "angle_max", "angle_increment")
        )
        ranges = scan.get("ranges")
        if (
            not 0 <= low < high
            or not isinstance(ranges, list)
            or not 2 <= len(ranges) <= 8192
            or not 0 < step <= math.tau
            or not 0 < end - start <= math.tau + 0.01
            or abs((end - start) / step - (len(ranges) - 1)) > 1.01
        ):
            raise ValueError("Invalid laser scan geometry")
        valid = 0
        nearest = high
        for value in ranges:
            if value in ("inf", "-inf", "nan"):
                continue
            distance = _finite(value)
            if low <= distance <= high and distance > 0:
                valid += 1
                nearest = min(nearest, distance)
        if not valid:
            raise ValueError("No usable laser returns")
        return BodyState(
            robot_id=robot_id,
            timestamp=stamp,
            source=cls.name,
            raw={
                "source_time": header["stamp"],
                "received_wall_time": received,
                "source_clock": "ros_unspecified",
                "scan": {
                    "frame_id": frame,
                    "nearest_return_m": nearest,
                    "valid_count": valid,
                    "sample_count": len(ranges),
                    "range_min_m": low,
                    "range_max_m": high,
                    "angle_min_rad": start,
                    "angle_max_rad": end,
                    "angle_increment_rad": step,
                },
            },
        )


class LimoDiagnosticsCollector(_PersistentObserver):
    """Use the oldest source stamp for expiry. Never interpolate independent frames."""

    name = "ros1:limo_diagnostics"
    worker = _WORKER
    _last_stamps: tuple[int, ...] = ()

    def _script(self) -> str:
        return "__name__ = 'limo_diagnostics'\n" + self._worker + "\nserve_diagnostics()\n"

    def _state_from_reply(self, reply: dict[str, Any]) -> BodyState:
        state = self.decode(self._robot_id, reply, max_age_ms=self._max_age_ms)
        stamps = tuple(
            ros_stamp_ns(state.raw[k]["source_time"]) for k in ("pose", "odometry", "scan")
        )
        if self._last_stamps and any(a < b for a, b in zip(stamps, self._last_stamps, strict=True)):
            raise ValueError("Diagnostic source time regressed")
        self._last_stamps = stamps
        return state

    @classmethod
    def decode(cls, robot_id: str, reply: dict[str, Any], *, max_age_ms: int) -> BodyState:
        if (
            set(reply) != {"protocol", "ok", "pose", "odometry", "scan"}
            or reply["protocol"] != "rosclaw.limo.diagnostics.v1"
            or reply["ok"] is not True
            or not all(isinstance(reply[k], dict) for k in ("pose", "odometry", "scan"))
        ):
            raise ValueError("Invalid joint observation")
        pose = reply["pose"]
        if set(pose) != _REPLY_FIELDS - {"ok", "protocol"}:
            raise ValueError("Invalid TF observation")
        tf = LimoPoseCollector.decode(
            robot_id, {**pose, "ok": True, "protocol": _PROTOCOL}, max_age_ms=max_age_ms
        )
        received = pose["received_wall_time"]
        laser = LimoScanCollector.decode(
            robot_id,
            {
                "protocol": LimoScanCollector.request["protocol"],
                "ok": True,
                "observation": "laser_scan",
                "message": reply["scan"],
                "received_wall_time": received,
            },
        )
        odom = reply["odometry"]
        if set(odom) != {"parent_frame", "child_frame", "source_time", "linear", "angular"} or (
            odom["parent_frame"],
            odom["child_frame"],
        ) != ("odom", "base_link"):
            raise ValueError("Invalid odometry frames")
        for field in ("linear", "angular"):
            if not isinstance(odom[field], list) or len(odom[field]) != 3:
                raise ValueError("Invalid odometry vector")
            for value in odom[field]:
                _finite(value)
        stamps = [tf.raw["source_time"], odom["source_time"], laser.raw["source_time"]]
        times = [ros_stamp_ns(stamp) for stamp in stamps]
        oldest = min(times)
        newest = max(times)
        checked = ros_stamp_ns(pose["received_ros_time"])
        if (
            newest > checked
            or newest - oldest > LIMO_MAX_SOURCE_SPAN_NS
            or abs(checked / _NANOSECONDS - received) > 0.05
            or (time.time() - oldest / _NANOSECONDS) * 1000 > max_age_ms
        ):
            raise ValueError("Stale, future or inconsistent diagnostic times")
        return BodyState(
            robot_id=robot_id,
            timestamp=oldest / _NANOSECONDS,
            source=cls.name,
            raw={
                "source_clock": "ros_wall",
                "source_time": stamps[times.index(oldest)],
                "source_span_ns": newest - oldest,
                "received_ros_time": pose["received_ros_time"],
                "received_wall_time": received,
                "pose": {**tf.raw["pose"], "source_time": stamps[0]},
                "odometry": odom,
                "scan": {**laser.raw["scan"], "source_time": stamps[2]},
            },
        )
