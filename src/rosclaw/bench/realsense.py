"""Offline analysis of one recorded RGB-D stream summary."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rosclaw.utils.files import parse_json_object, publish_private, read_regular_file

_STREAMS = ("color", "depth")
_MAX_BYTES = 8 * 1024 * 1024


def _numeric(value: Any, *, positive: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid nonnegative number")
    if positive and not value:
        raise ValueError("Expected positive number")
    return float(value)


def _count(value: Any) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("Invalid frame count")
    return value


def _interval_stats(
    arrivals: list[float], elapsed: float | None, target_fps: float | None = 30.0
) -> dict[str, Any]:
    """Monotonic seconds from recording start. Budget loss is an estimate."""
    if not arrivals:
        return {
            "frame_count": 0,
            "drop_rate": None,
            "inter_frame_p99_ms": None,
            "max_gap_ms": None,
            "jitter_ms": None,
        }
    duration = _numeric(elapsed, positive=True)
    stamps = [_numeric(t) for t in arrivals]
    intervals = [(b - a) * 1000 for a, b in zip(stamps, stamps[1:], strict=False)]
    if any(t <= 0 for t in intervals) or (stamps and stamps[-1] > duration):
        raise ValueError("Frame timestamps outside window or not strictly increasing")
    loss = None
    if target_fps is not None:
        expected = _numeric(duration * _numeric(target_fps, positive=True), positive=True)
        if intervals:
            loss = round(max(0, 1 - len(stamps) / expected), 4)
    gaps = [1000 * stamps[0], *intervals, 1000 * (duration - stamps[-1])]
    return {
        "frame_count": len(stamps),
        "drop_rate": loss,
        "inter_frame_p99_ms": round(sorted(intervals)[math.ceil(0.99 * len(intervals)) - 1], 2)
        if intervals
        else None,
        "max_gap_ms": round(_numeric(max(gaps)), 2),
        "jitter_ms": round(statistics.pstdev(intervals), 3) if intervals else None,
    }


def _summary(stdout: str) -> dict[str, Any]:
    """One JSON object or one unambiguous set of labeled text fields."""
    if stdout.lstrip().startswith(("{", "[")):
        return parse_json_object(stdout)
    data: dict[str, Any] = {}
    for line in stdout.splitlines():
        if not line.strip():
            continue
        label, sep, token = line.strip().partition(":")
        key = label.strip().lower().replace(" ", "_")
        token = token.strip()
        if not sep or key in data:
            raise ValueError("Ambiguous stream summary")
        if key in {"color_frames", "depth_frames", "drops"} and re.fullmatch("[0-9]+", token):
            data[key] = int(token)
        elif key in {"fps", "elapsed_s", "target_fps"} and re.fullmatch(
            r"[0-9]+(?:\.[0-9]+)?", token
        ):
            data[key] = float(token)
        elif key == "usb_mode":
            data[key] = token
        else:
            raise ValueError("Unrecognized stream summary field")
    return data


def parse_rs_data_collect(stdout: str, *, duration_sec: float | None = None) -> dict[str, Any]:
    """Read recorded metrics without trusting a source status or device identity."""
    raw = _summary(stdout)
    allowed = {
        "color_frames",
        "depth_frames",
        "fps",
        "target_fps",
        "drops",
        "usb_mode",
        "degraded",
        "elapsed_s",
        "color_arrivals_s",
        "depth_arrivals_s",
    }
    if raw.keys() - allowed:
        raise ValueError("Expected a stream summary without other record fields")
    if duration_sec is not None:
        _numeric(duration_sec, positive=True)
    elapsed = raw.get("elapsed_s", duration_sec)
    if "elapsed_s" in raw or elapsed is not None:
        elapsed = _numeric(elapsed, positive=True)
        _numeric(elapsed * 1000, positive=True)
    target = _numeric(raw["target_fps"], positive=True) if "target_fps" in raw else None
    drops = _count(raw["drops"]) if "drops" in raw else None
    reported = _numeric(raw["fps"]) if "fps" in raw else None
    usb = raw.get("usb_mode", "unknown")
    if not isinstance(usb, str) or not re.fullmatch(r"USB[0-9](?:\.[0-9]+)?|unknown", usb, re.I):
        raise ValueError("Unknown USB format")
    degraded = raw.get("degraded")
    if "degraded" in raw and type(degraded) is not bool:
        raise ValueError("Invalid degraded flag")
    if usb.upper().startswith(("USB1", "USB2")):
        degraded = True
    elif degraded is None and usb.upper().startswith("USB3"):
        degraded = False

    streams: dict[str, Any] = {}
    total = 0
    for name in _STREAMS:
        count = _count(raw.get(f"{name}_frames", 0))
        stamps = raw.get(f"{name}_arrivals_s", [])
        if not isinstance(stamps, list) or (f"{name}_arrivals_s" in raw and len(stamps) != count):
            raise ValueError("Timestamps and count disagree")
        if stamps and elapsed is None:
            raise ValueError("Timestamps require a capture window")
        stats = _interval_stats(stamps, elapsed, target)
        if (stats["max_gap_ms"] or 0) > 1000:
            degraded = True
        rate = _numeric(count / elapsed) if elapsed else None
        streams[name] = {
            **stats,
            "frame_count": count,
            "fps": round(rate, 3) if rate is not None else None,
        }
        total += count
    return {
        "backend": "recorded_summary",
        "usb_mode": usb,
        "degraded": degraded,
        "elapsed_s": elapsed,
        "elapsed_source": "record" if "elapsed_s" in raw else ("operator" if elapsed else None),
        "target_fps": target,
        "color_frames": streams["color"]["frame_count"],
        "depth_frames": streams["depth"]["frame_count"],
        "fps": reported,
        "drops": drops,
        "streams": streams,
        "aggregate": {
            "total_frame_count": total,
            "average_fps": round(_numeric((total / 2) / elapsed), 3) if elapsed else None,
            "drop_count": drops,
        },
    }


def bench_realsense(
    duration_sec: float | None, output_dir: str | Path, *, input_path: str | Path | None = None
) -> dict[str, Any]:
    """Analyze an existing summary, retaining a digest of the exact input bytes."""
    destination = Path(output_dir).absolute() / "report.json"
    report: dict[str, Any] = {
        "schema_version": "rosclaw.bench.realsense.v2",
        "analyzed_at": datetime.now(UTC).isoformat(),
        "execution_mode": "REPLAY",
        "physical_execution": False,
        "usable_for_real_execution": False,
        "duration_requested_sec": None,
        "source_sha256": None,
        "errors": [],
        **parse_rs_data_collect(""),
    }
    errors = report["errors"]
    try:
        if not input_path:
            errors.append("INPUT_REQUIRED")
        else:
            source = Path(input_path).absolute()
            if source == destination or (destination.exists() and source.samefile(destination)):
                return {
                    **report,
                    "ok": False,
                    "status": "failed",
                    "errors": ["INPUT_OUTPUT_CONFLICT"],
                }
            data = read_regular_file(source, max_bytes=_MAX_BYTES)
            report["source_sha256"] = hashlib.sha256(data).hexdigest()
            if duration_sec is not None:
                report["duration_requested_sec"] = _numeric(duration_sec, positive=True)
            report.update(parse_rs_data_collect(data.decode("utf-8"), duration_sec=duration_sec))
            if not report["color_frames"] or not report["depth_frames"]:
                errors.append("INCOMPLETE_RGBD")
            if not report["elapsed_s"]:
                errors.append("DURATION_REQUIRED")
    except OSError:
        errors.append("INPUT_UNAVAILABLE")
    except (ValueError, OverflowError, RecursionError):
        errors.append("INVALID_SUMMARY")
    report.update(ok=not errors, status="failed" if errors else "analyzed")
    try:
        publish_private(
            destination, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
        )
    except (OSError, ValueError):
        errors.append("REPORT_WRITE_FAILED")
        report.update(ok=False, status="failed")
    return report


def configure(parser: argparse.ArgumentParser) -> None:
    parser.description = "Analyze a recorded RGB-D summary offline. Never opens a device."
    parser.add_argument("--input", help="Recorded JSON or labeled text summary")
    parser.add_argument("--duration", type=float, help="Measured seconds if elapsed_s is absent")
    parser.add_argument("--output", required=True, help="Output directory for report.json")
    parser.add_argument("--json", action="store_true", help="Output report as JSON")


def cmd_bench_realsense(args: argparse.Namespace) -> int:
    report = bench_realsense(args.duration, args.output, input_path=getattr(args, "input", None))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print("RealSense offline analysis", report["status"])
        for name, stream in report["streams"].items():
            print(name, stream["frame_count"], "frames at", stream["fps"], "fps")
        print(
            "Reported drops",
            report["drops"],
            "USB",
            report["usb_mode"],
            "degraded",
            report["degraded"],
        )
        if report["errors"]:
            print(*report["errors"])
            print("Use --input for recorded data or rosclaw test realsense to verify a capture.")
    return 0 if report["ok"] else 1


def dispatch_bench_argv(argv: list[str]) -> int | None:
    if argv[:2] != ["bench", "realsense"]:
        return None
    parser = argparse.ArgumentParser(prog="rosclaw bench realsense")
    configure(parser)
    return cmd_bench_realsense(parser.parse_args(argv[2:]))
