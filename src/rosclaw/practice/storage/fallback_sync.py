"""Explicit HTTP adapter delivery and recovery of offline Practice events."""

from __future__ import annotations

import fcntl
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from rosclaw.contracts.common import fact_digest, fact_json
from rosclaw.practice.config import get_default_data_root, practice_http_destination
from rosclaw.utils.files import open_directory, parse_json_object, publish_bytes, read_regular_file

logger = logging.getLogger("rosclaw.practice.storage.fallback_sync")
MAX_EVENT = 8 * 1024 * 1024


@dataclass(frozen=True)
class PracticeHTTPWriter:
    """Return only on final HTTP success. The adapter owns idempotent upserts."""

    url: str
    table: str = "praxis_events"
    timeout: float = 2.0

    @property
    def destination(self) -> str:
        return practice_http_destination(self.url)

    def save_to_seekdb(self, data: dict[str, Any]) -> None:
        event = data.get("practice_id")
        if not isinstance(event, str) or not event.strip():
            raise ValueError("Missing practice identity")
        key = f"praxis_event:{event}"
        if data.get("idempotency_key", key) != key:
            raise ValueError("Conflicting practice delivery identity")
        identity = fact_digest({"target": self.destination, "table": self.table, "key": key})
        response = requests.post(
            f"{self.url.rstrip('/')}/api/v1/insert",
            json={"table": self.table, "data": data},
            headers={"Idempotency-Key": identity},
            timeout=self.timeout,
            allow_redirects=False,
        )
        if response.status_code not in (200, 201, 204):
            raise OSError("Practice adapter did not confirm delivery")
        if response.content:
            ack = parse_json_object(response.content)
            if (
                ack.get("success") is not True or ack.get("error")
                or ack.get("practice_id", event) != event
                or ack.get("idempotency_key", key) != key
            ):
                raise OSError("Unconfirmed Practice response")

    def stage(self, directory: Path, data: dict[str, Any]) -> None:
        raw = fact_json(data).encode()
        if len(raw) > MAX_EVENT:
            raise ValueError("Practice event exceeds fallback limit")
        name = self.filename(data)
        with open_directory(directory, create=True) as root:
            try:
                publish_bytes(root, name, raw, replace=False)
            except FileExistsError:
                if read_regular_file(directory / name, max_bytes=MAX_EVENT) != raw:
                    raise ValueError("Conflicting Practice fallback") from None

    def filename(self, data: dict[str, Any]) -> str:
        route = fact_digest({"adapter": self.destination, "table": self.table})
        return f"rosclaw-v1-{route}-{fact_digest(data)}.json"


class FallbackSync:
    """Re-submit fallback JSON files to the configured Practice HTTP adapter."""

    def __init__(
        self,
        seekdb_url: str = "http://localhost:2882",
        fallback_dir: Path | str | None = None,
        table: str = "praxis_events",
        timeout_sec: float = 2.0,
    ):
        self._writer = PracticeHTTPWriter(seekdb_url, table, timeout_sec)
        self._fallback_dir = Path(fallback_dir or get_default_data_root() / "fallback").absolute()
        self._archived_dir = self._fallback_dir / "archived"
        self._settling_dir = self._fallback_dir / ".settling"

    def sync(self) -> dict[str, Any]:
        summary: dict[str, Any] = {"attempted": 0, "success": 0, "failed": 0, "errors": []}
        for path in self.list_pending():
            summary["attempted"] += 1
            try:
                self._deliver(path)
                summary["success"] += 1
            except (OSError, ValueError, RecursionError, requests.RequestException) as exc:
                summary["failed"] += 1
                reason = f"event {summary['attempted']}: {type(exc).__name__}"
                summary["errors"].append(reason)
                logger.warning("Practice delivery deferred (%s)", reason)
        return summary

    def _deliver(self, path: Path) -> None:
        # Serialize competing sync processes. Never hold the runtime outbox or SQL lock here.
        with (
            open_directory(self._fallback_dir) as root,
            open_directory(self._archived_dir, create=True) as archive,
        ):
            fcntl.flock(root, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with open_directory(self._settling_dir, create=True) as settling:
                pending = path.parent == self._fallback_dir
                source = root if pending else settling
                if pending:
                    try:
                        os.stat(path.name, dir_fd=settling, follow_symlinks=False)
                    except FileNotFoundError:
                        pass
                    else:
                        raise ValueError("Earlier delivery awaits recovery")
                before = os.stat(path.name, dir_fd=source, follow_symlinks=False)
                raw = read_regular_file(path, max_bytes=MAX_EVENT)
                data = parse_json_object(raw)
                if path.name.startswith("rosclaw-v1-") and path.name != self._writer.filename(data):
                    raise ValueError("Fallback destination or event changed")
                self._writer.save_to_seekdb(data)
                self._check(path, source, before, raw)
                self._archive(archive, path, raw)
                if pending:
                    # Never unlink the producer's slot. A racing replacement belongs to
                    # the next delivery, even when the old event is already durable.
                    self._check(path, root, before, raw)
                    os.rename(path.name, path.name, src_dir_fd=root, dst_dir_fd=settling)
                    os.fsync(settling)
                    os.fsync(root)
                staged = self._settling_dir / path.name
                if (
                    not os.path.samestat(before, os.stat(path.name, dir_fd=settling, follow_symlinks=False))
                    or read_regular_file(staged, max_bytes=MAX_EVENT) != raw
                ):
                    raise ValueError("Practice fallback changed during archive")
                os.unlink(path.name, dir_fd=settling)
                os.fsync(settling)

    @staticmethod
    def _check(path: Path, directory: int, before: os.stat_result, raw: bytes) -> None:
        after = os.stat(path.name, dir_fd=directory, follow_symlinks=False)
        if (
            not os.path.samestat(before, after)
            or before.st_ctime_ns != after.st_ctime_ns
            or read_regular_file(path, max_bytes=MAX_EVENT) != raw
        ):
            raise ValueError("Practice fallback changed during delivery")

    def _archive(self, archive: int, path: Path, raw: bytes) -> None:
        for suffix in range(10000):
            name = path.name if not suffix else f"{path.stem}.{suffix:03d}.json"
            try:
                publish_bytes(archive, name, raw, replace=False)
            except FileExistsError:
                if read_regular_file(self._archived_dir / name, max_bytes=MAX_EVENT) != raw:
                    continue
                os.fsync(archive)
            return
        raise FileExistsError("Practice archive name unavailable")

    def list_pending(self) -> list[Path]:
        with (
            open_directory(self._fallback_dir, create=True) as root,
            open_directory(self._settling_dir, create=True) as settling,
        ):
            recovery = sorted(self._settling_dir / n for n in os.listdir(settling) if n.endswith(".json"))
            return recovery + sorted(self._fallback_dir / n for n in os.listdir(root) if n.endswith(".json"))
