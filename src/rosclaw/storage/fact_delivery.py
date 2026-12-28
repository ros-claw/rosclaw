"""Durable checkpoints and SQL delivery for local physical facts."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any

from rosclaw.memory.seekdb_client import SeekDBAddress, SeekDBPoolTimeout
from rosclaw.storage.outbox import OutboxStore, OutboxWorker
from rosclaw.storage.snapshot_files import _sync_directory
from rosclaw.utils.files import parse_json_object


def staged_fact(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep transport identity distinct from, and consistent with, the staged fact."""
    key = payload.get("idempotency_key")
    if not isinstance(key, str) or not key.strip() or key != payload.get("id"):
        raise ValueError("fact outbox identity mismatch")
    return {name: value for name, value in payload.items() if name != "idempotency_key"}


def fact_retry_limit(error: Exception) -> int | None:
    """Quarantine identity conflicts immediately. Keep outages recoverable."""
    from pymysql.err import InterfaceError, OperationalError

    if isinstance(error, ValueError):
        return 1
    if isinstance(error, (OSError, InterfaceError, SeekDBPoolTimeout)):
        return None
    # Server saturation, lock wait/deadlock, connection failure or lost reply.
    transient = {1040, 1205, 1213, 2002, 2003, 2006, 2013, 2055}
    if isinstance(error, OperationalError) and error.args and error.args[0] in transient:
        return None
    return 10


def private_queue(path: Path, *, create: bool) -> Path:
    path = path.expanduser().absolute()
    if path.is_symlink():
        raise ValueError("fact outbox must be a local file")
    if create:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory = path.parent.stat()
    if directory.st_uid != os.geteuid() or directory.st_mode & 0o077:
        raise ValueError("keep fact outboxes in an owned private directory (mode 0700)")
    if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError("fact outbox must be a regular file with a single link")
    if not create and not path.is_file():
        raise ValueError("fact delivery requires an existing outbox")
    return path


def bind_sql_destination(outbox_path: Path, dsn: str | None) -> str:
    if not dsn:
        raise ValueError("ROSCLAW_SEEKDB_URL must name the destination SeekDB database")
    address = SeekDBAddress.parse(dsn)
    identity = f"{address.host}\0{address.port}\0{address.database}"
    bind_destination(outbox_path, identity, "SeekDB")
    return dsn


def bind_destination(outbox_path: Path, identity: str, name: str) -> None:
    destination = hashlib.sha256(identity.encode()).hexdigest()
    target_path = destination_binding(outbox_path)
    if target_path.is_symlink():
        raise ValueError("destination binding must be a local file")
    if not target_path.exists():
        with tempfile.NamedTemporaryFile(dir=target_path.parent, prefix=".destination-") as target:
            target.write(destination.encode("ascii"))
            target.flush()
            os.fsync(target.fileno())
            with suppress(FileExistsError):
                os.link(target.name, target_path)
            _sync_directory(target_path.parent)
    if target_path.is_symlink() or target_path.read_text(encoding="utf-8") != destination:
        raise ValueError(f"fact outbox is bound to another {name} destination")


def destination_binding(outbox_path: Path) -> Path:
    return outbox_path.with_suffix(outbox_path.suffix + ".destination")


def save_cursor(path: Path, data: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".fact-cursor-", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(json.dumps(data, sort_keys=True).encode())
            file.flush()
            os.fsync(file.fileno())
            temporary.replace(path)
            _sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


class FactCursor:
    """Couple a feed position to its durable queue under the delivery lock.

    The queue commits first. A crash before rename leaves exactly one recoverable
    predecessor. A newer external cursor must never fast-forward a restored queue.
    """

    def __init__(self, outbox: OutboxStore, target: str, path: Path) -> None:
        self.outbox = outbox
        self.target = target
        self.path = private_queue(path, create=True)
        self.saved: dict[str, Any] | None = None
        self._raw: str | None = None
        queue_path = private_queue(outbox.path, create=True)
        outbox.connect()
        info = private_queue(queue_path, create=False).stat()
        self.queue = [info.st_dev, info.st_ino]
        row = outbox.checkpoint(target)
        external = None
        if self.path.exists():
            if self.path.stat().st_size > 2048:
                raise ValueError("oversized fact checkpoint")
            external = self.path.read_text(encoding="utf-8")
        if row is None:
            if external is not None:
                raise ValueError(
                    "unbound checkpoint or replaced outbox. Replay the retained feed into a fresh queue"
                )
            return
        self._raw, previous = row
        if not isinstance(self._raw, str) or len(self._raw.encode()) > 2048:
            raise ValueError("invalid or oversized fact checkpoint")
        try:
            data = parse_json_object(self._raw)
        except (ValueError, RecursionError) as exc:
            raise ValueError("invalid fact checkpoint") from exc
        if (
            "destination" not in data
            or data.get("queue") != self.queue
            or any(type(part) is not int for part in data["queue"])
            or json.dumps(data, sort_keys=True) != self._raw
        ):
            raise ValueError("invalid checkpoint or replaced outbox. Replay into a fresh queue")
        if data["destination"] is not None and data["destination"] != self._destination():
            raise ValueError("fact outbox destination is incomplete or changed")
        if external != self._raw:
            digest = hashlib.sha256(external.encode()).hexdigest() if external is not None else None
            if previous != digest:
                raise ValueError(
                    "fact checkpoint and queue disagree. Restore both or replay into a fresh queue"
                )
            save_cursor(self.path, data)
        self.saved = data

    def _destination(self) -> str | None:
        binding = private_queue(destination_binding(self.outbox.path), create=True)
        if not binding.exists():
            return None
        if binding.stat().st_size != 64:
            raise ValueError("invalid fact destination binding")
        return binding.read_text(encoding="ascii")

    def destination(self, stage_only: bool) -> str | None:
        # Validate the existing binding before bind_sql_destination can create a file.
        existing = self._destination()
        self.outbox.bind_delivery(self.target, existing)
        if stage_only:
            return None
        dsn = bind_sql_destination(self.outbox.path, os.getenv("ROSCLAW_SEEKDB_URL"))
        if existing is None:
            destination = self._destination()
            if destination is None:
                raise ValueError("fact outbox destination is incomplete")
            self.outbox.bind_delivery(self.target, destination)
        if self.saved is not None and self.saved["destination"] is None:
            self.save(self.saved)
        return dsn

    def save(self, data: dict[str, Any]) -> None:
        destination = self._destination()
        if self.saved and self.saved["destination"] not in (None, destination):
            raise ValueError("fact outbox destination is incomplete or changed")
        data = {**data, "queue": self.queue, "destination": destination}
        raw = json.dumps(data, sort_keys=True, allow_nan=False)
        if len(raw.encode()) > 2048:
            raise ValueError("oversized fact checkpoint")
        self.outbox.advance_checkpoint(self.target, raw, self._raw)
        save_cursor(self.path, data)
        self._raw, self.saved = raw, data


def lock_delivery(outbox_path: Path, resources: ExitStack) -> None:
    lock_fd = os.open(
        outbox_path.with_suffix(outbox_path.suffix + ".delivery.lock"),
        os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW,
        0o600,
    )
    resources.callback(os.close, lock_fd)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError("The fact outbox already has an active delivery process") from None


def drain_facts(
    outbox: OutboxStore,
    *,
    dsn: str | None,
    stage: Callable[[], dict[str, Any]],
    target: str,
    writer: Callable[[Any], Any],
    follow: bool,
    provision: bool = False,
    projection: OutboxStore | None = None,
) -> int:
    """Report a conservative SQL watermark only after every staged ID is acknowledged."""
    store = None
    worker = None
    if dsn is not None:
        from rosclaw.memory.seekdb_client import SeekDBSQLStore

        store = SeekDBSQLStore(dsn, initialize_schema=True) if provision else SeekDBSQLStore(dsn)
    try:
        if provision and store is not None:
            store.connect()
        while True:
            try:
                result = stage()
            except OverflowError:
                if not follow or store is None:
                    raise
                # Retry the same identities once delivery frees capacity.
                result = {"staging": "BACKPRESSURE"}
            if store is not None and worker is None:
                worker = OutboxWorker(
                    outbox,
                    writer(store),
                    target=target,
                    retry_limit=fact_retry_limit,
                    batch_size=1,
                    interval_sec=0.25,
                    wake_on_recovery=follow,
                )
                if follow:
                    # A socket timeout must not stall local discovery or checkpointing.
                    worker.start()
                else:
                    worker.flush()
            stats = outbox.stats()
            outstanding = stats["total"] + stats["dead_letters"]
            status = {**result, "outbox": stats}
            if follow:
                status["indexed_through"] = (
                    result.get("last_sequence") if store is not None and not outstanding else None
                )
            if projection is not None:
                status["powercontext_outbox"] = projection.stats()
            print(json.dumps(status), flush=True)
            if not follow:
                return int(store is not None and outstanding > 0)
            if not result.get("more"):
                time.sleep(0.5)
    finally:
        if worker is not None and follow:
            # Do not release the lock or close the stores under a pending SQL call.
            worker.stop(timeout=None)
        if store is not None:
            store.disconnect()
