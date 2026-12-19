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
from urllib.parse import urlsplit

from rosclaw.storage.outbox import OutboxStore, OutboxWorker
from rosclaw.storage.snapshot_files import _sync_directory


def fact_retry_limit(error: Exception) -> int | None:
    """Quarantine identity conflicts immediately. Keep outages recoverable."""
    from pymysql.err import InterfaceError, OperationalError

    if isinstance(error, ValueError):
        return 1
    if isinstance(error, (OSError, InterfaceError)):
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
    address = urlsplit(dsn)
    if address.scheme not in {"seekdb", "mysql", "mysql+pymysql"} or not address.hostname:
        raise ValueError("fact delivery requires a SeekDB SQL URL")
    identity = (
        f"{address.hostname}\0{address.port or 2881}\0{address.path.lstrip('/') or 'rosclaw'}"
    )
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
