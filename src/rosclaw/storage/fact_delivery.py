"""Common private queue and SQL destination checks for offline facts."""

import hashlib
import os
import tempfile
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlsplit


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
            directory = os.open(target_path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    if target_path.is_symlink() or target_path.read_text(encoding="utf-8") != destination:
        raise ValueError(f"fact outbox is bound to another {name} destination")


def destination_binding(outbox_path: Path) -> Path:
    return outbox_path.with_suffix(outbox_path.suffix + ".destination")
