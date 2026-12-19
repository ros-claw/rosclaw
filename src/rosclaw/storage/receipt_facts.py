"""Stage immutable receipt facts from live feed pages or offline ledgers."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sqlite3
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Protocol

from rosclaw.daemon.ledger import DaemonLedger, LedgerIntegrityError
from rosclaw.daemon.receipt_feed import (
    ReceiptFeedPage,
    open_feed,
    project_event,
    project_legacy_identity,
    receipt_fact,
    receipt_source_id,
    validate_scope,
)
from rosclaw.storage.fact_delivery import (
    bind_sql_destination,
    destination_binding,
    fact_retry_limit,
    private_queue,
)
from rosclaw.storage.outbox import OutboxStore, OutboxWorker

TARGET = "daemon_receipt_facts"


class ReceiptQueue(Protocol):
    def enqueue(
        self,
        target: str,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        entity_type: str,
        entity_id: str,
    ) -> Any: ...


def stage_daemon_receipts(
    database: Path,
    *,
    scope_id: str,
    outbox: ReceiptQueue,
    key_path: Path | None = None,
    after_sequence: int = 0,
    page_size: int = 200,
) -> dict[str, Any]:
    """Stage receipts in sequence from a stopped or independently saved ledger."""
    if (
        not scope_id
        or scope_id != scope_id.strip()
        or len(scope_id) > 128
        or any(ord(character) < 0x20 for character in scope_id)
        or not 1 <= page_size <= 1000
    ):
        raise ValueError(
            "a scope of up to 128 characters and a page size from 1 to 1000 are required"
        )
    staged = 0
    cursor = after_sequence
    with DaemonLedger(database, key_path=key_path, read_only=True) as ledger:
        status = ledger.status()
        source_id = receipt_source_id(ledger)
        if not 0 <= cursor <= status["head_sequence"]:
            raise ValueError("receipt cursor is outside the verified ledger")
        while page := ledger.events(entity_kind="ACTION", after_sequence=cursor, limit=page_size):
            for event in page:
                if event.event_type != "ACTION_TERMINAL":
                    continue
                receipt = event.payload.get("receipt")
                if not isinstance(receipt, dict) or receipt.get("action_id") != event.entity_id:
                    raise LedgerIntegrityError(
                        "terminal receipt does not match its ledger identity"
                    )
                if "schema_version" in receipt or "final_state" in receipt:
                    receipt = project_event(event)["receipt"]
                else:
                    # Pre-version snapshots carry identity only. Never export arbitrary payloads.
                    receipt = project_legacy_identity(receipt)
                _enqueue_receipt(
                    outbox,
                    scope_id,
                    source_id,
                    event.sequence,
                    event.created_at,
                    receipt,
                )
                staged += 1
            cursor = page[-1].sequence
    return {
        "source_id": source_id,
        "last_sequence": status["head_sequence"],
        "staged": staged,
    }


def _enqueue_receipt(
    outbox: ReceiptQueue,
    scope: str,
    source: str,
    sequence: int,
    recorded_at: str,
    receipt: dict[str, Any],
) -> None:
    fact = receipt_fact(scope, source, sequence, recorded_at, receipt)
    outbox.enqueue(
        TARGET,
        fact,
        idempotency_key=fact["id"],
        entity_type="daemon_execution_receipt",
        entity_id=receipt["action_id"],
    )


def _save_cursor(path: Path, data: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".receipt-cursor-", delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            file.write(json.dumps(data, sort_keys=True).encode())
            file.flush()
            os.fsync(file.fileno())
            temporary.replace(path)
            parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
        finally:
            temporary.unlink(missing_ok=True)


def stage_live_receipt_feed(
    directory: Path,
    *,
    owner_uid: int,
    scope_id: str,
    outbox: ReceiptQueue,
    checkpoint: Path,
    max_pages: int = 64,
) -> dict[str, Any]:
    """Stage a bounded batch and advance only after each page is durably enqueued."""
    if not 1 <= max_pages <= 1000:
        raise ValueError("max pages must be between 1 and 1000")
    validate_scope(scope_id)
    directory = directory.expanduser().absolute()
    if checkpoint.expanduser().resolve().is_relative_to(directory.resolve()):
        raise ValueError("keep the receipt checkpoint outside the feed directory")
    checkpoint = private_queue(checkpoint, create=True)
    directory_fd = open_feed(directory, owner_uid)
    staged = 0
    try:
        lock_fd = os.open(
            checkpoint.with_suffix(checkpoint.suffix + ".lock"),
            os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW,
            0o600,
        )
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            first = ReceiptFeedPage.open(directory_fd, owner_uid, 0)
            if first is None:
                if checkpoint.exists():
                    raise ValueError("receipt feed first page is missing for the saved checkpoint")
                return {"source_id": None, "last_sequence": 0, "staged": 0}
            if first.scope_id != scope_id:
                raise ValueError("receipt feed scope does not match the configured scope")
            stored = {
                "source_id": first.source_id,
                "scope_id": scope_id,
                "last_sequence": 0,
                "previous_cursor": None,
                "page_digest": None,
            }
            if checkpoint.exists():
                if checkpoint.stat().st_size > 2048:
                    raise ValueError("receipt checkpoint exceeded byte limit")
                data = json.loads(checkpoint.read_text())
                if (
                    not isinstance(data, dict)
                    or data.keys() != stored.keys()
                    or data["source_id"] != first.source_id
                    or data["scope_id"] != scope_id
                    or type(data["last_sequence"]) is not int
                    or type(data["previous_cursor"]) is not int
                    or not 0 <= data["previous_cursor"] < data["last_sequence"]
                ):
                    raise ValueError("invalid receipt checkpoint or different source or scope")
                previous = ReceiptFeedPage.open(directory_fd, owner_uid, data["previous_cursor"])
                if (
                    previous is None
                    or previous.digest != data["page_digest"]
                    or previous.through_sequence != data["last_sequence"]
                ):
                    raise ValueError("checkpoint receipt page is missing or changed")
                stored = data
            cursor = stored["last_sequence"]
            for _ in range(max_pages):
                page = (
                    first if cursor == 0 else ReceiptFeedPage.open(directory_fd, owner_uid, cursor)
                )
                if page is None:
                    break
                if page.source_id != first.source_id or page.scope_id != scope_id:
                    raise ValueError("receipt feed changed source or scope")
                for entry in page.receipts:
                    _enqueue_receipt(
                        outbox,
                        scope_id,
                        first.source_id,
                        entry["sequence"],
                        entry["recorded_at"],
                        entry["receipt"],
                    )
                    staged += 1
                stored.update(
                    previous_cursor=cursor,
                    last_sequence=page.through_sequence,
                    page_digest=page.digest,
                )
                cursor = page.through_sequence
                _save_cursor(checkpoint, stored)
            return {"source_id": first.source_id, "last_sequence": cursor, "staged": staged}
        finally:
            os.close(lock_fd)
    finally:
        os.close(directory_fd)


class _ReceiptFactWriter:
    def __init__(self, store: Any, powercontext: tuple[OutboxStore, str] | None):
        self._store = store
        self._powercontext = powercontext

    def save_to_seekdb(self, payload: dict[str, Any]) -> None:
        payload.pop("idempotency_key", None)
        if self._powercontext is not None and payload["scope_id"] != self._powercontext[1]:
            raise ValueError("Receipt is outside the configured PowerContext delivery scope")
        self._store.write_receipt_fact(payload)
        if self._powercontext is None:
            return
        from rosclaw.memory.physical_receipt import ReceiptLocator
        from rosclaw.storage.pc_receipt_delivery import TARGET as PC_TARGET

        queue, _ = self._powercontext
        locator = ReceiptLocator(
            body_id=payload["body_id"],
            action_id=payload["action_id"],
            evidence_domain=payload["evidence_domain"],
            digest_sha256=payload["content_hash"],
        )
        try:
            queue.enqueue(
                PC_TARGET,
                locator.model_dump(mode="json"),
                idempotency_key=locator.source_id,
                entity_type="powercontext_receipt_source",
                entity_id=locator.action_id,
            )
        except OverflowError as exc:
            raise OSError("PowerContext outbox at capacity") from exc


def flush_daemon_receipts(
    outbox: OutboxStore,
    store: Any,
    *,
    powercontext: tuple[OutboxStore, str] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Retry pending receipt deliveries independently of the source ledger."""
    OutboxWorker(
        outbox,
        _ReceiptFactWriter(store, powercontext),
        target=TARGET,
        retry_limit=fact_retry_limit,
        batch_size=1,
    ).flush(timeout=timeout)
    return outbox.stats()


def _drain_receipts(
    outbox: OutboxStore,
    *,
    dsn: str | None,
    stage: Callable[[], dict[str, Any]],
    follow: bool,
    powercontext: tuple[OutboxStore, str] | None = None,
) -> int:
    store = None
    if dsn is not None:
        from rosclaw.memory.seekdb_client import SeekDBSQLStore

        store = SeekDBSQLStore(dsn)
    try:
        while True:
            try:
                result = stage()
            except OverflowError:
                if not follow or store is None:
                    raise
                # Part of the page may already be enqueued. Flush space and
                # retry the same immutable IDs without advancing its cursor.
                result = {"staging": "BACKPRESSURE"}
            stats = (
                flush_daemon_receipts(
                    outbox, store, powercontext=powercontext, timeout=1.0 if follow else None
                )
                if store is not None
                else outbox.stats()
            )
            status = {**result, "outbox": stats}
            if powercontext is not None:
                status["powercontext_outbox"] = powercontext[0].stats()
            print(json.dumps(status), flush=True)
            if not follow:
                return 1 if store is not None and (stats["total"] or stats["dead_letters"]) else 0
            time.sleep(0.5)
    finally:
        if store is not None:
            store.disconnect()


def add_receipt_facts_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "receipt-facts", help="Import committed receipts from a live feed or offline ledger"
    )
    parser.add_argument(
        "--outbox", required=True, type=Path, help="Dedicated receipt delivery queue"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ledger", type=Path, help="Stopped or consistently saved daemon ledger")
    source.add_argument("--feed", type=Path, help="Read-only committed receipt export directory")
    parser.add_argument("--feed-owner-uid", type=int, help="Expected UID owning the receipt feed")
    parser.add_argument(
        "--follow", action="store_true", help="Continuously stage and deliver live feed pages"
    )
    parser.add_argument(
        "--ledger-key", type=Path, help="Original HMAC key if stored outside the ledger"
    )
    parser.add_argument("--scope", help="Destination scope for the ledger")
    parser.add_argument(
        "--after-sequence", type=int, default=0, help="Last successfully staged sequence"
    )
    parser.add_argument(
        "--stage-only", action="store_true", help="Queue facts without connecting to SQL"
    )
    parser.add_argument("--powercontext-socket", type=Path, help="Local PowerContext Unix socket")
    parser.add_argument("--powercontext-scope", help="PowerContext scope for this receipt feed")
    parser.set_defaults(func=cmd_receipt_facts)


def _start_powercontext(args: argparse.Namespace, outbox: Path, resources: ExitStack):
    from rosclaw.storage.pc_receipt_delivery import TARGET, bind_powercontext, open_powercontext

    token = os.getenv("ROSCLAW_POWERCONTEXT_TOKEN", "")
    if (
        not token
        or len(token) > 4096
        or not token.isascii()
        or not token.isprintable()
        or " " in token
    ):
        raise ValueError("Set ROSCLAW_POWERCONTEXT_TOKEN to an authorized service credential")
    socket = args.powercontext_socket.expanduser().absolute()
    target = private_queue(_powercontext_queue(outbox), create=True)
    delivery = resources.enter_context(open_powercontext(socket, args.powercontext_scope, token))
    bind_powercontext(target, socket, args.powercontext_scope, args.scope)
    queue = OutboxStore(str(target))
    resources.callback(queue.close)
    queue.connect()
    worker = OutboxWorker(
        queue,
        deliver=delivery.deliver,
        target=TARGET,
        batch_size=1,
        interval_sec=0.5,
        retry_limit=fact_retry_limit,
    )
    worker.start()
    resources.callback(worker.stop, timeout=15)
    return queue, args.scope


def _powercontext_queue(outbox: Path) -> Path:
    return outbox.with_suffix(outbox.suffix + ".powercontext")


def cmd_receipt_facts(args: argparse.Namespace) -> int:
    staging = args.ledger is not None or args.feed is not None
    if staging and not args.scope:
        print("--scope is required when staging receipts", file=sys.stderr)
        return 2
    if args.ledger is None and (args.ledger_key or args.after_sequence):
        print("ledger options require --ledger", file=sys.stderr)
        return 2
    if args.feed is not None and (args.feed_owner_uid is None or args.feed_owner_uid < 0):
        print("--feed-owner-uid is required with --feed", file=sys.stderr)
        return 2
    if (args.feed is None and args.feed_owner_uid is not None) or (
        not staging and (args.stage_only or args.scope)
    ):
        print("staging options require a matching receipt source", file=sys.stderr)
        return 2
    if args.follow and args.feed is None:
        print("--follow requires --feed", file=sys.stderr)
        return 2
    pc_enabled = args.powercontext_socket is not None or args.powercontext_scope is not None
    if pc_enabled and not (
        args.powercontext_socket is not None
        and args.powercontext_scope
        and args.follow
        and not args.stage_only
    ):
        print("PowerContext delivery requires both options and --follow with SQL", file=sys.stderr)
        return 2

    outbox_path = args.outbox.expanduser().absolute()
    try:
        if args.ledger is not None:
            source = args.ledger.expanduser().absolute()
            key = (
                args.ledger_key.expanduser().absolute()
                if args.ledger_key
                else Path(f"{source}.key")
            )
            if outbox_path.resolve() in {
                source.resolve(),
                key.resolve(),
                Path(f"{source}.anchor").resolve(),
            }:
                raise ValueError("receipt outbox must be separate from all source ledger files")
        if args.feed is not None and outbox_path.resolve().is_relative_to(
            args.feed.expanduser().resolve()
        ):
            raise ValueError("keep the receipt outbox outside the feed directory")
        private_queue(outbox_path, create=staging)
        with ExitStack() as resources:
            lock_fd = os.open(
                outbox_path.with_suffix(outbox_path.suffix + ".delivery.lock"),
                os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW,
                0o600,
            )
            resources.callback(os.close, lock_fd)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(
                    "The receipt outbox already has an active delivery process"
                ) from None
            return _use_receipt_outbox(args, outbox_path, pc_enabled, resources)
    except (OSError, ValueError, RuntimeError, OverflowError, sqlite3.Error) as exc:
        print(f"receipt facts import failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0


def _use_receipt_outbox(
    args: argparse.Namespace, outbox_path: Path, pc_enabled: bool, resources: ExitStack
) -> int:
    checkpoint = outbox_path.with_suffix(outbox_path.suffix + ".receipt-cursor")
    pc_path = _powercontext_queue(outbox_path)
    pc_binding = destination_binding(pc_path)
    if checkpoint.exists() and (not outbox_path.is_file() or not outbox_path.stat().st_size):
        raise ValueError("Receipt outbox is incomplete. Restore it or replay into a fresh queue")
    if pc_path.exists() != pc_binding.exists() or pc_binding.is_symlink() or pc_path.is_symlink():
        raise ValueError("PowerContext outbox or destination binding is incomplete")
    if pc_binding.exists() and (
        not pc_path.stat().st_size or not destination_binding(outbox_path).is_file()
    ):
        raise ValueError("PowerContext delivery state is incomplete")
    if pc_enabled and checkpoint.exists() and not pc_binding.exists():
        raise ValueError("Enable PowerContext with a fresh outbox and replay the available feed")
    if not pc_enabled and not args.stage_only and pc_binding.exists():
        raise ValueError("This receipt outbox requires its configured PowerContext delivery")
    dsn = None
    if not args.stage_only:
        dsn = bind_sql_destination(outbox_path, os.getenv("ROSCLAW_SEEKDB_URL"))
    outbox = OutboxStore(str(outbox_path))
    resources.callback(outbox.close)
    # Empty pages can also advance the cursor. Create the durable queue first.
    outbox.connect()

    def stage() -> dict[str, Any]:
        if args.feed is not None:
            return stage_live_receipt_feed(
                args.feed.expanduser(),
                owner_uid=args.feed_owner_uid,
                scope_id=args.scope,
                outbox=outbox,
                checkpoint=checkpoint,
            )
        if args.ledger is not None:
            return stage_daemon_receipts(
                args.ledger.expanduser(),
                scope_id=args.scope,
                outbox=outbox,
                key_path=args.ledger_key.expanduser() if args.ledger_key else None,
                after_sequence=args.after_sequence,
            )
        return {}

    delivery = _start_powercontext(args, outbox_path, resources) if pc_enabled else None
    return _drain_receipts(outbox, dsn=dsn, stage=stage, follow=args.follow, powercontext=delivery)
