"""Recover immutable receipt facts from an offline daemon ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from rosclaw.daemon.ledger import DaemonLedger, LedgerIntegrityError
from rosclaw.storage.outbox import OutboxStore, OutboxWorker, _canonical_sha256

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
        (genesis,) = ledger.events(limit=1)
        source_id = hashlib.sha256(genesis.event_mac.encode()).hexdigest()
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
                identity = {
                    "scope_id": scope_id,
                    "source_id": source_id,
                    "source_sequence": event.sequence,
                }
                fact = {
                    **identity,
                    "id": _canonical_sha256(identity),
                    "action_id": event.entity_id,
                    "body_id": receipt.get("body_id"),
                    "evidence_domain": receipt.get("evidence_domain"),
                    "recorded_at": event.created_at,
                    "receipt": receipt,
                }
                fact["content_hash"] = _canonical_sha256(fact)
                outbox.enqueue(
                    TARGET,
                    fact,
                    idempotency_key=fact["id"],
                    entity_type="daemon_execution_receipt",
                    entity_id=event.entity_id,
                )
                staged += 1
            cursor = page[-1].sequence
    return {
        "source_id": source_id,
        "last_sequence": status["head_sequence"],
        "staged": staged,
    }


class _ReceiptFactWriter:
    def __init__(self, store: Any):
        self._store = store

    def save_to_seekdb(self, payload: dict[str, Any]) -> None:
        payload.pop("idempotency_key", None)
        self._store.insert(TARGET, payload)


def flush_daemon_receipts(outbox: OutboxStore, store: Any) -> dict[str, Any]:
    """Retry pending receipt deliveries independently of the source ledger."""
    OutboxWorker(outbox, _ReceiptFactWriter(store), target=TARGET).flush()
    return outbox.stats()


def add_receipt_facts_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "receipt-facts", help="Import committed receipts from an offline ledger"
    )
    parser.add_argument(
        "--outbox", required=True, type=Path, help="Dedicated receipt delivery queue"
    )
    parser.add_argument("--ledger", type=Path, help="Stopped or consistently saved daemon ledger")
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
    parser.set_defaults(func=cmd_receipt_facts)


def cmd_receipt_facts(args: argparse.Namespace) -> int:
    if args.ledger is not None and not args.scope:
        print("--scope is required when staging a ledger", file=sys.stderr)
        return 2
    if args.ledger is None and (
        args.stage_only or args.ledger_key or args.scope or args.after_sequence
    ):
        print("ledger options require --ledger", file=sys.stderr)
        return 2

    outbox_path = args.outbox.expanduser().absolute()
    outbox = OutboxStore(str(outbox_path))
    store = None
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
        if outbox_path.is_symlink():
            raise ValueError("receipt outbox must be a local file")
        outbox_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        directory = outbox_path.parent.stat()
        if directory.st_uid != os.geteuid() or directory.st_mode & 0o077:
            raise ValueError("keep receipt outboxes in an owned private directory (mode 0700)")
        if args.ledger is None and not outbox_path.is_file():
            raise ValueError("receipt delivery requires an existing outbox")
        dsn = os.environ.get("ROSCLAW_SEEKDB_URL")
        if not args.stage_only and not dsn:
            raise ValueError("ROSCLAW_SEEKDB_URL must name the destination SeekDB database")
        target_path = outbox_path.with_suffix(outbox_path.suffix + ".destination")
        if not args.stage_only:
            assert dsn is not None
            address = urlsplit(dsn)
            if address.scheme not in {"seekdb", "mysql", "mysql+pymysql"} or not address.hostname:
                raise ValueError("receipt delivery requires a SeekDB SQL URL")
            destination = hashlib.sha256(
                f"{address.hostname}\0{address.port or 2881}\0{address.path.lstrip('/') or 'rosclaw'}".encode()
            ).hexdigest()
            try:
                with target_path.open("x", encoding="utf-8") as target:
                    target.write(destination)
            except FileExistsError:
                if target_path.read_text(encoding="utf-8") != destination:
                    raise ValueError(
                        "receipt outbox is bound to another SeekDB destination"
                    ) from None
        result = (
            stage_daemon_receipts(
                args.ledger.expanduser(),
                scope_id=args.scope,
                outbox=outbox,
                key_path=args.ledger_key.expanduser() if args.ledger_key else None,
                after_sequence=args.after_sequence,
            )
            if args.ledger is not None
            else {}
        )
        if args.stage_only:
            stats = outbox.stats()
        else:
            from rosclaw.memory.seekdb_client import SeekDBSQLStore

            assert dsn is not None
            store = SeekDBSQLStore(dsn)
            stats = flush_daemon_receipts(outbox, store)
        print(json.dumps({**result, "outbox": stats}))
        return 1 if not args.stage_only and (stats["total"] or stats["dead_letters"]) else 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"receipt facts import failed: {exc}", file=sys.stderr)
        return 1
    finally:
        outbox.close()
        if store is not None:
            store.disconnect()
