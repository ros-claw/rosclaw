"""Opt-in, filesystem-only export of committed daemon receipt projections."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import logging
import os
import re
import stat
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rosclaw.contracts.common import fact_digest, fact_json, fact_time_key
from rosclaw.contracts.receipt_fault import PUBLIC_FAULTS, primary_fault
from rosclaw.kernel import (
    RECEIPT_SCHEMA_VERSION,
    AcknowledgementStage,
    ActionState,
    EvidenceDomain,
    EvidenceLevel,
    ExecutionMode,
)
from rosclaw.kernel.contracts import TERMINAL_ACTION_STATES, evidence_domain_for_mode
from rosclaw.utils.files import parse_json_object

if TYPE_CHECKING:
    from rosclaw.daemon.ledger import DaemonLedger, LedgerEvent

logger = logging.getLogger(__name__)

SCHEMA = "rosclaw.receipt-feed.v1"
PAGE_SIZE = 32
MAX_PAGE_BYTES = 128 * 1024
_HEX = re.compile(r"[0-9a-f]{64}")
_IDENTIFIER = re.compile(r"[A-Za-z0-9_.:@+-]{1,256}")


def _encode(value: dict[str, Any]) -> bytes:
    return fact_json(value).encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def receipt_source_id(ledger: DaemonLedger) -> str:
    (genesis,) = ledger.events(limit=1)
    return _sha(f"{SCHEMA}\0{genesis.event_mac}".encode())


def receipt_fact(
    scope: str, source: str, sequence: int, recorded_at: str, projection: dict[str, Any]
) -> dict[str, Any]:
    """Stable identity shared by feed import, offline recovery and receipt reconciliation."""
    identity = {"scope_id": scope, "source_id": source, "source_sequence": sequence}
    fact = {
        **identity,
        "id": fact_digest(identity),
        "action_id": projection["action_id"],
        "body_id": projection["body_id"],
        "evidence_domain": projection["evidence_domain"],
        "recorded_at": recorded_at,
        "receipt": projection,
    }
    fact["content_hash"] = fact_digest(fact)
    return fact


def committed_fact_digest(ledger: DaemonLedger, scope: str, action_id: str, receipt: dict[str, Any]) -> str:
    """Recreate the exported digest only for the exact recorded terminal event."""
    (event,) = ledger.events(
        entity_kind="ACTION", entity_id=action_id, event_type="ACTION_TERMINAL", limit=2
    )
    committed = event.payload.get("receipt")
    # Python equality conflates true with 1, while the exported JSON digest distinguishes them.
    if not isinstance(committed, dict) or _encode(committed) != _encode(receipt):
        raise ValueError("receipt differs from committed event")
    return str(receipt_fact(
        scope, receipt_source_id(ledger), event.sequence, event.created_at, project_event(event)["receipt"]
    )["content_hash"])


def validate_scope(scope: str) -> None:
    if not isinstance(scope, str) or len(scope) > 128 or not _IDENTIFIER.fullmatch(scope):
        raise ValueError("receipt feed scope must be a bounded identifier")


def _identifier(value: Any, field: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or not (
        _IDENTIFIER.fullmatch(value) or allow_empty and value == ""
    ):
        raise ValueError(f"invalid receipt {field}")
    return value


def _boolean_values(value: Any, *keys: str) -> dict[str, bool | None]:
    if not isinstance(value, dict):
        return {}
    return {
        key: value[key]
        for key in keys
        if key in value and (value[key] is None or isinstance(value[key], bool))
    }


def project_legacy_identity(receipt: dict[str, Any]) -> dict[str, str]:
    """Unversioned imports may carry private details. Keep only typed identity fields."""
    domain = EvidenceDomain(_identifier(receipt.get("evidence_domain"), "evidence_domain"))
    if "mode" in receipt and evidence_domain_for_mode(ExecutionMode(receipt["mode"])) != domain:
        raise ValueError("inconsistent legacy receipt mode")
    fields = ("action_id", "body_id", "body_snapshot_hash", "mode", "evidence_domain",
              "capability_id", "final_state")
    return {
        key: _identifier(receipt.get(key), key, allow_empty=key == "body_snapshot_hash")
        for key in fields if key in receipt or key in ("action_id", "body_id")
    }


def project_receipt(receipt: dict[str, Any], action_id: object) -> dict[str, Any]:
    """Keep typed verdicts and provenance, removing private operational details."""
    if receipt.get("action_id") != action_id:
        raise ValueError("terminal receipt does not match its ledger identity")
    if receipt.get("schema_version", RECEIPT_SCHEMA_VERSION) != RECEIPT_SCHEMA_VERSION:
        raise ValueError("unsupported receipt schema")
    mode = ExecutionMode(_identifier(receipt.get("mode"), "mode"))
    if receipt.get("execution_mode", mode.value) != mode.value:
        raise ValueError("inconsistent receipt modes")
    evidence_domain = EvidenceDomain(_identifier(receipt.get("evidence_domain"), "evidence_domain"))
    state = ActionState(_identifier(receipt.get("final_state"), "final_state"))
    if evidence_domain is not evidence_domain_for_mode(mode) or state not in TERMINAL_ACTION_STATES:
        raise ValueError("invalid receipt mode, domain or terminal state")
    projected = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "action_id": _identifier(action_id, "action_id"),
        "body_id": _identifier(receipt.get("body_id"), "body_id"),
        "capability_id": _identifier(receipt.get("capability_id"), "capability_id"),
        "body_snapshot_hash": _identifier(
            receipt.get("body_snapshot_hash", ""), "body_snapshot_hash", allow_empty=True
        ),
        "mode": mode.value,
        "execution_mode": mode.value,
        "evidence_domain": evidence_domain.value,
        "evidence_level": EvidenceLevel(
            _identifier(receipt.get("evidence_level"), "evidence_level")
        ).value,
        "acknowledgement_stage": AcknowledgementStage(
            receipt.get("acknowledgement_stage", "REQUEST_ACCEPTED")
        ).value,
        "final_state": state.value,
        "verified": receipt.get("verified") is True,
        "dispatch_result": _boolean_values(receipt.get("dispatch_result"), "accepted"),
        "verification_result": _boolean_values(
            receipt.get("verification_result"), "success", "physical_stop_observed"
        ),
        "usable_for_real_execution": False,
    }
    if "fault_code" in receipt:
        code = receipt["fault_code"]
        if not isinstance(code, str) or code not in PUBLIC_FAULTS:
            raise ValueError("unsupported public receipt fault")
        projected["fault_code"] = code
    return projected


def project_event(event: LedgerEvent) -> dict[str, Any]:
    receipt = event.payload.get("receipt")
    if not isinstance(receipt, dict):
        raise ValueError("terminal ledger event is missing its receipt")
    # The public decision lives in authenticated event metadata, never in
    # driver-controlled fields or in a retrospective interpretation of errors.
    projection = project_receipt(
        {k: v for k, v in receipt.items() if k != "fault_code"}, event.entity_id
    )
    if "fault_code" in event.payload:
        code = primary_fault(receipt.get("errors"))
        if not code or event.payload["fault_code"] != code:
            raise ValueError("inconsistent primary receipt fault")
        projection["fault_code"] = code
    return {
        "sequence": event.sequence,
        "receipt": projection,
        "recorded_at": event.created_at,
    }


def _filename(after_sequence: int) -> str:
    return f"{after_sequence:020d}.json"


def _check_directory(metadata: os.stat_result, uid: int) -> None:
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or metadata.st_uid != uid
        or stat.S_IMODE(metadata.st_mode) != 0o750
    ):
        raise ValueError("receipt feed directory must be owned by the daemon with mode 0750")


def open_feed(directory: Path, owner_uid: int) -> int:
    """Pin the final directory and verify the configured OS trust boundary."""
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _check_directory(os.fstat(fd), owner_uid)
    except BaseException:
        os.close(fd)
        raise
    return fd


@dataclass(frozen=True)
class ReceiptFeedPage:
    source_id: str
    scope_id: str
    after_sequence: int
    through_sequence: int
    receipts: list[dict[str, Any]]
    digest: str

    @classmethod
    def open(cls, directory_fd: int, owner_uid: int, cursor: int) -> ReceiptFeedPage | None:
        try:
            fd = os.open(
                _filename(cursor),
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=directory_fd,
            )
        except FileNotFoundError:
            return None
        with os.fdopen(fd, "rb") as item:
            metadata = os.fstat(item.fileno())
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_uid != owner_uid
                or metadata.st_nlink != 1
                or stat.S_IMODE(metadata.st_mode) != 0o640
                or metadata.st_size > MAX_PAGE_BYTES
            ):
                raise ValueError("invalid receipt feed page file")
            raw = item.read(MAX_PAGE_BYTES + 1)
        if len(raw) > MAX_PAGE_BYTES:
            raise ValueError("receipt feed page exceeded byte limit")
        try:
            data = parse_json_object(raw)
        except (ValueError, RecursionError) as exc:
            raise ValueError("invalid receipt feed page") from exc
        digest = data.pop("sha256", None)
        if (
            data.keys()
            != {"schema", "source_id", "scope_id", "after_sequence", "through_sequence", "receipts"}
            or data["schema"] != SCHEMA
            or not isinstance(digest, str)
            or _sha(_encode(data)) != digest
            or not isinstance(data["source_id"], str)
            or not _HEX.fullmatch(data["source_id"])
            or type(data["after_sequence"]) is not int
            or data["after_sequence"] != cursor
            or type(data["through_sequence"]) is not int
            or not cursor < data["through_sequence"] <= cursor + PAGE_SIZE
            or not isinstance(data["receipts"], list)
            or len(data["receipts"]) > PAGE_SIZE
        ):
            raise ValueError("invalid receipt feed page integrity or bounds")
        validate_scope(data["scope_id"])
        previous = cursor
        for record in data["receipts"]:
            if (
                not isinstance(record, dict)
                or record.keys() != {"sequence", "receipt", "recorded_at"}
                or type(record["sequence"]) is not int
                or not previous < record["sequence"] <= data["through_sequence"]
                or not isinstance(record["receipt"], dict)
                or not isinstance(record["recorded_at"], str)
                or not re.fullmatch(
                    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]{1,6})?Z",
                    record["recorded_at"],
                )
            ):
                raise ValueError("invalid or unordered receipt feed record")
            fact_time_key(record["recorded_at"])
            receipt = record["receipt"]
            if _encode(project_receipt(receipt, receipt.get("action_id"))) != _encode(receipt):
                raise ValueError("invalid public receipt projection")
            previous = record["sequence"]
        return cls(
            data["source_id"],
            data["scope_id"],
            cursor,
            data["through_sequence"],
            data["receipts"],
            digest,
        )


class ReceiptFeedPublisher:
    """Read bounded authenticated history pages on a background thread."""

    def __init__(self, ledger: DaemonLedger, directory: Path, *, scope_id: str) -> None:
        validate_scope(scope_id)
        directory = directory.expanduser().absolute()
        if directory.resolve() in {ledger.path.parent.resolve(), ledger.key_path.parent.resolve()}:
            raise ValueError(
                "receipt feed directory must be separate from the private ledger and key"
            )
        self.ledger = ledger
        self.directory = directory
        self.scope_id = scope_id
        self.owner_uid = os.geteuid()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._fd: int | None = None
        self._cursor = 0
        self._source_id = ""

    def __enter__(self) -> ReceiptFeedPublisher:
        self._fd = open_feed(self.directory, self.owner_uid)
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(self._fd)
            self._fd = None
            raise
        return self

    def _validate_page_source(self, page: ReceiptFeedPage) -> None:
        if page.source_id != self._source_id or page.scope_id != self.scope_id:
            raise ValueError("receipt feed is already bound to another source or scope")

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        # Never wait on external storage during daemon shutdown. A running
        # publisher owns its own fd until its current operation returns.
        if self._thread is None:
            self._close()

    def _close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def start(self) -> None:
        if self._fd is None or self._thread is not None:
            raise RuntimeError("receipt publisher must be open and started once")
        self._thread = threading.Thread(target=self._run, name="rosclawd-receipts", daemon=True)
        try:
            self._thread.start()
        except BaseException:
            self._thread = None
            raise

    def _run(self) -> None:
        try:
            previous_error: str | None = None
            while not self._stop.is_set():
                try:
                    published = self.publish_page()
                    previous_error = None
                except (OSError, RuntimeError, ValueError, KeyError) as exc:
                    description = type(exc).__name__
                    if description != previous_error:
                        logger.error(
                            "Receipt feed stalled (%s); committed data remains in ledger",
                            description,
                        )
                        previous_error = description
                    published = False
                if not published:
                    self._stop.wait(0.5)
        finally:
            self._close()

    def publish_page(self) -> bool:
        fd = self._fd
        if fd is None:
            raise RuntimeError("receipt publisher is closed")
        if not self._source_id:
            self._source_id = receipt_source_id(self.ledger)
        head = self.ledger.status()["head_sequence"]
        # The filename is the previous cursor. Resuming requires neither a
        # mutable checkpoint on the writer side nor a directory listing.
        existing = ReceiptFeedPage.open(fd, self.owner_uid, self._cursor)
        if existing is not None:
            self._validate_page_source(existing)
            if existing.through_sequence > head:
                raise ValueError("receipt feed advanced beyond the authenticated ledger")
            self._cursor = existing.through_sequence
            return True
        through = min(head, self._cursor + PAGE_SIZE)
        if through <= self._cursor:
            return False
        events = self.ledger.events(
            entity_kind="ACTION",
            event_type="ACTION_TERMINAL",
            after_sequence=self._cursor,
            through_sequence=through,
        )
        body = {
            "source_id": self._source_id,
            "scope_id": self.scope_id,
            "schema": SCHEMA,
            "after_sequence": self._cursor,
            "through_sequence": through,
            "receipts": [project_event(event) for event in events],
        }
        output = _encode({**body, "sha256": _sha(_encode(body))})
        if len(output) > MAX_PAGE_BYTES:
            raise ValueError("receipt feed page exceeded byte limit")
        pending = "." + uuid.uuid4().hex
        temporary = os.open(
            pending, os.O_WRONLY | os.O_EXCL | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=fd
        )
        try:
            with os.fdopen(temporary, "wb") as stream:
                stream.write(output)
                stream.flush()
                os.fchown(stream.fileno(), -1, os.fstat(fd).st_gid)
                os.fchmod(stream.fileno(), 0o640)
                os.fsync(stream.fileno())
            os.rename(pending, _filename(self._cursor), src_dir_fd=fd, dst_dir_fd=fd)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(pending, dir_fd=fd)
        os.fsync(fd)
        self._cursor = through
        return True
