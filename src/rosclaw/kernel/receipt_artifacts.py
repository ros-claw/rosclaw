"""Optional file exports of committed daemon action receipts."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any


def export_receipt_artifact(receipt: dict[str, Any]) -> None:
    """Write an exact snapshot of the ledger receipt to its planned destination."""
    destination = Path(receipt["receipt_artifact_export"]["destination"])
    if destination.name != "receipt.json" or destination.parent.resolve() != destination.parent:
        raise ValueError("Invalid receipt artifact destination")
    write_receipt_artifact(destination, receipt)


def write_receipt_artifact(destination: Path, receipt: dict[str, Any]) -> None:
    """Replace a receipt copy atomically after its payload has been written."""
    directory = destination.parent
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f".receipt.json.{uuid.uuid4().hex}.tmp"
    try:
        temporary.write_text(
            json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
