"""Map optional rosclaw-practice event schemas onto the explicit HTTP adapter."""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from rosclaw.config.compat import practice_http_endpoint
from rosclaw.practice.config import get_default_data_root
from rosclaw.practice.storage.fallback_sync import PracticeHTTPWriter

if TYPE_CHECKING:
    from rosclaw.core.types import PraxisEvent as RosclawPraxisEvent
    from rosclaw.storage.outbox import OutboxStore, OutboxWorker

try:
    from rosclaw_practice.schemas import (
        CognitiveContext,
        DataPointers,
        PhysicalFeedback,
    )
    from rosclaw_practice.schemas import (
        PraxisEvent as PracticePraxisEvent,
    )
except ImportError as exc:  # pragma: no cover - exercised by optional-deps tests
    raise ImportError(
        "rosclaw-practice is required for SeekDB integration. "
        "Install the separately distributed rosclaw-practice package."
    ) from exc

logger = logging.getLogger("rosclaw.practice.seekdb_bridge")


class SeekDBBridge:
    """Commits ROSClaw ``PraxisEvent`` records to SeekDB via ``rosclaw_practice``."""

    def __init__(
        self,
        seekdb_url: str | None = None,
        fallback_dir: str | None = None,
        outbox: OutboxStore | None = None,
        outbox_worker: OutboxWorker | None = None,
        outbox_interval_sec: float = 5.0,
        outbox_batch_size: int = 100,
    ) -> None:
        """Initialize the bridge.

        :param seekdb_url: Base URL of the rosclaw_practice HTTP adapter.
            Defaults to ROSCLAW_PRACTICE_HTTP_ADAPTER_URL or
            http://localhost:2882 to avoid colliding with the SeekDB SQL
            protocol on port 2881.
        :param fallback_dir: Directory for offline JSON fallback files.
        :param outbox: Optional durable outbox. When provided, ``commit()``
            writes to the local outbox instead of performing a blocking HTTP
            request. A background worker must drain the outbox.
        :param outbox_worker: Optional worker for the exact same queue, target and HTTP writer. If omitted
            but *outbox* is provided, the bridge creates and starts its own
            worker using the internal committer.
        :param outbox_interval_sec: Drain interval for a bridge-owned worker.
        :param outbox_batch_size: Batch size for a bridge-owned worker.
        """
        self._committer = PracticeHTTPWriter(seekdb_url or practice_http_endpoint() or "http://localhost:2882")
        destination = self._committer.destination
        self._fallback = Path(
            fallback_dir or os.environ.get(
                "ROSCLAW_SEEKDB_FALLBACK_DIR", str(get_default_data_root() / "fallback")
            )
        ).expanduser().absolute()
        if outbox_worker is not None and (
            outbox is None or not outbox_worker.routes_to(outbox, "seekdb_http", self._committer)
        ):
            raise ValueError("Practice worker requires the same queue, HTTP writer and target")
        self._outbox = outbox
        self._owned_worker: OutboxWorker | None = None
        self._outbox_worker = outbox_worker
        if outbox is not None:
            outbox.bind_route("seekdb_http", destination)
        if self._outbox is not None and self._outbox_worker is None:
            from rosclaw.storage.outbox import OutboxWorker

            self._owned_worker = OutboxWorker(
                self._outbox,
                self._committer,
                interval_sec=outbox_interval_sec,
                batch_size=outbox_batch_size,
                target="seekdb_http",
            )
            self._owned_worker.start()
            self._outbox_worker = self._owned_worker

    def commit(self, event: RosclawPraxisEvent) -> None:
        """Send *event* to SeekDB, falling back to local JSON on failure.

        When an outbox is configured, this method only writes to the local
        outbox and returns immediately; the background worker handles the
        upstream HTTP call.  Without an outbox, this method performs
        a blocking HTTP request.  Use :meth:`commit_async` from async code to
        avoid blocking the event loop.
        """
        practice_event = self._convert(event)
        payload = practice_event.model_dump()
        if self._outbox is not None:
            self._outbox.enqueue(
                "seekdb_http",
                payload,
                idempotency_key=f"praxis_event:{event.event_id}",
                entity_type="praxis_event",
                entity_id=event.event_id,
            )
            return
        try:
            self._committer.save_to_seekdb(payload)
        except (OSError, ValueError, RecursionError) as exc:
            self._committer.stage(self._fallback, payload)
            logger.warning("Practice event staged for recovery (%s)", type(exc).__name__)

    async def commit_async(self, event: RosclawPraxisEvent) -> None:
        """Async wrapper around :meth:`commit`."""
        await asyncio.to_thread(self.commit, event)

    def close(self) -> None:
        """Flush and stop any outbox worker owned by this bridge."""
        if self._owned_worker is not None:
            self._owned_worker.flush()
            self._owned_worker.stop()
            self._owned_worker = None
            self._outbox_worker = None

    def _convert(self, event: RosclawPraxisEvent) -> PracticePraxisEvent:
        """Convert a ROSClaw ``PraxisEvent`` to a ``rosclaw_practice`` event."""
        return PracticePraxisEvent(
            practice_id=event.event_id,
            timestamp=_to_iso_utc(event.timestamp),
            robot_id=event.robot_id,
            cognitive_context=CognitiveContext(
                semantic_intent=event.agent_instruction,
                llm_cot="\n".join(event.cot_trace),
            ),
            physical_feedback=PhysicalFeedback(
                status=event.event_type.upper(),
                reward=float(event.metadata.get("reward", 0.0)),
                error_log=event.error_details or "",
            ),
            data_pointers=DataPointers(
                mcap_path=event.mcap_path or "",
            ),
        )


def _to_iso_utc(timestamp: float) -> str:
    """Format a Unix timestamp as an ISO 8601 UTC string."""
    dt = datetime.fromtimestamp(timestamp, tz=UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
