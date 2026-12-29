"""File replay collector for BodyState sequences stored as JSONL."""

from __future__ import annotations

import logging
import time

from rosclaw.contracts.observation import observation_provenance
from rosclaw.sense.collectors.base import BodyStateCollector
from rosclaw.sense.schemas import BodyState
from rosclaw.utils.files import parse_json_object

logger = logging.getLogger("rosclaw.sense.collectors.file_replay")


class FileReplayCollector(BodyStateCollector):
    """Replay BodyState snapshots from a JSONL file.

    Each nonempty row occupies one step. Malformed rows stay unavailable at
    their recorded position and never inherit defaults from another sample.
    """

    name = "file_replay"

    def __init__(self, replay_path: str | None = None, robot_id: str = "unknown"):
        self.replay_path = replay_path
        self.robot_id = robot_id
        self._frames: list[bytes] = []
        self._index = 0

    def _load(self) -> None:
        if self.replay_path is None or self._frames:
            return
        try:
            with open(self.replay_path, "rb") as stream:
                self._frames = [line for line in stream if line.strip()]
        except FileNotFoundError:
            logger.warning("Replay file not found: %s", self.replay_path)

    def _unavailable(self) -> BodyState:
        return BodyState(robot_id=self.robot_id, timestamp=time.time(), source="file_replay:empty")

    def collect(self) -> BodyState:
        """Preserve explicit recording identity and time, including time zero."""
        self._load()
        if not self._frames:
            return self._unavailable()
        try:
            frame = parse_json_object(self._frames[self._index % len(self._frames)])
            original_source = frame.get("source")
            raw = frame.get("raw", {})
            if not isinstance(original_source, str) or not isinstance(raw, dict) or "replay" in raw:
                return self._unavailable()
            frame["source"] = f"file_replay:{original_source}"
            if not observation_provenance(frame, frame.get("robot_id"), replay=True):
                return self._unavailable()
            state = BodyState.from_dict(frame)
        except (ValueError, TypeError, AttributeError, RecursionError):
            return self._unavailable()
        state.raw = {
            **raw,
            "replay": {"original_source": original_source, "replayed_at": time.time()},
        }
        return state

    def step(self) -> None:
        """Advance to the next frame."""
        self._load()
        if self._frames:
            self._index = (self._index + 1) % len(self._frames)
