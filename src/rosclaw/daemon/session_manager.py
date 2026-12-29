"""In-memory Agent Session ownership and heartbeat leases."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from rosclaw.daemon.protocol import PeerCredentials
from rosclaw.kernel import ActionEnvelope

SESSION_SCHEMA_VERSION = "rosclaw.daemon.session.v1"
DEFAULT_SESSION_TTL_MS = 10_000
MIN_SESSION_TTL_MS = 300
MAX_SESSION_TTL_MS = 3_600_000


class SessionError(ValueError):
    """A structured Agent Session validation failure."""

    def __init__(
        self, code: str, message: str, *, lost_session: AgentSession | None = None
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.lost_session = lost_session


class SessionState(StrEnum):
    ACTIVE = "ACTIVE"
    LOST = "LOST"
    CLOSED = "CLOSED"


@dataclass
class AgentSession:
    """One UID-bound Agent ownership lease."""

    session_id: str
    actor_id: str
    agent_framework: str
    peer_uid: int
    body_scope: tuple[str, ...]
    capability_scope: tuple[str, ...]
    ttl_ms: int
    created_at: datetime
    last_heartbeat: datetime
    expires_at: datetime
    expires_monotonic: float
    state: SessionState = SessionState.ACTIVE
    loss_reason: str | None = None
    creation_id: str | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SESSION_SCHEMA_VERSION,
            "session_id": self.session_id,
            "actor_id": self.actor_id,
            "agent_framework": self.agent_framework,
            "peer_uid": self.peer_uid,
            "body_scope": list(self.body_scope),
            "capability_scope": list(self.capability_scope),
            "ttl_ms": self.ttl_ms,
            "state": self.state.value,
            "created_at": _iso(self.created_at),
            "last_heartbeat": _iso(self.last_heartbeat),
            "expires_at": _iso(self.expires_at),
            "loss_reason": self.loss_reason,
        }


class SessionManager:
    """Own Agent Sessions without depending on the durable ledger."""

    def __init__(self) -> None:
        self._sessions: dict[str, AgentSession] = {}
        self._creating: set[str] = set()
        # An interrupted create may reach this manager after its cleanup.
        # Keep the close intent for this daemon generation and authenticated
        # UID. It grants no Session, scope, stop evidence or cross-UID veto.
        self._revoked_admissions: set[tuple[int, str, str | None]] = set()
        self._lock = threading.RLock()

    def _revoked(self, uid: int, session_id: str, creation_id: str | None) -> bool:
        return (uid, session_id, None) in self._revoked_admissions or (
            uid,
            session_id,
            creation_id,
        ) in self._revoked_admissions

    def _require_ready(self, session_id: str) -> None:
        if session_id in self._creating:
            raise SessionError("SESSION_CREATION_PENDING", "Session creation is in progress")

    def create_session(
        self,
        *,
        session_id: str,
        actor_id: str,
        agent_framework: str,
        body_scope: list[str] | tuple[str, ...],
        capability_scope: list[str] | tuple[str, ...],
        ttl_ms: int,
        peer: PeerCredentials,
        creation_id: str | None = None,
        exclusive: bool = False,
        commit_new: Callable[[AgentSession], None] | None = None,
    ) -> AgentSession:
        session_id = _identifier(session_id, "session_id")
        if creation_id is not None:
            creation_id = _identifier(creation_id, "creation_id")
        actor_id = _identifier(actor_id, "actor_id")
        agent_framework = _identifier(agent_framework, "agent_framework")
        normalized_bodies = _scope(body_scope, "body_scope")
        normalized_capabilities = _scope(capability_scope, "capability_scope")
        ttl_ms = _ttl(ttl_ms)
        with self._lock:
            if self._revoked(peer.uid, session_id, creation_id):
                raise SessionError(
                    "SESSION_CREATION_REVOKED",
                    "An earlier close request revoked this UID's pending Session creation",
                )
            self._require_ready(session_id)
            existing = self._sessions.get(session_id)
            if existing is not None:
                expected = (
                    actor_id,
                    agent_framework,
                    peer.uid,
                    normalized_bodies,
                    normalized_capabilities,
                    ttl_ms,
                )
                actual = (
                    existing.actor_id,
                    existing.agent_framework,
                    existing.peer_uid,
                    existing.body_scope,
                    existing.capability_scope,
                    existing.ttl_ms,
                )
                if not exclusive and existing.state is SessionState.ACTIVE and actual == expected:
                    self._require_active(existing)
                    return existing
                raise SessionError(
                    "SESSION_ID_CONFLICT",
                    "session_id is already bound to another or terminal Agent Session",
                )
            now = datetime.now(UTC)
            session = AgentSession(
                session_id=session_id,
                actor_id=actor_id,
                agent_framework=agent_framework,
                peer_uid=peer.uid,
                body_scope=normalized_bodies,
                capability_scope=normalized_capabilities,
                ttl_ms=ttl_ms,
                created_at=now,
                last_heartbeat=now,
                expires_at=now + timedelta(milliseconds=ttl_ms),
                expires_monotonic=time.monotonic() + ttl_ms / 1000.0,
                creation_id=creation_id,
            )
            if commit_new is None:
                self._sessions[session_id] = session
                return session
            self._creating.add(session_id)

        # A slow journal must never hold the lock used by heartbeats and stops.
        # Keep a terminal entry on failure so legacy adoption cannot reopen it.
        committed = False
        try:
            commit_new(session)
            committed = True
        finally:
            with self._lock:
                self._creating.remove(session_id)
                self._sessions[session_id] = session
                if not committed:
                    session.state = SessionState.CLOSED
                    session.loss_reason = "session_write_failed"
                elif self._revoked(peer.uid, session_id, creation_id):
                    session.state = SessionState.CLOSED
                    session.loss_reason = "creation_revoked"
                    raise SessionError(
                        "SESSION_CREATION_REVOKED",
                        "Session was closed during creation",
                        lost_session=session,
                    )
                else:
                    self._require_active(session)
        return session

    def adopt_action(self, action: ActionEnvelope, peer: PeerCredentials) -> AgentSession:
        """Create a bounded compatibility Session for a legacy action request."""

        return self.create_session(
            session_id=action.session_id,
            actor_id=action.actor_id,
            agent_framework=action.agent_framework,
            body_scope=[action.body_id],
            capability_scope=[action.capability_id],
            ttl_ms=max(DEFAULT_SESSION_TTL_MS, action.lease_ttl_ms),
            peer=peer,
        )

    @contextlib.contextmanager
    def guard_action(self, action: ActionEnvelope, peer: PeerCredentials) -> Iterator[None]:
        """Hold the session stable during an in-memory action transition."""
        with self._lock:
            self.require_action(action, peer)
            yield

    def require_action(self, action: ActionEnvelope, peer: PeerCredentials) -> AgentSession:
        with self._lock:
            session = self._get(action.session_id)
            self._require_owner(session, peer)
            self._require_active(session)
            if session.actor_id != action.actor_id:
                raise SessionError("SESSION_ACTOR_MISMATCH", "Action actor does not own Session")
            if session.agent_framework != action.agent_framework:
                raise SessionError(
                    "SESSION_FRAMEWORK_MISMATCH", "Action framework does not own Session"
                )
            if action.body_id not in session.body_scope:
                raise SessionError("SESSION_BODY_SCOPE_MISMATCH", "Body is outside Session scope")
            if action.capability_id not in session.capability_scope:
                raise SessionError(
                    "SESSION_CAPABILITY_SCOPE_MISMATCH",
                    "Capability is outside Session scope",
                )
            return session

    @staticmethod
    def _require_active(session: AgentSession) -> None:
        if session.state is not SessionState.ACTIVE:
            raise SessionError("SESSION_NOT_ACTIVE", "Agent Session is not active")
        if time.monotonic() >= session.expires_monotonic:
            session.state = SessionState.LOST
            session.loss_reason = "heartbeat_timeout"
            raise SessionError(
                "SESSION_EXPIRED", "Agent Session heartbeat expired", lost_session=session
            )

    def heartbeat(self, session_id: str, peer: PeerCredentials) -> AgentSession:
        with self._lock:
            session = self._get(session_id)
            self._require_owner(session, peer)
            self._require_active(session)
            now = datetime.now(UTC)
            session.last_heartbeat = now
            session.expires_at = now + timedelta(milliseconds=session.ttl_ms)
            session.expires_monotonic = time.monotonic() + session.ttl_ms / 1000.0
            return session

    def close_session(
        self,
        session_id: str,
        peer: PeerCredentials,
        *,
        reason: str = "client_closed",
        creation_id: str | None = None,
    ) -> AgentSession:
        return self.close_once(session_id, peer, reason=reason, creation_id=creation_id)[0]

    def close_once(
        self, session_id: str, peer: PeerCredentials, *, reason: str, creation_id: str | None
    ) -> tuple[AgentSession, bool]:
        """Only the caller that closed an active session may process its loss."""
        session_id = _identifier(session_id, "session_id")
        if creation_id is not None:
            creation_id = _identifier(creation_id, "creation_id")
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                self._revoked_admissions.add((peer.uid, session_id, creation_id))
                # Preserve absence/unknown, rather than inventing a CLOSED
                # Session or asserting that any physical effect was stopped.
                raise SessionError(
                    "SESSION_NOT_FOUND",
                    "Agent Session does not exist; pending creation by this UID is revoked",
                )
            self._require_owner(session, peer)
            if creation_id is not None and session.creation_id != creation_id:
                raise SessionError(
                    "SESSION_CREATION_MISMATCH",
                    "This creation attempt does not own the existing Agent Session",
                )
            if session.state is SessionState.ACTIVE:
                session.state = SessionState.CLOSED
                session.loss_reason = reason[:256]
                return session, True
            return session, False

    def expire_sessions(self, *, now_monotonic: float | None = None) -> list[AgentSession]:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        expired: list[AgentSession] = []
        with self._lock:
            for session in self._sessions.values():
                if session.state is SessionState.ACTIVE and now >= session.expires_monotonic:
                    session.state = SessionState.LOST
                    session.loss_reason = "heartbeat_timeout"
                    expired.append(session)
        return expired

    def get_session(self, session_id: str, peer: PeerCredentials) -> AgentSession:
        with self._lock:
            session = self._get(session_id)
            self._require_owner(session, peer)
            return session

    def status(self) -> dict[str, int]:
        with self._lock:
            counts = {state.value.lower(): 0 for state in SessionState}
            for session in self._sessions.values():
                counts[session.state.value.lower()] += 1
            return {"total": len(self._sessions), **counts}

    def _get(self, session_id: str) -> AgentSession:
        normalized = _identifier(session_id, "session_id")
        self._require_ready(normalized)
        session = self._sessions.get(normalized)
        if session is None:
            raise SessionError("SESSION_NOT_FOUND", "Agent Session does not exist")
        return session

    @staticmethod
    def _require_owner(session: AgentSession, peer: PeerCredentials) -> None:
        if peer.uid != session.peer_uid:
            raise SessionError(
                "SESSION_OWNERSHIP_MISMATCH",
                "Authenticated Unix peer does not own this Agent Session",
            )


def _identifier(value: str, field: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 256
        or any(ord(character) < 0x20 for character in value)
    ):
        raise SessionError(
            "INVALID_SESSION",
            f"{field} must contain 1..256 printable characters",
        )
    return value


def _scope(value: list[str] | tuple[str, ...], field: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise SessionError("INVALID_SESSION", f"{field} must be a non-empty string list")
    normalized = tuple(sorted({_identifier(item, field) for item in value}))
    if "*" in normalized:
        raise SessionError("INVALID_SESSION", f"{field} must use explicit identifiers")
    return normalized


def _ttl(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SessionError("INVALID_SESSION", "ttl_ms must be an integer")
    if not MIN_SESSION_TTL_MS <= value <= MAX_SESSION_TTL_MS:
        raise SessionError(
            "INVALID_SESSION",
            f"ttl_ms must be between {MIN_SESSION_TTL_MS} and {MAX_SESSION_TTL_MS}",
        )
    return value


def _iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


__all__ = [
    "DEFAULT_SESSION_TTL_MS",
    "SESSION_SCHEMA_VERSION",
    "AgentSession",
    "SessionError",
    "SessionManager",
    "SessionState",
]
