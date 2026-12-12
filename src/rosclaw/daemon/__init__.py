"""Public imports. Leave control-plane implementations unloaded in client processes."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from rosclaw.daemon.client import (
    DaemonClient,
    DaemonClientError,
    DaemonRequestError,
    DaemonSecurityError,
    DaemonUnavailableError,
)

if TYPE_CHECKING:
    from rosclaw.daemon.ledger import (
        DaemonLedger,
        LedgerError,
        LedgerEvent,
        LedgerIntegrityError,
        get_daemon_ledger_key_path,
        get_daemon_ledger_path,
    )
    from rosclaw.daemon.permits import (
        ExecutionPermit,
        PermitAuthority,
        action_intent_hash,
    )
    from rosclaw.daemon.server import RosclawDaemon
    from rosclaw.daemon.service import DaemonControlPlane


def __getattr__(name: str) -> Any:
    if name in (
        "DaemonLedger",
        "LedgerError",
        "LedgerEvent",
        "LedgerIntegrityError",
        "get_daemon_ledger_key_path",
        "get_daemon_ledger_path",
    ):
        return getattr(import_module(".ledger", __name__), name)
    if name in ("ExecutionPermit", "PermitAuthority", "action_intent_hash"):
        return getattr(import_module(".permits", __name__), name)
    if name in ("RosclawDaemon",):
        return getattr(import_module(".server", __name__), name)
    if name in ("DaemonControlPlane",):
        return getattr(import_module(".service", __name__), name)
    raise AttributeError(name)


__all__ = [
    "DaemonClient",
    "DaemonClientError",
    "DaemonControlPlane",
    "DaemonLedger",
    "DaemonRequestError",
    "DaemonSecurityError",
    "DaemonUnavailableError",
    "ExecutionPermit",
    "LedgerError",
    "LedgerEvent",
    "LedgerIntegrityError",
    "PermitAuthority",
    "RosclawDaemon",
    "action_intent_hash",
    "get_daemon_ledger_key_path",
    "get_daemon_ledger_path",
]
