"""Persistent operator enrollment registry（二次复核 R2/P0-5）。

替代初版的内存 dict + "空表首调放行"bootstrap：

* registry 持久化在 daemon state 目录（0600、原子写、文件+目录 fsync），
  daemon 重启不丢失、不重新打开抢注窗口；
* 空 registry = **全部拒绝**——只有 daemon 服务 UID（管理员）能
  register/revoke（`rosclaw operatord register-daemon` 以 daemon
  管理员身份执行）；
* 只存公钥 + operator UID + 用途 + 状态，不存任何对称秘密；
* 已焚毁的 challenge nonce 一并持久化（防跨重启重放）。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from rosclaw.contracts.common import fact_digest
from rosclaw.contracts.operator.decision import (
    key_fingerprint,
    public_key_from_pem,
    public_key_to_pem,
)
from rosclaw.daemon.ledger import LedgerEvent
from rosclaw.utils.files import private_directory, private_json, publish_bytes

REGISTRY_FILE = "operator-enrollments.json"


class RegistryError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class EnrollmentRecord:
    enrollment_id: str
    public_key_pem: str
    operator_uid: int
    purpose: str
    created_at: str
    status: str = "active"  # active | revoked
    version: int = 1
    revoked_at: str = ""

    @property
    def fingerprint(self) -> str:
        return key_fingerprint(self.public_key_pem)

    def public_dict(self) -> dict:
        data = asdict(self)
        data.pop("public_key_pem")
        data["fingerprint"] = self.fingerprint
        return data

    def validate(self) -> None:
        if (
            type(self.operator_uid) is not int
            or not 0 <= self.operator_uid < 2**32 - 1
            or type(self.version) is not int
            or self.version != 1
            or self.purpose != "operator-decision"
            or self.status not in ("active", "revoked")
            or not isinstance(self.enrollment_id, str)
            or not self.enrollment_id.strip()
            or self.enrollment_id.strip() != self.enrollment_id
            or not self.enrollment_id.isprintable()
            or len(self.enrollment_id) > 256
            or not isinstance(self.revoked_at, str)
            or (self.status == "active") != (self.revoked_at == "")
            or not isinstance(self.created_at, str)
            or not self.created_at
            or not isinstance(self.public_key_pem, str)
            or len(self.public_key_pem) > 1024
            or public_key_to_pem(public_key_from_pem(self.public_key_pem)) != self.public_key_pem
        ):
            raise ValueError("Invalid operator enrollment")


class OperatorRegistry:
    """Single writer under the daemon decision lock. Publish grants after durable commit."""

    MAX_BYTES = 16 * 1024 * 1024

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._records: dict[str, EnrollmentRecord] = {}
        self._burned_nonces: set[str] = set()
        self._retired: set[str] = set()
        if path is not None:
            self._load(path)

    def _load(self, path: Path) -> None:
        try:
            with private_directory(path.parent, create=True) as directory:
                try:
                    data = private_json(directory, path.name, max_bytes=self.MAX_BYTES)
                except FileNotFoundError:
                    return
            if set(data) != {"enrollments", "burned_nonces"} or not all(
                isinstance(v, list) for v in data.values()
            ):
                raise ValueError
            for raw in data["enrollments"]:
                record = EnrollmentRecord(**raw)
                record.validate()
                if record.enrollment_id in self._records:
                    raise ValueError
                self._records[record.enrollment_id] = record
            for nonce in data["burned_nonces"]:
                if not isinstance(nonce, str) or not nonce or nonce in self._burned_nonces:
                    raise ValueError
                self._burned_nonces.add(nonce)
        except (OSError, TypeError, KeyError, ValueError, RecursionError) as exc:
            raise RegistryError(
                "REGISTRY_CORRUPT", "Operator registry is invalid or unsafe"
            ) from exc

    def reconcile(self, events: Iterable[LedgerEvent]) -> None:
        """Never take a grant from just one side of an interrupted snapshot update."""
        grants: dict[str, dict] = {}
        for event in events:
            if event.event_type == "OPERATOR_ENROLLMENT_REVOKED":
                self._retired.add(event.entity_id)
            elif event.event_type == "OPERATOR_ENROLLMENT_REGISTERED":
                grants[event.entity_id] = event.payload
        self._retired.update(grants.keys() - self._records.keys())
        for key, record in self._records.items():
            if record.status != "active":
                continue
            event_data = grants.get(key, {})
            # Early v1 records stored only public metadata (including the fingerprint).
            if (
                key in self._retired
                or event_data.get("enrollment") != record.public_dict()
                or (
                    "record_sha256" in event_data
                    and event_data["record_sha256"] != fact_digest(asdict(record))
                )
            ):
                self._retired.add(key)
                self._records[key] = replace(
                    record, status="revoked", revoked_at=datetime.now(UTC).isoformat()
                )

    def _save(self, records: dict[str, EnrollmentRecord]) -> None:
        if self._path is None:
            return
        payload = json.dumps(
            {
                "enrollments": [asdict(r) for r in records.values()],
                "burned_nonces": sorted(self._burned_nonces),
            },
            separators=(",", ":"),
        ).encode()
        if len(payload) > self.MAX_BYTES:
            raise ValueError("Operator registry capacity exhausted")
        with private_directory(self._path.parent) as directory:
            publish_bytes(directory, self._path.name, payload)

    def _persist(self, records: dict[str, EnrollmentRecord]) -> None:
        try:
            self._save(records)
        except (OSError, ValueError) as exc:
            raise RegistryError(
                "REGISTRY_UNAVAILABLE", "Could not persist operator registry"
            ) from exc

    def register(
        self,
        enrollment_id: str,
        *,
        public_key_pem: str,
        operator_uid: int,
        purpose: str = "operator-decision",
        audit: Callable[[EnrollmentRecord], None] | None = None,
    ) -> EnrollmentRecord:
        record = EnrollmentRecord(
            enrollment_id, public_key_pem, operator_uid, purpose, datetime.now(UTC).isoformat()
        )
        try:
            record.validate()
        except (ValueError, TypeError) as exc:
            raise RegistryError("INVALID_ENROLLMENT", "Invalid operator enrollment") from exc
        existing = self._records.get(enrollment_id)
        if enrollment_id in self._retired or (existing and existing.status != "active"):
            raise RegistryError("ENROLLMENT_REVOKED", "Use a new operator enrollment ID")
        if existing:
            if replace(record, created_at=existing.created_at) != existing:
                raise RegistryError(
                    "ENROLLMENT_KEY_CONFLICT", "Enrollment ID bound to another key, purpose or UID"
                )
            return existing
        staged = {**self._records, enrollment_id: record}
        self._persist(staged)
        if audit is not None:
            audit(record)
        self._records = staged
        return record

    def revoke(
        self, enrollment_id: str, *, audit: Callable[[EnrollmentRecord], None] | None = None
    ) -> EnrollmentRecord:
        record = self._records.get(enrollment_id)
        if record is None:
            raise RegistryError("ENROLLMENT_UNKNOWN", f"unknown enrollment {enrollment_id}")
        revoked = replace(
            record, status="revoked", revoked_at=record.revoked_at or datetime.now(UTC).isoformat()
        )
        self._records = {**self._records, enrollment_id: revoked}
        self._retired.add(enrollment_id)
        # Close immediately, including on failure of either persistence path.
        try:
            if audit is not None:
                audit(revoked)
        finally:
            self._persist(self._records)
        return revoked

    # -- queries --------------------------------------------------------------

    def get(self, enrollment_id: str) -> EnrollmentRecord | None:
        return self._records.get(enrollment_id)

    def active(self, enrollment_id: str) -> EnrollmentRecord | None:
        record = self._records.get(enrollment_id)
        if record is None or record.status != "active":
            return None
        return record

    def list(self) -> list[EnrollmentRecord]:
        return list(self._records.values())

    def active_operator_uids(self) -> set[int]:
        return {r.operator_uid for r in self._records.values() if r.status == "active"}

    # -- nonce 焚毁（持久化，跨重启防重放） ------------------------------------

    def burn_nonce(self, nonce: str) -> None:
        if nonce in self._burned_nonces:
            raise RegistryError("NONCE_REPLAY", "challenge nonce already used")
        self._burned_nonces.add(nonce)
        self._persist(self._records)
