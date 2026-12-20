"""Local operator signing identity and public-only administrative enrollment."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from rosclaw.contracts.common import ValidationError, fact_digest, new_id
from rosclaw.contracts.operator.decision import (
    generate_ed25519_keypair,
    key_fingerprint,
    matching_keypair,
    private_key_to_pem,
    public_key_from_pem,
    public_key_to_pem,
    sign_b64,
)
from rosclaw.utils.files import private_directory, private_json, publish_bytes, read_json_object

DEV_SIM_ONLY_LABEL = "DEV_SIM_ONLY"
IDENTITY_FILE = "operator-identity.json"
PUBKEY_FILE = "operator-pubkey.pem"


class EnrollmentError(ValidationError):
    pass


@dataclass(frozen=True)
class OperatorIdentity:
    enrollment_id: str
    private_key: Ed25519PrivateKey
    public_key_pem: str
    created_at: str
    uid: int

    @property
    def fingerprint(self) -> str:
        return key_fingerprint(self.public_key_pem)

    def sign(self, payload: bytes) -> str:
        return sign_b64(self.private_key, payload)

    def public_record(self) -> dict[str, Any]:
        return _public_record(self.enrollment_id, self.public_key_pem, self.uid)


def _public_record(enrollment_id: str, pem: str, uid: int) -> dict[str, Any]:
    if (
        not re.fullmatch(r"oen_[0-9a-f]{24}", enrollment_id)
        or type(uid) is not int
        or not 0 <= uid < 2**32 - 1
        or public_key_to_pem(public_key_from_pem(pem)) != pem
    ):
        raise ValueError("Invalid operator enrollment")
    record = {
        "schema_version": "rosclaw.operator.public.v1",
        "enrollment_id": enrollment_id,
        "operator_uid": uid,
        "public_key_pem": pem,
        "fingerprint": key_fingerprint(pem),
    }
    return {**record, "record_sha256": fact_digest(record)}


def read_public_record(path: Path, uid: int, digest: str) -> dict[str, Any]:
    """Only import a complete public record verified via an independent channel."""
    try:
        data = read_json_object(path.absolute(), max_bytes=4096)
        expected = _public_record(
            data["enrollment_id"], data["public_key_pem"], data["operator_uid"]
        )
        if data == expected and data["operator_uid"] == uid and data["record_sha256"] == digest:
            return expected
    except (OSError, KeyError, TypeError, ValueError, AttributeError, RecursionError):
        pass
    raise EnrollmentError("Invalid public enrollment record, operator UID or record digest")


def enroll(home: Path, *, uid: int | None = None, created_at: str = "") -> OperatorIdentity:
    """Publish once. An existing, incomplete or linked identity always requires review."""
    uid = os.geteuid() if uid is None else uid
    private, pem = generate_ed25519_keypair()
    identity = OperatorIdentity(
        new_id("oen"), private, pem, created_at or datetime.now(UTC).isoformat(), uid
    )
    body = json.dumps(
        {
            "enrollment_id": identity.enrollment_id,
            "private_key_pem": private_key_to_pem(private),
            "public_key_pem": pem,
            "created_at": identity.created_at,
            "uid": uid,
        }
    ).encode()
    try:
        with private_directory(home, create=True) as directory:
            for name in (IDENTITY_FILE, PUBKEY_FILE):
                try:
                    os.stat(name, dir_fd=directory, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                raise EnrollmentError("Operator enrollment already exists. Refusing to overwrite")
            publish_bytes(directory, IDENTITY_FILE, body, replace=False)
            publish_bytes(directory, PUBKEY_FILE, pem.encode(), mode=0o644, replace=False)
    except (OSError, ValueError) as exc:
        raise EnrollmentError(
            "Cannot create operator identity. Check ownership and mode 0700"
        ) from exc
    return identity


def load_identity(home: Path) -> OperatorIdentity:
    try:
        with private_directory(home) as directory:
            data = private_json(directory, IDENTITY_FILE)
        if (
            set(data) != {"private_key_pem", "public_key_pem", "enrollment_id", "uid", "created_at"}
            or data["uid"] != os.geteuid()
            or not isinstance(data["created_at"], str)
        ):
            raise ValueError("Operator identity metadata mismatch")
        private, pem = matching_keypair(data)
        identity = OperatorIdentity(
            data["enrollment_id"], private, pem, data["created_at"], data["uid"]
        )
        identity.public_record()
        return identity
    except FileNotFoundError as exc:
        raise EnrollmentError("Missing operator identity. Run rosclaw operatord enroll") from exc
    except (OSError, KeyError, ValueError, TypeError, AttributeError, RecursionError) as exc:
        raise EnrollmentError(
            "Unsafe or corrupt operator identity. Inspect ownership, mode and key pair"
        ) from exc
