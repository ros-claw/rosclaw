"""The daemon signs decision receipts with a persistent, owner-private identity."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from rosclaw.contracts.operator.decision import (
    generate_ed25519_keypair,
    key_fingerprint,
    matching_keypair,
    private_key_to_pem,
    sign_b64,
)
from rosclaw.utils.files import private_directory, private_json, publish_bytes

IDENTITY_FILE = "daemon-identity.json"


@dataclass(frozen=True)
class DaemonIdentity:
    private_key: Ed25519PrivateKey
    public_key_pem: str

    @property
    def key_id(self) -> str:
        return key_fingerprint(self.public_key_pem)

    def sign(self, payload: bytes) -> str:
        return sign_b64(self.private_key, payload)

    @classmethod
    def load_or_create(cls, state_dir: Path | None) -> DaemonIdentity:
        """持久化加载；``state_dir=None`` 时临时生成（仅测试）。"""
        if state_dir is None:
            private, pem = generate_ed25519_keypair()
            return cls(private_key=private, public_key_pem=pem)
        with private_directory(state_dir, create=True) as directory:
            try:
                data = private_json(directory, IDENTITY_FILE)
            except FileNotFoundError:
                private, pem = generate_ed25519_keypair()
                body = json.dumps(
                    {"private_key_pem": private_key_to_pem(private), "public_key_pem": pem}
                ).encode()
                publish_bytes(directory, IDENTITY_FILE, body, replace=False)
                return cls(private, pem)
            if set(data) != {"private_key_pem", "public_key_pem"}:
                raise ValueError("Invalid daemon signing identity")
            return cls(*matching_keypair(data))
