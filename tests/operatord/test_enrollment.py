"""Operator credentials must stay local even for administrator registration."""

import hashlib
import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor

import pytest

from rosclaw.contracts.operator.decision import generate_ed25519_keypair
from rosclaw.daemon.client import DaemonClient
from rosclaw.daemon.identity import DaemonIdentity
from rosclaw.daemon.operator_registry import OperatorRegistry, RegistryError
from rosclaw.operatord.cli import dispatch_operatord_argv
from rosclaw.operatord.enrollment import (
    IDENTITY_FILE,
    PUBKEY_FILE,
    EnrollmentError,
    enroll,
    load_identity,
)


def run(tmp_path, *args):
    return dispatch_operatord_argv(["operatord", *args, "--home", str(tmp_path)])


def test_admin_registers_only_exported_public_record(tmp_path, monkeypatch, capsys):
    operator, admin = tmp_path / "operator", tmp_path / "admin"
    assert run(operator, "enroll") == 0
    record = capsys.readouterr().out
    exported = json.loads(record)
    assert set(exported) == {
        "schema_version",
        "enrollment_id",
        "operator_uid",
        "public_key_pem",
        "fingerprint",
        "record_sha256",
    }
    assert exported["operator_uid"] == os.geteuid()
    assert "PRIVATE" not in record
    assert run(operator, "export-public") == 0
    assert json.loads(capsys.readouterr().out) == exported
    original = exported.copy()
    digest = original.pop("record_sha256")
    assert (
        digest
        == hashlib.sha256(
            json.dumps(original, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    )
    public = tmp_path / "enrollment.json"
    public.write_text(record)
    calls = []

    def register(self, enrollment_id, **kwargs):
        calls.append((self.expected_daemon_uid, enrollment_id, kwargs))
        return {
            "registered": True,
            "status": "active",
            "operator_uid": os.geteuid(),
            "enrollment_id": enrollment_id,
            "fingerprint": exported["fingerprint"],
        }

    monkeypatch.setattr(DaemonClient, "register_operator_enrollment", register)
    args = [
        "register-daemon",
        "--public-record",
        str(public),
        "--operator-uid",
        str(os.geteuid()),
        "--record-sha256",
        digest,
    ]
    assert run(admin, *args) == 0
    assert not admin.exists()
    assert calls == [
        (
            os.geteuid(),
            exported["enrollment_id"],
            {"public_key_pem": exported["public_key_pem"], "operator_uid": os.geteuid()},
        )
    ]
    for bad in [
        args[:-1] + ["a" * 64],
        args[:4] + [str(os.geteuid() + 1)] + args[5:],
        args + ["--operator-uid", "1"],
        ["register-daemon"],
    ]:
        assert run(admin, *bad) == 2
    for bad_doc in [
        record.replace("{", '{"operator_uid":9,'),
        record.replace('"oen_', '"oen_X'),
        json.dumps({**exported, "another": "x"}),
        json.dumps({**exported, "operator_uid": False}),
        "{}",
        "[9]",
    ]:
        public.write_text(bad_doc)
        assert run(admin, *args) == 2
    assert len(calls) == 1


@pytest.mark.parametrize(
    "args", [["--yes"], ["--home"], ["--home", "__test_dup_home"], ["extra"], ["--random"]]
)
def test_enrollment_rejects_silent_options(tmp_path, args):
    assert (
        run(tmp_path, "enroll", *(str(tmp_path) if a == "__test_dup_home" else a for a in args))
        == 2
    )
    assert not (tmp_path / "operatord").exists()


@pytest.mark.parametrize(
    "kind",
    ["mode", "link", "symlink", "uid", "priv_pub_mismatch", "corrupt", "duplicate", "unknown"],
)
def test_invalid_identity_cannot_sign_or_be_silently_regenerated(tmp_path, kind):
    home = tmp_path / "operator"
    enroll(home)
    k = home / IDENTITY_FILE
    if kind == "mode":
        k.chmod(0o640)
    elif kind == "link":
        os.link(k, home / "link")
    elif kind == "symlink":
        k.rename(home / "target")
        k.symlink_to(home / "target")
    elif kind == "duplicate":
        k.write_text(k.read_text().replace("{", '{"uid":1,'))
    elif kind == "corrupt":
        k.write_text("[1]")
    else:
        key, value = {
            "uid": ("uid", os.geteuid() + 1),
            "priv_pub_mismatch": ("public_key_pem", generate_ed25519_keypair()[1]),
            "unknown": ("other", True),
        }[kind]
        k.write_text(json.dumps({**json.loads(k.read_text()), key: value}))
    contents = k.read_bytes()
    with pytest.raises(EnrollmentError):
        load_identity(home)
    with pytest.raises(EnrollmentError):
        enroll(home)
    assert k.read_bytes() == contents


@pytest.mark.parametrize("kind", ["public", "home", "permissions"])
def test_enrollment_cannot_truncate_public_target_or_change_unrelated_directory(tmp_path, kind):
    home = tmp_path / "op"
    target = tmp_path / "target"
    target.mkdir(mode=0o755)
    payload = target / "file"
    payload.write_text("do not overwrite")
    if kind == "home":
        home.symlink_to(target)
    else:
        home.mkdir(mode=0o700)
        if kind == "public":
            (home / PUBKEY_FILE).symlink_to(payload)
        else:
            home.chmod(0o755)
    before = stat.S_IMODE(home.stat().st_mode)
    with pytest.raises(EnrollmentError):
        enroll(home)
    assert stat.S_IMODE(home.stat().st_mode) == before
    assert payload.read_text() == "do not overwrite"
    assert not (home / IDENTITY_FILE).exists()


def test_racing_enrollment_only_publishes_a_single_matching_identity(tmp_path):
    def attempt(_):
        try:
            return enroll(tmp_path).enrollment_id
        except EnrollmentError:
            return None

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(filter(None, pool.map(attempt, range(32))))
    identity = load_identity(tmp_path)
    assert results == [identity.enrollment_id]
    assert identity.public_key_pem == (tmp_path / PUBKEY_FILE).read_text()
    assert stat.S_IMODE((tmp_path / IDENTITY_FILE).stat().st_mode) == 0o600


@pytest.mark.parametrize("kind", ["mode", "symlink", "mismatch", "duplicate"])
def test_daemon_identity_is_immutable_and_owner_private(tmp_path, kind):
    original = DaemonIdentity.load_or_create(tmp_path)
    path = tmp_path / "daemon-identity.json"
    assert DaemonIdentity.load_or_create(tmp_path).key_id == original.key_id
    if kind == "mode":
        path.chmod(0o644)
    elif kind == "symlink":
        path.rename(tmp_path / "other")
        path.symlink_to(tmp_path / "other")
    elif kind == "duplicate":
        path.write_text(path.read_text().replace("{", '{"public_key_pem":"x",'))
    else:
        path.write_text(
            json.dumps(
                {**json.loads(path.read_text()), "public_key_pem": generate_ed25519_keypair()[1]}
            )
        )
    contents = path.read_bytes()
    with pytest.raises((ValueError, OSError)):
        DaemonIdentity.load_or_create(tmp_path)
    assert path.read_bytes() == contents


def test_registry_rejects_rebinding_existing_enrollment(tmp_path):
    path = tmp_path / "registry"
    registry = OperatorRegistry(path)
    pem = generate_ed25519_keypair()[1]
    record = registry.register("test", public_key_pem=pem, operator_uid=101)
    assert registry.register("test", public_key_pem=pem, operator_uid=101) == record
    for changes in [{"operator_uid": 102}, {"purpose": "other"}, {"public_key_pem": pem + "extra"}]:
        with pytest.raises(RegistryError):
            registry.register("test", **{"public_key_pem": pem, "operator_uid": 101, **changes})
    assert OperatorRegistry(path).active("test") == record


@pytest.mark.parametrize(
    "kind", ["duplicate", "uid", "status", "purpose", "symlink", "unknown", "missing"]
)
def test_registry_rejects_malformed_snapshot(tmp_path, kind):
    path = tmp_path / "registry"
    registry = OperatorRegistry(path)
    registry.register("x", public_key_pem=generate_ed25519_keypair()[1], operator_uid=1)
    payload = json.loads(path.read_text())
    if kind == "duplicate":
        payload["enrollments"] *= 2
    elif kind == "missing":
        del payload["burned_nonces"]
    elif kind == "symlink":
        path.rename(tmp_path / "other")
        path.symlink_to(tmp_path / "other")
    elif kind == "unknown":
        payload["other"] = True
    else:
        payload["enrollments"][0].update(
            {
                "status": {"status": "ACTIVE"},
                "uid": {"operator_uid": True},
                "purpose": {"purpose": "unapproved"},
            }[kind]
        )
    path.write_text(json.dumps(payload))
    with pytest.raises(RegistryError):
        OperatorRegistry(path)


def test_registry_registration_never_visible_on_failed_persistence(tmp_path, monkeypatch):
    registry = OperatorRegistry(tmp_path / "registry")

    def fail(*args, **kwargs):
        raise OSError("storage fault")

    monkeypatch.setattr(registry, "_save", fail)
    with pytest.raises(RegistryError, match="persist"):
        registry.register("new", public_key_pem=generate_ed25519_keypair()[1], operator_uid=4)
    assert registry.active("new") is None
    assert not registry.active_operator_uids()


@pytest.mark.parametrize("variant", ["revocation", "publication", "restore", "uid", "new_key"])
def test_uncommitted_or_rewound_operator_cannot_approve_after_restart(
    tmp_path, monkeypatch, variant
):
    from rosclaw.daemon.ledger import DaemonLedger
    from rosclaw.daemon.protocol import PeerCredentials
    from rosclaw.daemon.service import ControlPlaneError, DaemonControlPlane
    from tests.daemon.test_operator_proposals import _runtime

    snapshot = tmp_path / "operator-enrollments.json"
    peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
    with DaemonLedger(tmp_path / "ledger") as ledger:
        service = DaemonControlPlane(runtime=_runtime(), ledger=ledger)

        def fail(*args, **kwargs):
            raise OSError("storage fault")

        params = {
            "public_key_pem": generate_ed25519_keypair()[1],
            "operator_uid": 4721,
            "peer": peer,
        }
        if variant == "publication":
            with monkeypatch.context() as mp:
                mp.setattr(ledger, "append", fail)
                with pytest.raises(ControlPlaneError):
                    service.register_operator_enrollment("test", **params)
            assert service._operator_registry.active("test") is None
        else:
            service.register_operator_enrollment("test", **params)
            current = snapshot.read_bytes()
            if variant == "revocation":
                with monkeypatch.context() as mp:
                    mp.setattr(service._operator_registry, "_save", fail)
                    with pytest.raises(ControlPlaneError):
                        service.revoke_operator_enrollment("test", peer=peer)
                assert service._operator_registry.active("test") is None
            elif variant == "restore":
                service.revoke_operator_enrollment("test", peer=peer)
                snapshot.write_bytes(current)
            else:
                data = json.loads(current)
                data["enrollments"][0].update(
                    {"operator_uid": 9482}
                    if variant == "uid"
                    else {"public_key_pem": generate_ed25519_keypair()[1]}
                )
                snapshot.write_text(json.dumps(data))
        reopened = DaemonControlPlane(runtime=_runtime(), ledger=ledger)
        assert not reopened._operator_registry.active_operator_uids()
        with pytest.raises(ControlPlaneError):
            reopened._require_operator_reader(PeerCredentials(pid=8, uid=4721, gid=3), "read")
