"""Deployment boundary between the PowerContext host and the installed Core."""

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest


def _contract_digest():
    import rosclaw_receipts

    root = Path(rosclaw_receipts.__file__).parent
    return hashlib.sha256(
        b"".join(
            hashlib.sha256((root / name).read_bytes()).digest()
            for name in ("__init__.py", "physical.py", "states.py")
        )
    ).hexdigest()


def test_export_uses_only_the_standalone_contract_and_never_overwrites(tmp_path, capsys):
    from rosclaw.entrypoint import _dispatch

    target = tmp_path / "plugins"
    args = ["memory", "powercontext-plugins", "--export", str(target)]
    assert _dispatch(args) == 0
    assert capsys.readouterr().out.strip() == str(target)
    for role in ("source", "memory"):
        root = target / f"rosclaw-physical-{role}"
        assert (root / "plugin.py").is_file()
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                """
import sys
sys.path.insert(0, sys.argv[1])
from rosclaw_receipts.physical import ReceiptLocator, read_confirmed_receipts
assert 'rosclaw' not in sys.modules and 'mcp' not in sys.modules
assert 'pymysql' not in sys.modules
""",
                str(root),
            ],
            check=True,
        )
    (root / "plugin.py").write_text("existing deployment")
    assert _dispatch(args) == 2
    assert (root / "plugin.py").read_text() == "existing deployment"


@pytest.mark.parametrize(
    "fault",
    ["valid", "interactive", "stale", "scope", "digest", "count", "timeout", "bad", "absent"],
)
def test_core_reader_binds_every_result_and_excludes_host_secrets(monkeypatch, fault):
    from rosclaw_receipts.physical import (
        ReceiptLocator,
        ReceiptStoreUnavailableError,
        read_confirmed_receipts,
    )

    items = [
        ReceiptLocator(
            body_id="body", action_id=name, evidence_domain="SHADOW", digest_sha256="a" * 64
        )
        for name in ("one", "two")
    ]
    monkeypatch.setenv(
        "ROSCLAW_RECEIPT_PYTHON", "relative" if fault == "absent" else "/core/bin/python"
    )
    monkeypatch.setenv("ROSCLAW_PC_READ_TOKEN", "private")
    calls = []

    def reader(cmd, **options):
        calls.append(cmd)
        assert cmd == ["/core/bin/python", "-I", "-B", "-m", "rosclaw.memory.physical_receipt"]
        assert options["env"] == {
            "ROSCLAW_MEMORY_SCOPE": "lab",
            "ROSCLAW_MEMORY_SEEKDB_URL": "private-url",
        }
        assert options["timeout"] <= (3 if fault == "interactive" else 50)
        envelope = json.loads(options["input"])
        assert envelope == {
            "contract": _contract_digest(),
            "request": [item.model_dump(mode="json") for item in items],
        }
        if fault == "timeout":
            raise subprocess.TimeoutExpired(cmd, 1)
        data = [
            dict(
                item,
                scope_id="lab",
                evidence_id="b" * 64,
                revision="1",
                capability_id="motion",
                recorded_at="2026-01-01T00:00:00Z",
                final_state="FAILED",
                acknowledgement_stage="REQUEST_ACCEPTED",
            )
            for item in envelope["request"]
        ]
        if fault == "scope":
            data[-1]["scope_id"] = "another"
        if fault == "digest":
            data[-1]["digest_sha256"] = "c" * 64
        if fault == "stale":
            data.reverse()
        if fault == "count":
            data.pop()
        return subprocess.CompletedProcess(
            cmd, 0, b"private-url" if fault == "bad" else json.dumps(data).encode()
        )

    monkeypatch.setattr(subprocess, "run", reader)
    if fault in {"valid", "interactive"}:
        confirmed = read_confirmed_receipts(
            "lab", "private-url", items, **({"interactive": True} if fault == "interactive" else {})
        )
        assert [item.action_id for item in confirmed] == ["one", "two"]
    else:
        with pytest.raises(ReceiptStoreUnavailableError) as exc:
            read_confirmed_receipts("lab", "private-url", items)
        assert "private" not in str(exc.value)
    assert len(calls) == (0 if fault == "absent" else 1)


@pytest.mark.parametrize(
    "fault", ["missing", "body", "domain", "capability", "stage", "oversize", "expired"]
)
def test_latest_receipt_cannot_cross_the_requested_collection(monkeypatch, fault):
    from rosclaw_receipts.physical import (
        HistorySelector,
        ReceiptStoreUnavailableError,
        read_latest_receipt,
    )

    selector = HistorySelector(body_id="sled", evidence_domain="SHADOW", capability_id="lab.slide")
    monkeypatch.setenv("ROSCLAW_RECEIPT_PYTHON", "/core/bin/python")

    def reader(cmd, **options):
        envelope = json.loads(options["input"])
        assert envelope == {
            "contract": _contract_digest(),
            "request": selector.model_dump(mode="json"),
        }
        assert options["timeout"] <= 3
        result = dict(
            selector.model_dump(mode="json"),
            action_id="slide-2",
            digest_sha256="a" * 64,
            scope_id="lab",
            evidence_id="b" * 64,
            revision="1",
            recorded_at="2026-01-01T00:00:00Z",
            final_state="COMPLETED",
            acknowledgement_stage="TASK_VERIFIED",
        )
        result.update(
            {
                "body": {"body_id": "other"},
                "domain": {"evidence_domain": "HARDWARE"},
                "capability": {"capability_id": "lab.push"},
                "stage": {"final_state": "PROPOSED"},
            }.get(fault, {})
        )
        if fault == "expired":
            raise subprocess.CalledProcessError(2, cmd)
        body = json.dumps([None if fault == "missing" else result]).encode()
        return subprocess.CompletedProcess(
            cmd, 0, body + (b" " * 2048 if fault == "oversize" else b"")
        )

    monkeypatch.setattr(subprocess, "run", reader)
    if fault == "missing":
        assert read_latest_receipt("lab", "private-url", selector) is None
    else:
        with pytest.raises(ReceiptStoreUnavailableError):
            read_latest_receipt("lab", "private-url", selector)


def test_reader_contract_probe_never_opens_a_store_or_reads_input(monkeypatch, capsys):
    import rosclaw_receipts
    from rosclaw.memory import physical_receipt
    from rosclaw_receipts.physical import contract_digest

    monkeypatch.setattr(
        physical_receipt, "SeekDBSQLStore", lambda *_a, **_kw: pytest.fail("database opened")
    )
    monkeypatch.delenv("ROSCLAW_MEMORY_SCOPE", raising=False)
    monkeypatch.delenv("ROSCLAW_MEMORY_SEEKDB_URL", raising=False)
    assert physical_receipt.main(["--contract-digest"]) == 0
    digest = contract_digest(Path(rosclaw_receipts.__file__).parent)
    assert capsys.readouterr().out == digest + "\n"
    assert physical_receipt.main(["--contract-digest", "anything"]) == 2
    assert physical_receipt.main(["--other"]) == 2
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("kind", ["batch", "latest"])
@pytest.mark.parametrize("fault", ["legacy", "missing", "stale", "override", "match"])
def test_every_read_checks_deployed_contract_before_storage(monkeypatch, kind, fault):
    from types import SimpleNamespace

    from rosclaw.memory import physical_receipt as reader

    selector = {"body_id": "sled", "evidence_domain": "SHADOW", "capability_id": "lab.slide"}
    batch = [
        {
            "body_id": "sled",
            "action_id": "one",
            "evidence_domain": "SHADOW",
            "digest_sha256": "1" * 64,
        }
    ]
    request = batch if kind == "batch" else selector
    content = {
        "legacy": request,
        "missing": {"request": request},
        "stale": {"request": request, "contract": "f" * 64},
        "override": {"request": request, "contract": _contract_digest(), "scope": "other"},
        "match": {"request": request, "contract": _contract_digest()},
    }[fault]
    calls = []
    output = io.BytesIO()

    def open_store(url, **kwargs):
        calls.append(url)
        return SimpleNamespace(disconnect=lambda: calls.append("closed"))

    monkeypatch.setattr(reader, "SeekDBSQLStore", open_store)
    monkeypatch.setattr(reader, "_read_batch", lambda store, scope, items: [None])
    monkeypatch.setattr(reader, "_latest_receipt", lambda store, scope, selected: None)
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "lab")
    monkeypatch.setenv("ROSCLAW_MEMORY_SEEKDB_URL", "private-url")
    monkeypatch.setattr(
        sys, "stdin", SimpleNamespace(buffer=io.BytesIO(json.dumps(content).encode()))
    )
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(buffer=output))
    status = reader.main([])
    if fault == "match":
        assert status == 0
        assert calls == ["private-url", "closed"]
        assert json.loads(output.getvalue()) == [None]
    else:
        assert calls == []
        assert status == 2
        assert output.getvalue() == b""
