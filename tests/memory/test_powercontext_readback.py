"""PowerContext links require a prior trusted SQL fact and exact source lineage."""

from __future__ import annotations

import hashlib
import json
import threading
from time import monotonic

import pytest

from rosclaw.contracts.physical_memory import PhysicalMemoryQuery
from rosclaw.daemon.receipt_feed import receipt_fact
from rosclaw.kernel.contracts import RECEIPT_SCHEMA_VERSION
from rosclaw.memory.runtime_retrieval.facade import build_retrieval_facade
from rosclaw_receipts.physical import FAMILY, SOURCE_TYPE, ReceiptLocator


class Store:
    def __init__(self):
        self.reads = []
        self.receipt = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "action_id": "slide-2",
            "body_id": "sled",
            "capability_id": "lab.slide",
            "mode": "SHADOW",
            "evidence_domain": "SHADOW",
            "evidence_level": "SYNTHETIC",
            "acknowledgement_stage": "TASK_VERIFIED",
            "final_state": "COMPLETED",
        }
        self.row = receipt_fact("lab", "a" * 64, 41, "2026-12-01T12:00:00+00:00", self.receipt)

    def read_receipt_facts(self, filters):
        self.reads.append(filters)
        return [self.row]


def query(**options):
    return PhysicalMemoryQuery.model_validate(
        {
            "body_id": "sled",
            "action_id": "slide-2",
            "allowed_domains": ["SHADOW"],
            "include_powercontext": True,
            **options,
        }
    )


def retrieve(store, lookup=None, **options):
    return build_retrieval_facade().retrieve_physical(
        query(**options), store=store, trusted_scope_id="lab", artifact_lookup=lookup
    )


def artifact(store):
    row = store.row
    locator = ReceiptLocator(
        body_id="sled",
        action_id="slide-2",
        evidence_domain="SHADOW",
        digest_sha256=row["content_hash"],
    )
    return {
        "family": FAMILY,
        "artifact_id": hashlib.sha256(f"physical-memory\0{row['id']}\0".encode()).hexdigest(),
        "revision": 2,
        "content": {
            **locator.model_dump(mode="json"),
            "schema_version": "rosclaw.physical-receipt-memory.v1",
            "scope_id": "lab",
            "evidence_id": row["id"],
            "revision": "41",
            "capability_id": "lab.slide",
            "recorded_at": "2026-12-01T12:00:00Z",
            "final_state": "COMPLETED",
            "acknowledgement_stage": "TASK_VERIFIED",
            "historical": True,
            "usable_for_real_execution": False,
        },
        "lineage": {
            "sources": [{"source_type": SOURCE_TYPE, "source_id": locator.source_id}],
            "artifacts": [],
        },
        "text": "untrusted passage",
    }


def test_powercontext_readback_uses_validated_fact_and_only_adds_a_link():
    store = Store()
    item = artifact(store)

    def read(receipt, deadline):
        assert len(store.reads) == 1
        assert receipt.digest_sha256 == store.row["content_hash"]
        assert receipt.scope_id == "lab"
        assert 0 < deadline - monotonic() <= 1.5
        return {"results": [item]}

    report = retrieve(store, read)
    assert report["status"] == "FOUND"
    assert report["authorization_granted"] is False
    (hit,) = report["hits"]
    assert hit["experts"] == ["task-episodic", "powercontext"]
    assert hit["usable_for_real_execution"] is False
    assert hit["powercontext"] == {
        "family": "physical-memory",
        "artifact_id": item["artifact_id"],
        "revision": 2,
        "source_id": item["lineage"]["sources"][0]["source_id"],
    }
    assert hit["evidence"]["revision"] == "41"
    assert "untrusted passage" not in str(report)
    assert report["selected_experts"] == hit["experts"]


def episode_store(monkeypatch):
    store = Store()
    other = receipt_fact("lab", "a" * 64, 40, "2026-12-01T11:00:00Z",
                         {**store.receipt, "action_id": "slide-1"})
    monkeypatch.setattr(store, "search_receipt_facts", lambda *a, **kw: [store.row, other], raising=False)
    return store


def search(store, lookup, **options):
    return retrieve(store, lookup, action_id=None,
                    episode_search={"capability_id": "lab.slide", "final_state": "COMPLETED"}, **options)


def test_episode_links_only_first_returned_match_after_exact_readback(monkeypatch):
    store = episode_store(monkeypatch)
    visited = []

    def read(receipt, deadline):
        visited.append(receipt.action_id)
        return {"results": [artifact(store)]}

    report = search(store, read)
    first, other = report["hits"]
    assert visited == ["slide-2"]
    assert store.reads == [{"body_id": "sled", "scope_id": "lab", "action_id": "slide-2",
                            "evidence_domain": "SHADOW"}]
    assert first["receipt_kind"] == "EPISODE_SUMMARY"
    assert first["powercontext"]["revision"] == 2
    assert "powercontext" not in other
    assert not report["authorization_granted"]
    assert "untrusted passage" not in str(report)


@pytest.mark.parametrize("fault", ["changed", "duplicate", "missing", "scope"])
def test_episode_link_requires_the_same_unique_fact_after_search(monkeypatch, fault):
    store = episode_store(monkeypatch)
    changed = receipt_fact("lab", "b" * 64, 41, store.row["recorded_at"], store.receipt)
    rows = {"changed": [changed], "duplicate": [store.row] * 2, "missing": [],
            "scope": [{**store.row, "scope_id": "different"}]}[fault]
    monkeypatch.setattr(store, "read_receipt_facts", lambda filters: rows)
    visited = threading.Event()
    report = search(store, lambda *_: visited.set())
    assert not visited.is_set()
    assert report["omissions"]["powercontext"] == "VERIFIED_FACT_REQUIRED"
    assert report["status"] == "PARTIAL"
    assert report["hits"][0]["evidence"]["evidence_id"] == store.row["id"]
    assert "powercontext" not in report["hits"][0]


def test_episode_lookup_never_spends_unavailable_read_budget(monkeypatch):
    store = episode_store(monkeypatch)
    touched = threading.Event()
    for opts in ({"max_experts": 1}, {"include_powercontext": False}):
        report = search(store, lambda *_: touched.set(), **opts)
        assert len(report["hits"]) == 2
    assert not touched.is_set() and not store.reads


def test_episode_exact_read_and_artifact_share_one_deadline(monkeypatch):
    store = episode_store(monkeypatch)
    entered, release, called = threading.Event(), threading.Event(), threading.Event()

    def slow(filters):
        entered.set()
        release.wait(2)
        return [store.row]

    monkeypatch.setattr(store, "read_receipt_facts", slow)
    try:
        result = search(store, lambda *_: called.set(), timeout_ms=150)
        assert entered.is_set()
        assert result["omissions"]["powercontext"] == "TIMEOUT"
        assert result["hits"][0]["value"]["action_id"] == "slide-2"
    finally:
        release.set()
    assert not called.wait(.1)


def test_episode_without_a_matching_capability_cannot_reach_artifact(monkeypatch):
    store = episode_store(monkeypatch)
    visited = threading.Event()
    result = retrieve(store, lambda *_: visited.set(), action_id=None,
                      episode_search={"capability_id": "other"})
    assert result["status"] == "ABSTAIN"
    assert not visited.is_set() and not store.reads


@pytest.mark.parametrize(
    ("field", "wrong"),
    [
        ("body_id", "other"),
        ("scope_id", "other"),
        ("action_id", "slide-1"),
        ("digest_sha256", "1" * 64),
        ("evidence_id", "a" * 63 + "0"),
        ("evidence_domain", "REAL"),
        ("revision", "42"),
        ("capability_id", "lab.point"),
        ("final_state", "FAILED"),
        ("acknowledgement_stage", "REQUEST_ACCEPTED"),
        ("recorded_at", "2026-12-01T12:00:01Z"),
        ("historical", 1),
        ("usable_for_real_execution", 0),
        ("free_text", "untrusted passage"),
        ("@lineage", {"sources": [{"source_type": SOURCE_TYPE, "source_id": "a" * 64}]}),
        ("@family", "different"),
        ("@artifact_id", "e" * 64),
        ("@lifecycle_state", "retired"),
        ("@lifecycle_state", "deprecated"),
        ("@lifecycle_state", "pending"),
        ("@replacement_artifact_id", "new"),
        ("@merged_into_id", "other"),
        ("@revision", True),
        ("@revision", 0),
    ],
)
def test_lookup_cannot_change_or_substitute_a_historical_fact(field, wrong):
    store = Store()
    item = artifact(store)
    target = item if field.startswith("@") else item["content"]
    target[field.lstrip("@")] = wrong
    report = retrieve(store, lambda *_: {"results": [item]})
    assert report["status"] == "PARTIAL"
    assert report["omissions"]["powercontext"] == "ARTIFACT_MISMATCH"
    (hit,) = report["hits"]
    assert "powercontext" not in hit
    assert hit["value"]["action_id"] == "slide-2"
    assert hit["experts"] == ["task-episodic"]
    assert "untrusted passage" not in str(report)


@pytest.mark.parametrize(
    ("count", "expected"), [(0, "ARTIFACT_NOT_FOUND"), (2, "ARTIFACT_AMBIGUOUS")]
)
def test_duplicate_or_absent_results_are_explicit(count, expected):
    store = Store()
    report = retrieve(store, lambda *_: {"results": [artifact(store)] * count})
    assert report["omissions"]["powercontext"] == expected
    assert report["hits"][0]["evidence"]["evidence_id"] == store.row["id"]


def test_unverified_fact_never_queries_powercontext():
    store = Store()
    store.row["scope_id"] = "other"
    invoked = threading.Event()
    report = retrieve(store, lambda *_: invoked.set())
    assert report["status"] == "ABSTAIN"
    assert not invoked.is_set()
    assert report["omissions"]["powercontext"] == "VERIFIED_FACT_REQUIRED"


def test_opt_in_budget_and_degraded_mode_never_discard_the_sql_hit():
    store = Store()
    invoked = threading.Event()
    for options, reason in [
        ({"max_experts": 1}, "EXPERT_BUDGET"),
        ({"include_powercontext": False}, None),
    ]:
        report = retrieve(store, lambda *_: invoked.set(), **options)
        assert not invoked.is_set() and report["hits"]
        assert report["omissions"].get("powercontext") == reason
    missing = retrieve(store)
    assert missing["omissions"]["powercontext"] == "POWERCONTEXT_NOT_CONFIGURED"
    assert missing["hits"]
    full = retrieve(store, lambda *_: {"results": [artifact(store)]})
    cap = len(json.dumps(full, ensure_ascii=False).encode()) - 10
    small = retrieve(store, lambda *_: {"results": [artifact(store)]}, max_bytes=cap)
    assert small["hits"] and "powercontext" not in small["hits"][0]
    assert small["omissions"]["powercontext"] == "CONTEXT_BUDGET_INSUFFICIENT"
    assert len(json.dumps(small, ensure_ascii=False).encode()) <= cap


def test_slow_or_failed_lookup_returns_only_the_original_sql_hit():
    store = Store()
    release = threading.Event()

    def fail(*_):
        raise RuntimeError("private-path")

    try:
        start = monotonic()
        report = retrieve(store, lambda *_: release.wait(5), timeout_ms=100)
        assert monotonic() - start < 1
        assert report["hits"] and report["omissions"]["powercontext"] == "TIMEOUT"
    finally:
        release.set()
    failure = retrieve(store, fail)
    assert failure["hits"] and failure["omissions"]["powercontext"] == "SOURCE_UNAVAILABLE"
    assert "private-path" not in str(failure)


@pytest.mark.parametrize(
    "params",
    [
        {"action_id": None, "episode_search": None, "recent_recordings": True,
         "allowed_domains": ["UNKNOWN"]},
        {"include_powercontext": 1},
        {"pc_scope": "other"},
        {"pc_socket": "/private"},
        {"pc_token": "forbidden"},
    ],
)
def test_powercontext_query_cannot_select_credentials_or_omit_identity(params):
    with pytest.raises(ValueError):
        query(**params)


def test_exact_budget_keeps_an_existing_hit_when_artifact_metadata_will_not_fit():
    store = Store()
    report = retrieve(store, include_powercontext=False)
    cap = len(json.dumps(report, ensure_ascii=False).encode())
    assert cap >= 1024
    invoked = threading.Event()
    result = retrieve(store, lambda *_: invoked.set(), max_bytes=cap)
    assert not invoked.is_set()
    assert result["hits"] == report["hits"]
    assert result["status"] == "PARTIAL"
    assert result["omissions"]["powercontext"] == "CONTEXT_BUDGET_INSUFFICIENT"
    assert len(json.dumps(result, ensure_ascii=False).encode()) <= cap


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "permission",
        "redirect",
        "large",
        "encoding",
        "slow",
        "duplicate",
        "pairs",
        "nan",
        "item_scope",
        "other_scope",
        "swapped",
        "gov_changed",
        "missing_scope",
        "missing",
        "nested",
        "foreign",
        "derived",
        "missing_sources",
        "gov_retired",
        "gov_deprecated",
        "gov_incomplete",
        "gov_merged",
        "gov_boolean",
        "gov_unknown",
        "gov_denied",
        "gov_missing",
        "gov_scope",
        "gov_invalid",
        "gov_duplicate",
        "gov_wrong_id",
        "gov_slow",
        "gov_unavailable",
        "source_missing",
        "source_denied",
        "source_scope",
        "source_name",
        "source_type",
        "source_position",
        "source_version",
        "source_generated",
        "source_locator",
        "source_projection",
        "source_omitted",
        "source_duplicate",
        "source_slow",
    ],
)
@pytest.mark.parametrize("required", [False, True])
def test_cli_reads_only_operator_bound_viewer_socket_and_respects_limits(
    pc_socket_path, monkeypatch, capsys, fault, required
):
    import socketserver
    from http.server import BaseHTTPRequestHandler
    from time import sleep

    pytest.importorskip("httpx2")
    from rosclaw.entrypoint import _dispatch
    from rosclaw.memory.seekdb_client import SeekDBSQLStore

    store = Store()
    requests = []
    governance = []
    sources = []
    locator = ReceiptLocator.model_validate(
        {k: artifact(store)["content"][k] for k in ReceiptLocator.model_fields}
    )

    class Handler(BaseHTTPRequestHandler):
        def read_source(self):
            sources.append((self.path, self.headers["Authorization"]))
            data = locator.model_dump(mode="json")
            identity = {
                "name": locator.source_id,
                "materialization": "captured",
                "definition_version": "1",
            }
            body = {
                **identity,
                "source_type": SOURCE_TYPE,
                "payload": {**identity, "locator": dict(data)},
                "projections": [{"key": {"name": SOURCE_TYPE, "version": "1"}, "value": data}],
            }
            record = {
                "scope_id": "pc-lab",
                "source_id": locator.source_id,
                "source_type": SOURCE_TYPE,
                "content": body,
                "position": 1,
                "metadata": {"note": "private annotations"},
            }
            if fault == "source_scope":
                record["scope_id"] = "pc-other"
            elif fault == "source_name":
                body["name"] = "wrong"
            elif fault == "source_type":
                record["source_type"] = "foreign"
            elif fault == "source_position":
                record["position"] = True
            elif fault == "source_version":
                body["payload"]["definition_version"] = "2"
            elif fault == "source_generated":
                body["materialization"] = "generated"
            elif fault == "source_locator":
                body["payload"]["locator"]["action_id"] = "another"
            elif fault == "source_projection":
                data["digest_sha256"] = "0" * 64
            elif fault == "source_omitted":
                del body["projections"]
            payload = json.dumps(record).encode()
            if fault == "source_duplicate":
                payload = b'{"position":1,' + payload[1:]
            if fault == "source_slow":
                sleep(0.32)
            try:
                self.send_response({"source_missing": 404, "source_denied": 403}.get(fault, 200))
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if "/sources/" in self.path:
                return self.read_source()
            if not self.path.endswith("/governance"):
                return self.read_artifact()
            governance.append((self.path, self.headers["Authorization"]))
            item = artifact(store)
            ref = {k: item[k] for k in ("family", "artifact_id", "revision")}
            state = {
                "artifact": ref,
                "lifecycle_state": "active",
                "state_version": 0,
                "merged_into_id": None,
            }
            # The first response was valid when the viewer read the revision.
            if fault == "gov_changed":
                ref["revision"] += 1
            elif fault == "gov_wrong_id":
                ref["artifact_id"] = "f" * 64
            elif fault == "gov_boolean":
                state["state_version"] = False
            elif fault in {"gov_retired", "gov_deprecated", "gov_unknown"}:
                state["lifecycle_state"] = fault[4:]
            elif fault == "gov_merged":
                state["merged_into_id"] = "other"
            elif fault == "gov_incomplete":
                del state["lifecycle_state"]
            elif fault == "gov_scope":
                state["scope_id"] = "other"
            payload = json.dumps(state).encode()
            if fault == "gov_duplicate":
                payload = b'{"lifecycle_state":"retired",' + payload[1:]
            if fault == "gov_invalid":
                payload = b"[]"
            if fault == "gov_slow":
                sleep(0.32)
            try:
                code = {"gov_denied": 403, "gov_missing": 404, "gov_unavailable": 503}
                self.send_response(code.get(fault, 200))
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def read_artifact(self):
            requests.append((self.path, self.headers["Authorization"]))
            item = artifact(store)
            item.update(item.pop("lineage"), scope_id="pc-lab")
            if fault == "swapped":
                item["artifact_id"] = "other"
            elif fault == "item_scope":
                item["scope_id"] = "another"
            elif fault == "other_scope":
                item["content"]["scope_id"] = "another"
            elif fault == "missing_scope":
                del item["scope_id"]
            elif fault == "foreign":
                item["sources"][0]["source_id"] = "another"
            elif fault == "missing_sources":
                del item["sources"]
            elif fault == "nested":
                item["lineage"] = {"sources": [], "artifacts": []}
            elif fault == "derived":
                item["artifacts"] = [{"artifact_id": "parent"}]
            payload = json.dumps(item).encode()
            self.send_response({"permission": 403, "redirect": 307, "missing": 404}.get(fault, 200))
            if fault in ("gov_slow", "source_slow"):
                sleep(0.32)
            if fault == "duplicate":
                payload = b'{"revision":1,' + payload[1:]
            if fault == "pairs":
                payload = json.dumps(list(item.items())).encode()
            if fault == "nan":
                payload = b'{"cost":NaN,' + payload[1:]
            if fault == "large":
                payload += b" " * 65536
            if fault == "redirect":
                self.send_header("Location", "/another-scope")
            if fault == "encoding":
                self.send_header("Content-Encoding", "br")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                if fault == "slow":
                    for i in range(0, len(payload), 10):
                        self.wfile.write(payload[i : i + 10])
                        sleep(0.045)
                else:
                    self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    endpoint = str(pc_socket_path)
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "lab")
    monkeypatch.setenv("ROSCLAW_MEMORY_SEEKDB_URL", "seekdb://reader@localhost/lab")
    monkeypatch.setenv("ROSCLAW_PC_SOCKET", endpoint)
    monkeypatch.setenv("ROSCLAW_PC_SCOPE", "pc-lab")
    monkeypatch.setenv("ROSCLAW_PC_READ_TOKEN", "local-viewer")
    monkeypatch.setenv("ROSCLAW_POWERCONTEXT_TOKEN", "private-writer")
    monkeypatch.setattr(
        SeekDBSQLStore, "read_receipt_facts", lambda _, filters: store.read_receipt_facts(filters)
    )
    argv = [
        "memory",
        "physical",
        "--body",
        "sled",
        "--domain",
        "SHADOW",
        "--action-id",
        "slide-2",
        "--require-powercontext" if required else "--include-powercontext",
    ]
    monkeypatch.setattr("sys.argv", ["rosclaw", *argv])
    with socketserver.UnixStreamServer(endpoint, Handler) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        worker.start()
        try:
            start = monotonic()
            assert _dispatch(argv) == (1 if required and fault != "none" else 0)
            duration = monotonic() - start
        finally:
            server.shutdown()
            worker.join(timeout=1)
    output = capsys.readouterr().out
    assert "local-viewer" not in output and "private-writer" not in output
    report = json.loads(output)
    assert "private annotations" not in output
    if fault == "none" or fault.startswith(("source_", "gov_")):
        assert sources == [
            (f"/v1/scopes/pc-lab/sources/{SOURCE_TYPE}/{locator.source_id}", "Bearer local-viewer")
        ]
    else:
        assert not sources
    assert len(requests) == 1
    path, auth = requests[0]
    assert path == f"/v1/scopes/pc-lab/artifacts/physical-memory/{artifact(store)['artifact_id']}"
    assert auth == "Bearer local-viewer"
    if fault == "none" or fault.startswith("gov_"):
        assert governance == [
            (
                f"/v1/scopes/pc-lab/artifacts/physical-memory/{artifact(store)['artifact_id']}/governance",
                "Bearer local-viewer",
            )
        ]
    else:
        assert not governance
    if fault == "none":
        (hit,) = report["hits"]
        assert hit["powercontext"]["revision"] == 2
    else:
        if required:
            assert report["status"] == "ABSTAIN" and not report["hits"]
            assert "slide-2" not in output
        else:
            (hit,) = report["hits"]
            assert "powercontext" not in hit
            assert report["status"] == "PARTIAL"
        if fault in {"gov_missing", "missing"}:
            assert report["omissions"]["powercontext"] == "ARTIFACT_NOT_FOUND"
        elif fault in ("gov_retired", "gov_deprecated"):
            assert report["omissions"]["powercontext"] == "ARTIFACT_WITHDRAWN"
        elif fault == "source_missing":
            assert report["omissions"]["powercontext"] == "SOURCE_NOT_FOUND"
        elif fault in ("gov_slow", "source_slow"):
            assert report["omissions"]["powercontext"] == "TIMEOUT"
        elif fault == "gov_unavailable":
            assert report["omissions"]["powercontext"] == "SOURCE_UNAVAILABLE"
        elif fault in ("permission", "gov_denied", "source_denied"):
            assert report["omissions"]["powercontext"] == "POWERCONTEXT_ACCESS_DENIED"
        elif fault.startswith("source_"):
            assert report["omissions"]["powercontext"] == "SOURCE_MISMATCH"
        elif fault.startswith("gov_") or fault in {
            "duplicate",
            "pairs",
            "nan",
            "item_scope",
            "other_scope",
            "swapped",
            "missing_scope",
            "nested",
            "foreign",
            "derived",
            "missing_sources",
        }:
            assert report["omissions"]["powercontext"] == "ARTIFACT_MISMATCH"
        else:
            assert report["omissions"]["powercontext"] in ("SOURCE_UNAVAILABLE", "TIMEOUT")
        if fault == "slow":
            assert duration < 1.4


@pytest.mark.parametrize(
    ("socket", "scope", "token"),
    [
        ("../pc.sock", "alpha", "viewer"),
        ("/tmp/pc.sock", "alpha/../other", "viewer"),
        ("/tmp/pc.sock", "alpha", "viewer\r\nunsafe"),
    ],
)
def test_viewer_rejects_invalid_bindings_before_io(monkeypatch, socket, scope, token):
    from rosclaw.memory.runtime_retrieval import powercontext

    monkeypatch.setenv("ROSCLAW_PC_SOCKET", socket)
    monkeypatch.setenv("ROSCLAW_PC_SCOPE", scope)
    monkeypatch.setenv("ROSCLAW_PC_READ_TOKEN", token)
    monkeypatch.setattr(
        powercontext, "_read_revision", lambda *_: pytest.fail("invalid IPC configuration")
    )
    result = retrieve(Store(), powercontext.configured_lookup())
    assert result["omissions"]["powercontext"] == "SOURCE_UNAVAILABLE"
    assert "viewer" not in str(result)
    assert "pc.sock" not in str(result)


def test_verified_receipt_and_locator_use_the_same_powercontext_source_identity():
    from rosclaw_receipts.physical import HistoricalReceipt

    item = artifact(Store())
    receipt = HistoricalReceipt.model_validate(item["content"])
    assert receipt.source_id == item["lineage"]["sources"][0]["source_id"]
    assert receipt.model_copy(update={"revision": "42"}).source_id == receipt.source_id


def test_stalled_artifacts_cannot_starve_receipts(monkeypatch):
    from rosclaw.memory.runtime_retrieval import physical

    # Two blocked lookups would exhaust a shared two-slot pool.
    monkeypatch.setattr(physical, "_READ_SLOTS", threading.BoundedSemaphore(2))
    slots = threading.BoundedSemaphore(2)
    monkeypatch.setitem(physical._RESERVED_SLOTS, "powercontext", slots)
    store = Store()
    release = threading.Event()
    entered = threading.Semaphore(0)

    def stall(*_):
        entered.release()
        release.wait(5)
        raise RuntimeError("offline")

    try:
        for _ in range(2):
            report = retrieve(store, stall, timeout_ms=100)
            assert entered.acquire(timeout=1)
            assert report["omissions"]["powercontext"] == "TIMEOUT"
        report = retrieve(store, stall)
        assert report["hits"][0]["value"]["action_id"] == "slide-2"
        assert report["omissions"] == {"powercontext": "READ_CAPACITY_EXHAUSTED"}
        assert not entered.acquire(blocking=False)
    finally:
        release.set()
    # Wait for the underlying reads to exit, independently of client timeouts.
    assert slots.acquire(timeout=2)
    assert slots.acquire(timeout=2)
    slots.release(2)
    recovered = retrieve(store, lambda *_: {"results": [artifact(store)]})
    assert recovered["status"] == "FOUND" and "powercontext" in recovered["hits"][0]


def test_powercontext_plugins_are_available_without_loading_the_server(monkeypatch, capsys):
    import sys
    from pathlib import Path

    from rosclaw.entrypoint import _dispatch

    monkeypatch.setitem(sys.modules, "powercontext", None)
    assert _dispatch(["memory", "powercontext-plugins"]) == 0
    path = Path(capsys.readouterr().out.strip())
    assert path.is_absolute()
    assert (path / "rosclaw-physical-source" / "plugin.py").is_file()
    assert (path / "rosclaw-physical-memory" / "plugin.py").is_file()


@pytest.mark.parametrize("linked", [False, True])
async def test_mcp_exact_budget_includes_execution_flags(monkeypatch, linked):
    from rosclaw.mcp.tools import _query_physical_memory

    store = Store()

    def read(request):
        return build_retrieval_facade().retrieve_physical(
            request, store=store, trusted_scope_id="lab",
            artifact_lookup=lambda *_: {"results": [artifact(store)]},
        )

    monkeypatch.setattr("rosclaw.memory.physical_cli.query_configured_physical_memory", read)
    request = query(include_powercontext=linked)
    direct = read(request)
    # Reuse the original SQL or linked payload budget, before the MCP flag.
    payload = {k: v for k, v in direct.items() if k != "usable_for_real_execution"}
    cap = len(json.dumps(payload, ensure_ascii=False).encode())
    result = await _query_physical_memory({**request.model_dump(mode="json"), "max_bytes": cap})
    assert result["hits"] == direct["hits"]
    assert result["usable_for_real_execution"] is result["authorization_granted"] is False
    assert len(json.dumps(result, ensure_ascii=False).encode()) <= cap


def test_budget_error_fits_even_when_identifiers_alone_are_too_large():
    request = query(body_id="🌐" * 160, max_bytes=1024)
    report = build_retrieval_facade().retrieve_physical(request, trusted_scope_id="🌎" * 160)
    assert report["status"] == "CONTEXT_BUDGET_INSUFFICIENT"
    assert report["authorization_granted"] is False
    assert len(json.dumps(report, ensure_ascii=False).encode()) <= request.max_bytes


@pytest.mark.parametrize("status", ["FOUND", "ARTIFACT_WITHDRAWN", "SOURCE_UNAVAILABLE"])
async def test_mcp_source_citations_only_for_verified_links(monkeypatch, status):
    from rosclaw.mcp.tools import _query_physical_memory

    store = Store()
    report = retrieve(store, lambda *_: {"results": [artifact(store)]})
    if status != "FOUND":
        report["hits"][0].pop("powercontext")
        report["hits"][0]["experts"].remove("powercontext")
        report["status"] = "PARTIAL"
        report["expert_status"]["powercontext"] = status
        report["omissions"]["powercontext"] = status
    monkeypatch.setattr(
        "rosclaw.memory.physical_cli.query_configured_physical_memory", lambda _: report
    )
    result = await _query_physical_memory(query().model_dump(mode="json"))
    assert result["hits"] == report["hits"] and result["omissions"] == report["omissions"]
    if status == "FOUND":
        assert "powercontext.source_id" in result["guidance"]
        assert "artifact_id" in result["guidance"] and "revision" in result["guidance"]
    else:
        assert "omissions.powercontext" in result["guidance"]
        assert "source_id" not in result["guidance"]
        assert ("withdrawn" in result["guidance"]) == (status == "ARTIFACT_WITHDRAWN")


@pytest.mark.parametrize("fault", ["none", "changed", "missing", "duplicate", "scope", "tie"])
def test_latest_receipt_requires_unique_current_evidence(monkeypatch, fault):
    from rosclaw.memory.physical_receipt import _latest_receipt
    from rosclaw_receipts.physical import HistorySelector

    store = episode_store(monkeypatch)
    if fault == "tie":
        other = receipt_fact(
            "lab", "a" * 64, 40, store.row["recorded_at"], {**store.receipt, "action_id": "another"}
        )
        monkeypatch.setattr(store, "search_receipt_facts", lambda *a, **kw: [store.row, other])
    if fault in {"changed", "missing", "duplicate", "scope"}:
        changed = receipt_fact("lab", "b" * 64, 41, store.row["recorded_at"], store.receipt)
        rows = {
            "changed": [changed],
            "duplicate": [store.row] * 2,
            "missing": [],
            "scope": [{**store.row, "scope_id": "different"}],
        }[fault]
        monkeypatch.setattr(store, "read_receipt_facts", lambda filters: rows)
    selector = HistorySelector(body_id="sled", evidence_domain="SHADOW", capability_id="lab.slide")
    actual = _latest_receipt(store, "lab", selector)
    if fault == "none":
        assert actual.action_id == "slide-2"
        assert actual.digest_sha256 == store.row["content_hash"]
    else:
        assert actual is None


def test_required_source_returns_only_the_verified_action(monkeypatch):
    from rosclaw.memory.runtime_retrieval.powercontext import _VerifiedRevision

    store = episode_store(monkeypatch)
    opts = {"include_powercontext": "required"}
    for read, args in [(retrieve, opts), (search, {**opts, "top_k": 1})]:
        report = read(store, lambda *_: _VerifiedRevision(artifact(store)), **args)
        (hit,) = report["hits"]
        assert hit["value"]["action_id"] == "slide-2"
        assert hit["powercontext"]["revision"] == 2
        assert report["authorization_granted"] is False

        def unavailable(*_):
            raise TimeoutError

        for lookup, limits in [
            (None, {}),
            (unavailable, {}),
            (lambda *_: {"results": []}, {}),
            (lambda *_: {"results": [artifact(store)] * 2}, {}),
            (lambda *_: {"results": [artifact(store)]}, {"max_experts": 1}),
            (lambda *_: {"results": [artifact(store)]}, {"max_bytes": 1024}),
        ]:
            failed = read(store, lookup, **args, **limits)
            assert failed["status"] == "ABSTAIN"
            assert failed["hits"] == [] and failed["omissions"]["powercontext"]
            assert "slide-" not in json.dumps(failed)


@pytest.mark.parametrize("params", [
    {"compare_current_body": True},
    {"recent_recordings": True, "allowed_domains": ["SHADOW", "FIXTURE"]},
    {"action_id": None, "episode_search": {"capability_id": "lab.slide"}, "top_k": 2},
])
def test_required_source_rejects_unlinked_evidence(params):
    with pytest.raises(ValueError, match="one action"):
        query(include_powercontext="required", **params)


async def test_required_source_abstains_through_cli_and_mcp(monkeypatch, capsys):
    from rosclaw.entrypoint import _dispatch
    from rosclaw.mcp.tools import _query_physical_memory

    def run(request):
        assert request.include_powercontext == "required"
        return build_retrieval_facade().retrieve_physical(
            request, store=Store(), trusted_scope_id="lab"
        )

    monkeypatch.setattr("rosclaw.memory.physical_cli.query_configured_physical_memory", run)
    argv = ["memory", "physical", "--body", "sled", "--domain", "SHADOW",
            "--action-id", "slide-2", "--require-powercontext"]
    monkeypatch.setattr("sys.argv", ["rosclaw", *argv])
    assert _dispatch(argv) == 1
    cli = json.loads(capsys.readouterr().out)
    result = await _query_physical_memory(query(include_powercontext="required").model_dump(mode="json"))
    for report in (cli, result):
        assert report["status"] == "ABSTAIN" and not report["hits"]
        assert "slide-2" not in json.dumps(report)
    assert "Do not infer" in result["guidance"]


def test_required_source_rejects_artifact_search_without_source_read():
    store = Store()
    report = retrieve(store, lambda *_: {"results": [artifact(store)], "verified": True},
                      include_powercontext="required")
    assert report["status"] == "ABSTAIN" and not report["hits"]
    assert report["omissions"]["powercontext"] == "SOURCE_UNVERIFIED"
