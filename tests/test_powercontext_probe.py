"""Deployment checks need the exact link, even when the CLI can return partial history."""

import pytest

from rosclaw.memory import powercontext_probe as probe


@pytest.fixture
def check(monkeypatch, capsys):
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "site-a")
    monkeypatch.setattr(probe, "_search_status", lambda *_: "READY")
    attempts = []
    monkeypatch.setattr(probe.time, "sleep", lambda _: None)

    def run(*statuses):
        def read(query):
            assert query.action_id == "slide" and query.include_powercontext
            assert query.allowed_domains == ["SHADOW"] and not query.compare_current_body
            status = statuses[len(attempts)]
            attempts.append(status)
            hit = {
                "value": {"action_id": "slide"},
                "evidence": {
                    "digest_sha256": ("b" if status == "conflict" else "a") * 64,
                    "domain": "SHADOW",
                    "scope_id": "site-a",
                },
            }
            if status == "FOUND":
                hit["powercontext"] = {"family": "physical-memory", "revision": 1}
            return {
                "status": "FOUND" if status == "FOUND" else "PARTIAL",
                "body_id": "sled",
                "hits": [hit],
                "omissions": {} if status == "FOUND" else {"powercontext": status},
            }

        monkeypatch.setattr(probe, "query_configured_physical_memory", read)
        code = probe.main(
            [
                "--body",
                "sled",
                "--action-id",
                "slide",
                "--domain",
                "SHADOW",
                "--digest",
                "a" * 64,
                "--attempts",
                "3",
            ]
        )
        output = capsys.readouterr().out
        assert "slide" not in output and "site-a" not in output
        return code, attempts

    return run


def test_cold_plugin_rechecks_only_the_exact_receipt(check):
    statuses = ["TIMEOUT", "SOURCE_UNAVAILABLE", "FOUND"]
    assert check(*statuses, "FOUND") == (0, [*statuses, "FOUND"])


@pytest.mark.parametrize(
    "reason",
    [
        "ARTIFACT_NOT_FOUND",
        "ARTIFACT_MISMATCH",
        "ARTIFACT_WITHDRAWN",
        "SOURCE_MISMATCH",
        "SOURCE_NOT_FOUND",
        "POWERCONTEXT_ACCESS_DENIED",
        "READY",
        "conflict",
    ],
)
def test_no_retry_on_wrong_evidence_retirement_or_denial(check, reason):
    assert check(reason) == (1, [reason])


def test_timeout_never_counts_as_ready(check):
    assert check(*["TIMEOUT"] * 3) == (1, ["TIMEOUT"] * 3)


@pytest.mark.parametrize("pending", ["PLUGIN_TIMEOUT", "PLUGIN_UNAVAILABLE"])
def test_search_warmup_rechecks_direct_link_before_ready(check, monkeypatch, pending):
    responses = iter([pending, "READY"])
    monkeypatch.setattr(probe, "_search_status", lambda *_: next(responses))
    assert check("FOUND", "FOUND", "FOUND") == (0, ["FOUND", "FOUND", "FOUND"])


@pytest.mark.parametrize("status", ["SEARCH_MISMATCH", "RECEIPT_STORE_UNAVAILABLE"])
def test_search_mismatch_is_not_ready(check, monkeypatch, status):
    monkeypatch.setattr(probe, "_search_status", lambda *_: status)
    assert check("FOUND") == (1, ["FOUND"])


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        ("none", "READY"),
        ("changed", "SEARCH_MISMATCH"),
        ("foreign", "INVALID_SEARCH"),
        ("derived", "SEARCH_MISMATCH"),
        ("multiple", "SEARCH_MISMATCH"),
        ("missing", "SEARCH_MISMATCH"),
        ("denied", "POWERCONTEXT_ACCESS_DENIED"),
        ("timeout", "PLUGIN_TIMEOUT"),
        ("pending", "PLUGIN_UNAVAILABLE"),
        ("unavailable", "RECEIPT_STORE_UNAVAILABLE"),
        ("other_424", "INVALID_SEARCH"),
        ("wrong_status", "INVALID_SEARCH"),
        ("other_504", "INVALID_SEARCH"),
        ("duplicate_key", "SEARCH_UNVERIFIED"),
    ],
)
def test_search_worker_must_serve_same_verified_revision(
    pc_socket_path, monkeypatch, fault, expected
):
    import json
    import socketserver
    import threading
    from http.server import BaseHTTPRequestHandler

    pytest.importorskip("httpx2")
    from tests.memory.test_powercontext_readback import Store, artifact, retrieve

    store = Store()
    item = artifact(store)
    (hit,) = retrieve(store, lambda *_: {"results": [item]})["hits"]
    if fault == "changed":
        item["revision"] += 1
    if fault == "foreign":
        item["scope_id"] = "other"
    if fault == "derived":
        item["lineage"]["artifacts"] = [{"artifact_id": "parent"}]
    codes = {
        "timeout": (504, "plugin_timeout"),
        "pending": (503, "plugin_unavailable"),
        "unavailable": (424, "receipt_store_unavailable"),
        "other_424": (424, "unknown"),
        "wrong_status": (503, "receipt_store_unavailable"),
        "denied": (403, "forbidden"),
        "other_504": (504, "unknown"),
    }
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers["Authorization"], body))
            code, reason = codes.get(fault, (200, None))
            items = [item] * {"multiple": 2, "missing": 0}.get(fault, 1)
            payload = json.dumps(
                {"error": {"code": reason}} if reason else {"results": items}
            ).encode()
            if fault == "duplicate_key":
                payload = b'{"results":[],' + payload[1:]
            self.send_response(code)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    endpoint = str(pc_socket_path)
    monkeypatch.setenv("ROSCLAW_PC_SCOPE", "pc-lab")
    monkeypatch.setenv("ROSCLAW_PC_SOCKET", endpoint)
    monkeypatch.setenv("ROSCLAW_PC_READ_TOKEN", "viewer")
    with socketserver.UnixStreamServer(endpoint, Handler) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        worker.start()
        try:
            assert probe._search_status(hit, "sled") == expected
        finally:
            server.shutdown()
            worker.join(timeout=1)
    assert calls == [
        (
            "/v1/scopes/pc-lab/artifacts/physical-memory/search",
            "Bearer viewer",
            {
                "query": "slide-2",
                "mode": "verify",
                "filters": {"body_id": "sled", "evidence_domain": "SHADOW"},
                "limit": 2,
            },
        )
    ]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("withdrawn", "ARTIFACT_WITHDRAWN"),
        ("source_missing", "SOURCE_NOT_FOUND"),
        ("source_changed", "SOURCE_MISMATCH"),
        ("fresh_link", "LINK_CHANGED"),
        ("fresh_fact", "LINK_CHANGED"),
    ],
)
def test_slow_search_cannot_confirm_an_outdated_link(monkeypatch, capsys, change, reason):
    from copy import deepcopy

    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "site-a")
    initial = {
        "status": "FOUND",
        "body_id": "sled",
        "hits": [
            {
                "value": {"action_id": "slide"},
                "evidence": {"digest_sha256": "a" * 64, "domain": "SHADOW", "scope_id": "site-a"},
                "powercontext": {"family": "physical-memory", "revision": 1},
            }
        ],
    }
    current = deepcopy(initial)
    if change == "fresh_link":
        current["hits"][0]["powercontext"]["revision"] = 2
    elif change == "fresh_fact":
        current["hits"][0]["evidence"]["digest_sha256"] = "b" * 64
    else:
        del current["hits"][0]["powercontext"]
        current.update(status="PARTIAL", omissions={"powercontext": reason})
    events = []

    def read(_):
        events.append("read")
        return current if "search" in events else initial

    def search(*_):
        events.append("search")
        return "READY"

    monkeypatch.setattr(probe, "query_configured_physical_memory", read)
    monkeypatch.setattr(probe, "_search_status", search)
    assert (
        probe.main(
            ["--body", "sled", "--action-id", "slide", "--domain", "SHADOW", "--digest", "a" * 64]
        )
        == 1
    )
    assert reason in capsys.readouterr().out
    assert events == ["read", "search", "read"]


@pytest.mark.parametrize("fault", ["ready", "retired", "malformed", "unavailable", "denied"])
def test_installed_probe_uses_viewer_and_reports_only_measured_stages(monkeypatch, capsys, fault):
    import json

    from rosclaw.entrypoint import _dispatch

    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "site-a")
    events = []

    def read(query):
        assert query.action_id == "slide" and query.include_powercontext
        assert not query.compare_current_body
        events.append("read")
        if fault == "malformed":
            return {"status": "FOUND", "hits": [None]}
        if fault == "unavailable":
            raise RuntimeError("sensitive endpoint")
        hit = {
            "value": {"action_id": "slide"},
            "evidence": {"digest_sha256": "a" * 64, "domain": "SHADOW", "scope_id": "site-a"},
            "powercontext": {"family": "physical-memory", "revision": 1},
        }
        report = {"status": "FOUND", "body_id": "sled", "hits": [hit]}
        if fault == "retired" and len(events) > 1:
            del hit["powercontext"]
            report.update(status="PARTIAL", omissions={"powercontext": "ARTIFACT_WITHDRAWN"})
        return report

    def search(*_):
        events.append("search")
        return "POWERCONTEXT_ACCESS_DENIED" if fault == "denied" else "READY"

    monkeypatch.setattr(probe, "query_configured_physical_memory", read)
    monkeypatch.setattr(probe, "_search_status", search)
    code = _dispatch(
        [
            "memory",
            "powercontext-ready",
            "--body",
            "sled",
            "--action-id",
            "slide",
            "--domain",
            "SHADOW",
            "--digest",
            "a" * 64,
            "--attempts",
            "1",
        ]
    )
    assert code == int(fault != "ready")
    output = capsys.readouterr()
    assert not output.err
    result = json.loads(output.out)
    assert (
        result["status"]
        == {
            "ready": "READY",
            "retired": "ARTIFACT_WITHDRAWN",
            "malformed": "UNVERIFIED",
            "unavailable": "UNVERIFIED",
            "denied": "POWERCONTEXT_ACCESS_DENIED",
        }[fault]
    )
    assert set(result) == {"status", "attempt", "elapsed_ms", "stages_ms"}
    assert result["attempt"] == 1 and result["elapsed_ms"] >= 0
    assert list(result["stages_ms"]) == ["read", "search", "recheck"][: len(events)]
    assert all(0 <= t <= result["elapsed_ms"] for t in result["stages_ms"].values())
    assert "sensitive" not in output.out and "site-a" not in output.out


@pytest.mark.parametrize("http", [True, False])
def test_search_deadline_reports_retryable_code_without_transport_details(monkeypatch, http):
    httpx2 = pytest.importorskip("httpx2")
    monkeypatch.setenv("ROSCLAW_PC_SCOPE", "pc-lab")
    monkeypatch.setenv("ROSCLAW_PC_SOCKET", "/lab.sock")
    monkeypatch.setenv("ROSCLAW_PC_READ_TOKEN", "viewer")

    async def over_budget(*args):
        raise (httpx2.ReadTimeout if http else TimeoutError)("sensitive transport text")

    monkeypatch.setattr(probe, "_check_search", over_budget)
    assert probe._search_status({}, "sled") == "PLUGIN_TIMEOUT"


def _ready_report(monkeypatch):
    from tests.memory.test_powercontext_readback import Store, artifact, retrieve

    store = Store()
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "lab")
    monkeypatch.setenv("ROSCLAW_PC_SCOPE", "pc-lab")
    monkeypatch.setenv("ROSCLAW_PC_READ_TOKEN", "viewer")
    monkeypatch.setenv("ROSCLAW_PC_SOCKET", "/private/pc.sock")
    args = [
        "--body",
        "sled",
        "--action-id",
        "slide-2",
        "--domain",
        "SHADOW",
        "--digest",
        store.row["content_hash"],
    ]
    return args, retrieve(store, lambda *_: {"results": [artifact(store)]})


@pytest.mark.parametrize("changed", ["revision", "time", "scope", "fact"])
def test_retry_cannot_switch_receipts_after_a_cold_worker(monkeypatch, capsys, changed):
    import json
    from copy import deepcopy

    args, first = _ready_report(monkeypatch)
    later = deepcopy(first)
    hit = later["hits"][0]
    if changed == "revision":
        hit["powercontext"]["revision"] += 1
    elif changed == "time":
        hit["recorded_at"] = "2026-12-01T12:00:01Z"
    elif changed == "fact":
        hit["evidence"]["revision"] = "100"
    searches = []

    def cold(*_):
        searches.append(1)
        if changed == "scope":
            monkeypatch.setenv("ROSCLAW_PC_SCOPE", "different")
        return "PLUGIN_UNAVAILABLE" if len(searches) == 1 else "READY"

    monkeypatch.setattr(
        probe, "query_configured_physical_memory", lambda _: later if searches else first
    )
    monkeypatch.setattr(probe, "_search_status", cold)
    monkeypatch.setattr(probe.time, "sleep", lambda _: None)
    assert probe.main(args) == 1
    assert len(searches) == 1
    assert [json.loads(line)["status"] for line in capsys.readouterr().out.splitlines()] == [
        "PLUGIN_UNAVAILABLE",
        "LINK_CHANGED",
    ]


@pytest.mark.parametrize("slow", ["read", "search", "recheck", "backoff"])
def test_probe_never_passes_after_its_total_budget(monkeypatch, capsys, slow):
    import json

    args, report = _ready_report(monkeypatch)
    clock = [0]
    calls = []

    def stage(name):
        calls.append(name)
        if name == slow:
            clock[0] += 2_000_000_000

    def read(_):
        stage("recheck" if calls else "read")
        return report

    def search(*_):
        stage("search")
        return "PLUGIN_TIMEOUT" if slow == "backoff" else "READY"

    monkeypatch.setattr(probe, "query_configured_physical_memory", read)
    monkeypatch.setattr(probe, "_search_status", search)
    monkeypatch.setattr(probe.time, "monotonic_ns", lambda: clock[0])
    monkeypatch.setattr(probe.time, "sleep", lambda _: pytest.fail("retry exceeds budget"))
    assert probe.main([*args, "--timeout-ms", "1000"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "PROBE_TIMEOUT"
    assert calls == (
        ["read"] if slow == "read" else ["read", "search"] + ["recheck"] * (slow == "recheck")
    )


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "empty",
        "wrong_scope",
        "another",
        "truncated",
        "old_revision",
        "misleading_content",
        "mixed",
        "missing",
        "digest",
        "query",
        "incomplete",
        "wrong_bytes",
        "float_size",
        "float_budget",
        "float_total",
        "false_revision",
        "rendered_bytes",
        "extra",
        "omission",
        "privileged",
        "timeout",
        "reader_unavailable",
        "withdrawn",
    ],
)
def test_prepared_context_requires_the_exact_rendered_receipt(monkeypatch, capsys, fault):
    import hashlib
    import json
    from pathlib import Path

    from tests.memory.test_powercontext_readback import Store, artifact

    httpx2 = pytest.importorskip("httpx2")
    args, report = _ready_report(monkeypatch)
    payload = json.loads(
        (Path(__file__).parent / "fixtures/powercontext-prepared-v1.json").read_bytes()
    )
    receipt = payload["receipt"]
    selected = receipt["selected"][0]
    address = selected["artifact_address"]
    code = "CONTEXT_MISMATCH"
    if fault == "empty":
        payload.update(status="empty", content=None, content_bytes=0)
    if fault == "wrong_scope":
        address["scope_id"] = "private"
    if fault == "another":
        receipt["selected"].append(selected)
    if fault == "omission":
        receipt["omitted"] = [{"family": "physical-memory", "reason": "budget", "count": 1}]
    if fault == "truncated":
        selected["truncated"] = True
    if fault == "incomplete":
        receipt["truncated"] = True
    if fault == "old_revision":
        address["artifact"]["revision"] = 1
    if fault == "false_revision":
        address["artifact"]["revision"] = 2.0
    if fault == "wrong_bytes":
        receipt["used_bytes"] -= 1
    if fault == "float_size":
        payload["content_bytes"] = float(payload["content_bytes"])
    if fault == "float_budget":
        receipt["requested_max_bytes"] = 8000.0
    if fault == "float_total":
        receipt["used_bytes"] = float(receipt["used_bytes"])
    if fault == "rendered_bytes":
        selected["rendered_bytes"] -= 1
    if fault in ("misleading_content", "mixed", "extra"):
        if fault == "mixed":
            payload["content"] += "\n\nprivate"
        elif fault == "extra":
            payload["content"] = "private\n" + payload["content"]
        else:
            payload["content"] = payload["content"].replace("COMPLETED", "CANCELLED")
        data = payload["content"].encode()
        payload["content_bytes"] = receipt["used_bytes"] = len(data)
        receipt["content_digest"] = "sha256:" + hashlib.sha256(data).hexdigest()
    if fault == "missing":
        del payload["receipt"]
    if fault in ("digest", "query"):
        receipt["content_digest" if fault == "digest" else "query_digest"] = "sha256:" + "0" * 64

    events = []

    def read(_):
        if events and fault == "withdrawn":
            return {
                **report,
                "status": "PARTIAL",
                "hits": [{**report["hits"][0], "powercontext": {}}],
                "omissions": {"powercontext": "ARTIFACT_WITHDRAWN"},
            }
        return report

    async def post(request):
        events.append(
            (request.url.path, request.headers["Authorization"], json.loads(request.content))
        )
        if request.url.path.endswith("/search"):
            return httpx2.Response(
                200, stream=httpx2.ByteStream(json.dumps({"results": [artifact(Store())]}).encode())
            )
        if fault == "privileged":
            return httpx2.Response(403, json={"private": True})
        if fault == "reader_unavailable":
            error = {"code": "receipt_store_unavailable", "message": "private"}
            return httpx2.Response(
                424, stream=httpx2.ByteStream(json.dumps({"error": error}).encode())
            )
        if fault == "timeout":
            raise httpx2.ReadTimeout("private")
        return httpx2.Response(200, stream=httpx2.ByteStream(json.dumps(payload).encode()))

    monkeypatch.setattr(probe, "query_configured_physical_memory", read)
    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", lambda **_: httpx2.MockTransport(post))
    assert probe.main([*args, "--attempts", "1", "--prepared-context"]) == int(fault != "none")
    out = capsys.readouterr()
    assert not out.err and all(
        term not in out.out for term in ("private", "slide", "pc-lab", "viewer", "sled")
    )
    result = json.loads(out.out)
    assert result["status"] == {
        "none": "READY",
        "withdrawn": "ARTIFACT_WITHDRAWN",
        "privileged": "POWERCONTEXT_ACCESS_DENIED",
        "timeout": "PLUGIN_TIMEOUT",
        "reader_unavailable": "RECEIPT_STORE_UNAVAILABLE",
    }.get(fault, code)
    assert list(result["stages_ms"]) == ["read", "search", "prepare"] + (
        ["recheck"] if fault in ("none", "withdrawn") else []
    )
    filters = {"body_id": "sled", "evidence_domain": "SHADOW"}
    assert events == [
        (
            "/v1/scopes/pc-lab/artifacts/physical-memory/search",
            "Bearer viewer",
            {"query": "slide-2", "limit": 2, "filters": filters, "mode": "verify"},
        ),
        (
            "/v1/context/prepare",
            "Bearer viewer",
            {
                "scope_id": "pc-lab",
                "query": "slide-2",
                "max_bytes": 8000,
                "include_receipt": True,
                "assembly": {
                    "sections": [
                        {
                            "family": "physical-memory",
                            "limit": 2,
                            "search": {"filters": filters, "mode": "verify"},
                        }
                    ]
                },
            },
        ),
    ]


def test_viewer_timeout_still_pins_the_first_sql_fact(monkeypatch, capsys):
    from copy import deepcopy

    args, original = _ready_report(monkeypatch)
    first = deepcopy(original)
    first.update(status="PARTIAL", omissions={"powercontext": "TIMEOUT"})
    del first["hits"][0]["powercontext"]
    first["hits"][0]["evidence"]["revision"] = "40"
    reports = iter([first, original])
    monkeypatch.setattr(probe, "query_configured_physical_memory", lambda _: next(reports))
    monkeypatch.setattr(probe.time, "sleep", lambda _: None)
    monkeypatch.setattr(probe, "_search_status", lambda *_: pytest.fail("changed SQL fact"))
    assert probe.main(args) == 1
    assert "LINK_CHANGED" in capsys.readouterr().out


def test_prepare_shares_the_remaining_search_budget(monkeypatch, capsys):
    args, report = _ready_report(monkeypatch)
    clock = [0]
    stages = []

    def read(query):
        assert query.timeout_ms == 1000
        clock[0] += 200_000_000
        return report

    def search(hit, body, timeout, prepare):
        stages.append((timeout, prepare))
        clock[0] += 400_000_000
        return "READY"

    monkeypatch.setattr(probe, "query_configured_physical_memory", read)
    monkeypatch.setattr(probe, "_search_status", search)
    monkeypatch.setattr(probe.time, "monotonic_ns", lambda: clock[0])
    assert probe.main([*args, "--timeout-ms", "1000", "--prepared-context"]) == 1
    assert "PROBE_TIMEOUT" in capsys.readouterr().out
    assert stages == [(0.8, False), (0.4, True)]


@pytest.mark.parametrize("budget", ["0", "-1", "300001"])
def test_budget_validation_precedes_any_access(monkeypatch, budget):
    args, _ = _ready_report(monkeypatch)
    monkeypatch.setattr(probe, "query_configured_physical_memory", lambda _: pytest.fail("read"))
    with pytest.raises(SystemExit) as error:
        probe.main([*args, "--timeout-ms", budget])
    assert error.value.code == 2
