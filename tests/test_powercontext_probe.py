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


def test_search_mismatch_is_not_ready(check, monkeypatch):
    monkeypatch.setattr(probe, "_search_status", lambda *_: "SEARCH_MISMATCH")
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
        ("other_504", "INVALID_SEARCH"),
        ("duplicate_key", "SEARCH_UNVERIFIED"),
    ],
)
def test_search_worker_must_serve_same_verified_revision(tmp_path, monkeypatch, fault, expected):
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

    endpoint = str(tmp_path / "pc.sock")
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
