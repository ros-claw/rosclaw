"""Deployment checks need the exact link, even when the CLI can return partial history."""

import pytest

from scripts.acceptance import powercontext_probe as probe


@pytest.fixture
def check(monkeypatch, capsys):
    monkeypatch.setenv("ROSCLAW_MEMORY_SCOPE", "site-a")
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
    assert check(*statuses) == (0, statuses)


@pytest.mark.parametrize(
    "reason",
    ["ARTIFACT_NOT_FOUND", "ARTIFACT_MISMATCH", "POWERCONTEXT_ACCESS_DENIED", "READY", "conflict"],
)
def test_no_retry_on_wrong_evidence_retirement_or_denial(check, reason):
    assert check(reason) == (1, [reason])


def test_timeout_never_counts_as_ready(check):
    assert check(*["TIMEOUT"] * 3) == (1, ["TIMEOUT"] * 3)
