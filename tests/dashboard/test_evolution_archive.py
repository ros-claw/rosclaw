"""Legacy experiment pages should display only the active workspace archive."""

import json

import pytest
from fastapi.testclient import TestClient

from rosclaw.dashboard.web_server import DashboardWebServer
from rosclaw.evolution.hardware.evidence import EvidenceManifest


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ROSCLAW_HOME", str(tmp_path / "workspace"))
    return TestClient(DashboardWebServer().app), tmp_path / "workspace/acceptance/evo_rps"


API = "/api/evolution/evo-rps/"
UI = "/evolution/evo-rps/"


def test_workspace_bound_archive_and_no_database_probe(dashboard, monkeypatch):
    from rosclaw.storage.factory import StoreFactory

    client, folder = dashboard
    attempts = []
    monkeypatch.setattr(StoreFactory, "create_structured_store", lambda **kw: attempts.append(kw))
    for root, exp in [
        (folder / "work", "work"),
        (folder.parents[2] / ".rosclaw/acceptance/evo_rps/work", "home"),
    ]:
        manifest = EvidenceManifest.open(root, exp, "digest")
        manifest.record(
            "candidate_evaluated", candidate_id=exp, state="PROPOSED", verdicts=[{"passed": False}]
        )
        manifest.record("promotion_decision", candidate_id=exp, decision="ROLLED_BACK")
        (root / "namespace.json").write_text(json.dumps({"dsn": "no-contact"}))
    response = client.get(API + "work")
    assert attempts == []
    assert response.status_code == 200
    result = response.json()
    assert result["source"] == "ARCHIVE" and result["hardware_qualified"] is False
    assert result["sections"]["physical_system"]["camera"] == "UNKNOWN"
    (row,) = result["sections"]["decision_evidence"]
    assert row["candidate_id"] == "work"
    assert row["gate_verdicts"] == [{"passed": False}]
    assert result["sections"]["promotion_state"]["decisions"][0]["decision"] == "ROLLED_BACK"


def test_ignore_cross_experiment_evidence_and_links(dashboard):
    client, folder = dashboard
    EvidenceManifest.open(folder / "one", "two", "digest")
    assert client.get(API + "one").status_code == 422
    (folder / "two").symlink_to(folder / "one", target_is_directory=True)
    assert client.get(API + "two").status_code == 422
    assert client.get(API + "absent").status_code == 404


@pytest.mark.parametrize("name", ["white space", "..alias", "x" * 180])
def test_invalid_identifier_is_never_rendered(dashboard, name):
    for prefix in (API, UI):
        assert dashboard[0].get(prefix + name).status_code == 422


def test_page_uses_text_and_includes_loading_failure(dashboard):
    response = dashboard[0].get(UI + "work")
    assert response.status_code == 200
    assert "innerHTML" not in response.text
    assert "textContent" in response.text and "response.ok" in response.text
    assert "{{" not in response.text and "归档" in response.text


def test_archive_summary_and_table_are_visible_without_unpacking_json(dashboard):
    html = dashboard[0].get(UI+"work").text
    assert "基线场次" in html and "中止次数" in html
    assert "查看原始字段" in html
    assert 'createElement("table")' in html
    assert 'createElement("details")' in html
