"""Dashboard API validation and isolated job execution."""

import json
from pathlib import Path
from threading import Event
from time import monotonic, sleep

from fastapi.testclient import TestClient
import pytest

from exogen.config import Settings
from exogen.dashboard import jobs
from exogen.dashboard import api as dashboard_api
from exogen.dashboard.api import create_app
from exogen.dashboard.archive import DEMO
from exogen.dashboard.observations import ObservationAvailability, ObservationIssue, ObservationProduct
from exogen.dashboard.targets import Target


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    archive = tmp_path / "reports/ml_v2/agent" / DEMO
    archive.mkdir(parents=True)
    (archive / "research_report.json").write_text(json.dumps({
        "target": "WASP-18", "tic_id": 100100827, "sector": 2, "provider": "gemini",
        "blind_assessment": "planet_like_candidate", "elapsed_seconds": 30, "tool_calls": 6,
        "stopping_reason": "sufficient_evidence", "report_paths": {"ledger": "C:/private/ledger.json"},
    }), encoding="utf-8")
    (archive / "research_report.md").write_text("# WASP-18", encoding="utf-8")
    (archive / "secret.txt").write_text("test secret", encoding="utf-8")
    entered = Event()
    release = Event()

    def runner(state, output, memory, settings, *, cancelled, emit):
        memory.save(state)
        state.decision_history.append({"event": "tool_started", "tool": "detect_transits", "elapsed_seconds": 0.1})
        memory.save(state)
        entered.set()
        deadline = monotonic() + 6
        while not release.is_set() and not cancelled() and monotonic() < deadline:
            sleep(.01)
        if cancelled():
            state.stopping_reason = "user_requested_stop"
        else:
            state.stopping_reason = "sufficient_evidence"
            state.next_node = "__end__"
            state.blind_frozen = True
        memory.save(state)
        return state

    monkeypatch.setattr(jobs, "research_run", runner)
    def lookup(name, _cache):
        if name == "Unknown star":
            raise ObservationIssue("target_not_found", "Astronomical target not found.", 404)
        if name == "Offline star":
            raise ObservationIssue("mast_network_failure", "MAST observation discovery failed.", 503)
        target = Target(name=name, tic=123, ra=1, dec=2, source="test", source_url="https://example.test")
        status = {"No light curve": "no_compatible_product",
                  "No coverage": "no_tess_observations"}.get(name, "available")
        products = [ObservationProduct(sector=9, author="SPOC", cadence_seconds=120, filename="test.fits")]
        return ObservationAvailability(target=target, status=status,
                                       sectors=[] if status == "no_tess_observations" else [9, 36],
                                       compatible_sectors=[9] if status == "available" else [],
                                       products=products if status == "available" else [],
                                       automatic_sector=9 if status == "available" else None)

    monkeypatch.setattr(jobs, "observations", lookup)
    monkeypatch.setattr(dashboard_api, "observations", lookup)
    with TestClient(create_app(tmp_path, Settings(_env_file=None, google_api_key=None))) as client:
        try:
            yield client, entered, release
        finally:
            release.set()


def create(client, target="WASP-18", **options):
    return client.post("/api/jobs", json={"target": target, "objective": "Verify the transit", **options})


def test_api_target_validation(dashboard):
    client, _, _ = dashboard
    target = client.get("/api/targets/resolve", params={"query": "TIC 100100827"})
    assert target.json()["name"] == "WASP-18"
    for value in ("../../.env", "TIC 0", "a|any", "   "):
        assert create(client, target=value).status_code == 422
        assert client.get("/api/targets/resolve", params={"query": value}).status_code == 422
    assert create(client, max_runtime=601).status_code == 422


def test_observation_preflight_before_job_creation(dashboard):
    client, entered, _ = dashboard
    data = client.get("/api/targets/observations", params={"query": "WASP-19"}).json()
    assert (data["target"]["tic"], data["sectors"], data["compatible_sectors"]) == (123, [9, 36], [9])
    for name, options, status, code in (
        ("Unknown star", {}, 404, "target_not_found"),
        ("Offline star", {}, 503, "mast_network_failure"),
        ("No light curve", {}, 409, "no_compatible_product"),
        ("No coverage", {}, 409, "no_tess_observations"),
        ("WASP-19", {"sector": 2}, 409, "requested_sector_unavailable"),
        ("WASP-19", {"sector": 36}, 409, "no_compatible_product"),
    ):
        response = create(client, target=name, provider="gemini", **options)
        assert (response.status_code, response.json()["code"]) == (status, code)
    assert not entered.is_set()


def test_sector_remains_optional_until_acquisition(dashboard):
    client, _, release = dashboard
    for options, expected in (({}, "null"), ({"sector": None}, "null"), ({"sector": 9}, "9")):
        response = create(client, target="WASP-19", **options)
        assert response.status_code == 202
        identifier = response.json()["id"]
        release.set()
        with client.stream("GET", f"/api/jobs/{identifier}/events") as events:
            stream = "\n".join(events.iter_lines())
        assert f'"sector": {expected},' in stream
        assert '"stopping_reason": "sufficient_evidence"' in stream


def test_api_job_creation_progress_and_session_isolation(dashboard):
    client, entered, release = dashboard
    first = create(client)
    second = create(client, "TOI-700")
    assert first.status_code == second.status_code == 202
    a, b = first.json()["id"], second.json()["id"]
    assert a != b
    assert create(client).status_code == 429
    assert entered.wait(2)
    release.set()
    with client.stream("GET", f"/api/jobs/{a}/events") as response:
        stream = "\n".join(response.iter_lines())
    assert "event: activity" in stream and "detect_transits" in stream
    assert '"target": "WASP-18"' in stream and "TOI-700" not in stream and b not in stream
    assert '"status": "completed"' in stream
    assert client.get("/api/jobs/ffffffffffff").status_code == 404


def test_api_cancellation_and_resume(dashboard):
    client, entered, release = dashboard
    identifier = create(client).json()["id"]
    assert entered.wait(2)
    assert client.post(f"/api/jobs/{identifier}/cancel").json()["status"] == "cancelling"
    with client.stream("GET", f"/api/jobs/{identifier}/events") as response:
        assert '"status": "cancelled"' in "\n".join(response.iter_lines())
    assert client.get(f"/api/jobs/{identifier}").json()["can_resume"]
    release.set()
    assert client.post(f"/api/jobs/{identifier}/resume").status_code == 202
    with client.stream("GET", f"/api/jobs/{identifier}/events") as response:
        assert '"status": "completed"' in "\n".join(response.iter_lines())


def test_api_archived_session_and_artifact_security(dashboard):
    client, _, _ = dashboard
    assert client.get("/api/health").json()["demo"] == DEMO
    assert client.get("/api/sessions").json()[0]["mode"] == "archived"
    result = client.get(f"/api/sessions/{DEMO}").json()
    assert result["summary"]["target"] == "WASP-18"
    assert "report_paths" not in result["report"]
    assert client.get(f"/api/sessions/{DEMO}/artifacts/research_report.md?download=true").text == "# WASP-18"
    for path in (
        f"/api/sessions/{DEMO}/artifacts/secret.txt",
        f"/api/sessions/{DEMO}/artifacts/%2E%2E%2F.env",
        "/api/sessions/ffffffffffff/artifacts/research_report.md",
        "/api/ml/figures/model.skops",
    ):
        assert client.get(path).status_code == 404
    assert client.post("/api/jobs", headers={"Origin": "https://untrusted.example"},
                       json={"target": "WASP-18", "objective": "Verify"}).status_code == 403

