import pytest
from fastapi.testclient import TestClient
from siftai.api import app, _effective_iterations, _jobs, _jobs_lock


@pytest.fixture
def client():
    return TestClient(app)


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "groq_configured" in data


def test_dashboard_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Multi-Agent Research Assistant" in response.text


def test_research_endpoints(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy_key_for_test")
    monkeypatch.setattr("siftai.api._run_job", lambda job_id, req: None)

    # Start research job
    res = client.post("/api/research", json={"question": "What is reinforcement learning?", "max_iterations": 6})
    assert res.status_code == 202
    job = res.json()
    job_id = job["id"]
    assert job["question"] == "What is reinforcement learning?"
    assert job["max_iterations"] == 4
    assert job["status"] in ("queued", "running")

    # Fetch job status
    res = client.get(f"/api/research/{job_id}")
    assert res.status_code == 200
    assert res.json()["id"] == job_id

    # Fetch job events
    res = client.get(f"/api/research/{job_id}/events")
    assert res.status_code == 200
    assert "events" in res.json()

    # Cancel job
    res = client.post(f"/api/research/{job_id}/cancel")
    assert res.status_code == 200
    assert res.json()["status"] == "cancelled"

    # Retry job
    res = client.post(f"/api/research/{job_id}/retry")
    assert res.status_code == 202
    new_job = res.json()
    assert new_job["id"] != job_id
    assert new_job["question"] == "What is reinforcement learning?"


def test_get_nonexistent_job(client):
    res = client.get("/api/research/non_existent_id")
    assert res.status_code == 404


def test_research_budget_is_adaptive():
    assert _effective_iterations("What is retrieval augmented generation?", 8) == 4
    assert _effective_iterations(
        "Compare single-agent and multi-agent research systems", 10
    ) == 6


def test_cancel_job_does_not_deadlock(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy_key_for_test")
    monkeypatch.setattr("siftai.api._run_job", lambda job_id, req: None)
    res = client.post("/api/research", json={"question": "Compare agent systems"})
    assert res.status_code == 202
    job_id = res.json()["id"]

    cancelled = client.post(f"/api/research/{job_id}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    assert cancelled.json()["events"][-1]["type"] == "job_cancelled"


def test_invalid_runtime_settings_use_safe_defaults(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "not-a-number")
    monkeypatch.setenv("JOB_TTL_SECONDS", "-1")
    monkeypatch.setenv("MAX_STORED_JOBS", "0")
    from siftai import config

    assert config.rate_limit_per_minute() == 10
    assert config.job_ttl_seconds() == 3600
    assert config.max_stored_jobs() == 200
