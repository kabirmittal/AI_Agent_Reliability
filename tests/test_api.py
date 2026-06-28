"""API tests using FastAPI's TestClient with an injected temp-db store."""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from agent_auditor.api.app import create_app  # noqa: E402
from agent_auditor.engine import AuditEngine  # noqa: E402
from agent_auditor.storage import TraceStore  # noqa: E402


@pytest.fixture
def client(tmp_db):
    store = TraceStore(tmp_db)
    app = create_app(store=store, engine=AuditEngine())
    with TestClient(app) as c:
        yield c
    store.close()


CANONICAL_TRACE = {
    "agent_name": "api-agent",
    "task": "What is the capital of France?",
    "status": "success",
    "final_output": "The capital of France is Paris.",
    "steps": [
        {"index": 0, "type": "tool_call", "tool_name": "search",
         "tool_input": {"q": "capital of France"}},
        {"index": 1, "type": "tool_result", "tool_name": "search",
         "tool_output": "Paris is the capital of France."},
        {"index": 2, "type": "final_answer", "content": "The capital of France is Paris."},
    ],
}


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ingest_and_fetch_trace(client):
    r = client.post("/api/traces", json=CANONICAL_TRACE)
    assert r.status_code == 201, r.text
    body = r.json()
    trace_id = body["trace_id"]
    assert body["report"]["reliability_score"] >= 95

    r2 = client.get(f"/api/traces/{trace_id}")
    assert r2.status_code == 200
    assert r2.json()["agent_name"] == "api-agent"

    r3 = client.get(f"/api/reports/{trace_id}")
    assert r3.status_code == 200
    assert r3.json()["passed"] is True


def test_ingest_generic_payload(client):
    # a loose shape the generic adapter should rescue
    loose = {
        "agent_name": "loose",
        "task": "do x",
        "steps": [
            {"type": "thought", "content": "thinking"},
            {"type": "answer", "content": "done"},
        ],
    }
    r = client.post("/api/traces", json=loose)
    assert r.status_code == 201, r.text


def test_ingest_rejects_garbage(client):
    r = client.post("/api/traces", json={"nonsense": True, "steps": "not a list"})
    assert r.status_code == 422


def test_list_traces_and_reports(client):
    client.post("/api/traces", json=CANONICAL_TRACE)
    r = client.get("/api/traces")
    assert r.json()["count"] == 1
    r2 = client.get("/api/reports")
    assert r2.json()["count"] == 1


def test_metrics_endpoint(client):
    client.post("/api/traces", json=CANONICAL_TRACE)
    r = client.get("/api/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["total_runs"] == 1
    assert 0 <= body["mean_score"] <= 100


def test_timeseries_endpoint(client):
    client.post("/api/traces", json=CANONICAL_TRACE)
    r = client.get("/api/metrics/timeseries?granularity=day")
    assert r.status_code == 200
    assert "series" in r.json()


def test_agents_endpoint(client):
    client.post("/api/traces", json=CANONICAL_TRACE)
    r = client.get("/api/agents")
    assert "api-agent" in r.json()["agents"]


def test_404s(client):
    assert client.get("/api/traces/nope").status_code == 404
    assert client.get("/api/reports/nope").status_code == 404


def test_dashboard_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Reliability Console" in r.text
