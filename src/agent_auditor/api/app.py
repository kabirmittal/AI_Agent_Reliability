"""FastAPI service.

Exposes the auditor over HTTP so agents (in any language) can POST their traces
and teams can read reliability metrics and the dashboard. FastAPI is an optional
dependency (``pip install 'agent-auditor[api]'``); the core library has no web
dependency.

Endpoints
---------
* ``GET  /healthz``                 - liveness probe
* ``POST /api/traces``              - ingest a trace (canonical or generic dict),
                                       audit it, persist both, return the report
* ``GET  /api/traces``              - list recent traces (filter by agent)
* ``GET  /api/traces/{trace_id}``   - fetch one trace
* ``GET  /api/reports``             - list reports (filter by agent, max_score)
* ``GET  /api/reports/{trace_id}``  - fetch one report
* ``GET  /api/metrics``             - fleet metrics snapshot
* ``GET  /api/metrics/timeseries``  - reliability over time
* ``GET  /api/agents``              - distinct agent names
* ``GET  /``                        - the dashboard (static HTML)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

try:
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.responses import HTMLResponse, JSONResponse
    from pydantic import BaseModel, Field
except ModuleNotFoundError as exc:  # pragma: no cover - clear message if missing
    raise ModuleNotFoundError(
        "The API requires FastAPI. Install with: pip install 'agent-auditor[api]'"
    ) from exc

from ..adapters import generic
from ..engine import AuditEngine
from ..metrics import compute_fleet_metrics, reliability_timeseries
from ..schema import Trace
from ..storage import TraceStore

_DASHBOARD = Path(__file__).resolve().parent.parent / "dashboard" / "index.html"


class TraceIngest(BaseModel):
    """Accept either a fully-formed canonical trace or a loose generic dict.

    We try canonical validation first; on failure we fall back to the forgiving
    generic adapter, so heterogeneous clients 'just work'.
    """

    model_config = {"extra": "allow"}


def create_app(
    *,
    store: Optional[TraceStore] = None,
    engine: Optional[AuditEngine] = None,
    db_path: Optional[str] = None,
) -> FastAPI:
    """Application factory (so tests can inject an in-memory store)."""
    store = store or TraceStore(db_path or os.environ.get("AUDITOR_DB", "agent_auditor.db"))
    engine = engine or AuditEngine()

    app = FastAPI(
        title="Agent Auditor",
        version="0.1.0",
        description="Reliability & failure auditing for AI agents.",
    )
    app.state.store = store
    app.state.engine = engine

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", **store.counts()}

    @app.post("/api/traces")
    def ingest_trace(payload: dict[str, Any]) -> JSONResponse:
        # 1) try canonical schema, 2) fall back to the generic adapter
        try:
            trace = Trace.model_validate(payload)
        except Exception:
            try:
                trace = generic.from_dict(payload)
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(
                    status_code=422,
                    detail=f"Could not parse trace payload: {exc}",
                ) from exc
        report = engine.audit(trace)
        store.save_trace(trace)
        store.save_report(report)
        return JSONResponse(
            status_code=201,
            content={
                "trace_id": trace.trace_id,
                "report": report.model_dump(mode="json"),
            },
        )

    @app.get("/api/traces")
    def list_traces(
        agent_name: Optional[str] = None,
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ) -> dict[str, Any]:
        traces = store.list_traces(agent_name=agent_name, limit=limit, offset=offset)
        return {"count": len(traces), "traces": [t.model_dump(mode="json") for t in traces]}

    @app.get("/api/traces/{trace_id}")
    def get_trace(trace_id: str) -> dict[str, Any]:
        trace = store.get_trace(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="trace not found")
        return trace.model_dump(mode="json")

    @app.get("/api/reports")
    def list_reports(
        agent_name: Optional[str] = None,
        max_score: Optional[float] = Query(None, ge=0, le=100),
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ) -> dict[str, Any]:
        reports = store.list_reports(
            agent_name=agent_name, max_score=max_score, limit=limit, offset=offset
        )
        return {"count": len(reports), "reports": [r.model_dump(mode="json") for r in reports]}

    @app.get("/api/reports/{trace_id}")
    def get_report(trace_id: str) -> dict[str, Any]:
        report = store.get_report(trace_id)
        if report is None:
            raise HTTPException(status_code=404, detail="report not found")
        return report.model_dump(mode="json")

    @app.get("/api/metrics")
    def metrics(agent_name: Optional[str] = None) -> dict[str, Any]:
        reports = store.list_reports(agent_name=agent_name, limit=100000)
        return compute_fleet_metrics(reports).model_dump(mode="json")

    @app.get("/api/metrics/timeseries")
    def metrics_timeseries(
        agent_name: Optional[str] = None,
        granularity: str = Query("day", pattern="^(hour|day|week)$"),
    ) -> dict[str, Any]:
        rows = store.report_timeseries_rows(agent_name=agent_name)
        series = reliability_timeseries(rows, granularity=granularity)
        return {"granularity": granularity, "series": [s.model_dump(mode="json") for s in series]}

    @app.get("/api/agents")
    def agents() -> dict[str, Any]:
        return {"agents": store.agents()}

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        if _DASHBOARD.exists():
            return _DASHBOARD.read_text(encoding="utf-8")
        return "<h1>Agent Auditor</h1><p>Dashboard asset missing.</p>"

    return app


# A module-level default app for `uvicorn agent_auditor.api.app:app`.
# Guarded so importing the module (e.g. in tests) doesn't fail without a DB.
app: Optional[FastAPI] = None
if os.environ.get("AUDITOR_AUTOCREATE_APP", "1") == "1":  # pragma: no cover
    try:
        app = create_app()
    except Exception:  # noqa: BLE001
        app = None
