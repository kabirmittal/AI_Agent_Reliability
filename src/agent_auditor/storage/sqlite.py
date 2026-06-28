"""SQLite trace + report store.

A zero-dependency persistence layer so the auditor runs as a self-contained
sidecar (no Postgres/Redis required to get value). Traces and reports are
stored as JSON blobs with a handful of indexed columns for the queries the
dashboard and CLI actually run (filter by agent, time range, score).

Concurrency: SQLite with WAL mode handles concurrent readers + a writer well
for sidecar-scale traffic. A thread lock serializes writes from this process.
For high-volume, swap this class for a Postgres-backed implementation behind
the same small interface (``save_trace`` / ``save_report`` / ``list_*``).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from ..engine import AuditReport
from ..schema import Trace

__all__ = ["TraceStore"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id    TEXT PRIMARY KEY,
    agent_name  TEXT NOT NULL,
    status      TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    num_steps   INTEGER NOT NULL DEFAULT 0,
    total_cost  REAL NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    tags        TEXT,
    data        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_traces_agent ON traces(agent_name);
CREATE INDEX IF NOT EXISTS idx_traces_started ON traces(started_at);

CREATE TABLE IF NOT EXISTS reports (
    trace_id     TEXT PRIMARY KEY,
    agent_name   TEXT NOT NULL,
    score        REAL NOT NULL,
    max_severity TEXT,
    num_findings INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT NOT NULL,
    data         TEXT NOT NULL,
    FOREIGN KEY(trace_id) REFERENCES traces(trace_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_reports_agent ON reports(agent_name);
CREATE INDEX IF NOT EXISTS idx_reports_score ON reports(score);
CREATE INDEX IF NOT EXISTS idx_reports_created ON reports(created_at);
"""


class TraceStore:
    """Persist and query traces and audit reports."""

    def __init__(self, path: str | Path = "agent_auditor.db") -> None:
        self.path = str(path)
        self._lock = threading.Lock()
        # check_same_thread=False + our lock lets a threaded server share one conn
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # --- writes -----------------------------------------------------------
    def save_trace(self, trace: Trace) -> None:
        payload = trace.model_dump(mode="json")
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO traces
                   (trace_id, agent_name, status, started_at, ended_at,
                    num_steps, total_cost, total_tokens, tags, data)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    trace.trace_id,
                    trace.agent_name,
                    trace.status.value,
                    trace.started_at.isoformat(),
                    trace.ended_at.isoformat() if trace.ended_at else None,
                    trace.num_steps,
                    trace.total_cost_usd,
                    trace.total_tokens,
                    json.dumps(trace.tags),
                    json.dumps(payload),
                ),
            )
            self._conn.commit()

    def save_report(self, report: AuditReport) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO reports
                   (trace_id, agent_name, score, max_severity, num_findings,
                    created_at, data)
                   VALUES (?,?,?,?,?,?,?)""",
                (
                    report.trace_id,
                    report.agent_name,
                    report.reliability_score,
                    report.max_severity.value if report.max_severity else None,
                    report.num_findings,
                    report.created_at,
                    json.dumps(report.model_dump(mode="json")),
                ),
            )
            self._conn.commit()

    # --- reads ------------------------------------------------------------
    def get_trace(self, trace_id: str) -> Optional[Trace]:
        row = self._conn.execute(
            "SELECT data FROM traces WHERE trace_id=?", (trace_id,)
        ).fetchone()
        return Trace.model_validate(json.loads(row["data"])) if row else None

    def get_report(self, trace_id: str) -> Optional[AuditReport]:
        row = self._conn.execute(
            "SELECT data FROM reports WHERE trace_id=?", (trace_id,)
        ).fetchone()
        return AuditReport.model_validate(json.loads(row["data"])) if row else None

    def list_traces(
        self,
        *,
        agent_name: Optional[str] = None,
        since: Optional[datetime] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Trace]:
        q = "SELECT data FROM traces"
        clauses, params = [], []
        if agent_name:
            clauses.append("agent_name=?")
            params.append(agent_name)
        if since:
            clauses.append("started_at>=?")
            params.append(since.isoformat())
        if clauses:
            q += " WHERE " + " AND ".join(clauses)
        q += " ORDER BY started_at DESC LIMIT ? OFFSET ?"
        params += [limit, offset]
        rows = self._conn.execute(q, params).fetchall()
        return [Trace.model_validate(json.loads(r["data"])) for r in rows]

    def list_reports(
        self,
        *,
        agent_name: Optional[str] = None,
        since: Optional[datetime] = None,
        max_score: Optional[float] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AuditReport]:
        q = "SELECT data FROM reports"
        clauses, params = [], []
        if agent_name:
            clauses.append("agent_name=?")
            params.append(agent_name)
        if since:
            clauses.append("created_at>=?")
            params.append(since.isoformat())
        if max_score is not None:
            clauses.append("score<=?")
            params.append(max_score)
        if clauses:
            q += " WHERE " + " AND ".join(clauses)
        q += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params += [limit, offset]
        rows = self._conn.execute(q, params).fetchall()
        return [AuditReport.model_validate(json.loads(r["data"])) for r in rows]

    def report_timeseries_rows(
        self, *, agent_name: Optional[str] = None
    ) -> list[tuple[datetime, AuditReport]]:
        reports = self.list_reports(agent_name=agent_name, limit=100000)
        out = []
        for r in reports:
            try:
                ts = datetime.fromisoformat(r.created_at)
            except ValueError:
                continue
            out.append((ts, r))
        return out

    def counts(self) -> dict[str, int]:
        t = self._conn.execute("SELECT COUNT(*) c FROM traces").fetchone()["c"]
        r = self._conn.execute("SELECT COUNT(*) c FROM reports").fetchone()["c"]
        return {"traces": t, "reports": r}

    def agents(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT agent_name FROM reports ORDER BY agent_name"
        ).fetchall()
        return [r["agent_name"] for r in rows]

    def delete_trace(self, trace_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM traces WHERE trace_id=?", (trace_id,))
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "TraceStore":
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False
