"""Agent Auditor — reliability & failure auditing for AI agents.

A framework-agnostic toolkit that records agent run traces, detects failure
modes (looping, tool misuse, unhandled errors, instruction drift, hallucination,
no-progress, cost/latency anomalies, empty/invalid output), and computes a
transparent reliability score you can gate CI on and track over time.

Quick start
-----------
>>> from agent_auditor import Tracer, AuditEngine, TraceStatus
>>> with Tracer("my-agent", task="Summarize the news") as tr:
...     tr.tool_call("search", {"q": "today's headlines"})
...     tr.tool_result("search", output="...")
...     tr.final_answer("Here is a summary ...")
>>> report = AuditEngine().audit(tr.trace)
>>> report.reliability_score
100.0

The public API is intentionally small; submodules (``detectors``, ``adapters``,
``storage``, ``metrics``, ``benchmark``) hold the depth.
"""

from __future__ import annotations

from .engine import AuditEngine, AuditReport, BatchReport
from .metrics import FleetMetrics, compute_fleet_metrics, reliability_timeseries
from .redaction import RedactionPolicy, Redactor
from .schema import Severity, Step, StepType, Trace, TraceStatus
from .tracer import Tracer
from .detectors import (
    Detector,
    DetectorContext,
    FailureCategory,
    Finding,
    default_detectors,
    get_detector,
    register,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # core schema
    "Trace",
    "Step",
    "StepType",
    "TraceStatus",
    "Severity",
    # recording
    "Tracer",
    # auditing
    "AuditEngine",
    "AuditReport",
    "BatchReport",
    # detectors
    "Detector",
    "DetectorContext",
    "FailureCategory",
    "Finding",
    "default_detectors",
    "get_detector",
    "register",
    # metrics
    "FleetMetrics",
    "compute_fleet_metrics",
    "reliability_timeseries",
    # privacy
    "RedactionPolicy",
    "Redactor",
]
