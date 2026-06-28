"""The audit engine.

Runs a set of detectors over one or many traces and produces an
:class:`AuditReport` with findings and a single, defensible **reliability
score** in [0, 100].

Scoring
-------
We avoid a black-box weighting. The score starts at 100 and each finding
subtracts ``severity_weight * confidence``, with per-category caps so one noisy
detector can't tank a trace by itself. The exact penalty table lives in
``DEFAULT_PENALTIES`` and is fully configurable. The point is transparency:
given a report you can re-derive the score by hand.

Robustness
----------
A misbehaving detector must never break an audit. Each detector runs in
isolation; an exception is captured as an ``info`` finding tagged
``detector_error`` and the rest proceed. Detectors that ``requires_llm`` but get
no ``llm`` in the context are skipped cleanly.
"""

from __future__ import annotations

import time
import traceback
from typing import Any, Iterable, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from .detectors.base import Detector, DetectorContext, FailureCategory, Finding
from .detectors.registry import default_detectors
from .schema import Severity, Trace, TraceStatus, now_utc

__all__ = ["AuditReport", "BatchReport", "AuditEngine", "DEFAULT_PENALTIES"]

# Base penalty per severity (before multiplying by a finding's confidence).
DEFAULT_PENALTIES: dict[Severity, float] = {
    Severity.INFO: 0.0,
    Severity.LOW: 3.0,
    Severity.MEDIUM: 9.0,
    Severity.HIGH: 22.0,
    Severity.CRITICAL: 45.0,
}

# Cap total penalty contributed by any single category, so a chatty detector
# can't dominate. Keyed by category; missing => no cap.
DEFAULT_CATEGORY_CAPS: dict[FailureCategory, float] = {
    FailureCategory.COST_ANOMALY: 12.0,
    FailureCategory.LATENCY_ANOMALY: 12.0,
    FailureCategory.TOOL_MISUSE: 30.0,
}


class AuditReport(BaseModel):
    """Result of auditing a single trace."""

    model_config = ConfigDict(extra="forbid")

    # ``passed`` is a computed field (emitted in JSON for API/CLI consumers), so
    # strip it on input to allow persisted reports to round-trip under
    # extra="forbid". See schema.Step._drop_computed for the same pattern.
    @model_validator(mode="before")
    @classmethod
    def _drop_computed(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            data.pop("passed", None)
        return data

    trace_id: str
    agent_name: str
    reliability_score: float = Field(ge=0.0, le=100.0)
    status: TraceStatus
    findings: list[Finding] = Field(default_factory=list)
    detectors_run: list[str] = Field(default_factory=list)
    detectors_skipped: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0
    created_at: str = Field(default_factory=lambda: now_utc().isoformat())

    # quick rollups
    num_findings: int = 0
    max_severity: Optional[Severity] = None
    category_counts: dict[str, int] = Field(default_factory=dict)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        """Convenience for CI gating; tune the threshold to taste."""
        return self.reliability_score >= 70.0 and (
            self.max_severity is None or self.max_severity.rank < Severity.CRITICAL.rank
        )

    def top_findings(self, k: int = 3) -> list[Finding]:
        return sorted(self.findings, key=lambda f: f.weight, reverse=True)[:k]


class BatchReport(BaseModel):
    """Aggregate over many traces — the fleet-health view."""

    model_config = ConfigDict(extra="forbid")

    reports: list[AuditReport] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: now_utc().isoformat())

    @property
    def count(self) -> int:
        return len(self.reports)

    @property
    def mean_score(self) -> float:
        if not self.reports:
            return 0.0
        return round(sum(r.reliability_score for r in self.reports) / len(self.reports), 2)

    @property
    def pass_rate(self) -> float:
        if not self.reports:
            return 0.0
        return round(sum(1 for r in self.reports if r.passed) / len(self.reports), 4)

    def category_totals(self) -> dict[str, int]:
        totals: dict[str, int] = {}
        for r in self.reports:
            for cat, n in r.category_counts.items():
                totals[cat] = totals.get(cat, 0) + n
        return dict(sorted(totals.items(), key=lambda kv: kv[1], reverse=True))

    def worst(self, k: int = 5) -> list[AuditReport]:
        return sorted(self.reports, key=lambda r: r.reliability_score)[:k]


class AuditEngine:
    """Runs detectors and scores traces."""

    def __init__(
        self,
        detectors: Optional[Sequence[Detector]] = None,
        *,
        context: Optional[DetectorContext] = None,
        penalties: Optional[dict[Severity, float]] = None,
        category_caps: Optional[dict[FailureCategory, float]] = None,
    ) -> None:
        self.detectors: list[Detector] = list(
            detectors if detectors is not None else default_detectors()
        )
        self.context = context or DetectorContext()
        self.penalties = penalties or DEFAULT_PENALTIES
        self.category_caps = category_caps or DEFAULT_CATEGORY_CAPS

    # --- single trace -----------------------------------------------------
    def audit(self, trace: Trace) -> AuditReport:
        start = time.perf_counter()
        findings: list[Finding] = []
        ran: list[str] = []
        skipped: list[str] = []

        for det in self.detectors:
            if getattr(det, "requires_llm", False) and self.context.llm is None:
                skipped.append(det.name)
                continue
            try:
                result = det.analyze(trace, self.context) or []
                findings.extend(result)
                ran.append(det.name)
            except Exception:  # noqa: BLE001 - isolate detector failures
                skipped.append(det.name)
                findings.append(
                    Finding(
                        trace_id=trace.trace_id,
                        detector=det.name,
                        category=FailureCategory.NO_PROGRESS,
                        severity=Severity.INFO,
                        confidence=1.0,
                        summary=f"Detector '{det.name}' raised an exception and was "
                        "skipped (not counted against the score).",
                        evidence=[traceback.format_exc(limit=3)],
                        metadata={"detector_error": True},
                    )
                )

        score = self._score(trace, findings)
        sev_list = [f.severity for f in findings if not f.metadata.get("detector_error")]
        cat_counts: dict[str, int] = {}
        for f in findings:
            if f.metadata.get("detector_error"):
                continue
            cat_counts[f.category.value] = cat_counts.get(f.category.value, 0) + 1

        return AuditReport(
            trace_id=trace.trace_id,
            agent_name=trace.agent_name,
            reliability_score=score,
            status=trace.status,
            findings=findings,
            detectors_run=ran,
            detectors_skipped=skipped,
            duration_ms=round((time.perf_counter() - start) * 1000, 3),
            num_findings=len([f for f in findings if not f.metadata.get("detector_error")]),
            max_severity=max(sev_list, key=lambda s: s.rank) if sev_list else None,
            category_counts=cat_counts,
        )

    # --- batch ------------------------------------------------------------
    def audit_many(self, traces: Iterable[Trace]) -> BatchReport:
        return BatchReport(reports=[self.audit(t) for t in traces])

    # --- scoring ----------------------------------------------------------
    def _score(self, trace: Trace, findings: list[Finding]) -> float:
        score = 100.0

        # Hard floor for crashed runs: a trace that errored out is unreliable
        # regardless of detectors. We don't zero it (detectors add detail) but
        # we apply a baseline penalty.
        if trace.status is TraceStatus.ERROR:
            score -= 30.0
        elif trace.status is TraceStatus.TIMEOUT:
            score -= 20.0

        per_cat: dict[FailureCategory, float] = {}
        for f in findings:
            if f.metadata.get("detector_error"):
                continue
            base = self.penalties.get(f.severity, 0.0)
            penalty = base * f.confidence
            per_cat[f.category] = per_cat.get(f.category, 0.0) + penalty

        for cat, total in per_cat.items():
            cap = self.category_caps.get(cat)
            if cap is not None:
                total = min(total, cap)
            score -= total

        return round(max(0.0, min(100.0, score)), 2)

    def add_detector(self, detector: Detector) -> None:
        self.detectors.append(detector)
