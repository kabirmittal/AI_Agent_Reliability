"""Metrics aggregation.

Turns a collection of :class:`AuditReport` objects into the numbers a reliability
dashboard needs: score distributions, failure-category frequencies, per-agent
breakdowns, and a time-series of reliability so teams can see whether a change
made their agents better or worse.

Everything here is pure functions over reports, so it's trivial to test and to
feed from any storage backend.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from statistics import mean, median, pstdev
from typing import Iterable, Sequence

from pydantic import BaseModel, Field

from .engine import AuditReport
from .schema import Severity

__all__ = ["FleetMetrics", "TimeBucket", "compute_fleet_metrics", "reliability_timeseries"]


class AgentBreakdown(BaseModel):
    agent_name: str
    runs: int
    mean_score: float
    pass_rate: float
    top_category: str | None = None


class FleetMetrics(BaseModel):
    """Snapshot metrics across many audited runs."""

    total_runs: int = 0
    mean_score: float = 0.0
    median_score: float = 0.0
    score_stdev: float = 0.0
    pass_rate: float = 0.0
    p10_score: float = 0.0  # the unreliable tail
    severity_counts: dict[str, int] = Field(default_factory=dict)
    category_counts: dict[str, int] = Field(default_factory=dict)
    category_rate: dict[str, float] = Field(default_factory=dict)  # share of runs hit
    per_agent: list[AgentBreakdown] = Field(default_factory=list)
    detector_skips: dict[str, int] = Field(default_factory=dict)


class TimeBucket(BaseModel):
    bucket: str  # ISO date or datetime label
    runs: int
    mean_score: float
    pass_rate: float


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * pct
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    frac = k - lo
    return s[lo] + (s[hi] - s[lo]) * frac


def compute_fleet_metrics(reports: Iterable[AuditReport]) -> FleetMetrics:
    reports = list(reports)
    if not reports:
        return FleetMetrics()

    scores = [r.reliability_score for r in reports]
    sev_counts: dict[str, int] = defaultdict(int)
    cat_counts: dict[str, int] = defaultdict(int)
    cat_runs: dict[str, int] = defaultdict(int)  # runs with >=1 of this category
    skips: dict[str, int] = defaultdict(int)

    for r in reports:
        if r.max_severity is not None:
            sev_counts[r.max_severity.value] += 1
        for cat, n in r.category_counts.items():
            cat_counts[cat] += n
        for cat in set(r.category_counts):
            cat_runs[cat] += 1
        for d in r.detectors_skipped:
            skips[d] += 1

    n = len(reports)
    # per-agent
    by_agent: dict[str, list[AuditReport]] = defaultdict(list)
    for r in reports:
        by_agent[r.agent_name].append(r)
    per_agent: list[AgentBreakdown] = []
    for agent, rs in sorted(by_agent.items()):
        a_scores = [x.reliability_score for x in rs]
        a_cats: dict[str, int] = defaultdict(int)
        for x in rs:
            for c, k in x.category_counts.items():
                a_cats[c] += k
        top_cat = max(a_cats, key=a_cats.get) if a_cats else None
        per_agent.append(
            AgentBreakdown(
                agent_name=agent,
                runs=len(rs),
                mean_score=round(mean(a_scores), 2),
                pass_rate=round(sum(1 for x in rs if x.passed) / len(rs), 4),
                top_category=top_cat,
            )
        )

    return FleetMetrics(
        total_runs=n,
        mean_score=round(mean(scores), 2),
        median_score=round(median(scores), 2),
        score_stdev=round(pstdev(scores), 2) if n > 1 else 0.0,
        pass_rate=round(sum(1 for r in reports if r.passed) / n, 4),
        p10_score=round(_percentile(scores, 0.10), 2),
        severity_counts=dict(sev_counts),
        category_counts=dict(sorted(cat_counts.items(), key=lambda kv: kv[1], reverse=True)),
        category_rate={k: round(v / n, 4) for k, v in cat_runs.items()},
        per_agent=per_agent,
        detector_skips=dict(skips),
    )


def reliability_timeseries(
    pairs: Iterable[tuple[datetime, AuditReport]],
    *,
    granularity: str = "day",
) -> list[TimeBucket]:
    """Bucket (timestamp, report) pairs into a reliability time-series.

    ``granularity`` is one of 'hour' | 'day' | 'week'. Buckets are sorted.
    """
    fmt = {
        "hour": "%Y-%m-%dT%H:00",
        "day": "%Y-%m-%d",
        "week": "%Y-W%W",
    }.get(granularity, "%Y-%m-%d")

    buckets: dict[str, list[float]] = defaultdict(list)
    passes: dict[str, int] = defaultdict(int)
    for ts, rep in pairs:
        key = ts.strftime(fmt)
        buckets[key].append(rep.reliability_score)
        if rep.passed:
            passes[key] += 1

    out: list[TimeBucket] = []
    for key in sorted(buckets):
        vals = buckets[key]
        out.append(
            TimeBucket(
                bucket=key,
                runs=len(vals),
                mean_score=round(mean(vals), 2),
                pass_rate=round(passes[key] / len(vals), 4),
            )
        )
    return out
