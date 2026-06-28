"""Metrics tests."""

from datetime import datetime, timedelta, timezone

from agent_auditor.engine import AuditEngine
from agent_auditor.metrics import compute_fleet_metrics, reliability_timeseries

from fixtures import clean_trace, looping_trace, unhandled_error_trace


def _reports():
    eng = AuditEngine()
    return [eng.audit(t) for t in (clean_trace(), unhandled_error_trace(), looping_trace(4))]


def test_fleet_metrics_empty():
    m = compute_fleet_metrics([])
    assert m.total_runs == 0
    assert m.mean_score == 0.0


def test_fleet_metrics_basic():
    m = compute_fleet_metrics(_reports())
    assert m.total_runs == 3
    assert 0 <= m.mean_score <= 100
    assert 0 <= m.pass_rate <= 1
    assert m.p10_score <= m.median_score <= 100
    # the broken traces contribute failure categories
    assert m.category_counts


def test_fleet_metrics_per_agent():
    m = compute_fleet_metrics(_reports())
    names = {a.agent_name for a in m.per_agent}
    assert {"good-agent", "ignorer", "loopy"} <= names
    for a in m.per_agent:
        assert a.runs >= 1
        assert 0 <= a.pass_rate <= 1


def test_category_rate_is_fraction_of_runs():
    m = compute_fleet_metrics(_reports())
    for _, rate in m.category_rate.items():
        assert 0 <= rate <= 1


def test_timeseries_buckets_by_day():
    eng = AuditEngine()
    rep = eng.audit(clean_trace())
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    pairs = [
        (base, rep),
        (base + timedelta(hours=2), rep),
        (base + timedelta(days=1), rep),
    ]
    series = reliability_timeseries(pairs, granularity="day")
    assert len(series) == 2  # two distinct days
    assert series[0].runs == 2  # first day had two runs
    assert all(0 <= s.mean_score <= 100 for s in series)


def test_timeseries_hourly_vs_daily():
    eng = AuditEngine()
    rep = eng.audit(clean_trace())
    base = datetime(2024, 1, 1, 10, 0, tzinfo=timezone.utc)
    pairs = [(base, rep), (base + timedelta(hours=1), rep)]
    assert len(reliability_timeseries(pairs, granularity="hour")) == 2
    assert len(reliability_timeseries(pairs, granularity="day")) == 1


def test_timeseries_empty():
    assert reliability_timeseries([]) == []
