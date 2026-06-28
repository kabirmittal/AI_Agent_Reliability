"""Storage tests: persistence, retrieval, filtering, cascade."""

from datetime import datetime, timedelta, timezone

from agent_auditor.engine import AuditEngine
from agent_auditor.storage import TraceStore

from fixtures import clean_trace, looping_trace, unhandled_error_trace


def test_save_and_get_trace(tmp_db):
    with TraceStore(tmp_db) as store:
        tr = clean_trace()
        store.save_trace(tr)
        fetched = store.get_trace(tr.trace_id)
        assert fetched is not None
        assert fetched.agent_name == tr.agent_name
        assert fetched.num_steps == tr.num_steps


def test_save_and_get_report(tmp_db):
    with TraceStore(tmp_db) as store:
        tr = unhandled_error_trace()
        report = AuditEngine().audit(tr)
        store.save_trace(tr)
        store.save_report(report)
        fetched = store.get_report(tr.trace_id)
        assert fetched is not None
        assert fetched.reliability_score == report.reliability_score
        assert fetched.max_severity == report.max_severity


def test_list_traces_filter_by_agent(tmp_db):
    with TraceStore(tmp_db) as store:
        store.save_trace(clean_trace())
        store.save_trace(looping_trace(4))
        good = store.list_traces(agent_name="good-agent")
        assert len(good) == 1
        assert good[0].agent_name == "good-agent"
        assert len(store.list_traces()) == 2


def test_list_reports_filter_by_max_score(tmp_db):
    eng = AuditEngine()
    with TraceStore(tmp_db) as store:
        for t in (clean_trace(), unhandled_error_trace()):
            store.save_trace(t)
            store.save_report(eng.audit(t))
        low = store.list_reports(max_score=70)
        assert all(r.reliability_score <= 70 for r in low)
        assert len(low) >= 1


def test_counts_and_agents(tmp_db):
    eng = AuditEngine()
    with TraceStore(tmp_db) as store:
        for t in (clean_trace(), unhandled_error_trace()):
            store.save_trace(t)
            store.save_report(eng.audit(t))
        c = store.counts()
        assert c["traces"] == 2 and c["reports"] == 2
        assert set(store.agents()) == {"good-agent", "ignorer"}


def test_delete_cascades_report(tmp_db):
    eng = AuditEngine()
    with TraceStore(tmp_db) as store:
        tr = clean_trace()
        store.save_trace(tr)
        store.save_report(eng.audit(tr))
        store.delete_trace(tr.trace_id)
        assert store.get_trace(tr.trace_id) is None
        # FK cascade removes the report too
        assert store.get_report(tr.trace_id) is None


def test_upsert_replaces(tmp_db):
    with TraceStore(tmp_db) as store:
        tr = clean_trace()
        store.save_trace(tr)
        store.save_trace(tr)  # same id again
        assert store.counts()["traces"] == 1


def test_list_traces_since(tmp_db):
    with TraceStore(tmp_db) as store:
        store.save_trace(clean_trace())
        future = datetime.now(timezone.utc) + timedelta(days=1)
        assert store.list_traces(since=future) == []
        past = datetime.now(timezone.utc) - timedelta(days=1)
        assert len(store.list_traces(since=past)) == 1


def test_roundtrip_preserves_findings(tmp_db):
    eng = AuditEngine()
    with TraceStore(tmp_db) as store:
        tr = unhandled_error_trace()
        report = eng.audit(tr)
        store.save_trace(tr)
        store.save_report(report)
        fetched = store.get_report(tr.trace_id)
        assert len(fetched.findings) == len(report.findings)
        assert fetched.findings[0].category == report.findings[0].category
