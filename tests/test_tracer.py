"""Tracer SDK tests."""

import pytest

from agent_auditor.engine import AuditEngine
from agent_auditor.redaction import RedactionPolicy
from agent_auditor.schema import StepType, TraceStatus
from agent_auditor.storage import TraceStore
from agent_auditor.tracer import Tracer


def test_context_manager_happy_path():
    with Tracer("a", task="do x") as tr:
        tr.reasoning("thinking")
        tr.tool_call("search", {"q": "x"})
        tr.tool_result("search", output="result")
        tr.final_answer("done")
    trace = tr.trace
    assert trace.status is TraceStatus.SUCCESS
    assert trace.ended_at is not None
    assert trace.num_steps == 4
    assert [s.index for s in trace.steps] == [0, 1, 2, 3]
    assert trace.final_output == "done"


def test_indices_are_sequential_and_typed():
    tr = Tracer("a").start()
    tr.llm_call("gen", prompt_tokens=5, completion_tokens=3, cost_usd=0.01)
    tr.retrieval("fetched docs", output=["d1", "d2"])
    tr.human_input("user says hi")
    trace = tr.finish()
    types = [s.type for s in trace.steps]
    assert types == [StepType.LLM_CALL, StepType.RETRIEVAL, StepType.HUMAN_INPUT]
    assert trace.steps[0].total_tokens == 8


def test_exception_recorded_as_error_and_reraised():
    with pytest.raises(ValueError):
        with Tracer("a", task="t") as tr:
            tr.tool_call("x", {})
            raise ValueError("boom")
    assert tr.trace.status is TraceStatus.ERROR
    # an error step was recorded
    assert any(s.metadata.get("agent_error") for s in tr.trace.steps)


def test_tool_call_with_schema_metadata():
    tr = Tracer("a").start()
    tr.tool_call("email", {"to": "x"}, input_schema={"required": ["to", "subject"]})
    trace = tr.finish()
    assert trace.steps[0].metadata["input_schema"]["required"] == ["to", "subject"]


def test_audit_on_finish_produces_report():
    tr = Tracer("a", task="What is 2+2?", audit_on_finish=True)
    tr.start()
    tr.final_answer("4")
    tr.finish()
    assert tr.report is not None
    assert 0 <= tr.report.reliability_score <= 100


def test_redaction_scrubs_secrets():
    policy = RedactionPolicy()
    tr = Tracer("a", task="login", redaction=policy)
    tr.start()
    tr.reasoning("the api key is sk-abcdef0123456789abcdef and email a@b.com")
    tr.tool_call("auth", {"password": "hunter2", "user": "bob"})
    trace = tr.finish()
    txt = trace.steps[0].content
    assert "sk-abcdef0123456789abcdef" not in txt
    assert "a@b.com" not in txt
    # sensitive key value masked
    assert trace.steps[1].tool_input["password"] != "hunter2"
    assert trace.steps[1].tool_input["user"] == "bob"


def test_store_persists_on_finish(tmp_db):
    store = TraceStore(tmp_db)
    tr = Tracer("a", task="t", store=store, audit_on_finish=True)
    tr.start()
    tr.final_answer("done")
    trace = tr.finish()
    fetched = store.get_trace(trace.trace_id)
    assert fetched is not None
    assert store.get_report(trace.trace_id) is not None
    store.close()


def test_step_timer_measures():
    tr = Tracer("a").start()
    with tr.step_timer() as t:
        sum(range(1000))
    assert t.elapsed_ms >= 0
    tr.finish()


def test_thread_safe_appends():
    import threading

    tr = Tracer("a").start()

    def worker():
        for _ in range(50):
            tr.reasoning("step")

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    trace = tr.finish()
    # 4 * 50 = 200 steps, indices unique and complete
    assert trace.num_steps == 200
    assert sorted(s.index for s in trace.steps) == list(range(200))
