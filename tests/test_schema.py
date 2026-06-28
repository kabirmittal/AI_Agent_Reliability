"""Schema model tests: validation, invariants, computed fields."""

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from agent_auditor.schema import (
    Severity,
    Step,
    StepType,
    Trace,
    TraceStatus,
    new_id,
    now_utc,
)


def test_now_utc_is_tz_aware():
    assert now_utc().tzinfo is not None


def test_new_id_prefix_and_uniqueness():
    a, b = new_id("tr_"), new_id("tr_")
    assert a.startswith("tr_") and b.startswith("tr_")
    assert a != b


def test_step_rejects_naive_timestamp():
    with pytest.raises(ValidationError):
        Step(index=0, type=StepType.REASONING, timestamp=datetime(2024, 1, 1))


def test_step_converts_timestamp_to_utc():
    eastern = timezone(timedelta(hours=-5))
    s = Step(index=0, type=StepType.REASONING,
             timestamp=datetime(2024, 1, 1, 12, 0, tzinfo=eastern))
    assert s.timestamp.tzinfo == timezone.utc
    assert s.timestamp.hour == 17


def test_tool_call_requires_name():
    with pytest.raises(ValidationError):
        Step(index=0, type=StepType.TOOL_CALL)


def test_tool_result_requires_name():
    with pytest.raises(ValidationError):
        Step(index=0, type=StepType.TOOL_RESULT, tool_output="x")


def test_total_tokens_computed():
    s = Step(index=0, type=StepType.LLM_CALL, prompt_tokens=10, completion_tokens=5)
    assert s.total_tokens == 15
    s2 = Step(index=1, type=StepType.LLM_CALL)
    assert s2.total_tokens is None


def test_step_is_error_flag():
    ok = Step(index=0, type=StepType.TOOL_RESULT, tool_name="t", tool_output="x")
    bad = Step(index=1, type=StepType.TOOL_RESULT, tool_name="t", tool_error="boom")
    assert not ok.is_error and bad.is_error


def test_tool_signature_order_invariant():
    a = Step(index=0, type=StepType.TOOL_CALL, tool_name="s", tool_input={"a": 1, "b": 2})
    b = Step(index=1, type=StepType.TOOL_CALL, tool_name="s", tool_input={"b": 2, "a": 1})
    assert a.tool_signature() == b.tool_signature()


def test_trace_duration_and_counts():
    start = now_utc()
    tr = Trace(
        agent_name="a",
        started_at=start,
        ended_at=start + timedelta(milliseconds=1500),
        steps=[
            Step(index=0, type=StepType.LLM_CALL, prompt_tokens=10, completion_tokens=2, cost_usd=0.01),
            Step(index=1, type=StepType.TOOL_CALL, tool_name="t", cost_usd=0.02),
        ],
    )
    assert tr.duration_ms == pytest.approx(1500.0)
    assert tr.num_steps == 2
    assert tr.total_tokens == 12
    assert tr.total_cost_usd == pytest.approx(0.03)


def test_trace_rejects_end_before_start():
    start = now_utc()
    with pytest.raises(ValidationError):
        Trace(agent_name="a", started_at=start, ended_at=start - timedelta(seconds=1))


def test_trace_rejects_duplicate_step_indices():
    with pytest.raises(ValidationError):
        Trace(agent_name="a", steps=[
            Step(index=0, type=StepType.REASONING),
            Step(index=0, type=StepType.REASONING),
        ])


def test_trace_requires_agent_name():
    with pytest.raises(ValidationError):
        Trace(agent_name="")


def test_steps_of_and_tool_calls():
    tr = Trace(agent_name="a", steps=[
        Step(index=0, type=StepType.TOOL_CALL, tool_name="t"),
        Step(index=1, type=StepType.REASONING, content="x"),
        Step(index=2, type=StepType.TOOL_CALL, tool_name="u"),
    ])
    assert len(tr.tool_calls()) == 2
    assert len(tr.steps_of(StepType.REASONING)) == 1


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        Trace(agent_name="a", bogus_field=123)


# --- Severity ordering (regression test for the str-enum comparison bug) ---
def test_severity_rank_ordering():
    assert Severity.INFO < Severity.LOW < Severity.MEDIUM < Severity.HIGH < Severity.CRITICAL


def test_severity_max_uses_rank_not_string():
    # "medium" > "critical" alphabetically; rank ordering must win.
    assert max([Severity.MEDIUM, Severity.CRITICAL]) == Severity.CRITICAL
    assert max([Severity.INFO, Severity.HIGH, Severity.LOW]) == Severity.HIGH
    assert min([Severity.MEDIUM, Severity.CRITICAL, Severity.HIGH]) == Severity.MEDIUM


def test_severity_sorted():
    s = sorted([Severity.HIGH, Severity.INFO, Severity.CRITICAL, Severity.LOW])
    assert s == [Severity.INFO, Severity.LOW, Severity.HIGH, Severity.CRITICAL]
