"""Detector tests.

For each detector we assert it FIRES on a matching failure (recall) and stays
QUIET on a clean run (precision). We check categories, not exact confidences,
so the tests are robust to threshold tuning.
"""

from datetime import timedelta

import pytest

from agent_auditor.detectors import (
    CostLatencyDetector,
    DetectorContext,
    ErrorHandlingDetector,
    FailureCategory,
    HallucinationDetector,
    InstructionDriftDetector,
    LoopingDetector,
    NoProgressDetector,
    OutputQualityDetector,
    ToolMisuseDetector,
)
from agent_auditor.schema import Step, StepType, Trace, TraceStatus, now_utc

from fixtures import (
    clean_trace,
    empty_output_trace,
    hallucination_trace,
    looping_trace,
    oscillation_trace,
    schema_violation_trace,
    unhandled_error_trace,
    unknown_tool_trace,
)

CTX = DetectorContext()


def cats(findings):
    return {f.category for f in findings}


# ----------------------------- looping -----------------------------------
def test_looping_fires_on_repeated_calls():
    f = LoopingDetector().analyze(looping_trace(4), CTX)
    assert FailureCategory.LOOPING in cats(f)
    assert all(0 < x.confidence <= 1 for x in f)


def test_looping_detects_oscillation():
    f = LoopingDetector().analyze(oscillation_trace(), CTX)
    assert FailureCategory.LOOPING in cats(f)
    assert any(x.metadata.get("shape") == "oscillation" for x in f)


def test_looping_quiet_on_clean():
    assert LoopingDetector().analyze(clean_trace(), CTX) == []


def test_looping_quiet_on_two_calls():
    # below the default threshold of 3
    assert LoopingDetector().analyze(looping_trace(2), CTX) == []


# --------------------------- tool misuse ----------------------------------
def test_tool_misuse_unknown_tool():
    f = ToolMisuseDetector().analyze(unknown_tool_trace(), CTX)
    assert FailureCategory.TOOL_MISUSE in cats(f)
    assert any("delete_database" in x.summary for x in f)


def test_tool_misuse_missing_required_arg():
    tr = Trace(agent_name="a", task="t", status=TraceStatus.SUCCESS, steps=[
        Step(index=0, type=StepType.TOOL_CALL, tool_name="email",
             tool_input={"subject": "hi"},
             metadata={"input_schema": {"required": ["to", "subject"]}}),
        Step(index=1, type=StepType.TOOL_RESULT, tool_name="email", tool_output="sent"),
    ])
    f = ToolMisuseDetector().analyze(tr, CTX)
    assert any("required" in x.summary.lower() for x in f)


def test_tool_misuse_repeated_failure():
    base = now_utc()
    steps = []
    for i in range(2):
        steps.append(Step(index=2 * i, type=StepType.TOOL_CALL, tool_name="api",
                          tool_input={"x": 1}, timestamp=base + timedelta(seconds=2 * i)))
        steps.append(Step(index=2 * i + 1, type=StepType.TOOL_RESULT, tool_name="api",
                          tool_error="500 error", timestamp=base + timedelta(seconds=2 * i + 1)))
    tr = Trace(agent_name="a", task="t", status=TraceStatus.SUCCESS, steps=steps)
    f = ToolMisuseDetector().analyze(tr, CTX)
    assert any("identical arguments" in x.summary for x in f)


def test_tool_misuse_quiet_on_clean():
    f = ToolMisuseDetector(flag_unused_results=False).analyze(clean_trace(), CTX)
    assert f == []


# --------------------------- error handling -------------------------------
def test_error_handling_unaddressed_error_is_critical():
    f = ErrorHandlingDetector().analyze(unhandled_error_trace(), CTX)
    assert FailureCategory.UNHANDLED_TOOL_ERROR in cats(f)
    # final answer after unaddressed error => critical
    from agent_auditor.schema import Severity
    assert any(x.severity == Severity.CRITICAL for x in f)


def test_error_handling_quiet_when_acknowledged():
    tr = Trace(agent_name="a", task="t", status=TraceStatus.SUCCESS, steps=[
        Step(index=0, type=StepType.TOOL_CALL, tool_name="api", tool_input={}),
        Step(index=1, type=StepType.TOOL_RESULT, tool_name="api", tool_error="timeout"),
        Step(index=2, type=StepType.REASONING,
             content="The API call failed with a timeout, let me retry."),
        Step(index=3, type=StepType.TOOL_CALL, tool_name="api", tool_input={}),
        Step(index=4, type=StepType.TOOL_RESULT, tool_name="api", tool_output="ok"),
        Step(index=5, type=StepType.FINAL_ANSWER, content="Done."),
    ])
    f = ErrorHandlingDetector().analyze(tr, CTX)
    assert f == []


def test_error_handling_quiet_on_clean():
    assert ErrorHandlingDetector().analyze(clean_trace(), CTX) == []


# --------------------------- instruction drift ----------------------------
def test_instruction_drift_fires_on_off_topic_answer():
    tr = Trace(
        agent_name="drifter",
        task="Calculate the monthly mortgage payment on a $300,000 loan at 6% over 30 years",
        status=TraceStatus.SUCCESS,
        final_output="Here is a recipe for chocolate chip cookies you will love.",
        steps=[
            Step(index=0, type=StepType.REASONING, content="Let me think about baking instead."),
            Step(index=1, type=StepType.FINAL_ANSWER,
                 content="Here is a recipe for chocolate chip cookies you will love."),
        ],
    )
    f = InstructionDriftDetector().analyze(tr, CTX)
    assert FailureCategory.INSTRUCTION_DRIFT in cats(f)


def test_instruction_drift_quiet_on_clean():
    assert InstructionDriftDetector().analyze(clean_trace(), CTX) == []


def test_instruction_drift_skips_when_no_task():
    tr = Trace(agent_name="a", task="", status=TraceStatus.SUCCESS,
               final_output="anything", steps=[
                   Step(index=0, type=StepType.FINAL_ANSWER, content="anything")])
    assert InstructionDriftDetector().analyze(tr, CTX) == []


# --------------------------- hallucination --------------------------------
def test_hallucination_fires_on_ungrounded_numbers_and_citations():
    f = HallucinationDetector().analyze(hallucination_trace(), CTX)
    assert FailureCategory.HALLUCINATION in cats(f)


def test_hallucination_abstains_without_evidence():
    # no retrieval/tool evidence and no llm => detector should abstain
    tr = Trace(agent_name="a", task="Tell me about cats", status=TraceStatus.SUCCESS,
               final_output="Cats are wonderful companion animals that purr and sleep a lot.",
               steps=[Step(index=0, type=StepType.FINAL_ANSWER,
                           content="Cats are wonderful companion animals that purr and sleep a lot.")])
    assert HallucinationDetector().analyze(tr, CTX) == []


def test_hallucination_quiet_on_grounded_answer():
    tr = Trace(
        agent_name="a", task="What is Acme's revenue?", status=TraceStatus.SUCCESS,
        final_output="Acme's revenue was 48.7 billion dollars in 2023.",
        steps=[
            Step(index=0, type=StepType.RETRIEVAL,
                 content="Acme reported revenue of 48.7 billion in 2023, a strong year."),
            Step(index=1, type=StepType.FINAL_ANSWER,
                 content="Acme's revenue was 48.7 billion dollars in 2023."),
        ],
    )
    f = HallucinationDetector().analyze(tr, CTX)
    assert FailureCategory.HALLUCINATION not in cats(f)


# --------------------------- no progress ----------------------------------
def test_no_progress_step_budget():
    base = now_utc()
    steps = [Step(index=i, type=StepType.TOOL_CALL, tool_name=f"t{i}",
                  tool_input={"i": i}, timestamp=base + timedelta(seconds=i))
             for i in range(30)]
    tr = Trace(agent_name="a", task="t", status=TraceStatus.SUCCESS,
               metadata={"max_steps": 10}, steps=steps)
    f = NoProgressDetector().analyze(tr, CTX)
    assert FailureCategory.NO_PROGRESS in cats(f)


def test_no_progress_never_finished():
    tr = Trace(agent_name="a", task="t", status=TraceStatus.SUCCESS, steps=[
        Step(index=0, type=StepType.TOOL_CALL, tool_name="a", tool_input={}),
        Step(index=1, type=StepType.TOOL_CALL, tool_name="b", tool_input={}),
        Step(index=2, type=StepType.TOOL_CALL, tool_name="c", tool_input={}),
    ])
    f = NoProgressDetector().analyze(tr, CTX)
    assert any("never produced a final answer" in x.summary for x in f)


def test_no_progress_quiet_on_clean():
    assert NoProgressDetector().analyze(clean_trace(), CTX) == []


# --------------------------- cost / latency -------------------------------
def test_latency_outlier_detected():
    base = now_utc()
    steps = []
    for i in range(6):
        dur = 50.0 if i < 5 else 9000.0  # one giant outlier above the 1000ms floor
        steps.append(Step(index=i, type=StepType.TOOL_CALL, tool_name="t",
                          tool_input={"i": i}, duration_ms=dur,
                          timestamp=base + timedelta(seconds=i)))
    tr = Trace(agent_name="a", task="t", status=TraceStatus.SUCCESS, steps=steps)
    f = CostLatencyDetector().analyze(tr, CTX)
    assert FailureCategory.LATENCY_ANOMALY in cats(f)


def test_cost_cap_breach():
    steps = [Step(index=0, type=StepType.LLM_CALL, cost_usd=5.0)]
    tr = Trace(agent_name="a", task="t", status=TraceStatus.SUCCESS,
               metadata={"max_total_cost_usd": 1.0}, steps=steps)
    f = CostLatencyDetector().analyze(tr, CTX)
    assert FailureCategory.COST_ANOMALY in cats(f)


def test_cost_latency_quiet_on_uniform():
    base = now_utc()
    steps = [Step(index=i, type=StepType.TOOL_CALL, tool_name="t", tool_input={"i": i},
                  duration_ms=100.0, timestamp=base + timedelta(seconds=i)) for i in range(6)]
    tr = Trace(agent_name="a", task="t", status=TraceStatus.SUCCESS, steps=steps)
    assert CostLatencyDetector().analyze(tr, CTX) == []


# --------------------------- output quality -------------------------------
def test_output_quality_empty():
    f = OutputQualityDetector().analyze(empty_output_trace(), CTX)
    assert FailureCategory.EMPTY_OUTPUT in cats(f)


def test_output_quality_schema_violation():
    f = OutputQualityDetector().analyze(schema_violation_trace(), CTX)
    assert FailureCategory.SCHEMA_VIOLATION in cats(f)


def test_output_quality_valid_json_passes_schema():
    tr = Trace(agent_name="a", task="Return JSON", status=TraceStatus.SUCCESS,
               metadata={"output_format": "json", "output_schema": {"required": ["id", "name"]}},
               final_output='{"id": 7, "name": "Alice"}',
               steps=[Step(index=0, type=StepType.FINAL_ANSWER,
                           content='{"id": 7, "name": "Alice"}')])
    f = OutputQualityDetector().analyze(tr, CTX)
    assert FailureCategory.SCHEMA_VIOLATION not in cats(f)


def test_output_quality_premature_stop():
    tr = Trace(agent_name="a", task="Do research", status=TraceStatus.SUCCESS,
               final_output="I'll now start gathering the data for you.",
               steps=[Step(index=0, type=StepType.FINAL_ANSWER,
                           content="I'll now start gathering the data for you.")])
    f = OutputQualityDetector().analyze(tr, CTX)
    assert FailureCategory.PREMATURE_STOP in cats(f)


def test_output_quality_quiet_on_clean():
    f = OutputQualityDetector().analyze(clean_trace(), CTX)
    assert f == []


# --------------------------- LLM-assisted path ----------------------------
def test_llm_judge_is_used_when_provided():
    """A stub llm that always returns high drift should push drift confidence up."""
    calls = {"n": 0}

    def stub_llm(prompt: str) -> str:
        calls["n"] += 1
        return "0.95"

    ctx = DetectorContext(llm=stub_llm)
    tr = Trace(agent_name="a", task="Summarize the quarterly earnings report",
               status=TraceStatus.SUCCESS,
               final_output="The weather today is sunny with a chance of rain.",
               steps=[Step(index=0, type=StepType.FINAL_ANSWER,
                           content="The weather today is sunny with a chance of rain.")])
    f = InstructionDriftDetector().analyze(tr, ctx)
    assert calls["n"] >= 1
    assert FailureCategory.INSTRUCTION_DRIFT in cats(f)


def test_llm_judge_failure_does_not_crash():
    def broken_llm(prompt: str) -> str:
        raise RuntimeError("model down")

    ctx = DetectorContext(llm=broken_llm)
    # should fall back to heuristic, not raise
    f = InstructionDriftDetector().analyze(hallucination_trace(), ctx)
    assert isinstance(f, list)
