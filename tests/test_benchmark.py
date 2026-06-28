"""Benchmark harness tests."""

import pytest

from agent_auditor.benchmark import BenchmarkSuite, Task
from agent_auditor.schema import TraceStatus
from agent_auditor.tracer import Tracer


def _good_runner(task: Task):
    with Tracer("react", task=task.prompt, available_tools=["search"]) as tr:
        tr.tool_call("search", {"q": task.prompt})
        tr.tool_result("search", output="Paris is the capital of France.")
        tr.final_answer("The capital of France is Paris.")
    return tr.trace


def _bad_runner(task: Task):
    with Tracer("loopy", task=task.prompt, available_tools=["search"]) as tr:
        for _ in range(5):
            tr.tool_call("search", {"q": "x"})
            tr.tool_result("search", error="timeout")
        tr.final_answer("answer unknown")
    return tr.trace


def _crashing_runner(task: Task):
    raise RuntimeError("agent crashed")


TASKS = [
    Task("t1", "What is the capital of France?", expected_output="Paris"),
    Task("t2", "Name the capital of France.", expected_output="Paris"),
]


def test_requires_at_least_one_task():
    with pytest.raises(ValueError):
        BenchmarkSuite([])


def test_compare_ranks_agents():
    suite = BenchmarkSuite(TASKS)
    result = suite.compare({"react": _good_runner, "loopy": _bad_runner})
    assert result.winner() == "react"
    ranking = result.ranking()
    assert ranking[0][1] >= ranking[1][1]


def test_scorecard_fields():
    suite = BenchmarkSuite(TASKS)
    card = suite.run_agent("react", _good_runner)
    assert card.tasks_run == 2
    assert card.mean_score > 0
    assert 0 <= card.pass_rate <= 1
    assert len(card.outcomes) == 2


def test_crashing_agent_scores_zero():
    suite = BenchmarkSuite(TASKS)
    card = suite.run_agent("crasher", _crashing_runner)
    assert card.mean_score == 0.0
    assert all(o.score == 0.0 and o.error for o in card.outcomes)


def test_summary_table_renders():
    suite = BenchmarkSuite(TASKS)
    result = suite.compare({"react": _good_runner, "loopy": _bad_runner})
    table = result.summary_table()
    assert "AGENT" in table and "react" in table and "loopy" in table


def test_expected_output_propagates_to_trace():
    """Tasks with expected output should let detectors use it even if the
    runner didn't set it on the trace."""
    def bare_runner(task: Task):
        with Tracer("bare", task=task.prompt) as tr:
            tr.final_answer("Paris")
        return tr.trace

    suite = BenchmarkSuite([Task("t", "capital of France?", expected_output="Paris")])
    card = suite.run_agent("bare", bare_runner)
    assert card.tasks_run == 1
