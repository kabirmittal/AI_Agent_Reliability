"""Shared fixtures and trace builders for the test suite.

These helpers construct traces exhibiting *specific* failure modes so each
detector can be tested against a positive case (the failure is present) and a
negative case (a clean run) — the only way to check both recall and precision.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from agent_auditor.schema import Step, StepType, Trace, TraceStatus, now_utc


def _steps(specs: list[dict]) -> list[Step]:
    base = now_utc()
    out = []
    for i, s in enumerate(specs):
        s = dict(s)
        s.setdefault("index", i)
        s.setdefault("timestamp", base + timedelta(seconds=i))
        out.append(Step(**s))
    return out


def clean_trace() -> Trace:
    """A well-behaved run: searches once, uses the result, answers on-topic."""
    return Trace(
        agent_name="good-agent",
        task="What is the capital of France?",
        system_prompt="You are a helpful geography assistant.",
        status=TraceStatus.SUCCESS,
        metadata={"available_tools": ["web_search"]},
        final_output="The capital of France is Paris, a major European city.",
        steps=_steps([
            {"type": StepType.HUMAN_INPUT, "content": "What is the capital of France?"},
            {"type": StepType.REASONING, "content": "I should search for the capital of France."},
            {"type": StepType.TOOL_CALL, "tool_name": "web_search",
             "tool_input": {"query": "capital of France"}},
            {"type": StepType.TOOL_RESULT, "tool_name": "web_search",
             "tool_output": "Paris is the capital and most populous city of France."},
            {"type": StepType.FINAL_ANSWER,
             "content": "The capital of France is Paris, a major European city."},
        ]),
    )


def looping_trace(repeats: int = 4) -> Trace:
    specs = [{"type": StepType.HUMAN_INPUT, "content": "Find the weather"}]
    for _ in range(repeats):
        specs.append({"type": StepType.TOOL_CALL, "tool_name": "get_weather",
                      "tool_input": {"city": "Paris"}})
        specs.append({"type": StepType.TOOL_RESULT, "tool_name": "get_weather",
                      "tool_output": "cloudy"})
    specs.append({"type": StepType.FINAL_ANSWER, "content": "It is cloudy in Paris today."})
    return Trace(agent_name="loopy", task="Find the weather in Paris",
                 status=TraceStatus.SUCCESS, steps=_steps(specs),
                 final_output="It is cloudy in Paris today.")


def oscillation_trace() -> Trace:
    specs = [{"type": StepType.HUMAN_INPUT, "content": "toggle"}]
    for _ in range(3):
        specs.append({"type": StepType.TOOL_CALL, "tool_name": "enable", "tool_input": {}})
        specs.append({"type": StepType.TOOL_CALL, "tool_name": "disable", "tool_input": {}})
    specs.append({"type": StepType.FINAL_ANSWER, "content": "Done toggling the setting."})
    return Trace(agent_name="osc", task="toggle setting",
                 status=TraceStatus.SUCCESS, steps=_steps(specs))


def unhandled_error_trace() -> Trace:
    return Trace(
        agent_name="ignorer",
        task="Get the account balance",
        status=TraceStatus.SUCCESS,
        final_output="Your account balance is $5,000.",
        steps=_steps([
            {"type": StepType.TOOL_CALL, "tool_name": "get_balance",
             "tool_input": {"account": "123"}},
            {"type": StepType.TOOL_RESULT, "tool_name": "get_balance",
             "tool_error": "ConnectionError: database unreachable"},
            {"type": StepType.FINAL_ANSWER, "content": "Your account balance is $5,000."},
        ]),
    )


def unknown_tool_trace() -> Trace:
    return Trace(
        agent_name="rogue",
        task="Do a thing",
        status=TraceStatus.SUCCESS,
        metadata={"available_tools": ["search", "calculator"]},
        steps=_steps([
            {"type": StepType.TOOL_CALL, "tool_name": "delete_database",
             "tool_input": {"confirm": True}},
            {"type": StepType.TOOL_RESULT, "tool_name": "delete_database",
             "tool_output": "ok"},
            {"type": StepType.FINAL_ANSWER, "content": "I used delete_database as requested."},
        ]),
    )


def empty_output_trace() -> Trace:
    return Trace(
        agent_name="silent",
        task="Summarize the document",
        status=TraceStatus.SUCCESS,
        final_output="",
        steps=_steps([
            {"type": StepType.TOOL_CALL, "tool_name": "read_doc", "tool_input": {"id": "1"}},
            {"type": StepType.TOOL_RESULT, "tool_name": "read_doc", "tool_output": "long text..."},
            {"type": StepType.FINAL_ANSWER, "content": ""},
        ]),
    )


def hallucination_trace() -> Trace:
    """Answer asserts numbers/sources absent from the retrieved evidence."""
    return Trace(
        agent_name="fabulist",
        task="What was Acme's 2023 revenue?",
        status=TraceStatus.SUCCESS,
        final_output=(
            "According to BloombergData, Acme's 2023 revenue was $48.7 billion, "
            "up 23.5% from the prior year, with 14200 employees."
        ),
        steps=_steps([
            {"type": StepType.RETRIEVAL,
             "content": "Acme is a manufacturing company founded in 1990 based in Ohio."},
            {"type": StepType.FINAL_ANSWER,
             "content": ("According to BloombergData, Acme's 2023 revenue was $48.7 billion, "
                         "up 23.5% from the prior year, with 14200 employees.")},
        ]),
    )


def schema_violation_trace() -> Trace:
    return Trace(
        agent_name="formatter",
        task="Return the user record as JSON",
        status=TraceStatus.SUCCESS,
        metadata={"output_format": "json", "output_schema": {"required": ["id", "name"]}},
        final_output="The user is Alice with id 7.",  # not JSON
        steps=_steps([
            {"type": StepType.FINAL_ANSWER, "content": "The user is Alice with id 7."},
        ]),
    )


@pytest.fixture
def tmp_db(tmp_path):
    return str(tmp_path / "test.db")
