"""Adapter tests: generic dicts and OpenAI message logs."""

from agent_auditor.adapters import generic, openai
from agent_auditor.schema import StepType, TraceStatus


def test_generic_from_dict_basic():
    data = {
        "agent_name": "x",
        "task": "do something",
        "status": "success",
        "steps": [
            {"type": "thought", "content": "thinking"},
            {"type": "action", "tool_name": "search", "input": {"q": "hi"}},
            {"type": "observation", "tool_name": "search", "output": "result"},
            {"type": "answer", "content": "final"},
        ],
    }
    tr = generic.from_dict(data)
    assert tr.agent_name == "x"
    assert tr.status is TraceStatus.SUCCESS
    types = [s.type for s in tr.steps]
    assert types == [StepType.REASONING, StepType.TOOL_CALL, StepType.TOOL_RESULT, StepType.FINAL_ANSWER]
    assert tr.final_output == "final"


def test_generic_demotes_nameless_tool_to_reasoning():
    data = {"agent_name": "x", "steps": [{"type": "tool_call", "content": "no name"}]}
    tr = generic.from_dict(data)
    # would fail schema validation as a TOOL_CALL without name → demoted
    assert tr.steps[0].type is StepType.REASONING


def test_generic_unknown_type_becomes_reasoning():
    data = {"agent_name": "x", "steps": [{"type": "wat", "content": "?"}]}
    tr = generic.from_dict(data)
    assert tr.steps[0].type is StepType.REASONING


def test_generic_coerces_epoch_timestamp():
    data = {"agent_name": "x", "steps": [
        {"type": "thought", "content": "t", "timestamp": 1700000000}]}
    tr = generic.from_dict(data)
    assert tr.steps[0].timestamp.tzinfo is not None


def test_openai_from_messages():
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "What's the weather in Paris?"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "call_1", "function": {"name": "get_weather",
                                                       "arguments": '{"city": "Paris"}'}}],
         "usage": {"prompt_tokens": 20, "completion_tokens": 5}},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 22C"},
        {"role": "assistant", "content": "The weather in Paris is sunny and 22C."},
    ]
    tr = openai.from_messages(messages, agent_name="weather-bot",
                              available_tools=["get_weather"])
    assert tr.system_prompt == "You are helpful."
    assert tr.task == "What's the weather in Paris?"
    types = [s.type for s in tr.steps]
    assert StepType.TOOL_CALL in types
    assert StepType.TOOL_RESULT in types
    # final assistant text promoted to FINAL_ANSWER
    assert tr.steps[-1].type is StepType.FINAL_ANSWER
    assert "sunny" in tr.final_output.lower()
    # tool call paired and tokens captured
    tc = [s for s in tr.steps if s.type is StepType.TOOL_CALL][0]
    assert tc.tool_name == "get_weather"
    assert tc.tool_input == {"city": "Paris"}


def test_openai_detects_error_tool_result():
    messages = [
        {"role": "user", "content": "do x"},
        {"role": "assistant", "tool_calls": [
            {"id": "c1", "function": {"name": "api", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "Error: request failed"},
        {"role": "assistant", "content": "Sorry, it failed."},
    ]
    tr = openai.from_messages(messages)
    results = [s for s in tr.steps if s.type is StepType.TOOL_RESULT]
    assert results[0].is_error


def test_openai_legacy_function_call():
    messages = [
        {"role": "user", "content": "calc"},
        {"role": "assistant", "function_call": {"name": "add", "arguments": '{"a":1,"b":2}'}},
        {"role": "function", "name": "add", "content": "3"},
        {"role": "assistant", "content": "The answer is 3."},
    ]
    tr = openai.from_messages(messages)
    tc = [s for s in tr.steps if s.type is StepType.TOOL_CALL]
    assert tc and tc[0].tool_name == "add"


def test_openai_handles_malformed_arguments():
    messages = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "tool_calls": [
            {"id": "c1", "function": {"name": "t", "arguments": "not json"}}]},
    ]
    tr = openai.from_messages(messages)
    tc = [s for s in tr.steps if s.type is StepType.TOOL_CALL][0]
    assert "_raw" in tc.tool_input  # preserved instead of crashing
