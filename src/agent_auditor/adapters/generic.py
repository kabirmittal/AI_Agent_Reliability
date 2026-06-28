"""Generic adapter.

Convert loosely-structured logs (lists of dicts, JSON exports) into a canonical
:class:`Trace`. Useful when you have your own logging format and just want to
map fields once.

The expected shape is forgiving::

    {
      "agent_name": "my-agent",
      "task": "...",
      "system_prompt": "...",
      "status": "success",
      "steps": [
        {"type": "tool_call", "tool_name": "search", "tool_input": {...}},
        {"type": "tool_result", "tool_name": "search", "tool_output": "..."},
        {"type": "final_answer", "content": "..."}
      ]
    }

Unknown step types map to ``reasoning`` so nothing is silently dropped.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..schema import Step, StepType, Trace, TraceStatus

__all__ = ["from_dict", "from_steps"]

_TYPE_ALIASES = {
    "llm": StepType.LLM_CALL,
    "model": StepType.LLM_CALL,
    "generation": StepType.LLM_CALL,
    "llm_call": StepType.LLM_CALL,
    "tool": StepType.TOOL_CALL,
    "tool_call": StepType.TOOL_CALL,
    "action": StepType.TOOL_CALL,
    "tool_result": StepType.TOOL_RESULT,
    "observation": StepType.TOOL_RESULT,
    "tool_output": StepType.TOOL_RESULT,
    "reasoning": StepType.REASONING,
    "thought": StepType.REASONING,
    "scratchpad": StepType.REASONING,
    "final": StepType.FINAL_ANSWER,
    "final_answer": StepType.FINAL_ANSWER,
    "answer": StepType.FINAL_ANSWER,
    "output": StepType.FINAL_ANSWER,
    "retrieval": StepType.RETRIEVAL,
    "retrieve": StepType.RETRIEVAL,
    "human": StepType.HUMAN_INPUT,
    "human_input": StepType.HUMAN_INPUT,
    "user": StepType.HUMAN_INPUT,
}


def _coerce_type(raw: Any) -> StepType:
    if isinstance(raw, StepType):
        return raw
    key = str(raw or "reasoning").strip().lower()
    return _TYPE_ALIASES.get(key, StepType.REASONING)


def _coerce_dt(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
    if isinstance(raw, (int, float)):
        return datetime.fromtimestamp(raw, tz=timezone.utc)
    if isinstance(raw, str):
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def from_steps(
    agent_name: str,
    steps: list[dict[str, Any]],
    *,
    task: str = "",
    system_prompt: str | None = None,
    status: str | TraceStatus = TraceStatus.SUCCESS,
    **trace_kwargs: Any,
) -> Trace:
    """Build a Trace from a list of step dicts."""
    built: list[Step] = []
    for i, raw in enumerate(steps):
        st = _coerce_type(raw.get("type"))
        kwargs: dict[str, Any] = {
            "index": raw.get("index", i),
            "type": st,
            "content": raw.get("content") or raw.get("text"),
            "tool_name": raw.get("tool_name") or raw.get("name") or raw.get("tool"),
            "tool_input": raw.get("tool_input") or raw.get("input") or raw.get("args"),
            "tool_output": raw.get("tool_output")
            if "tool_output" in raw
            else raw.get("output", raw.get("result")),
            "tool_error": raw.get("tool_error") or raw.get("error"),
            "prompt_tokens": raw.get("prompt_tokens"),
            "completion_tokens": raw.get("completion_tokens"),
            "cost_usd": raw.get("cost_usd") or raw.get("cost"),
            "duration_ms": raw.get("duration_ms") or raw.get("latency_ms"),
            "metadata": raw.get("metadata", {}) or {},
        }
        ts = _coerce_dt(raw.get("timestamp") or raw.get("ts"))
        if ts is not None:
            kwargs["timestamp"] = ts
        # tool_* steps without a name would fail validation; demote to reasoning
        if st in (StepType.TOOL_CALL, StepType.TOOL_RESULT) and not kwargs["tool_name"]:
            kwargs["type"] = StepType.REASONING
            kwargs["tool_name"] = None
        built.append(Step(**{k: v for k, v in kwargs.items() if v is not None or k in ("tool_output",)}))

    final = next(
        (s.content for s in reversed(built) if s.type is StepType.FINAL_ANSWER), None
    )
    status_enum = status if isinstance(status, TraceStatus) else TraceStatus(str(status))
    return Trace(
        agent_name=agent_name,
        task=task,
        system_prompt=system_prompt,
        status=status_enum,
        steps=built,
        final_output=trace_kwargs.pop("final_output", final),
        **trace_kwargs,
    )


def from_dict(data: dict[str, Any]) -> Trace:
    """Build a Trace from a full dict export (see module docstring)."""
    return from_steps(
        agent_name=data.get("agent_name", "unknown-agent"),
        steps=data.get("steps", []),
        task=data.get("task", ""),
        system_prompt=data.get("system_prompt"),
        status=data.get("status", TraceStatus.SUCCESS),
        expected_output=data.get("expected_output"),
        expected_tools=data.get("expected_tools"),
        tags=data.get("tags", []),
        metadata=data.get("metadata", {}),
    )
