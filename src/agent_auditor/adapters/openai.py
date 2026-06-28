"""OpenAI chat-completions adapter.

Converts a list of OpenAI-style chat messages (the kind you accumulate when
running a tool-calling loop) into a canonical :class:`Trace`.

Handles:
* ``system`` message -> trace.system_prompt
* first ``user`` message -> trace.task (if not given)
* ``assistant`` messages with ``tool_calls`` -> a TOOL_CALL step per call
* ``assistant`` messages with plain content -> LLM_CALL / FINAL_ANSWER
* ``tool`` / ``function`` role messages -> TOOL_RESULT steps (paired by id/name)
* usage dicts (``{"prompt_tokens":..,"completion_tokens":..}``) attached to
  assistant turns

This is intentionally defensive: real logs have ragged shapes. Anything it
can't classify becomes a reasoning step rather than an error.
"""

from __future__ import annotations

import json
from typing import Any

from ..schema import Step, StepType, Trace, TraceStatus

__all__ = ["from_messages"]


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            v = json.loads(raw)
            return v if isinstance(v, dict) else {"_value": v}
        except (json.JSONDecodeError, ValueError):
            return {"_raw": raw}
    return {}


def from_messages(
    messages: list[dict[str, Any]],
    *,
    agent_name: str = "openai-agent",
    task: str | None = None,
    available_tools: list[str] | None = None,
    status: str | TraceStatus = TraceStatus.SUCCESS,
    expected_output: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Trace:
    steps: list[Step] = []
    system_prompt: str | None = None
    derived_task: str | None = None
    idx = 0
    # map tool_call_id -> tool name so tool results can be paired
    call_names: dict[str, str] = {}
    last_assistant_tool: str | None = None

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if isinstance(content, list):
            # content parts (vision etc.) — join text parts
            content = " ".join(
                p.get("text", "") for p in content if isinstance(p, dict)
            ).strip() or None

        if role == "system":
            system_prompt = content if not system_prompt else f"{system_prompt}\n{content}"
            continue

        if role == "user":
            if derived_task is None and content:
                derived_task = content
            steps.append(Step(index=idx, type=StepType.HUMAN_INPUT, content=content))
            idx += 1
            continue

        if role == "assistant":
            usage = msg.get("usage") or {}
            tool_calls = msg.get("tool_calls") or []
            # legacy single function_call
            if not tool_calls and msg.get("function_call"):
                fc = msg["function_call"]
                tool_calls = [{"function": fc, "id": fc.get("name")}]

            if tool_calls:
                for tc in tool_calls:
                    fn = tc.get("function", tc)
                    name = fn.get("name", "unknown_tool")
                    args = _parse_args(fn.get("arguments"))
                    call_id = tc.get("id") or name
                    call_names[call_id] = name
                    last_assistant_tool = name
                    steps.append(
                        Step(
                            index=idx,
                            type=StepType.TOOL_CALL,
                            tool_name=name,
                            tool_input=args,
                            content=content,
                            prompt_tokens=usage.get("prompt_tokens"),
                            completion_tokens=usage.get("completion_tokens"),
                            metadata={"tool_call_id": call_id},
                        )
                    )
                    idx += 1
            elif content:
                # plain assistant text; classify the last one as final later
                steps.append(
                    Step(
                        index=idx,
                        type=StepType.LLM_CALL,
                        content=content,
                        prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens"),
                    )
                )
                idx += 1
            continue

        if role in ("tool", "function"):
            name = (
                call_names.get(msg.get("tool_call_id", ""))
                or msg.get("name")
                or last_assistant_tool
                or "tool"
            )
            # detect error-ish tool results
            text = content if isinstance(content, str) else json.dumps(content, default=str)
            err = None
            low = (text or "").lower()
            if any(k in low for k in ("error", "exception", "traceback", "failed")):
                err = text
            steps.append(
                Step(
                    index=idx,
                    type=StepType.TOOL_RESULT,
                    tool_name=name,
                    tool_output=content,
                    tool_error=err,
                    metadata={"tool_call_id": msg.get("tool_call_id")},
                )
            )
            idx += 1
            continue

        # unknown role
        if content:
            steps.append(Step(index=idx, type=StepType.REASONING, content=str(content)))
            idx += 1

    # promote the final assistant text step to FINAL_ANSWER
    final_text: str | None = None
    for s in reversed(steps):
        if s.type is StepType.LLM_CALL and s.content:
            s.type = StepType.FINAL_ANSWER
            final_text = s.content
            break

    meta = dict(metadata or {})
    if available_tools is not None:
        meta.setdefault("available_tools", list(available_tools))

    status_enum = status if isinstance(status, TraceStatus) else TraceStatus(str(status))
    return Trace(
        agent_name=agent_name,
        task=task or derived_task or "",
        system_prompt=system_prompt,
        status=status_enum,
        steps=steps,
        final_output=final_text,
        expected_output=expected_output,
        metadata=meta,
    )
