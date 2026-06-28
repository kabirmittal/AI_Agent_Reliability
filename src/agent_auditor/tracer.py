"""Tracer SDK.

The developer-facing API for *recording* agent runs. It is deliberately tiny
and framework-agnostic: you wrap a run in a :class:`Tracer`, log steps as they
happen, and call :meth:`finish`. The tracer handles indexing, timing, optional
redaction, and (optionally) persistence + immediate auditing.

Two ergonomic styles are supported:

Context manager (recommended)::

    with Tracer("research-agent", task="Find Q3 revenue") as tr:
        tr.llm_call("thinking about which tool to use", ...)
        tr.tool_call("search", {"q": "Q3 revenue"})
        tr.tool_result("search", output="...")
        tr.final_answer("Q3 revenue was ...")
    report = tr.report  # if audit_on_finish=True

Manual::

    tr = Tracer("agent"); tr.start()
    ... ; tr.finish(status=TraceStatus.SUCCESS)

The tracer is thread-safe for appends so a single run shared across worker
threads won't corrupt step ordering.
"""

from __future__ import annotations

import threading
import time
from types import TracebackType
from typing import Any, Optional

from .engine import AuditEngine, AuditReport
from .redaction import RedactionPolicy, Redactor
from .schema import Step, StepType, Trace, TraceStatus, now_utc

__all__ = ["Tracer"]


class Tracer:
    """Records a single agent run into a :class:`Trace`."""

    def __init__(
        self,
        agent_name: str,
        *,
        task: str = "",
        system_prompt: Optional[str] = None,
        available_tools: Optional[list[str]] = None,
        expected_output: Optional[str] = None,
        max_steps: Optional[int] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        redaction: Optional[RedactionPolicy] = None,
        store: Optional[Any] = None,  # storage.TraceStore (duck-typed)
        audit_on_finish: bool = False,
        engine: Optional[AuditEngine] = None,
    ) -> None:
        meta: dict[str, Any] = dict(metadata or {})
        if available_tools is not None:
            meta.setdefault("available_tools", list(available_tools))
        if max_steps is not None:
            meta.setdefault("max_steps", int(max_steps))

        self.trace = Trace(
            agent_name=agent_name,
            task=task,
            system_prompt=system_prompt,
            expected_output=expected_output,
            tags=list(tags or []),
            metadata=meta,
        )
        self._lock = threading.Lock()
        self._index = 0
        self._step_start: Optional[float] = None
        self._redactor = Redactor(redaction) if redaction is not None else None
        self._store = store
        self._audit_on_finish = audit_on_finish
        self._engine = engine
        self.report: Optional[AuditReport] = None
        self._started = False

    # --- lifecycle --------------------------------------------------------
    def start(self) -> "Tracer":
        self.trace.started_at = now_utc()
        self.trace.status = TraceStatus.RUNNING
        self._started = True
        return self

    def __enter__(self) -> "Tracer":
        return self.start()

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> bool:
        if exc is not None:
            # capture the exception as the terminal state
            self.error(str(exc))
            self.finish(status=TraceStatus.ERROR)
            return False  # re-raise
        if self.trace.status is TraceStatus.RUNNING:
            self.finish(status=TraceStatus.SUCCESS)
        return False

    # --- step logging -----------------------------------------------------
    def _add(
        self,
        type_: StepType,
        *,
        content: Optional[str] = None,
        tool_name: Optional[str] = None,
        tool_input: Optional[dict[str, Any]] = None,
        tool_output: Any = None,
        tool_error: Optional[str] = None,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        cost_usd: Optional[float] = None,
        duration_ms: Optional[float] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Step:
        with self._lock:
            idx = self._index
            self._index += 1
        step = Step(
            index=idx,
            type=type_,
            content=content,
            tool_name=tool_name,
            tool_input=tool_input,
            tool_output=tool_output,
            tool_error=tool_error,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            duration_ms=duration_ms,
            metadata=metadata or {},
        )
        self.trace.add_step(step)
        return step

    def llm_call(
        self,
        content: str,
        *,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        cost_usd: Optional[float] = None,
        duration_ms: Optional[float] = None,
        **metadata: Any,
    ) -> Step:
        return self._add(
            StepType.LLM_CALL,
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            duration_ms=duration_ms,
            metadata=metadata,
        )

    def reasoning(self, content: str, **metadata: Any) -> Step:
        return self._add(StepType.REASONING, content=content, metadata=metadata)

    def tool_call(
        self,
        name: str,
        tool_input: Optional[dict[str, Any]] = None,
        *,
        input_schema: Optional[dict[str, Any]] = None,
        **metadata: Any,
    ) -> Step:
        if input_schema is not None:
            metadata = {**metadata, "input_schema": input_schema}
        return self._add(
            StepType.TOOL_CALL,
            tool_name=name,
            tool_input=tool_input or {},
            metadata=metadata,
        )

    def tool_result(
        self,
        name: str,
        output: Any = None,
        *,
        error: Optional[str] = None,
        duration_ms: Optional[float] = None,
        cost_usd: Optional[float] = None,
        **metadata: Any,
    ) -> Step:
        return self._add(
            StepType.TOOL_RESULT,
            tool_name=name,
            tool_output=output,
            tool_error=error,
            duration_ms=duration_ms,
            cost_usd=cost_usd,
            metadata=metadata,
        )

    def retrieval(self, content: str, *, output: Any = None, **metadata: Any) -> Step:
        return self._add(
            StepType.RETRIEVAL, content=content, tool_output=output, metadata=metadata
        )

    def human_input(self, content: str, **metadata: Any) -> Step:
        return self._add(StepType.HUMAN_INPUT, content=content, metadata=metadata)

    def final_answer(self, content: str, **metadata: Any) -> Step:
        self.trace.final_output = content
        return self._add(StepType.FINAL_ANSWER, content=content, metadata=metadata)

    def error(self, message: str, **metadata: Any) -> Step:
        """Record a terminal/agent-level error as a reasoning step tagged error."""
        return self._add(
            StepType.REASONING,
            content=f"[ERROR] {message}",
            metadata={**metadata, "agent_error": True},
        )

    # --- timing helper ----------------------------------------------------
    def step_timer(self) -> "_StepTimer":
        """Context manager that measures wall-clock for a block and returns the
        elapsed ms, handy for populating ``duration_ms`` manually."""
        return _StepTimer()

    # --- finish -----------------------------------------------------------
    def finish(
        self,
        status: TraceStatus = TraceStatus.SUCCESS,
        *,
        final_output: Optional[str] = None,
    ) -> Trace:
        if final_output is not None:
            self.trace.final_output = final_output
        self.trace.status = status
        self.trace.ended_at = now_utc()

        sealed = self.trace
        if self._redactor is not None:
            sealed = self._redactor.redact_trace(self.trace)

        if self._audit_on_finish:
            engine = self._engine or AuditEngine()
            self.report = engine.audit(sealed)

        if self._store is not None:
            self._store.save_trace(sealed)
            if self.report is not None and hasattr(self._store, "save_report"):
                self._store.save_report(self.report)

        # expose the (possibly redacted) sealed trace
        self.trace = sealed
        return sealed


class _StepTimer:
    def __enter__(self) -> "_StepTimer":
        self._t0 = time.perf_counter()
        self.elapsed_ms = 0.0
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.elapsed_ms = (time.perf_counter() - self._t0) * 1000.0
        return False
