"""Canonical trace schema for agent runs.

Every framework (OpenAI tool-calling, LangChain, custom loops) is normalized
into these models before analysis. Keeping a single, strict schema is what lets
the detection engine stay framework-agnostic.

Design notes
------------
* Models are immutable-ish: we allow construction but discourage mutation after
  a trace is sealed. The tracer seals a trace on ``finish()``.
* All timestamps are timezone-aware UTC. Naive datetimes are rejected.
* ``Step`` is deliberately a flat, tagged-union-style record rather than a class
  hierarchy. Real agent logs are messy; a single shape with optional fields is
  far easier to (de)serialize and to query in SQL than polymorphic subclasses.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

__all__ = [
    "StepType",
    "TraceStatus",
    "Severity",
    "Step",
    "Trace",
    "now_utc",
    "new_id",
]


def now_utc() -> datetime:
    """Timezone-aware current time. Used as the single clock source."""
    return datetime.now(timezone.utc)


def new_id(prefix: str = "") -> str:
    """Short, sortable-ish unique id. Prefix helps when eyeballing logs."""
    raw = uuid.uuid4().hex[:12]
    return f"{prefix}{raw}" if prefix else raw


class StepType(str, Enum):
    """The kind of event a step records.

    LLM_CALL        - a model generation (may include a tool-call decision)
    TOOL_CALL       - the agent invoked a tool with some input
    TOOL_RESULT     - the result (or error) returned by a tool
    REASONING       - intermediate thought / scratchpad text
    FINAL_ANSWER    - the agent's terminal output to the user
    RETRIEVAL       - a context/document fetch (RAG)
    HUMAN_INPUT     - a human-in-the-loop message
    """

    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    REASONING = "reasoning"
    FINAL_ANSWER = "final_answer"
    RETRIEVAL = "retrieval"
    HUMAN_INPUT = "human_input"


class TraceStatus(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    ERROR = "error"  # crashed / exception
    TIMEOUT = "timeout"
    RUNNING = "running"  # not yet finished


class Severity(str, Enum):
    """Severity of a finding. Ordered; see ``rank``."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return {
            Severity.INFO: 0,
            Severity.LOW: 1,
            Severity.MEDIUM: 2,
            Severity.HIGH: 3,
            Severity.CRITICAL: 4,
        }[self]

    # NOTE: this enum subclasses ``str``, which already supplies *alphabetical*
    # comparison operators. We must override ALL of them by rank, not just
    # __lt__ — otherwise max()/min() (which use __gt__) silently fall back to
    # string ordering and mis-rank severities (e.g. "medium" > "critical").
    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Severity):
            return NotImplemented
        return self.rank < other.rank

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Severity):
            return NotImplemented
        return self.rank <= other.rank

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Severity):
            return NotImplemented
        return self.rank > other.rank

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Severity):
            return NotImplemented
        return self.rank >= other.rank


class Step(BaseModel):
    """A single event in an agent run.

    Most fields are optional because different step types populate different
    subsets. Validators enforce the combinations that actually matter (e.g. a
    TOOL_CALL must name a tool).
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    # Computed fields are emitted by model_dump() but cannot be passed back in
    # under extra="forbid". Strip them on input so serialized traces round-trip
    # cleanly through storage / the API, while still rejecting genuine typos.
    @model_validator(mode="before")
    @classmethod
    def _drop_computed(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            data.pop("total_tokens", None)
        return data

    step_id: str = Field(default_factory=lambda: new_id("st_"))
    index: int = Field(ge=0, description="0-based position within the trace.")
    type: StepType
    timestamp: datetime = Field(default_factory=now_utc)
    duration_ms: Optional[float] = Field(
        default=None, ge=0, description="Wall-clock time this step took."
    )

    # Free-form text payload: reasoning text, the model's message, the answer.
    content: Optional[str] = None

    # Tool fields ----------------------------------------------------------
    tool_name: Optional[str] = None
    tool_input: Optional[dict[str, Any]] = None
    tool_output: Optional[Any] = None
    tool_error: Optional[str] = Field(
        default=None,
        description="Set when a tool raised / returned an error. Presence of "
        "this field is the canonical 'this tool failed' signal.",
    )

    # Token / cost accounting ---------------------------------------------
    prompt_tokens: Optional[int] = Field(default=None, ge=0)
    completion_tokens: Optional[int] = Field(default=None, ge=0)
    cost_usd: Optional[float] = Field(default=None, ge=0)

    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def _tz_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("timestamp must be timezone-aware (use UTC)")
        return v.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _check_type_invariants(self) -> "Step":
        if self.type is StepType.TOOL_CALL and not self.tool_name:
            raise ValueError("TOOL_CALL steps must set tool_name")
        if self.type is StepType.TOOL_RESULT and not self.tool_name:
            raise ValueError("TOOL_RESULT steps must set tool_name")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> Optional[int]:
        if self.prompt_tokens is None and self.completion_tokens is None:
            return None
        return (self.prompt_tokens or 0) + (self.completion_tokens or 0)

    @property
    def is_error(self) -> bool:
        return self.tool_error is not None

    def tool_signature(self) -> str:
        """A stable string identifying *what* this step did, used by the
        looping detector. Two tool calls with identical name+input share a
        signature. We sort dict keys so ordering noise doesn't matter."""
        import json

        name = self.tool_name or self.type.value
        try:
            payload = json.dumps(self.tool_input or {}, sort_keys=True, default=str)
        except (TypeError, ValueError):
            payload = str(self.tool_input)
        return f"{name}:{payload}"


class Trace(BaseModel):
    """A complete (or in-progress) agent run."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    # See Step._drop_computed — strip serialized computed fields on input so
    # persisted traces reload cleanly under extra="forbid".
    @model_validator(mode="before")
    @classmethod
    def _drop_computed(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            for key in ("duration_ms", "num_steps", "total_tokens", "total_cost_usd"):
                data.pop(key, None)
        return data

    trace_id: str = Field(default_factory=lambda: new_id("tr_"))
    agent_name: str = Field(min_length=1)
    task: str = Field(
        default="",
        description="The user goal / request that kicked off this run.",
    )
    system_prompt: Optional[str] = None

    started_at: datetime = Field(default_factory=now_utc)
    ended_at: Optional[datetime] = None
    status: TraceStatus = TraceStatus.RUNNING

    steps: list[Step] = Field(default_factory=list)
    final_output: Optional[str] = None

    # Optional ground-truth / expectations for evaluation. When present,
    # some detectors (e.g. hallucination, success-check) become much stronger.
    expected_output: Optional[str] = None
    expected_tools: Optional[list[str]] = None

    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    # --- validators -------------------------------------------------------
    @field_validator("started_at", "ended_at")
    @classmethod
    def _tz_aware(cls, v: Optional[datetime]) -> Optional[datetime]:
        if v is None:
            return v
        if v.tzinfo is None:
            raise ValueError("datetimes must be timezone-aware (use UTC)")
        return v.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _check_ordering(self) -> "Trace":
        if self.ended_at and self.ended_at < self.started_at:
            raise ValueError("ended_at cannot be before started_at")
        # step indices should be unique and contiguous-ish; we only enforce
        # uniqueness because some frameworks skip numbers.
        seen = [s.index for s in self.steps]
        if len(seen) != len(set(seen)):
            raise ValueError("step indices must be unique within a trace")
        return self

    # --- convenience ------------------------------------------------------
    @computed_field  # type: ignore[prop-decorator]
    @property
    def duration_ms(self) -> Optional[float]:
        if self.ended_at is None:
            return None
        return (self.ended_at - self.started_at).total_seconds() * 1000.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def num_steps(self) -> int:
        return len(self.steps)

    @property
    def total_tokens(self) -> int:
        return sum(s.total_tokens or 0 for s in self.steps)

    @property
    def total_cost_usd(self) -> float:
        return sum(s.cost_usd or 0.0 for s in self.steps)

    def steps_of(self, *types: StepType) -> list[Step]:
        wanted = set(types)
        return [s for s in self.steps if s.type in wanted]

    def tool_calls(self) -> list[Step]:
        return self.steps_of(StepType.TOOL_CALL)

    def ordered(self) -> list[Step]:
        """Steps sorted by index then timestamp (defensive against bad input)."""
        return sorted(self.steps, key=lambda s: (s.index, s.timestamp))

    def add_step(self, step: Step) -> None:
        """Append a step, auto-assigning index if the caller left it at the
        sentinel of len(steps)."""
        self.steps = [*self.steps, step]
