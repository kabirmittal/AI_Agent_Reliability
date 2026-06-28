"""Detector contract and the ``Finding`` result type.

A detector is a small, single-responsibility unit that inspects a :class:`Trace`
and emits zero or more :class:`Finding` objects. Detectors are intentionally
*cheap and composable*: the engine runs many of them over the same trace.

Why heuristics + optional LLM
-----------------------------
Some failure modes (looping, tool-arg errors, no-progress) are crisply
detectable with deterministic rules — these are fast, free, and reproducible,
which is what you want in CI and production monitoring. Others (hallucination,
goal-drift) are fuzzy; for those we ship a defensible heuristic *and* allow an
optional LLM-backed judge. We never pretend a heuristic is ground truth: every
finding carries a calibrated ``confidence`` and a human-readable ``evidence``
trail so a reviewer can judge for themselves.
"""

from __future__ import annotations

import abc
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..schema import Severity, Trace, new_id

__all__ = [
    "FailureCategory",
    "Finding",
    "Detector",
    "DetectorContext",
]


class FailureCategory(str, Enum):
    """Taxonomy of agent failure modes.

    Grounded in observed production incidents and the public literature on
    agent evaluation. Each category maps to at least one detector.
    """

    LOOPING = "looping"  # repeating the same action without progress
    TOOL_MISUSE = "tool_misuse"  # bad args, unknown tool, wrong tool
    UNHANDLED_TOOL_ERROR = "unhandled_tool_error"  # tool failed, agent ignored it
    INSTRUCTION_DRIFT = "instruction_drift"  # wandered from the original goal
    HALLUCINATION = "hallucination"  # claims not grounded in context/tools
    NO_PROGRESS = "no_progress"  # many steps, no convergence
    PREMATURE_STOP = "premature_stop"  # stopped before completing the task
    SCHEMA_VIOLATION = "schema_violation"  # output violates required shape
    COST_ANOMALY = "cost_anomaly"  # abnormal token/$ burn
    LATENCY_ANOMALY = "latency_anomaly"  # abnormally slow step
    EMPTY_OUTPUT = "empty_output"  # produced nothing useful

    @property
    def default_severity(self) -> Severity:
        return {
            FailureCategory.LOOPING: Severity.HIGH,
            FailureCategory.TOOL_MISUSE: Severity.MEDIUM,
            FailureCategory.UNHANDLED_TOOL_ERROR: Severity.HIGH,
            FailureCategory.INSTRUCTION_DRIFT: Severity.MEDIUM,
            FailureCategory.HALLUCINATION: Severity.HIGH,
            FailureCategory.NO_PROGRESS: Severity.MEDIUM,
            FailureCategory.PREMATURE_STOP: Severity.MEDIUM,
            FailureCategory.SCHEMA_VIOLATION: Severity.MEDIUM,
            FailureCategory.COST_ANOMALY: Severity.LOW,
            FailureCategory.LATENCY_ANOMALY: Severity.LOW,
            FailureCategory.EMPTY_OUTPUT: Severity.HIGH,
        }[self]


class Finding(BaseModel):
    """A single detected issue within a trace."""

    model_config = ConfigDict(extra="forbid")

    finding_id: str = Field(default_factory=lambda: new_id("fd_"))
    trace_id: str
    detector: str = Field(description="Name of the detector that produced this.")
    category: FailureCategory
    severity: Severity
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="How sure the detector is. Heuristic detectors should be "
        "honestly calibrated, not always 1.0.",
    )
    summary: str = Field(description="One-line human summary.")
    evidence: list[str] = Field(
        default_factory=list,
        description="Concrete supporting facts (step indices, repeated calls, "
        "quoted snippets). This is what makes a finding auditable.",
    )
    step_indices: list[int] = Field(
        default_factory=list,
        description="Steps implicated, so the UI can highlight them.",
    )
    remediation: Optional[str] = Field(
        default=None, description="Suggested fix or mitigation."
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("confidence")
    @classmethod
    def _round_conf(cls, v: float) -> float:
        return round(float(v), 4)

    @property
    def weight(self) -> float:
        """severity-rank * confidence; used to score/rank a trace."""
        return (self.severity.rank + 1) * self.confidence


class DetectorContext(BaseModel):
    """Shared, optional services handed to detectors at run time.

    Notably an ``llm`` callable for detectors that want a model judge. It is a
    plain ``Callable[[str], str]`` so the project has *zero* hard dependency on
    any particular SDK — you wire in OpenAI, Anthropic, a local model, or a mock.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    llm: Optional[Any] = Field(
        default=None,
        description="Callable(prompt:str)->str enabling LLM-assisted detectors. "
        "When None, such detectors fall back to heuristics or skip.",
    )
    config: dict[str, Any] = Field(default_factory=dict)


class Detector(abc.ABC):
    """Base class for all detectors.

    Subclasses set ``name`` and ``category`` and implement :meth:`analyze`.
    Keep ``analyze`` pure and side-effect free so detectors can run in parallel
    and be unit-tested in isolation.
    """

    #: stable identifier, also used in config keys and the dashboard
    name: str = "base"
    #: the primary category this detector reports (a detector may emit others)
    category: FailureCategory = FailureCategory.NO_PROGRESS
    #: set True if the detector needs ctx.llm to do anything
    requires_llm: bool = False

    def __init__(self, **options: Any) -> None:
        #: per-detector tunables, merged over class defaults
        self.options: dict[str, Any] = {**self.default_options(), **options}

    @classmethod
    def default_options(cls) -> dict[str, Any]:
        """Override to declare tunable thresholds with sane defaults."""
        return {}

    @abc.abstractmethod
    def analyze(self, trace: Trace, ctx: DetectorContext) -> list[Finding]:
        """Inspect ``trace`` and return any findings (possibly empty)."""
        raise NotImplementedError

    # helper used by subclasses to build findings with shared defaults
    def _finding(
        self,
        trace: Trace,
        *,
        summary: str,
        confidence: float,
        evidence: Optional[list[str]] = None,
        step_indices: Optional[list[int]] = None,
        severity: Optional[Severity] = None,
        category: Optional[FailureCategory] = None,
        remediation: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Finding:
        cat = category or self.category
        return Finding(
            trace_id=trace.trace_id,
            detector=self.name,
            category=cat,
            severity=severity or cat.default_severity,
            confidence=confidence,
            summary=summary,
            evidence=evidence or [],
            step_indices=step_indices or [],
            remediation=remediation,
            metadata=metadata or {},
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<Detector {self.name}>"
