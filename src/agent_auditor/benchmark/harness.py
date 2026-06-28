"""Benchmark harness.

Compare multiple agent implementations (e.g. ReAct vs Plan-and-Execute vs a
Reflection loop) on the *same* set of tasks, scored by the same auditor. This
turns "which architecture is more reliable?" from a vibe into a number.

You provide:
* a set of :class:`Task` objects (a prompt, optional expected output/tools), and
* one or more **agent runners** — callables ``(task) -> Trace`` that execute
  your agent and return a recorded trace (use :class:`~agent_auditor.Tracer`).

The harness runs every agent on every task, audits each run, and produces a
:class:`BenchmarkResult` with per-agent reliability, pass rate, failure-category
breakdowns, and per-task scores — plus a ranking.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from pydantic import BaseModel, Field

from ..engine import AuditEngine, AuditReport
from ..schema import Trace

__all__ = [
    "Task",
    "AgentRunner",
    "AgentScorecard",
    "BenchmarkResult",
    "BenchmarkSuite",
]


@dataclass
class Task:
    """A single benchmark task."""

    task_id: str
    prompt: str
    expected_output: Optional[str] = None
    expected_tools: Optional[list[str]] = None
    metadata: dict = field(default_factory=dict)


# A runner takes a Task and returns a recorded Trace.
AgentRunner = Callable[[Task], Trace]


class TaskOutcome(BaseModel):
    task_id: str
    trace_id: str
    score: float
    passed: bool
    num_findings: int
    top_categories: list[str] = Field(default_factory=list)
    error: Optional[str] = None


class AgentScorecard(BaseModel):
    """Aggregate performance of one agent across all tasks."""

    agent_name: str
    tasks_run: int
    mean_score: float
    median_score: float
    pass_rate: float
    worst_score: float
    total_findings: int
    category_counts: dict[str, int] = Field(default_factory=dict)
    mean_wall_ms: float = 0.0
    outcomes: list[TaskOutcome] = Field(default_factory=list)


class BenchmarkResult(BaseModel):
    """Full comparison across agents."""

    scorecards: list[AgentScorecard] = Field(default_factory=list)

    def ranking(self) -> list[tuple[str, float]]:
        """Agents sorted best-to-worst by mean reliability score."""
        return [
            (s.agent_name, s.mean_score)
            for s in sorted(self.scorecards, key=lambda s: s.mean_score, reverse=True)
        ]

    def winner(self) -> Optional[str]:
        r = self.ranking()
        return r[0][0] if r else None

    def summary_table(self) -> str:
        """A plain-text comparison table (handy for CLIs and CI logs)."""
        if not self.scorecards:
            return "(no results)"
        rows = [("AGENT", "RUNS", "MEAN", "MEDIAN", "PASS%", "WORST", "FINDINGS")]
        for s in sorted(self.scorecards, key=lambda s: s.mean_score, reverse=True):
            rows.append(
                (
                    s.agent_name[:24],
                    str(s.tasks_run),
                    f"{s.mean_score:.1f}",
                    f"{s.median_score:.1f}",
                    f"{s.pass_rate*100:.0f}%",
                    f"{s.worst_score:.1f}",
                    str(s.total_findings),
                )
            )
        widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        lines = []
        for ri, row in enumerate(rows):
            line = "  ".join(c.ljust(widths[i]) for i, c in enumerate(row))
            lines.append(line)
            if ri == 0:
                lines.append("  ".join("-" * widths[i] for i in range(len(row))))
        return "\n".join(lines)


class BenchmarkSuite:
    """Runs agents over tasks and scores them with the auditor."""

    def __init__(
        self,
        tasks: Sequence[Task],
        *,
        engine: Optional[AuditEngine] = None,
    ) -> None:
        if not tasks:
            raise ValueError("BenchmarkSuite needs at least one task.")
        self.tasks = list(tasks)
        self.engine = engine or AuditEngine()

    def run_agent(self, agent_name: str, runner: AgentRunner) -> AgentScorecard:
        outcomes: list[TaskOutcome] = []
        wall_times: list[float] = []
        cat_counts: dict[str, int] = {}

        for task in self.tasks:
            t0 = time.perf_counter()
            try:
                trace = runner(task)
                # ensure expectations propagate to the trace for detectors
                if task.expected_output and not trace.expected_output:
                    trace.expected_output = task.expected_output
                if task.expected_tools and not trace.expected_tools:
                    trace.expected_tools = task.expected_tools
                report: AuditReport = self.engine.audit(trace)
                wall = (time.perf_counter() - t0) * 1000
                wall_times.append(wall)
                for c, n in report.category_counts.items():
                    cat_counts[c] = cat_counts.get(c, 0) + n
                outcomes.append(
                    TaskOutcome(
                        task_id=task.task_id,
                        trace_id=trace.trace_id,
                        score=report.reliability_score,
                        passed=report.passed,
                        num_findings=report.num_findings,
                        top_categories=[f.category.value for f in report.top_findings(3)],
                    )
                )
            except Exception as exc:  # noqa: BLE001 - a crashing agent scores 0
                wall_times.append((time.perf_counter() - t0) * 1000)
                outcomes.append(
                    TaskOutcome(
                        task_id=task.task_id,
                        trace_id="",
                        score=0.0,
                        passed=False,
                        num_findings=0,
                        error=str(exc),
                    )
                )

        scores = [o.score for o in outcomes]
        return AgentScorecard(
            agent_name=agent_name,
            tasks_run=len(outcomes),
            mean_score=round(statistics.mean(scores), 2) if scores else 0.0,
            median_score=round(statistics.median(scores), 2) if scores else 0.0,
            pass_rate=round(sum(1 for o in outcomes if o.passed) / len(outcomes), 4),
            worst_score=round(min(scores), 2) if scores else 0.0,
            total_findings=sum(o.num_findings for o in outcomes),
            category_counts=dict(sorted(cat_counts.items(), key=lambda kv: kv[1], reverse=True)),
            mean_wall_ms=round(statistics.mean(wall_times), 2) if wall_times else 0.0,
            outcomes=outcomes,
        )

    def compare(self, agents: dict[str, AgentRunner]) -> BenchmarkResult:
        """Run every agent over every task and return a comparison."""
        cards = [self.run_agent(name, runner) for name, runner in agents.items()]
        return BenchmarkResult(scorecards=cards)
