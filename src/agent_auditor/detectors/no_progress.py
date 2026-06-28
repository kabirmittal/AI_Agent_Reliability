"""No-progress / efficiency detector.

Distinct from looping (identical repeats): here the agent keeps *doing
different things* but never converges. Signals:

* **Step-budget overrun** — exceeded a configured or metadata-provided
  ``max_steps`` budget.
* **Reasoning churn** — many LLM/reasoning steps relative to tool calls, i.e.
  the agent is "thinking in circles" without acting (or vice-versa, acting
  without ever concluding).
* **No terminal answer** — a long run that simply never produced a final
  answer (and wasn't an exception).
"""

from __future__ import annotations

from ..schema import StepType, Trace, TraceStatus
from .base import Detector, DetectorContext, FailureCategory, Finding


class NoProgressDetector(Detector):
    name = "no_progress"
    category = FailureCategory.NO_PROGRESS

    @classmethod
    def default_options(cls) -> dict:
        return {
            "default_max_steps": 25,
            "churn_min_steps": 8,
            # if reasoning steps are this multiple of tool calls (and there are
            # few/no tool calls), flag thinking-in-circles
            "reasoning_to_action_ratio": 4.0,
        }

    def analyze(self, trace: Trace, ctx: DetectorContext) -> list[Finding]:
        findings: list[Finding] = []
        ordered = trace.ordered()

        # --- step budget -----------------------------------------------------
        budget = trace.metadata.get("max_steps") or self.options["default_max_steps"]
        try:
            budget = int(budget)
        except (TypeError, ValueError):
            budget = int(self.options["default_max_steps"])
        action_like = [
            s for s in ordered
            if s.type in (StepType.TOOL_CALL, StepType.LLM_CALL, StepType.RETRIEVAL)
        ]
        if len(action_like) > budget:
            findings.append(
                self._finding(
                    trace,
                    summary=f"Run used {len(action_like)} actions, exceeding the "
                    f"budget of {budget}.",
                    confidence=0.7,
                    evidence=[f"{len(action_like)} action steps vs budget {budget}."],
                    remediation="Enforce a hard step cap and a 'are we done?' "
                    "checkpoint; escalate or return partial results at the cap.",
                    metadata={"actions": len(action_like), "budget": budget},
                )
            )

        # --- reasoning churn -------------------------------------------------
        reasoning = trace.steps_of(StepType.REASONING, StepType.LLM_CALL)
        tools = trace.tool_calls()
        if (
            len(reasoning) >= int(self.options["churn_min_steps"])
            and len(reasoning) >= float(self.options["reasoning_to_action_ratio"]) * max(len(tools), 1)
            and len(tools) <= 2
        ):
            findings.append(
                self._finding(
                    trace,
                    summary=f"Heavy reasoning ({len(reasoning)} steps) with almost "
                    f"no action ({len(tools)} tool calls) — thinking in circles.",
                    confidence=0.55,
                    evidence=[
                        f"{len(reasoning)} reasoning/LLM steps, {len(tools)} tool calls."
                    ],
                    remediation="Bias the agent toward acting: limit consecutive "
                    "reasoning steps before it must take an action or conclude.",
                )
            )

        # --- never finished --------------------------------------------------
        has_final = any(s.type is StepType.FINAL_ANSWER for s in ordered)
        if (
            not has_final
            and not trace.final_output
            and trace.status not in (TraceStatus.ERROR,)
            and len(action_like) >= 3
        ):
            findings.append(
                self._finding(
                    trace,
                    category=FailureCategory.NO_PROGRESS,
                    summary="Run performed multiple actions but never produced a "
                    "final answer.",
                    confidence=0.6,
                    evidence=[f"No FINAL_ANSWER step across {len(ordered)} steps."],
                    remediation="Guarantee a terminal step: on reaching the cap or "
                    "a stop condition, emit the best available answer.",
                )
            )

        return findings
