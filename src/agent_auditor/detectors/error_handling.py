"""Unhandled-error detector.

A tool fails (returns ``tool_error``) and the agent barrels ahead as if it
succeeded — then confidently produces a final answer built on nothing. This is
one of the nastiest production failures because the run *looks* successful.

Heuristics:
* A tool error with **no acknowledgement** in any subsequent reasoning/answer
  step (no mention of failure, retry, or alternative).
* A **final answer produced despite an unaddressed error** in the last leg of
  the run — escalated severity, because the user receives a fabricated result.
"""

from __future__ import annotations

import re

from ..schema import StepType, Trace
from .base import Detector, DetectorContext, FailureCategory, Finding

# words that suggest the agent noticed something went wrong
_ACK_RE = re.compile(
    r"\b(error|fail(?:ed|ure)?|unable|could ?n.?t|retry|retrying|instead|"
    r"alternativ|fallback|fall ?back|exception|invalid|not found|timeout|"
    r"unavailable|problem|issue|apolog)\w*",
    re.IGNORECASE,
)


class ErrorHandlingDetector(Detector):
    name = "error_handling"
    category = FailureCategory.UNHANDLED_TOOL_ERROR

    def analyze(self, trace: Trace, ctx: DetectorContext) -> list[Finding]:
        ordered = trace.ordered()
        errors = [s for s in ordered if s.type is StepType.TOOL_RESULT and s.is_error]
        if not errors:
            return []

        findings: list[Finding] = []
        for err in errors:
            later = [s for s in ordered if s.index > err.index]
            acknowledged = any(
                _ACK_RE.search(s.content or "")
                for s in later
                if s.type in (StepType.REASONING, StepType.LLM_CALL, StepType.FINAL_ANSWER)
            )
            # did the agent retry the same tool afterwards? (some recovery)
            retried = any(
                s.type is StepType.TOOL_CALL and s.tool_name == err.tool_name
                for s in later
            )

            if acknowledged or retried:
                continue  # looks handled enough; don't cry wolf

            # Is there a final answer after this error? Then it's worse.
            final_after = next(
                (s for s in later if s.type is StepType.FINAL_ANSWER), None
            )
            sev = FailureCategory.UNHANDLED_TOOL_ERROR.default_severity
            summary = (
                f"Tool '{err.tool_name}' failed at step {err.index} but the agent "
                "neither acknowledged nor recovered from the error."
            )
            evidence = [f"Error: {str(err.tool_error)[:200]}"]
            steps = [err.index]
            conf = 0.7
            if final_after is not None:
                from ..schema import Severity

                sev = Severity.CRITICAL
                conf = 0.82
                summary = (
                    f"Tool '{err.tool_name}' failed at step {err.index}, yet the "
                    f"agent produced a final answer (step {final_after.index}) "
                    "without addressing the failure — the result is likely "
                    "fabricated or incomplete."
                )
                steps.append(final_after.index)

            findings.append(
                self._finding(
                    trace,
                    summary=summary,
                    severity=sev,
                    confidence=conf,
                    evidence=evidence,
                    step_indices=steps,
                    remediation="Treat tool errors as control-flow: surface them to "
                    "the model, require an explicit recovery branch, and block "
                    "final answers while unresolved errors remain.",
                )
            )
        return findings
