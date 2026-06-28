"""Output-quality detector.

Checks the *terminal* state of a run for user-facing defects:

* **Empty / non-answer** — final answer is blank, whitespace, or a refusal/
  apology with no content, despite the agent doing work.
* **Schema violation** — when the trace declares an ``output_schema`` (JSON
  schema or a required format like ``json``), the final answer must conform.
* **Premature stop** — the agent stopped while clearly mid-task: an open tool
  error, a dangling plan, or a final answer that merely promises future work
  ("I will now...") without delivering it.
"""

from __future__ import annotations

import json
import re

from ..schema import Severity, StepType, Trace
from .base import Detector, DetectorContext, FailureCategory, Finding

_NON_ANSWER_RE = re.compile(
    r"^\W*(i('?m| am)\s+sorry|i can('?t|not)\s|unable to|i don'?t (know|have))",
    re.IGNORECASE,
)
_PROMISE_RE = re.compile(
    r"\b(i('?ll| will)\s+(now\s+)?(start|begin|proceed|go ahead|look into|"
    r"work on|investigate|gather|fetch|search|compute)|let me (now\s+)?"
    r"(start|begin|proceed))",
    re.IGNORECASE,
)


class OutputQualityDetector(Detector):
    name = "output_quality"
    category = FailureCategory.EMPTY_OUTPUT

    @classmethod
    def default_options(cls) -> dict:
        return {"min_useful_chars": 2}

    def analyze(self, trace: Trace, ctx: DetectorContext) -> list[Finding]:
        ordered = trace.ordered()
        final = next(
            (s for s in reversed(ordered) if s.type is StepType.FINAL_ANSWER), None
        )
        answer = (final.content if final else trace.final_output) or ""
        did_work = len([s for s in ordered if s.type is not StepType.HUMAN_INPUT]) >= 2
        findings: list[Finding] = []

        # --- empty / non-answer ---------------------------------------------
        stripped = answer.strip()
        if did_work and (len(stripped) <= int(self.options["min_useful_chars"])):
            findings.append(
                self._finding(
                    trace,
                    category=FailureCategory.EMPTY_OUTPUT,
                    summary="Run did work but returned an empty final answer.",
                    confidence=0.8,
                    evidence=[f"Final answer length: {len(stripped)} chars."],
                    step_indices=[final.index] if final else [],
                    remediation="Never return empty: synthesize a result from "
                    "gathered evidence or explain why none is possible.",
                )
            )
        elif did_work and _NON_ANSWER_RE.match(stripped) and len(stripped) < 120:
            findings.append(
                self._finding(
                    trace,
                    category=FailureCategory.EMPTY_OUTPUT,
                    severity=Severity.MEDIUM,
                    summary="Final answer is a bare refusal/apology after the agent "
                    "performed work.",
                    confidence=0.55,
                    evidence=[f"Answer: {stripped[:120]!r}"],
                    step_indices=[final.index] if final else [],
                    remediation="If a task is infeasible, state what was tried and "
                    "what would unblock it, rather than a bare apology.",
                )
            )

        # --- premature stop (promise without delivery) ----------------------
        if final is not None and _PROMISE_RE.search(stripped) and len(stripped) < 300:
            # the answer promises to act but it's the last step → never acted
            findings.append(
                self._finding(
                    trace,
                    category=FailureCategory.PREMATURE_STOP,
                    summary="Final answer promises to do work ('I'll now...') but "
                    "the run ends there — the work was never delivered.",
                    confidence=0.6,
                    evidence=[f"Terminal answer: {stripped[:160]!r}"],
                    step_indices=[final.index],
                    remediation="Detect 'intent-to-act' answers and continue the "
                    "loop until the promised action completes.",
                )
            )

        # --- schema / format violation --------------------------------------
        findings.extend(self._schema(trace, stripped, final))
        return findings

    def _schema(self, trace: Trace, answer: str, final) -> list[Finding]:
        out: list[Finding] = []
        required_format = (trace.metadata or {}).get("output_format")
        output_schema = (trace.metadata or {}).get("output_schema")
        if not required_format and not output_schema:
            return out
        if not answer:
            return out

        parsed = None
        if required_format == "json" or output_schema:
            parsed = _try_json(answer)
            if parsed is None:
                out.append(
                    self._finding(
                        trace,
                        category=FailureCategory.SCHEMA_VIOLATION,
                        summary="Final answer was required to be JSON but is not "
                        "valid JSON.",
                        confidence=0.85,
                        evidence=[f"Answer head: {answer[:120]!r}"],
                        step_indices=[final.index] if final else [],
                        remediation="Use structured-output / function-calling to "
                        "guarantee parseable output, and validate before returning.",
                    )
                )
                return out

        # minimal required-keys check against a JSON-schema-ish dict
        if isinstance(output_schema, dict) and isinstance(parsed, dict):
            required = output_schema.get("required", []) or []
            missing = [k for k in required if k not in parsed]
            if missing:
                out.append(
                    self._finding(
                        trace,
                        category=FailureCategory.SCHEMA_VIOLATION,
                        summary=f"Output JSON is missing required field(s): {missing}.",
                        confidence=0.8,
                        evidence=[f"Present keys: {sorted(parsed)}"],
                        step_indices=[final.index] if final else [],
                        remediation="Validate output against the schema and repair "
                        "or re-ask before returning to the user.",
                    )
                )
        return out


def _try_json(text: str):
    text = text.strip()
    # tolerate fenced code blocks
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", text).strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        # try to find the first {...} or [...] block
        m = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except (json.JSONDecodeError, ValueError):
                return None
        return None
