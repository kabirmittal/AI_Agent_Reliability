"""Tool-misuse detector.

Flags ways agents abuse tools:

* **Unknown tool** — calling a tool not in the declared registry (when the
  trace declares ``available_tools`` / ``expected_tools``).
* **Malformed arguments** — a tool call whose input fails the tool's declared
  JSON-schema, or is empty when the tool requires arguments.
* **Result never used** — a tool returns a result that is never referenced by
  any later step (dead tool call → wasted cost, often a planning bug).
* **Repeated identical failure** — calling a tool that errored with the *same*
  arguments again (distinct from generic looping: here the tool explicitly
  failed and the agent retried blindly).
"""

from __future__ import annotations

import json
from typing import Any

from ..schema import StepType, Trace
from ..textutil import tokenize
from .base import Detector, DetectorContext, FailureCategory, Finding


class ToolMisuseDetector(Detector):
    name = "tool_misuse"
    category = FailureCategory.TOOL_MISUSE

    @classmethod
    def default_options(cls) -> dict:
        return {
            # if True, a tool call whose result is never textually referenced
            # later is flagged. Disable for agents that legitimately fire-and-forget.
            "flag_unused_results": True,
            # minimum token overlap to consider a later step "referenced" the result
            "reference_overlap": 0.12,
        }

    def analyze(self, trace: Trace, ctx: DetectorContext) -> list[Finding]:
        findings: list[Finding] = []
        findings.extend(self._unknown_tools(trace))
        findings.extend(self._malformed_args(trace))
        findings.extend(self._repeated_failures(trace))
        if self.options["flag_unused_results"]:
            findings.extend(self._unused_results(trace))
        return findings

    # --- unknown tool -----------------------------------------------------
    def _declared_tools(self, trace: Trace) -> set[str] | None:
        # Look in a few conventional places. None => we can't judge, so skip.
        meta_tools = trace.metadata.get("available_tools")
        if isinstance(meta_tools, (list, tuple, set)):
            return {str(t) for t in meta_tools}
        if trace.expected_tools:
            return set(trace.expected_tools)
        return None

    def _unknown_tools(self, trace: Trace) -> list[Finding]:
        declared = self._declared_tools(trace)
        if not declared:
            return []
        out: list[Finding] = []
        for s in trace.tool_calls():
            if s.tool_name and s.tool_name not in declared:
                out.append(
                    self._finding(
                        trace,
                        summary=f"Called undeclared tool '{s.tool_name}'.",
                        confidence=0.9,
                        evidence=[
                            f"Step {s.index} used '{s.tool_name}'; declared tools "
                            f"are {sorted(declared)}."
                        ],
                        step_indices=[s.index],
                        remediation="Constrain the model to the tool list (function "
                        "schema / allow-list) and reject hallucinated tool names "
                        "before execution.",
                    )
                )
        return out

    # --- malformed args ---------------------------------------------------
    def _malformed_args(self, trace: Trace) -> list[Finding]:
        out: list[Finding] = []
        for s in trace.tool_calls():
            schema = (s.metadata or {}).get("input_schema")
            required = []
            if isinstance(schema, dict):
                required = schema.get("required", []) or []
            inp = s.tool_input or {}

            # empty input where the schema requires fields
            missing = [k for k in required if k not in inp]
            if missing:
                out.append(
                    self._finding(
                        trace,
                        summary=f"Tool '{s.tool_name}' called without required "
                        f"argument(s): {missing}.",
                        confidence=0.85,
                        evidence=[f"Step {s.index} input keys: {sorted(inp)}."],
                        step_indices=[s.index],
                        remediation="Validate tool inputs against the schema and "
                        "return a structured error the agent can recover from.",
                    )
                )

            # input that isn't JSON-serializable is a red flag of a wiring bug
            try:
                json.dumps(inp, default=str)
            except (TypeError, ValueError):
                out.append(
                    self._finding(
                        trace,
                        summary=f"Tool '{s.tool_name}' received non-serializable "
                        "arguments.",
                        confidence=0.7,
                        evidence=[f"Step {s.index} input could not be serialized."],
                        step_indices=[s.index],
                    )
                )
        return out

    # --- repeated identical failure --------------------------------------
    def _repeated_failures(self, trace: Trace) -> list[Finding]:
        # Map tool-call signature -> indices where the *result* was an error.
        # We pair each TOOL_CALL with the next TOOL_RESULT of the same tool.
        out: list[Finding] = []
        ordered = trace.ordered()
        errored_sigs: dict[str, list[int]] = {}
        last_call_by_tool: dict[str, Any] = {}

        for s in ordered:
            if s.type is StepType.TOOL_CALL:
                last_call_by_tool[s.tool_name or ""] = s
            elif s.type is StepType.TOOL_RESULT and s.is_error:
                call = last_call_by_tool.get(s.tool_name or "")
                sig = call.tool_signature() if call else (s.tool_name or "")
                errored_sigs.setdefault(sig, []).append(
                    call.index if call else s.index
                )

        for sig, idxs in errored_sigs.items():
            if len(idxs) >= 2:
                name = sig.split(":", 1)[0]
                out.append(
                    self._finding(
                        trace,
                        category=FailureCategory.TOOL_MISUSE,
                        summary=f"Retried tool '{name}' with identical arguments "
                        f"after it errored {len(idxs)} times.",
                        confidence=0.8,
                        evidence=[f"Failing calls at steps {idxs}."],
                        step_indices=idxs,
                        remediation="On tool error, change the input or strategy "
                        "instead of resubmitting the same call.",
                        metadata={"failures": len(idxs)},
                    )
                )
        return out

    # --- unused result ----------------------------------------------------
    def _unused_results(self, trace: Trace) -> list[Finding]:
        ordered = trace.ordered()
        out: list[Finding] = []
        overlap_thr = float(self.options["reference_overlap"])

        for i, s in enumerate(ordered):
            if s.type is not StepType.TOOL_RESULT or s.is_error:
                continue
            result_text = _stringify(s.tool_output)
            if not result_text.strip():
                continue
            result_toks = set(tokenize(result_text))
            if not result_toks:
                continue
            # is the result echoed/used by any later content step?
            used = False
            for later in ordered[i + 1 :]:
                later_text = later.content or _stringify(later.tool_input)
                if not later_text:
                    continue
                later_toks = set(tokenize(later_text))
                if not later_toks:
                    continue
                overlap = len(result_toks & later_toks) / len(result_toks)
                if overlap >= overlap_thr:
                    used = True
                    break
            if not used:
                out.append(
                    self._finding(
                        trace,
                        category=FailureCategory.TOOL_MISUSE,
                        severity=FailureCategory.COST_ANOMALY.default_severity,
                        summary=f"Result of tool '{s.tool_name}' (step {s.index}) "
                        "appears unused by any later step.",
                        confidence=0.45,  # heuristic: deliberately modest
                        evidence=[
                            "No later step's text overlaps the tool result above "
                            f"the {overlap_thr:.0%} threshold."
                        ],
                        step_indices=[s.index],
                        remediation="Either the call was unnecessary (remove it to "
                        "save cost/latency) or its output was silently dropped.",
                        metadata={"low_confidence_heuristic": True},
                    )
                )
        return out


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return str(value)
