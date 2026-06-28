"""Looping detector.

Catches the most common and most expensive agent failure: doing the same thing
over and over without making progress. We detect three shapes:

1. **Exact repetition** — the identical tool call (same name + args) issued
   ``threshold`` times. Strong signal; high confidence.
2. **Oscillation** — an A,B,A,B,... cycle between two actions (common when two
   tools "undo" each other or the model flip-flops).
3. **Near-saturation** — a single action makes up a dominant fraction of all
   actions in a long run, even if not perfectly consecutive.

We work over *tool signatures* (name + normalized args) from
:meth:`Step.tool_signature`, so argument ordering noise doesn't hide a loop.
"""

from __future__ import annotations

from collections import Counter

from ..schema import StepType, Trace
from .base import Detector, DetectorContext, FailureCategory, Finding


class LoopingDetector(Detector):
    name = "looping"
    category = FailureCategory.LOOPING

    @classmethod
    def default_options(cls) -> dict:
        return {
            # consecutive identical calls needed to flag exact repetition
            "exact_repeat_threshold": 3,
            # times an A,B oscillation must repeat to flag
            "oscillation_threshold": 2,
            # fraction of all actions a single signature must exceed (long runs)
            "saturation_fraction": 0.5,
            # only apply saturation rule once we have at least this many actions
            "saturation_min_actions": 6,
        }

    def analyze(self, trace: Trace, ctx: DetectorContext) -> list[Finding]:
        actions = [
            s
            for s in trace.ordered()
            if s.type in (StepType.TOOL_CALL, StepType.LLM_CALL, StepType.RETRIEVAL)
        ]
        if len(actions) < 2:
            return []

        sigs = [s.tool_signature() for s in actions]
        findings: list[Finding] = []

        findings.extend(self._exact_runs(trace, actions, sigs))
        findings.extend(self._oscillation(trace, actions, sigs))
        findings.extend(self._saturation(trace, actions, sigs))

        # De-duplicate: if exact repetition already fired for a signature, don't
        # also raise saturation for the same one (avoid double-counting).
        return self._dedupe(findings)

    # --- 1. exact consecutive runs ---------------------------------------
    def _exact_runs(self, trace, actions, sigs) -> list[Finding]:
        thr = int(self.options["exact_repeat_threshold"])
        out: list[Finding] = []
        run_start = 0
        for i in range(1, len(sigs) + 1):
            if i < len(sigs) and sigs[i] == sigs[run_start]:
                continue
            run_len = i - run_start
            if run_len >= thr:
                involved = actions[run_start:i]
                label = involved[0].tool_name or involved[0].type.value
                out.append(
                    self._finding(
                        trace,
                        summary=f"Repeated the same action '{label}' "
                        f"{run_len} times in a row without progressing.",
                        confidence=min(0.95, 0.6 + 0.1 * (run_len - thr)),
                        evidence=[
                            f"Steps {[s.index for s in involved]} share signature "
                            f"'{involved[0].tool_signature()[:120]}'."
                        ],
                        step_indices=[s.index for s in involved],
                        remediation="Add a loop-breaker: cap retries per tool, or "
                        "detect unchanged tool inputs and force a different "
                        "strategy / escalate to a human.",
                        metadata={"run_length": run_len, "shape": "exact_run"},
                    )
                )
            run_start = i
        return out

    # --- 2. oscillation A,B,A,B ------------------------------------------
    def _oscillation(self, trace, actions, sigs) -> list[Finding]:
        thr = int(self.options["oscillation_threshold"])
        out: list[Finding] = []
        n = len(sigs)
        i = 0
        while i < n - 3:
            a, b = sigs[i], sigs[i + 1]
            if a == b:
                i += 1
                continue
            # count how many full A,B repeats follow
            reps = 0
            j = i
            while j + 1 < n and sigs[j] == a and sigs[j + 1] == b:
                reps += 1
                j += 2
            if reps >= thr + 1:  # +1 because first A,B isn't yet a "repeat"
                involved = actions[i:j]
                la = actions[i].tool_name or a[:30]
                lb = actions[i + 1].tool_name or b[:30]
                out.append(
                    self._finding(
                        trace,
                        summary=f"Oscillating between '{la}' and '{lb}' "
                        f"{reps} times — flip-flopping without convergence.",
                        confidence=min(0.9, 0.55 + 0.12 * reps),
                        evidence=[
                            f"Alternating pattern over steps "
                            f"{[s.index for s in involved]}."
                        ],
                        step_indices=[s.index for s in involved],
                        remediation="Two actions are likely cancelling each other. "
                        "Track state between steps and forbid immediately "
                        "reversing the previous action.",
                        metadata={"repeats": reps, "shape": "oscillation"},
                    )
                )
                i = j
            else:
                i += 1
        return out

    # --- 3. saturation ----------------------------------------------------
    def _saturation(self, trace, actions, sigs) -> list[Finding]:
        if len(actions) < int(self.options["saturation_min_actions"]):
            return []
        frac = float(self.options["saturation_fraction"])
        counts = Counter(sigs)
        sig, c = counts.most_common(1)[0]
        share = c / len(sigs)
        if share >= frac and c >= 3:
            involved = [a for a, s in zip(actions, sigs) if s == sig]
            label = involved[0].tool_name or involved[0].type.value
            return [
                self._finding(
                    trace,
                    summary=f"Action '{label}' accounts for {share:.0%} of all "
                    f"actions ({c}/{len(sigs)}) — likely stuck.",
                    confidence=min(0.85, 0.5 + share / 2),
                    severity=None,
                    evidence=[
                        f"{c} of {len(sigs)} actions share one signature.",
                        f"Steps: {[s.index for s in involved][:20]}",
                    ],
                    step_indices=[s.index for s in involved],
                    remediation="The agent keeps returning to one action. Inspect "
                    "whether its result is being ignored or misread.",
                    metadata={"share": round(share, 3), "shape": "saturation"},
                )
            ]
        return []

    @staticmethod
    def _dedupe(findings: list[Finding]) -> list[Finding]:
        # Drop a saturation finding if an exact_run finding covers a superset
        exact_steps: set[int] = set()
        for f in findings:
            if f.metadata.get("shape") == "exact_run":
                exact_steps.update(f.step_indices)
        kept = []
        for f in findings:
            if f.metadata.get("shape") == "saturation" and set(
                f.step_indices
            ).issubset(exact_steps):
                continue
            kept.append(f)
        return kept
