"""Instruction-drift detector.

Over a long run, agents wander: they start on the user's goal and end up doing
something tangential. We measure how *on-topic* the run stays relative to the
original task (and system prompt), using two complementary signals:

* **Final-answer relevance** — lexical similarity between the original task and
  the final answer. A near-zero score on a non-trivial task is suspicious.
* **Relevance decay** — relevance of each action to the goal across the run.
  If the trajectory starts relevant and decays to near-zero, that's drift even
  if the final answer superficially mentions the topic.

Lexical similarity is a floor, not a ceiling. If ``ctx.llm`` is provided we add
a model judge that returns a calibrated drift probability; its verdict is
blended with the heuristic rather than blindly trusted.
"""

from __future__ import annotations

from statistics import mean

from ..schema import StepType, Trace
from ..textutil import cosine, jaccard, tokenize
from .base import Detector, DetectorContext, FailureCategory, Finding


class InstructionDriftDetector(Detector):
    name = "instruction_drift"
    category = FailureCategory.INSTRUCTION_DRIFT

    @classmethod
    def default_options(cls) -> dict:
        return {
            # below this final-answer relevance we consider drift plausible
            "final_relevance_floor": 0.08,
            # need at least this many words in the task to bother judging
            "min_task_tokens": 4,
            # need at least this many actions to assess a decay trend
            "min_actions_for_trend": 4,
            # weight given to LLM judge vs heuristic when both present
            "llm_blend": 0.6,
        }

    def analyze(self, trace: Trace, ctx: DetectorContext) -> list[Finding]:
        goal_text = " ".join(filter(None, [trace.task, trace.system_prompt or ""]))
        goal_toks = tokenize(goal_text)
        if len(goal_toks) < int(self.options["min_task_tokens"]):
            return []  # no meaningful goal to compare against

        findings: list[Finding] = []

        # --- signal 1: final answer relevance --------------------------------
        final = next(
            (s for s in reversed(trace.ordered()) if s.type is StepType.FINAL_ANSWER),
            None,
        )
        final_text = (final.content if final else trace.final_output) or ""
        final_rel = cosine(goal_toks, tokenize(final_text)) if final_text else 0.0

        # --- signal 2: relevance decay across actions ------------------------
        action_rels = self._relevance_series(trace, goal_toks)
        decay_flag, decay_detail = self._decay(action_rels)

        # heuristic drift score in [0,1]
        heur = 0.0
        reasons: list[str] = []
        floor = float(self.options["final_relevance_floor"])
        if final_text and final_rel < floor:
            heur = max(heur, 0.55 + (floor - final_rel))
            reasons.append(
                f"Final answer relevance to the task is only {final_rel:.2f} "
                f"(below {floor:.2f})."
            )
        if decay_flag:
            heur = max(heur, 0.5)
            reasons.append(decay_detail)

        if heur <= 0 and ctx.llm is None:
            return []

        # --- optional LLM judge ---------------------------------------------
        confidence = min(heur, 0.7)  # heuristic alone is capped — it's lexical
        if ctx.llm is not None:
            judged = self._llm_judge(ctx, trace, goal_text, final_text)
            if judged is not None:
                blend = float(self.options["llm_blend"])
                confidence = blend * judged + (1 - blend) * min(heur, 1.0)
                reasons.append(f"LLM judge drift probability: {judged:.2f}.")

        if confidence < 0.45:
            return []

        findings.append(
            self._finding(
                trace,
                summary="The run appears to drift from the original task.",
                confidence=min(confidence, 0.95),
                evidence=reasons or ["Heuristic relevance signals indicate drift."],
                step_indices=[final.index] if final else [],
                remediation="Re-inject the goal into the context periodically and "
                "add a self-check step ('does this action serve the user's "
                "original request?') before tool calls and final answers.",
                metadata={
                    "final_relevance": round(final_rel, 3),
                    "action_relevances": [round(r, 3) for r in action_rels],
                },
            )
        )
        return findings

    def _relevance_series(self, trace: Trace, goal_toks: list[str]) -> list[float]:
        rels: list[float] = []
        for s in trace.ordered():
            if s.type in (StepType.REASONING, StepType.LLM_CALL, StepType.TOOL_CALL):
                text = s.content or ""
                if s.type is StepType.TOOL_CALL:
                    text = f"{s.tool_name} {text}"
                if text.strip():
                    rels.append(jaccard(goal_toks, tokenize(text)))
        return rels

    def _decay(self, rels: list[float]) -> tuple[bool, str]:
        if len(rels) < int(self.options["min_actions_for_trend"]):
            return False, ""
        half = len(rels) // 2
        first, second = rels[:half], rels[half:]
        m1, m2 = mean(first), mean(second)
        # drift = was relevant, became irrelevant
        if m1 >= 0.12 and m2 <= 0.04 and (m1 - m2) >= 0.08:
            return True, (
                f"Goal relevance decayed from {m1:.2f} (first half) to "
                f"{m2:.2f} (second half) across the run."
            )
        return False, ""

    def _llm_judge(
        self, ctx: DetectorContext, trace: Trace, goal: str, final: str
    ) -> float | None:
        prompt = (
            "You are auditing an AI agent run for INSTRUCTION DRIFT (the agent "
            "wandering off the user's original goal).\n\n"
            f"ORIGINAL GOAL:\n{goal[:1500]}\n\n"
            f"AGENT'S FINAL OUTPUT:\n{final[:1500]}\n\n"
            "Did the agent stay on the user's goal? Reply with ONLY a number "
            "between 0.0 (perfectly on-goal) and 1.0 (completely drifted)."
        )
        try:
            raw = str(ctx.llm(prompt)).strip()
        except Exception:  # noqa: BLE001 - judge must never crash the engine
            return None
        return _parse_prob(raw)


def _parse_prob(raw: str) -> float | None:
    import re

    m = re.search(r"\d*\.?\d+", raw)
    if not m:
        return None
    try:
        v = float(m.group())
    except ValueError:
        return None
    return max(0.0, min(1.0, v))
