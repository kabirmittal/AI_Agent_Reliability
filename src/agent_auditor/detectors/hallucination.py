"""Hallucination detector.

Hallucination is the hardest failure to detect without ground truth, so we are
explicit about scope and confidence. We look for *grounding gaps*: places where
the final answer asserts something the run never retrieved or computed.

Signals (each modest on its own; combined for confidence):

* **Numeric ungrounding** — numbers in the final answer that never appear in any
  tool output / retrieved context. Fabricated stats are a classic hallucination.
* **Citation fabrication** — the answer references a source/tool/URL that was
  never actually produced in the trace.
* **Unsupported answer** — a content-rich final answer in a run that performed
  retrieval/tool calls, yet shares almost no vocabulary with any of those
  results (the answer didn't come from the evidence it supposedly used).
* **LLM judge** (optional) — when ``ctx.llm`` exists and the trace has
  retrievable context, ask the model whether the answer is grounded.

We deliberately *do not* fire on short/clarifying answers or runs with no
external evidence step (nothing to ground against → we abstain).
"""

from __future__ import annotations

import re
from typing import Any

from ..schema import StepType, Trace
from ..textutil import extract_numbers, ngram_overlap, tokenize
from .base import Detector, DetectorContext, FailureCategory, Finding

_URL_RE = re.compile(r"https?://[^\s)\]}>\"']+")
# "according to X", "[1]", "source: X", "per the X tool"
_CITATION_RE = re.compile(
    r"(?:according to|per|source[:\s]|cited in|reference[:\s]|based on)\s+([A-Za-z0-9_.\- ]{2,40})",
    re.IGNORECASE,
)


class HallucinationDetector(Detector):
    name = "hallucination"
    category = FailureCategory.HALLUCINATION

    @classmethod
    def default_options(cls) -> dict:
        return {
            # answers shorter than this (chars) are exempt (greetings, asks)
            "min_answer_chars": 80,
            # below this answer/evidence ngram overlap we suspect ungrounding
            "support_overlap_floor": 0.10,
            # fraction of answer numbers that may be ungrounded before flagging
            "max_ungrounded_number_ratio": 0.34,
            "llm_blend": 0.6,
        }

    def analyze(self, trace: Trace, ctx: DetectorContext) -> list[Finding]:
        final = next(
            (s for s in reversed(trace.ordered()) if s.type is StepType.FINAL_ANSWER),
            None,
        )
        answer = (final.content if final else trace.final_output) or ""
        if len(answer.strip()) < int(self.options["min_answer_chars"]):
            return []

        evidence_text = self._evidence_corpus(trace)
        has_evidence = bool(evidence_text.strip())

        # If there's no retrieval/tool evidence at all, we can't assess grounding
        # from the trace alone; abstain unless an LLM judge is available.
        if not has_evidence and ctx.llm is None:
            return []

        reasons: list[str] = []
        score = 0.0
        answer_step = [final.index] if final else []

        # --- numeric ungrounding --------------------------------------------
        if has_evidence:
            ans_nums = extract_numbers(answer)
            if ans_nums:
                ev_nums = extract_numbers(evidence_text)
                ungrounded = {n for n in ans_nums if n not in ev_nums and not _is_trivial(n)}
                ratio = len(ungrounded) / len(ans_nums)
                if ratio > float(self.options["max_ungrounded_number_ratio"]):
                    score = max(score, 0.4 + 0.3 * ratio)
                    sample = sorted(ungrounded)[:6]
                    reasons.append(
                        f"{len(ungrounded)}/{len(ans_nums)} numbers in the answer "
                        f"(e.g. {sample}) do not appear in any tool/retrieval "
                        "output."
                    )

        # --- citation fabrication -------------------------------------------
        fabricated = self._fabricated_citations(answer, trace, evidence_text)
        if fabricated:
            score = max(score, 0.55)
            reasons.append(
                "Answer cites source(s) not present in the run: "
                f"{fabricated[:5]}."
            )

        # --- unsupported answer ---------------------------------------------
        if has_evidence:
            support = ngram_overlap(answer, evidence_text, n=2)
            if support < float(self.options["support_overlap_floor"]):
                # only meaningful if the answer is substantive
                if len(set(tokenize(answer))) >= 12:
                    score = max(score, 0.45)
                    reasons.append(
                        f"Answer shares little vocabulary (bigram overlap "
                        f"{support:.2f}) with the evidence it should be based on."
                    )

        # --- optional LLM judge ---------------------------------------------
        confidence = min(score, 0.65)
        if ctx.llm is not None and has_evidence:
            judged = self._llm_judge(ctx, evidence_text, answer)
            if judged is not None:
                blend = float(self.options["llm_blend"])
                confidence = blend * judged + (1 - blend) * min(score, 1.0)
                reasons.append(f"LLM grounding judge hallucination prob: {judged:.2f}.")

        if confidence < 0.45 or not reasons:
            return []

        return [
            self._finding(
                trace,
                summary="Final answer contains claims not grounded in the run's "
                "retrieved evidence (possible hallucination).",
                confidence=min(confidence, 0.92),
                evidence=reasons,
                step_indices=answer_step,
                remediation="Require the agent to cite the specific tool/retrieval "
                "step backing each claim, and add a grounding check that rejects "
                "answers whose assertions aren't supported by gathered evidence.",
                metadata={"has_evidence": has_evidence},
            )
        ]

    # --- helpers ---------------------------------------------------------
    def _evidence_corpus(self, trace: Trace) -> str:
        parts: list[str] = []
        for s in trace.ordered():
            if s.type is StepType.TOOL_RESULT and not s.is_error:
                parts.append(_stringify(s.tool_output))
            elif s.type is StepType.RETRIEVAL:
                parts.append(s.content or _stringify(s.tool_output))
        return "\n".join(p for p in parts if p)

    def _fabricated_citations(
        self, answer: str, trace: Trace, evidence_text: str
    ) -> list[str]:
        fabricated: list[str] = []

        # URLs in the answer that never appeared in evidence or task
        seen_urls = set(_URL_RE.findall(evidence_text)) | set(
            _URL_RE.findall(trace.task or "")
        )
        for url in set(_URL_RE.findall(answer)):
            if url not in seen_urls:
                fabricated.append(url)

        # named tool/source citations not matching any real tool or evidence
        tool_names = {s.tool_name for s in trace.tool_calls() if s.tool_name}
        ev_tokens = set(tokenize(evidence_text))
        for m in _CITATION_RE.findall(answer):
            cited = m.strip().rstrip(".,")
            cited_l = cited.lower()
            if cited_l in {t.lower() for t in tool_names}:
                continue
            # if none of the cited words appear in the evidence, suspect fabrication
            if not (set(tokenize(cited)) & ev_tokens) and len(cited) > 3:
                fabricated.append(cited)

        return list(dict.fromkeys(fabricated))  # dedupe, keep order

    def _llm_judge(self, ctx: DetectorContext, evidence: str, answer: str) -> float | None:
        prompt = (
            "You are auditing an AI agent answer for HALLUCINATION (claims not "
            "supported by the evidence the agent gathered).\n\n"
            f"EVIDENCE AVAILABLE TO THE AGENT:\n{evidence[:2500]}\n\n"
            f"AGENT'S ANSWER:\n{answer[:1500]}\n\n"
            "Estimate the probability that the answer contains unsupported or "
            "fabricated claims. Reply with ONLY a number from 0.0 (fully "
            "grounded) to 1.0 (clearly hallucinated)."
        )
        try:
            raw = str(ctx.llm(prompt)).strip()
        except Exception:  # noqa: BLE001
            return None
        from .instruction_drift import _parse_prob

        return _parse_prob(raw)


def _is_trivial(num: str) -> bool:
    # small integers (0-9), years, list ordinals are often fine; don't penalize
    try:
        f = float(num)
    except ValueError:
        return True
    return f.is_integer() and 0 <= f <= 9


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    import json

    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return str(value)
