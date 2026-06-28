# Detector reference

Each detector inspects a trace and emits zero or more **findings**. A finding
carries a category, a severity, an honest confidence (0–1), human-readable
evidence, and a suggested remediation. The engine turns findings into a score
(see [architecture.md](architecture.md)).

All detectors are pure functions of the trace. The two that *can* use an LLM
judge degrade gracefully to heuristics when no model is configured.

| Detector | Category | What it catches | Primary signals |
|---|---|---|---|
| `LoopingDetector` | `looping` | The agent repeats itself instead of progressing | ≥3 identical consecutive actions; A‑B‑A‑B oscillation; one action dominating ≥50% of a long run |
| `ToolMisuseDetector` | `tool_misuse` | Tools used wrongly | Calling an unknown tool; missing/empty required arguments; retrying identical failing calls; tool results never used |
| `ErrorHandlingDetector` | `unhandled_tool_error` | Failures swallowed silently | A tool error with no acknowledgement and no retry; **critical** when a final answer follows an unaddressed error (likely fabricated) |
| `InstructionDriftDetector` | `instruction_drift` | The answer wanders off-task | Low lexical relevance between task and final answer; relevance decaying over the run; optional LLM judge blended in |
| `HallucinationDetector` | `hallucination` | Claims not grounded in evidence | Numbers/citations in the answer absent from retrieved/tool evidence; low overlap between answer and evidence; abstains when there is no evidence to check |
| `NoProgressDetector` | `no_progress` | Effort without resolution | Exceeding a step budget; repeated reasoning churn with no tool/answer; never producing a final answer |
| `CostLatencyDetector` | `cost_anomaly`, `latency_anomaly` | Runaway cost or slow steps | Robust outlier detection (median + MAD modified z‑score, with a mean‑absolute‑deviation fallback); absolute floors; whole‑run budget caps |
| `OutputQualityDetector` | `empty_output`, `premature_stop`, `schema_violation` | The deliverable is bad | Empty/non-answer; bare refusal; promising work without delivering; invalid JSON or missing required keys when a format/schema is declared |

## Severity and confidence

- **Severity** (`info < low < medium < high < critical`) reflects how damaging
  the failure is if real. It maps to a score penalty.
- **Confidence** reflects how sure the detector is. Penalties are scaled by
  confidence, so a low-confidence medium finding barely moves the score, while
  a high-confidence critical finding moves it a lot.

A finding's **weight** (used for ranking in the UI and `top_findings`) is
`(severity_rank + 1) * confidence`.

## Tuning

Most detectors accept options via `default_detectors(options=...)` or by
constructing them directly, e.g.:

```python
from agent_auditor.detectors import LoopingDetector, CostLatencyDetector

detectors = [
    LoopingDetector(min_repeats=4),
    CostLatencyDetector(mad_z_threshold=4.0, latency_floor_ms=2000),
]
```

You can also pass per-trace budgets through `trace.metadata`, e.g.
`{"max_steps": 12, "max_total_cost_usd": 0.50}`.

## The LLM judge (optional)

`InstructionDriftDetector` and `HallucinationDetector` accept an optional
callable via `DetectorContext(llm=...)`. The callable takes a prompt string and
returns text; the detector parses a probability from it and blends it with the
heuristic. If the callable is absent or raises, the detector falls back to the
heuristic and never crashes the audit. This keeps the core dependency-free —
you wire in whatever model you already use.

```python
from agent_auditor import AuditEngine
from agent_auditor.detectors import DetectorContext

def my_llm(prompt: str) -> str:
    # call your model of choice; return its text answer
    ...

engine = AuditEngine(context=DetectorContext(llm=my_llm))
```
